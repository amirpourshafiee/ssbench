"""Viewpoint correction for DashPairMatcher: detect again in a photo compressed to look like the other photo's view.

DASH patches are squares, so a surface seen at a slant changes both what the detector finds and what the descriptor sees. AdaLAM's
accepted neighbourhoods already say how each part of the scene is stretched from photo to photo. Up to TOP dominant stretches are
taken from them; for each, the photo with more detail is compressed along the stretch, features are found again, and they are
matched against the other photo's ordinary features. New matches are added to the first ones.

When the first pass finds fewer than FEW matches there is little to learn a stretch from, so preset 2x compressions along both
photo axes are tried on either photo (view synthesis, as in ASIFT, Morel and Yu 2009, and MODS, Mishkin et al. 2015), and the best of
them then supplies the stretches. The settings were fixed on eight MegaDepth scenes outside every benchmark.

It gains 1.3 AUC@5 points indoors (ScanNet-1500), next to nothing on MegaDepth-1500 and about 3 on the photos of the Image Matching Challenge 2021,
for 2 to 2.5 times the time, so it is off by default. See docs/experiments.md, rounds fourteen and fifteen.
"""
import numpy as np

from . import adalam, filters

STRETCH, SPREAD, TOP = 1.25, 0.35, 3  # least stretch worth a pass; radius of a group (log stretch); passes
FEW, TILT = 60, 0.5
SAME = 2.0  # pixels: a new match this close to a kept one is dropped


def turn(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]])


def split(A):
    """A = rotation times stretch; returns the stretch as (ratio, unit direction of the larger axis in the first photo)."""
    _, S, Vt = np.linalg.svd(A)
    return S[..., 0] / np.maximum(S[..., 1], 1e-9), Vt[..., 0, :]


def dominant_stretches(maps):
    """Mean 2x2 map of each of the largest groups of local maps with a similar stretch, largest group first."""
    A = np.asarray(maps, float)[:, 4:8].reshape(-1, 2, 2)
    A = A[np.linalg.det(A) > 0]
    if not len(A):
        return []
    r, v = split(A)
    a = 2 * np.arctan2(v[:, 1], v[:, 0])  # an axis has no sign, so its angle is doubled
    X = np.log(r)[:, None] * np.stack([np.cos(a), np.sin(a)], 1)
    left, out = r > STRETCH, []
    near = np.linalg.norm(X[:, None] - X[None], axis=2) < SPREAD
    while left.any() and len(out) < TOP:
        s = ((near & left).sum(1) * left).argmax()
        m = near[s] & left
        out.append(A[m].mean(0))
        left &= ~m
    return out


def compress(img, B, device=None, threads=None):
    """img under the 2x2 map B (no axis longer than 1), low-passed first so that nothing aliases. Returns the photo and the 2x3 matrix.
    device: a gpu.Extractor that does the work and keeps the photo on its device."""
    _, S, Vt = np.linalg.svd(B)
    C = (Vt.T * (0.64 * np.maximum(1 / S**2 - 1, 0) + 0.01)) @ Vt
    r = min(25, int(3 * np.sqrt(C.max())) + 1)
    y, x = np.mgrid[-r:r + 1, -r:r + 1]
    I = np.linalg.inv(C)
    k = np.exp(-0.5 * (I[0, 0] * x * x + 2 * I[0, 1] * x * y + I[1, 1] * y * y)).astype(np.float32)
    h, w = img.shape
    c = np.array([[0, 0], [w, 0], [w, h], [0, h]]) @ B.T
    lo = c.min(0)
    M = np.c_[B, -lo]
    size = tuple(int(np.ceil(v)) for v in c.max(0) - lo)
    if device is not None:
        return device.compress(img, M, size, k / k.sum()), M
    y, x = np.nonzero(k > 1e-5)  # a photo is squeezed along one axis, so most of the kernel is empty
    return filters.warp(filters.sum_taps(img, x - r, y - r, k[y, x] / k[y, x].sum(), threads), M, size, threads), M


def features_in_view(dash, img, B, border=4, threads=None):
    """Upright DASH features of img seen under B, with positions and sizes in img's own pixels."""
    g, M = compress(img, B, dash.e if dash.backend == "gpu" and dash.e.compresses else None, threads)
    if min(g.shape) < 48:
        return None
    p, was = dash.e.params, dash.e.params.upright
    p.upright = True
    try:
        k, t, d = dash.detect_and_compute(g)
    finally:
        p.upright = was
    k = k.copy()
    k[:, :2] = (k[:, :2] - M[:, 2]) @ np.linalg.inv(B).T
    k[:, 2] /= np.sqrt(np.linalg.det(B))
    ok = (k[:, :2] > border).all(1) & (k[:, 0] < img.shape[1] - border) & (k[:, 1] < img.shape[0] - border)
    return k[ok], t[ok], d[ok]


def matcher(dash):
    """What provides `nearest` and `consensus` for this extractor's backend."""
    if dash.backend != "gpu":
        return adalam
    from .gpu import Matcher

    return Matcher(dash.e.dev)


def match_view(dash, img0, img1, f0, f1, A, angle, threads=1):
    """Matches (points in img0, in img1, ratios) and local maps, after compressing the photo that A shows in more detail."""
    first = np.linalg.det(A) <= 1  # the second photo is the coarser one
    r, v = split(A if first else np.linalg.inv(A))
    B = v[:, None] * v[None] * (1 - 1 / r) + np.eye(2) / r  # keeps the axis v, shortens the other one by r
    f = features_in_view(dash, img0 if first else img1, B if first else turn(-angle) @ B, threads=threads)
    if f is None:
        return None
    (k0, t0, d0), (k1, t1, d1) = (f, f1) if first else (f0, f)
    on = matcher(dash)
    nn, q, mutual = on.nearest(d0, d1, t0, t1, 512.0**2, threads, fast=dash.e.params.fast)
    c, maps = on.consensus(k0[:, :2], k1[:, :2], nn, q, mutual, img0.shape[::-1], img1.shape[::-1], (k0[:, 2], k1[:, 2]), n_threads=threads)
    i = np.nonzero((c > 0) & mutual)[0]
    return k0[i, :2], k1[nn[i], :2], q[i], maps


def alone(p, q, block=1024):
    """Which points of p have no point of q within SAME pixels."""
    return np.concatenate([(((p[i:i + block, None] - q[None]) ** 2).sum(2) > SAME**2).all(1) for i in range(0, len(p), block)])


def add(kept, new):
    """Appends the matches of `new` that are not within SAME pixels of a kept match in either photo."""
    if not len(new[0]) or not len(kept[0]):
        return kept if len(kept[0]) else new
    ok = alone(new[0], kept[0]) & alone(new[1], kept[1])
    return tuple(np.concatenate([a, b[ok]]) for a, b in zip(kept, new))


def extend(dash, img0, img1, f0, f1, base, maps, angle, threads=1):
    """Adds matches found in corrected views to `base` = (points in img0, in img1, ratios). Returns them and the number of extra passes."""
    look = lambda A: match_view(dash, img0, img1, f0, f1, A, angle, threads)
    found = [look(A) for A in dominant_stretches(maps)]
    if len(base[0]) < FEW or not len(maps):
        presets = [P for S in (np.diag([1, TILT]), np.diag([TILT, 1])) for P in (turn(angle) @ S * 0.999, turn(angle) @ np.linalg.inv(S) * 1.001)]
        tried = sorted((v for v in map(look, presets) if v), key=lambda v: -len(v[0]))
        found += tried + [look(A) for A in dominant_stretches(tried[0][3])] if tried else []
        found += [None] * (len(presets) - len(tried))
    out = base if len(maps) else tuple(x[:0] for x in base)  # without local maps, base is only the ratio test's guess
    for v in found:
        if v:
            out = add(out, v[:3])
    return (out if len(out[0]) else base), len(found)
