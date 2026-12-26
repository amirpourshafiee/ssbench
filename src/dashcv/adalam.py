"""AdaLAM (Adaptive Locally-Affine Matching; Cavalli, Larsson, Oswald, Sattler, Pollefeys, ECCV 2020): a match filter with no learned weights.

A confident match (mutual, clear ratio, best within its circle) is a seed. The matches around it should follow one local affine
map from photo to photo. The map is searched among pairs of the most confident neighbours, and a neighbourhood is kept only
when its inliers are far denser than chance. Descriptor ratios then only pick seeds, so good matches that fail the ratio test survive.

Written from the paper and kornia's implementation (Apache 2.0), with two differences: neighbour pairs are tried in a fixed order
with degenerate ones skipped, and angles are compared on the circle. C++ in native/core.cpp, NumPy version here (suffix _py).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .kinds import check_fast, distances_py
from .native import core, threads

FLOOR = 2.0**-24  # smallest residual area, so that exact fits keep a finite confidence


@dataclass(frozen=True)
class Params:
    area_ratio: float = 100  # image area over seed circle area: higher means more, smaller neighbourhoods
    expansion: float = 4  # neighbourhood radius over seed circle radius
    min_confidence: float = 200  # inlier density over the density expected by chance
    scale_rate: float = 1.5  # keypoint scale change may differ from the seed's by this factor
    max_scale: float = 5  # largest stretch of a local map
    angle: float = float(np.deg2rad(30))  # keypoint rotation may differ from the seed's by this much
    seed_ratio: float = 0.8
    iters: int = 128
    min_inliers: int = 6


def nearest(a, b, kind_a=None, kind_b=None, norm2=0.0, n_threads=None, fast=False):
    """For every row of a: nearest row of b of the same kind (-1 if there is none), distance ratio, and whether it is mutual.

    fast=True (8-bit descriptors only) compares each row with a short list of about 20 rows, those whose signs differ least from its own. It is 2 to 7 times
    faster and misses some neighbours, mostly unclear ones. Mutual then means nearest among the rows that had it on their list."""
    a, b = np.asarray(a), np.asarray(b)
    check_fast(a, b, fast)
    if a.dtype != np.int8 or b.dtype != np.int8:  # 8-bit descriptors have a faster matcher with the same result
        a, b = a.astype(np.float32, copy=False), b.astype(np.float32, copy=False)
    if len(a) == 0 or len(b) < 2:
        return np.full(len(a), -1, np.int32), np.ones(len(a), np.float32), np.zeros(len(a), bool)
    if core is None:
        return nearest_py(a, b, kind_a, kind_b, norm2, fast)
    return core.nearest_by_kind(a, b, kind_a, kind_b, norm2, n_threads or threads(), fast)


def nearest_py(a, b, kind_a=None, kind_b=None, norm2=0.0, fast=False):
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    nn, ratio, mutual = np.full(len(a), -1, np.int32), np.ones(len(a), np.float32), np.zeros(len(a), bool)
    ka, kb = (np.zeros(len(a), int), np.zeros(len(b), int)) if kind_a is None or kind_b is None else (np.asarray(kind_a), np.asarray(kind_b))
    for g in np.unique(ka):
        p, q = np.nonzero(ka == g)[0], np.nonzero(kb == g)[0]
        if len(p) == 0 or len(q) < 2:
            continue
        d = distances_py(a[p], b[q], norm2, fast)
        j = d.argmin(1)
        two = np.sqrt(np.partition(d, 1, axis=1)[:, :2])
        nn[p], mutual[p] = q[j], d.argmin(0)[j] == np.arange(len(p))
        ratio[p] = np.where(two[:, 1] > 0, two[:, 0] / np.maximum(two[:, 1], 1e-30), 1)
    return nn, ratio, mutual


def confidence(*a, **kw):
    """The first result of `consensus`."""
    return consensus(*a, **kw)[0]


def consensus(k0, k1, nn, ratio, mutual, size0, size1, scales=None, oris=None, params=Params(), n_threads=None):
    """(confidence of each match nn[i], 0 where it is rejected; local maps). size: (width, height). scales, oris: (first photo, second photo) or None.

    A row of the maps (px, py, qx, qy, a, b, c, d, confidence) is one accepted neighbourhood: near p, x goes to q + [[a, b], [c, d]] (x - p), in pixels.
    """
    s, o = scales or (None, None), oris or (None, None)
    if len(k0) == 0 or len(k1) == 0:
        return np.zeros(len(k0), np.float32), np.zeros((0, 9), np.float32)
    if core is None:
        return consensus_py(k0, k1, nn, ratio, mutual, size0, size1, scales, oris, params)
    q = core.AdalamParams()
    for k, v in asdict(params).items():
        setattr(q, k, v)
    return core.adalam(k0, k1, nn, ratio, mutual, s[0], s[1], o[0], o[1], float(size0[0] * size0[1]), float(size1[0] * size1[1]), q, n_threads or threads())[1:]


def confidence_py(*a, **kw):
    return consensus_py(*a, **kw)[0]


def consensus_py(k0, k1, nn, ratio, mutual, size0, size1, scales=None, oris=None, params=Params()):
    q, out, maps = params, np.zeros(len(k0), np.float32), []
    k0, k1, nn, ratio = np.asarray(k0, np.float32), np.asarray(k1, np.float32), np.asarray(nn), np.asarray(ratio, np.float32)
    r0, r1 = (np.float32(np.sqrt(w * h / q.area_ratio / np.pi)) for w, h in (size0, size1))
    order = np.nonzero(nn >= 0)[0]
    order = order[np.argsort(ratio[order], kind="stable")]
    cand = np.nonzero((nn >= 0) & np.asarray(mutual, bool) & (ratio < q.seed_ratio))[0]
    P, Q = k0[order], k1[nn[order]]
    ds = scales[1][nn[order]] / scales[0][order] if scales else None
    da = oris[1][nn[order]] - oris[0][order] if oris else None
    at = np.empty(len(k0), int)
    at[order] = np.arange(len(order))
    for s in cand:
        if ((((k0[cand] - k0[s]) ** 2).sum(1) < r0 * r0) & (ratio[cand] < ratio[s])).any():
            continue
        x, u = (P - k0[s]) / (q.expansion * r0), (Q - k1[nn[s]]) / (q.expansion * r1)
        near = ((x * x).sum(1) < 1) & ((u * u).sum(1) < 1)
        if ds is not None:
            r = ds[at[s]] / ds
            near &= (r < q.scale_rate) & (r > 1 / q.scale_rate)
        if da is not None:
            near &= np.cos(da - da[at[s]]) > np.cos(q.angle)
        ids, x, u = order[near], x[near], u[near]
        if len(ids) < q.min_inliers:
            continue
        first = np.zeros(len(ids), bool)
        first[np.unique(x, axis=0, return_index=True)[1]] = True
        only = np.zeros(len(ids), bool)
        only[np.unique(u, axis=0, return_index=True)[1]] = True
        first &= only
        j, i = np.tril_indices(min(len(ids), int(np.sqrt(2 * q.iters)) + 2), -1)
        i, j = i[:q.iters], j[:q.iters]
        det = x[i, 0] * x[j, 1] - x[j, 0] * x[i, 1]
        ok = np.abs(det) > 1e-6
        i, j, det = i[ok], j[ok], det[ok, None]
        A = np.stack([(u[i] * x[j, 1:] - u[j] * x[i, 1:]) / det, (x[i, :1] * u[j] - x[j, :1] * u[i]) / det], 2)
        best = max((_judge(a, x, u, first, q) for a in A), key=lambda f: f[:2], default=(0, 0, 0))
        if not best[0]:
            continue
        keep = _residual(best[3], x, u) <= best[2]
        X, U = x[keep].astype(float), u[keep].astype(float)
        if np.linalg.det(X.T @ X) <= 1e-12:
            continue
        f = _judge(np.linalg.solve(X.T @ X, X.T @ U).T.astype(np.float32), x, u, first, q)
        if f[0]:
            keep = ids[_residual(f[3], x, u) <= f[2]]
            out[keep] = np.maximum(out[keep], f[1])
            maps.append([*k0[s], *k1[nn[s]], *(f[3] * r1 / r0).ravel(), f[1]])
    return out, np.array(maps, np.float32).reshape(-1, 9)


def _residual(A, x, u):
    e = x @ A.T - u
    return (e * e).sum(1)


def _judge(A, x, u, first, q):
    """(support, confidence, residual area, A) of the largest consensus around the map A, or zeros when none beats chance.

    Wrong matches would spread evenly over the unit disc, so a residual area r^2 should hold a share r^2 of them. The inliers must
    exceed that min_confidence times, in total and over the last min_inliers of them. The seed and the fitted pair don't count.
    """
    a, b, c = (A[0] ** 2).sum(), (A[1] ** 2).sum(), (A[0] * A[1]).sum()
    d = np.sqrt((a - b) ** 2 + 4 * c * c)
    if not ((a + b - d) / 2 >= q.max_scale**-2 and (a + b + d) / 2 <= q.max_scale**2):
        return 0, 0, 0, A
    r, m, n = _residual(A, x, u), q.min_inliers, max(1, first.sum())
    o = np.argsort(r, kind="stable")
    o = o[r[o] <= 1 / q.min_confidence]
    area, ev = np.maximum(r[o], FLOOR), np.maximum(np.cumsum(first[o]) - 3, 0)
    ok = (ev >= m) & (ev >= n * q.min_confidence * area)
    ok[m:] &= ev[m:] - ev[:-m] >= n * q.min_confidence * np.maximum(area[m:] - area[:-m], FLOOR)
    if not ok.any():
        return 0, 0, 0, A
    k = np.nonzero(ok)[0][-1]
    return int(ev[k]), float(ev[k] / (n * area[k])), area[k], A


def match_adalam(f0, f1, params=Params(), use_scale=True, use_angle=True, mutual_only=True, fallback=0.8, n_threads=None):
    """(M, 2) index pairs between two Features, best match first. Scales and orientations are used when both sides have them.

    mutual_only drops matches that are not mutual nearest neighbours: best or close to best for every feature on MegaDepth scene 0015.
    When fewer than 8 matches survive, the ratio test at `fallback` decides instead.
    """
    nn, ratio, mutual = nearest(f0.descriptors, f1.descriptors, n_threads=n_threads)
    pick = lambda on, k: (getattr(f0, k), getattr(f1, k)) if on and getattr(f0, k) is not None and getattr(f1, k) is not None else None
    c = confidence(f0.keypoints, f1.keypoints, nn, ratio, mutual, f0.image_size, f1.image_size, pick(use_scale, "scales"), pick(use_angle, "oris"), params, n_threads)
    keep = (c > 0) & (mutual if mutual_only else True)
    if keep.sum() < 8:
        keep = mutual & (ratio < fallback)
    i = np.nonzero(keep)[0]
    i = i[np.argsort(ratio[i], kind="stable")]
    return np.stack([i, nn[i]], 1).astype(np.int64)
