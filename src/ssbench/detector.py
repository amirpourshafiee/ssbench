"""Ziggurat: a training-free keypoint detector built on the score map of a learned model (ALIKED, default the authors'
rotation-trained aliked-n16rot), with classical techniques added one switch at a time so each can be measured on its own.

    c4        Rotation pooling. The score map is computed on the image rotated by 0, 90, 180 and 270 degrees (np.rot90, exact),
              rotated back and averaged, so the detector responds identically to an image and its 90-degree rotations.
              SIFT gets rotation invariance from an orientation-normalised descriptor; here the detector itself is pooled
              over the rotation group.
    pyramid   Scale space. The score map is computed on a pyramid (shrink factors `levels`), as SIFT does with its
              octaves. With `scale_select`, a candidate is kept only if its score is at least the best score in a 3x3 window
              of the neighbouring pyramid levels at the same image position: the Difference-of-Gaussians idea of keeping
              extrema in (x, y, scale), applied to a learned response. Each kept keypoint is described at its own level.
    subpixel  SIFT's localisation: fit a quadratic to the 3x3 score neighbourhood and move to its peak (offset clamped to half
              a pixel).
    edge_r    SIFT's edge rejection: drop peaks whose Hessian has principal-curvature ratio above r (tr^2 / det >= (r+1)^2 / r,
              or det <= 0). Points on edges slide along the edge and are poorly localised.
    anms      ORB-style spatial spread: adaptive non-maximal suppression (Brown et al.). Each point gets the distance to the
              nearest stronger point; the `max_kpts` points with the largest radii are kept,
              so keypoints cover the image instead of clustering on texture.

RANSAC and MAGSAC++ are not detector techniques; they remain the geometry step after matching (MAGSAC++ is used throughout).
"""
from __future__ import annotations

import cv2
import numpy as np

from .features import Features
from dashcv.native import core, threads

PRESETS = {
    "base": dict(),
    "sub": dict(subpixel=True),
    "edge": dict(edge_r=10.0),
    "anms": dict(anms=True),
    "c4": dict(c4=True),
    "pyr": dict(levels=(1.0, 0.71, 0.5, 0.35, 0.25)),
    "ss": dict(levels=(1.0, 0.71, 0.5, 0.35, 0.25), scale_select=True),
    "classic": dict(subpixel=True, edge_r=10.0, anms=True),
    # added after the c4 fresh-pair result showed that c4 without sub-pixel refinement localises worse than the stock detector
    "c4sub": dict(c4=True, subpixel=True),
    "full": dict(subpixel=True, edge_r=10.0, anms=True, c4=True, levels=(1.0, 0.71, 0.5, 0.35, 0.25), scale_select=True),
}


def local_maxima(sm: np.ndarray, radius: int = 2, threshold: float = 0.2, border: int = 4):
    """(y, x) of pixels that are the maximum of their (2r+1)^2 window and above threshold, away from the border."""
    k = 2 * radius + 1
    mx = cv2.dilate(sm, np.ones((k, k), np.uint8))
    peak = (sm >= mx) & (sm > threshold)
    peak[:border], peak[-border:], peak[:, :border], peak[:, -border:] = False, False, False, False
    ys, xs = np.nonzero(peak)
    return ys, xs


def derivatives(sm: np.ndarray, ys: np.ndarray, xs: np.ndarray):
    """Gradient and Hessian of the map at integer positions, by central differences."""
    c = sm[ys, xs]
    dx = (sm[ys, xs + 1] - sm[ys, xs - 1]) / 2
    dy = (sm[ys + 1, xs] - sm[ys - 1, xs]) / 2
    dxx = sm[ys, xs + 1] + sm[ys, xs - 1] - 2 * c
    dyy = sm[ys + 1, xs] + sm[ys - 1, xs] - 2 * c
    dxy = (sm[ys + 1, xs + 1] - sm[ys + 1, xs - 1] - sm[ys - 1, xs + 1] + sm[ys - 1, xs - 1]) / 4
    return dx, dy, dxx, dyy, dxy


def subpixel_offsets(sm, ys, xs):
    """Peak of the fitted quadratic, relative to the integer position, clamped to [-0.5, 0.5]."""
    dx, dy, dxx, dyy, dxy = derivatives(sm, ys, xs)
    det = dxx * dyy - dxy * dxy
    ok = np.abs(det) > 1e-12
    ox = np.where(ok, -(dyy * dx - dxy * dy) / np.where(ok, det, 1), 0.0)
    oy = np.where(ok, -(dxx * dy - dxy * dx) / np.where(ok, det, 1), 0.0)
    return np.clip(ox, -0.5, 0.5), np.clip(oy, -0.5, 0.5)


def edge_mask(sm, ys, xs, r: float = 10.0) -> np.ndarray:
    """True for blob-like peaks (both curvatures negative and similar), False for edge-like ones. SIFT's test."""
    _, _, dxx, dyy, dxy = derivatives(sm, ys, xs)
    tr, det = dxx + dyy, dxx * dyy - dxy * dxy
    return (det > 0) & (tr * tr * r < (r + 1) ** 2 * det)


def anms(pts: np.ndarray, scores: np.ndarray, n: int, robust: float = 1.0, chunk: int = 2048) -> np.ndarray:
    """Indices of the n points with the largest suppression radius: the distance to the nearest point ranked above it (ties broken
    by rank) whose score is at least `robust` times its own. robust = 1 is plain ANMS. Brown et al.'s robust variant (1.1) leaves
    a cluster of near-equal scores unsuppressed, which defeats the spreading, so it is not the default."""
    if len(pts) <= n:
        return np.argsort(-scores)
    order = np.argsort(-scores)
    p, s = pts[order].astype(np.float32), scores[order]
    radius = core.anms_radius(p, s, robust, threads()) if core is not None else anms_radius_py(p, s, robust, chunk)
    keep = np.argsort(-radius, kind="stable")[:n]
    return order[keep]


def anms_radius_py(p, s, robust=1.0, chunk=2048):
    """Distance from each point to the nearest one ranked above it that is `robust` times stronger. Points sorted by falling score."""
    radius = np.full(len(p), np.inf, np.float32)
    for i0 in range(1, len(p), chunk):
        i1 = min(len(p), i0 + chunk)
        rank_above = np.arange(i1)[None, :] < np.arange(i0, i1)[:, None]
        stronger = rank_above & (s[None, :i1] >= robust * s[i0:i1, None])
        d = np.linalg.norm(p[i0:i1, None] - p[None, :i1], axis=2)
        d[~stronger] = np.inf
        radius[i0:i1] = d.min(1)
    return radius


def sample_max3(sm: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Best value of the map in the 3x3 window around (x, y) (nearest pixel); -inf outside the map."""
    mx = cv2.dilate(sm, np.ones((3, 3), np.uint8))
    h, w = sm.shape
    xi, yi = np.round(xs).astype(int), np.round(ys).astype(int)
    inside = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
    out = np.full(len(xs), -np.inf, np.float32)
    out[inside] = mx[yi[inside], xi[inside]]
    return out


def to_level(pts, s):
    return (np.asarray(pts, np.float64) + 0.5) * s - 0.5


def from_level(pts, s):
    return (np.asarray(pts, np.float64) + 0.5) / s - 0.5


class ZigguratDetector:
    """`score_fn(img) -> (h, w) float32 score map`; `describer.describe_at(img, pts)` describes points of an image."""

    def __init__(self, score_fn, describer, max_kpts=1024, levels=(1.0,), scale_select=False, c4=False, subpixel=False,
                 edge_r=None, anms=False, threshold=0.2, radius=2, name="zig"):
        self.score_fn, self.desc, self.max_kpts, self.levels = score_fn, describer, max_kpts, tuple(levels)
        self.scale_select, self.c4, self.subpixel, self.edge_r, self.use_anms = scale_select, c4, subpixel, edge_r, anms
        self.threshold, self.radius, self.name = threshold, radius, name

    def score_map(self, img):
        if not self.c4:
            return self.score_fn(img)
        acc = None
        for k in range(4):
            m = np.rot90(self.score_fn(np.ascontiguousarray(np.rot90(img, k))), -k)
            acc = m if acc is None else acc + m
        return np.ascontiguousarray(acc / 4.0, dtype=np.float32)

    def candidates(self, img):
        """Per level: (level image, scale, score map, keypoints in level pixels, scores)."""
        h, w = img.shape[:2]
        out = []
        for s in self.levels:
            nw, nh = max(32, int(round(w * s))), max(32, int(round(h * s)))
            im = img if (nw, nh) == (w, h) else cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
            sx = nw / w  # actual factor after rounding
            sm = self.score_map(im).astype(np.float32)
            ys, xs = local_maxima(sm, self.radius, self.threshold)
            keep = np.ones(len(ys), bool)
            if self.edge_r:
                keep &= edge_mask(sm, ys, xs, self.edge_r)
            ys, xs = ys[keep], xs[keep]
            sc = sm[ys, xs]
            px, py = xs.astype(np.float64), ys.astype(np.float64)
            if self.subpixel and len(xs):
                ox, oy = subpixel_offsets(sm, ys, xs)
                px, py = px + ox, py + oy
            out.append((im, sx, sm, np.stack([px, py], 1) if len(px) else np.zeros((0, 2)), sc))
        return out

    def extract(self, img) -> Features:
        h, w = img.shape[:2]
        levels = self.candidates(img)
        if self.scale_select and len(levels) > 1:
            for i, (im, s, sm, kp, sc) in enumerate(levels):
                keep = np.ones(len(kp), bool)
                base = from_level(kp, s)
                for j in (i - 1, i + 1):
                    if 0 <= j < len(levels):
                        sj, smj = levels[j][1], levels[j][2]
                        q = to_level(base, sj) if len(base) else base
                        keep &= sc >= sample_max3(smj, q[:, 0], q[:, 1]) if len(q) else keep
                levels[i] = (im, s, sm, kp[keep], sc[keep])
        # pool every level in full-image coordinates
        lvl = np.concatenate([np.full(len(L[3]), i) for i, L in enumerate(levels)]).astype(int)
        base = np.concatenate([from_level(L[3], L[1]) if len(L[3]) else np.zeros((0, 2)) for L in levels])
        sc = np.concatenate([L[4] for L in levels]).astype(np.float32)
        inside = (base[:, 0] >= 0) & (base[:, 0] <= w - 1) & (base[:, 1] >= 0) & (base[:, 1] <= h - 1)
        lvl, base, sc = lvl[inside], base[inside], sc[inside]
        if len(self.levels) > 1 and not self.scale_select:
            # plain pyramid: keypoint budget proportional to level area, as in features.MultiScaleExtractor
            area = np.array(self.levels) ** 2
            budget = np.maximum(1, np.round(self.max_kpts * area / area.sum())).astype(int)
            idx = []
            for i in range(len(self.levels)):
                ii = np.nonzero(lvl == i)[0]
                sel = anms(base[ii], sc[ii], budget[i]) if self.use_anms else np.argsort(-sc[ii])[:budget[i]]
                idx.append(ii[sel])
            idx = np.concatenate(idx) if idx else np.zeros(0, int)
        else:
            idx = anms(base, sc, self.max_kpts) if self.use_anms else np.argsort(-sc)[: self.max_kpts]
        lvl, base, sc = lvl[idx], base[idx], sc[idx]
        desc = np.zeros((len(base), 128), np.float32)
        for i, L in enumerate(levels):
            m = lvl == i
            if m.any():
                desc[m] = self.desc.describe_at(L[0], to_level(base[m], L[1]).astype(np.float32))
        return Features(base.astype(np.float32), desc, sc, (w, h))

    def describe_at(self, img, pts):
        return self.desc.describe_at(img, pts)


def aliked_score_fn(model):
    """Score map of a kornia ALIKED model for an RGB uint8 image, cropped to the image size."""
    import torch

    from .features import _to_tensor

    @torch.inference_mode()
    def fn(img):
        h, w = img.shape[:2]
        _, sm = model.extract_dense_map(_to_tensor(img, pad_to=32))
        return sm[0, 0, :h, :w].numpy().astype(np.float32)

    return fn


def build(name: str, max_kpts: int):
    """alikedzig_<preset>__<descriptor extractor name>, e.g. alikedzig_full__alikedft_rot5. The score map is aliked-n16rot."""
    from kornia.feature import ALIKED

    from .features import get_extractor

    preset, desc_name = name[len("alikedzig_"):].split("__")
    det = ALIKED.from_pretrained("aliked-n16rot").eval()
    return ZigguratDetector(aliked_score_fn(det), get_extractor(desc_name, max_kpts), max_kpts=max_kpts, name=name, **PRESETS[preset])
