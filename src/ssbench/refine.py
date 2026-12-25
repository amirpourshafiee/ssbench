"""Post-match keypoint refinement: move each matched keypoint in image B to the sub-pixel position that best agrees with the
patch around its partner in image A. Training-free and detector-agnostic.

For every match (a, b):
  1. Estimate the local linear map J (A -> B) from the k nearest other matches (least-squares affine), falling back to the
     global similarity (RANSAC) when the neighbourhood is degenerate. Mode "global" always uses the global similarity.
  2. Sample a (2r+1)^2 patch of A around a, and a larger patch of B around b on the grid b + J q, so B is warped into A's frame
     (this undoes the rotation, scale and local skew between the views).
  3. Normalised cross-correlation of the A patch over the B patch within +-`search` px; quadratic fit around the peak.
  4. Accept the shift o only if the peak correlation is at least `min_ncc` and the peak is not on the search border; then
     b <- b + J o. Otherwise b stays where the detector put it.
A stays fixed. The geometry (essential matrix, homography) is estimated afterwards from the refined points as usual.
"""
from __future__ import annotations

import cv2
import numpy as np

from dashcv.native import core, threads

SETTINGS = {
    # both fixed before any evaluation; one is chosen on the development pairs
    "refL": dict(mode="local", radius=8, search=3, k_nn=12, min_ncc=0.6),
    "refG": dict(mode="global", radius=8, search=3, k_nn=12, min_ncc=0.6),
}


def to_gray(img: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if img.ndim == 3 else img
    return g.astype(np.float32)


def global_linear(ka: np.ndarray, kb: np.ndarray) -> np.ndarray:
    """2x2 linear part of the similarity A -> B (RANSAC), identity if it cannot be estimated."""
    if len(ka) >= 3:
        M, _ = cv2.estimateAffinePartial2D(ka.astype(np.float32), kb.astype(np.float32), method=cv2.RANSAC, ransacReprojThreshold=8.0)
        if M is not None:
            return M[:, :2].astype(np.float64)
    return np.eye(2)


def local_linears(ka: np.ndarray, kb: np.ndarray, k: int, fallback: np.ndarray) -> np.ndarray:
    """Per match, the 2x2 linear part of a least-squares affine A -> B fitted to its k nearest matches (in A)."""
    n = len(ka)
    J = np.repeat(fallback[None], n, 0)
    if n < 4:
        return J
    k = min(k, n - 1)
    d = np.linalg.norm(ka[:, None] - ka[None], axis=2)
    nn = np.argsort(d, axis=1)[:, 1:k + 1]
    for i in range(n):
        idx = nn[i]
        X = np.c_[ka[idx] - ka[i], np.ones(len(idx))]
        sol, *_ = np.linalg.lstsq(X, kb[idx] - kb[i], rcond=None)
        L = sol[:2].T  # 2x2
        det = np.linalg.det(L)
        if det > 0 and np.linalg.cond(L) < 10 and 0.2 < np.sqrt(det) / max(np.sqrt(abs(np.linalg.det(fallback))), 1e-9) < 5:
            J[i] = L
    return J


def _sample(gray: np.ndarray, centers: np.ndarray, J: np.ndarray, half: int) -> np.ndarray:
    """Patches (n, 2h+1, 2h+1) of `gray` on the grids centre + J q, q in [-h, h]^2 (bilinear)."""
    q = np.arange(-half, half + 1, dtype=np.float64)
    qx, qy = np.meshgrid(q, q)
    gx = centers[:, 0, None, None] + J[:, 0, 0, None, None] * qx + J[:, 0, 1, None, None] * qy
    gy = centers[:, 1, None, None] + J[:, 1, 0, None, None] * qx + J[:, 1, 1, None, None] * qy
    n, s = len(centers), 2 * half + 1
    out = cv2.remap(gray, gx.reshape(n * s, s).astype(np.float32), gy.reshape(n * s, s).astype(np.float32),
                    cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)
    return out.reshape(n, s, s)


def _peak_1d(l, c, r):
    den = l - 2 * c + r
    return 0.0 if den >= 0 else float(np.clip(0.5 * (l - r) / den, -0.5, 0.5))


def refine_matches(imgA, imgB, ka, kb, mode="local", radius=8, search=3, k_nn=12, min_ncc=0.6, force_python=False):
    """Refined B keypoints (n, 2) and a mask of which ones moved. ka, kb: matched keypoints in pixel coordinates of A and B."""
    ka, kb = np.asarray(ka, np.float64), np.asarray(kb, np.float64)
    out, moved = kb.copy(), np.zeros(len(kb), bool)
    if len(ka) == 0:
        return out.astype(np.float32), moved
    A, B = to_gray(imgA), to_gray(imgB)
    G = global_linear(ka, kb)
    if core is not None and not force_python:
        return core.refine(A, B, ka, kb, G, mode == "local", radius, search, k_nn, min_ncc, threads())
    J = local_linears(ka, kb, k_nn, G) if mode == "local" else np.repeat(G[None], len(ka), 0)
    pa = _sample(A, ka, np.repeat(np.eye(2)[None], len(ka), 0), radius)
    pb = _sample(B, kb, J, radius + search)
    for i in range(len(ka)):
        t, s = pa[i], pb[i]
        if not (np.isfinite(t).all() and np.isfinite(s).all()) or t.std() < 1e-3:
            continue
        res = cv2.matchTemplate(s, t, cv2.TM_CCOEFF_NORMED)
        y, x = np.unravel_index(np.argmax(res), res.shape)
        if res[y, x] < min_ncc or not (0 < x < res.shape[1] - 1 and 0 < y < res.shape[0] - 1):
            continue
        dx = _peak_1d(res[y, x - 1], res[y, x], res[y, x + 1])
        dy = _peak_1d(res[y - 1, x], res[y, x], res[y + 1, x])
        o = np.array([x - search + dx, y - search + dy])
        out[i] = kb[i] + J[i] @ o
        moved[i] = True
    return out.astype(np.float32), moved
