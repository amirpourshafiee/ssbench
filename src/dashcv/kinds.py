"""Helpers DASH shares with the benchmark: matching among keypoints of equal kind, and how crowded a keypoint's surroundings are.

They need NumPy only, because the pip package has no PyTorch or SciPy.
"""

from __future__ import annotations

import numpy as np

from .native import core, threads

CTX_RADII = (1.5, 4.5)  # in units of the mean keypoint spacing, so crowding does not depend on resolution or budget


def match_kinds(a, b, ratio, kind_a=None, kind_b=None, norm2=0.0, n_threads=None):
    """Mutual matches restricted to keypoints of equal kind. norm2 > 0 says every descriptor has that squared norm.
    Returns (indices in a, indices in b, distance ratios)."""
    if core is None:
        return match_kinds_py(a, b, ratio, kind_a, kind_b, norm2)
    return core.match_ratio(a, b, ratio, True, kind_a, kind_b, norm2, n_threads or threads())


def match_kinds_py(a, b, ratio, kind_a=None, kind_b=None, norm2=0.0):
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    ka, kb = (np.zeros(len(a), int), np.zeros(len(b), int)) if kind_a is None or kind_b is None else (np.asarray(kind_a), np.asarray(kind_b))
    I, J, R = [], [], []
    for g in np.unique(ka):
        p, q = np.nonzero(ka == g)[0], np.nonzero(kb == g)[0]
        if len(p) == 0 or len(q) < 2:
            continue
        x, y = a[p], b[q]
        na, nb = (norm2, norm2) if norm2 > 0 else ((x * x).sum(1)[:, None], (y * y).sum(1)[None])
        d = np.maximum(na + nb - 2 * (x @ y.T), 0)
        j = d.argmin(1)
        two = np.sqrt(np.partition(d, 1, axis=1)[:, :2])
        ok = (d.argmin(0)[j] == np.arange(len(p))) & (two[:, 0] < ratio * two[:, 1])
        I.append(p[ok])
        J.append(q[j[ok]])
        R.append(two[ok, 0] / two[ok, 1])
    if not I:
        return np.zeros(0, int), np.zeros(0, int), np.zeros(0, np.float32)
    I, J, R = map(np.concatenate, (I, J, R))
    o = np.argsort(I)
    return I[o], J[o], R[o].astype(np.float32)


def context(k, shape):
    """Per-keypoint numbers that need no descriptor: size, contrast, blob sign and how crowded the neighbourhood is."""
    if core is None:
        return context_py(k, shape)
    r = np.array(CTX_RADII) * np.sqrt(shape[0] * shape[1] / max(1, len(k)))
    return _context(k, np.log1p(core.radius_counts(k[:, :2], r, threads())))


def context_py(k, shape):
    spacing = np.sqrt(shape[0] * shape[1] / max(1, len(k)))
    return _context(k, np.log1p(radius_counts_py(k[:, :2], [r * spacing for r in CTX_RADII])))


def radius_counts_py(p, radii, use_scipy=True):
    """For each radius, how many points lie within it of every point, itself included. Without SciPy it compares all pairs, in blocks."""
    p = np.asarray(p, np.float64)
    if use_scipy:
        try:
            from scipy.spatial import cKDTree
        except ImportError:
            pass
        else:
            t = cKDTree(p)
            return [t.query_ball_point(p, r, return_length=True) for r in radii]
    out = [np.zeros(len(p), int) for _ in radii]
    for i in range(0, len(p), 1024):
        d = ((p[i:i + 1024, None] - p[None]) ** 2).sum(2)
        for o, r in zip(out, radii):
            o[i:i + 1024] = (d <= r * r).sum(1)
    return out


def _context(k, n):
    rank = np.argsort(np.argsort(-k[:, 4], kind="stable"), kind="stable") / max(1, len(k) - 1)
    return np.stack([np.log(k[:, 2]), np.log(k[:, 4] + 1e-6), *n, rank], 1).astype(np.float32)
