"""Helpers DASH shares with the benchmark: matching among keypoints of equal kind, and how crowded a keypoint's surroundings are.

They need NumPy only, because the pip package has no PyTorch or SciPy.
"""

from __future__ import annotations

import numpy as np

from .native import core, threads

CTX_RADII = (1.5, 4.5)  # in units of the mean keypoint spacing, so crowding does not depend on resolution or budget
LIST = 16  # fast=True: how many descriptors each one is compared with, not counting ties for the last place (native/match_fast.cpp)


def match_kinds(a, b, ratio, kind_a=None, kind_b=None, norm2=0.0, n_threads=None, fast=False):
    """Mutual matches restricted to keypoints of equal kind. norm2 > 0 says every descriptor has that squared norm. fast: see distances_py.
    Returns (indices in a, indices in b, distance ratios)."""
    check_fast(a, b, fast)
    if core is None:
        return match_kinds_py(a, b, ratio, kind_a, kind_b, norm2, fast)
    return core.match_ratio(a, b, ratio, True, kind_a, kind_b, norm2, n_threads or threads(), fast)


def check_fast(a, b, fast):
    if fast and not np.asarray(a).dtype == np.asarray(b).dtype == np.int8:
        raise ValueError("fast=True needs 8-bit descriptors")


def distances_py(x, y, norm2=0.0, fast=False):
    """Squared distances between the rows of x and of y. fast: only for the short list of each row of x, infinite elsewhere. On the list are the LIST rows
    of y whose signs differ least from its own, and those that tie with the last of them. Counts are taken for up to 248 numbers, as in the C++ version."""
    na, nb = (norm2, norm2) if norm2 > 0 else ((x * x).sum(1)[:, None], (y * y).sum(1)[None])
    d = np.maximum(na + nb - 2 * (x @ y.T), 0)
    if not fast or x.shape[1] > 248:
        return d
    s, t = (np.where(v < 0, -1, 1).astype(np.float32) for v in (x, y))
    differ, n = -(s @ t.T), min(LIST, len(y))  # grows with the number of signs that differ
    return np.where(differ <= np.partition(differ, n - 1, axis=1)[:, n - 1:n], d, np.inf)


def match_kinds_py(a, b, ratio, kind_a=None, kind_b=None, norm2=0.0, fast=False):
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    ka, kb = (np.zeros(len(a), int), np.zeros(len(b), int)) if kind_a is None or kind_b is None else (np.asarray(kind_a), np.asarray(kind_b))
    I, J, R = [], [], []
    for g in np.unique(ka):
        p, q = np.nonzero(ka == g)[0], np.nonzero(kb == g)[0]
        if len(p) == 0 or len(q) < 2:
            continue
        d = distances_py(a[p], b[q], norm2, fast)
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
