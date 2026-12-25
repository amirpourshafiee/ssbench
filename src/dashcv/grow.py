"""Match growing for DashPairMatcher: more matches, in more exact places, by lining up small patches of the two photos.

The matcher leaves matches, and AdaLAM an affine map for the neighbourhood of each. From there (no descriptors, nothing learned):

1. align: every match moves to where the patch around it fits best. Least squares finds the shift and the affine change together (Lucas and
   Kanade 1981, in the inverse compositional form of Baker and Matthews 2004).
2. grow: keypoints that have no match are looked for where the nearest match predicts them, first with a wide patch, then with a finer one.
   They count as matched if the patches correlate by more than 0.8. New matches help predict others in a second round. Both photos take turns.

A grown match pairs a keypoint of one photo with a computed place in the other, where no keypoint need be. Growing matches from seeds is an old
idea (Lhuillier and Quan 2002; Čech, Matas and Perďoch 2008). C++ in native/grow.cpp, NumPy versions here (suffix _py), about 15 times slower.

At twice the usual keypoints, with saddle points, it adds 1.6 AUC@5 points on the landmarks of the Image Matching Challenge 2021 and 1.2 on
ScanNet-1500, for 1.5 times the time, when PoseLib estimates the pose. With OpenCV's MAGSAC++ it does not pay (1.2 points lost on MegaDepth-1500).
So it is off by default. See docs/experiments.md, round seventeen.
"""
import numpy as np

from . import adalam
from .native import core

FEW = 8  # with fewer matches there is nothing to start from
MOST = 2000  # keypoints of each photo to look for, drawn evenly from those without a match (0: all of them)
WIDE, FINE = dict(half=8, spacing=0.8, least=2.0, iterations=8, settled=0.01), dict(half=8, spacing=0.4, least=1.0, iterations=10, settled=0.01)
BORDER, COARSE, SAME = 8, 0.6, 2.0  # pixels without predictions; least correlation for trusting the wide patch; pixels within which a keypoint counts as matched


def _version(e):
    """(align, grow) for the kind of extractor that holds the pyramids."""
    return (core.align, core.grow) if core is not None and isinstance(e, core.Extractor) else (align_py, grow_py)


def pyramids(a, b, img0, img1, used=False):
    """Two CPU extractors that hold the pyramids of img0 and img1: those of the DASH objects a and b, which have them after matching.
    used: a has looked at other photos since."""
    if a.backend != "gpu":
        if used:
            a.e.set_image(img0)
        return a.e, b.e
    from . import pure

    out = (core or pure).Extractor(), (core or pure).Extractor()
    for e, d, img in zip(out, (a, b), (img0, img1)):
        for name in ("intervals", "sigma0", "extra", "threads"):
            setattr(e.params, name, getattr(d.e.params, name))
        e.set_image(img)
    return out


def extend(e0, e1, k0, k1, x, y, ratio, size0, size1, n_threads=1, most=None):
    """x, y: matched points of the two photos; ratio: their distance ratios; k0, k1: all keypoints; size: (width, height).

    Returns the points with y made more exact, followed by the grown matches."""
    n, most = len(x), MOST if most is None else most
    x, y = np.asarray(x, np.float32).reshape(-1, 2), np.asarray(y, np.float32).reshape(-1, 2)
    if n < FEW or not len(k0) or not len(k1):  # viewpoint correction can find matches where the photos themselves have no keypoints
        return x, y
    conf, maps = adalam.consensus(x, y, np.arange(n, dtype=np.int32), np.asarray(ratio, np.float32), np.ones(n, bool), size0, size1, n_threads=n_threads)
    maps = maps[_det(maps[:, 4:8]) > 1e-3]
    if not len(maps):
        return x, y
    align, grow = _version(e0)
    A = np.ascontiguousarray(maps[closest(maps[:, :2], x, n_threads), 4:8])
    size = k0[closest(k0[:, :2], x, n_threads), 2]
    z, before, after = align(e0, e1, x, y, size, A, half=10, spacing=0.4, least=1.0, iterations=12, settled=0.01, threads=n_threads)
    good = (after > 0.7) & (after >= before) & (np.linalg.norm(z - y, axis=1) < np.maximum(3, 1.5 * size * np.sqrt(_det(A))))
    y = np.where(good[:, None], z, y).astype(np.float32)
    seed = good & (conf > 0)
    if seed.sum() < 5:
        seed = conf > 0
    if seed.sum() < 3:
        return x, y
    p, q, M = x[seed], y[seed], A[seed]
    back = np.linalg.inv(M.astype(float).reshape(-1, 2, 2)).reshape(-1, 4).astype(np.float32)
    i, to, _ = grow(e0, e1, p, q, M, p, k0[:, :3], most=most, threads=n_threads)
    j, fro, _ = grow(e1, e0, q, p, back, q, k1[:, :3], most=most, threads=n_threads)
    return np.concatenate([x, k0[i, :2], fro]), np.concatenate([y, to, k1[j, :2]])


def _det(A):
    return A[:, 0] * A[:, 3] - A[:, 1] * A[:, 2]


def closest(p, q, n_threads=1):
    """For every point of q, the index of the closest point of p."""
    return closest_py(p, q) if core is None else core.closest(p, q, n_threads)


# ---- NumPy versions of native/grow.cpp
def closest_py(p, q, block=2048):
    p, q = np.asarray(p, float), np.asarray(q, float)
    s, out = (p * p).sum(1), [np.zeros(0, np.int32)]
    for i in range(0, len(q), block):
        out.append((s - 2 * (q[i:i + block] @ p.T)).argmin(1))  # squared distance less |q|^2
    return np.concatenate(out).astype(np.int32)


def _levels(e, blur):
    """For every blur: octave and index of the pyramid level that is closest to it, or (-1, 0) for the photo itself."""
    p, raw = e.params, blur < 0.7071
    li = np.floor(p.intervals * np.log2(np.maximum(blur, p.sigma0) / p.sigma0) + 0.5).astype(int)
    o = np.where(li < p.extra + p.intervals, 0, np.minimum((li - p.extra) // p.intervals, len(e._pyr) - 1))
    i = np.minimum(np.where(o > 0, li - p.extra - o * p.intervals, li), np.array([len(L) - 1 for L in e._pyr])[o])
    return np.where(raw, -1, o), np.where(raw, 0, i)


def _sample(e, level, X, Y):
    """Bilinear samples at photo positions X, Y (matches x samples), each match from its own level."""
    out = np.empty(X.shape, np.float32)
    for o, i in set(zip(*(v.tolist() for v in level))):
        m = np.nonzero((level[0] == o) & (level[1] == i))[0]
        L, z = (e._raw, 1) if o < 0 else (e._pyr[o][i], 2**o)
        x, y = np.clip(X[m] / z, 0, L.shape[1] - 1.001), np.clip(Y[m] / z, 0, L.shape[0] - 1.001)
        a, b = x.astype(int), y.astype(int)
        u, v = x - a, y - b
        out[m] = (L[b, a] * (1 - u) + L[b, a + 1] * u) * (1 - v) + (L[b + 1, a] * (1 - u) + L[b + 1, a + 1] * u) * v
    return out


def _normal(T, w):
    T = T - (T @ w)[:, None]
    return T / (np.sqrt((T * T) @ w) + 1e-6)[:, None]


def align_py(e0, e1, x, y, size, maps, half=8, spacing=0.4, least=1.0, iterations=10, settled=0.01, threads=1):
    """Moves each y so that the patch around it, seen through its 2x2 map, fits the patch around x. Returns y, and the correlation before and after."""
    n, CHUNK = len(x), 2048
    if n > CHUNK:
        parts = [align_py(e0, e1, *(v[s : s + CHUNK] for v in (x, y, size, maps)), half, spacing, least, iterations, settled) for s in range(0, n, CHUNK)]
        return tuple(np.concatenate(v) for v in zip(*parts))
    x, y, A, N = np.asarray(x, float), np.asarray(y, float), np.asarray(maps, float).reshape(-1, 2, 2), 2 * half + 1
    if not n:
        return np.zeros((0, 2), np.float32), np.zeros(0, np.float32), np.zeros(0, np.float32)
    v, u = (g.ravel().astype(float) for g in np.mgrid[-half : half + 1, -half : half + 1])
    w = np.exp(-(u * u + v * v) / (0.5 * half * half))
    w /= w.sum()
    sp = np.maximum(least, spacing * np.asarray(size, float))
    l0, l1 = _levels(e0, 0.5 * sp), _levels(e1, 0.5 * sp * np.sqrt(np.maximum(np.abs(np.linalg.det(A)), 1e-6)))
    T = _normal(_sample(e0, l0, x[:, :1] + sp[:, None] * u, x[:, 1:] + sp[:, None] * v), w)
    I = T.reshape(n, N, N)
    gx, gy = np.zeros((2, n, N, N))
    gx[:, :, 1:-1], gy[:, 1:-1] = 0.5 * (I[:, :, 2:] - I[:, :, :-2]), 0.5 * (I[:, 2:] - I[:, :-2])
    gx, gy = gx.reshape(n, -1), gy.reshape(n, -1)
    J = np.stack([gx, gy, gx * u / half, gx * v / half, gy * u / half, gy * v / half], 1)
    J -= (J @ w)[:, :, None]
    JW = J * w
    solve = np.linalg.inv(JW @ J.transpose(0, 2, 1) + 1e-6 * np.eye(6))
    W, best, before, after = np.tile(np.eye(3), (n, 1, 1)), np.zeros((n, 2)), np.zeros(n), np.full(n, -2.0)
    live, last = np.arange(n), np.zeros(n, bool)
    for it in range(iterations + 1):
        U = W[live, :2, :2] @ np.stack([u, v]) + W[live, :2, 2:]
        S = y[live, :, None] + sp[live, None, None] * (A[live] @ U)
        Q = _normal(_sample(e1, tuple(v[live] for v in l1), S[:, 0], S[:, 1]), w)
        c = (Q * T[live]) @ w
        if not it:
            before = c.copy()
        up = c > after[live]
        after[live[up]], best[live[up]] = c[up], W[live[up], :2, 2]
        go = ~last[live]
        live, Q = live[go], Q[go]
        if it == iterations or not len(live):
            break
        d = np.clip(np.einsum("npq,nqk,nk->np", solve[live], JW[live], Q - T[live], optimize=True), -1.5, 1.5)
        D = np.tile(np.eye(3), (len(live), 1, 1))
        D[:, :2, 2], D[:, 0, :2], D[:, 1, :2] = d[:, :2], [1, 0] + d[:, 2:4] / half, [0, 1] + d[:, 4:] / half
        ok = np.abs(np.linalg.det(D)) >= 1e-6
        W[live[ok]] = W[live[ok]] @ np.linalg.inv(D[ok])
        ok &= (np.abs(W[live, :2, 2]).max(1) <= 40) & (np.abs(W[live, :2, :2]).max((1, 2)) <= 9)
        last[live] = np.abs(d).max(1) < settled
        live = live[ok]
    return (y + sp[:, None] * (A @ best[:, :, None])[:, :, 0]).astype(np.float32), before.astype(np.float32), after.astype(np.float32)


def grow_py(e0, e1, x, y, maps, known, keypoints, rounds=2, most=0, reach=0.06, drift=0.02, correlation=0.8, threads=1):
    """Looks for keypoints (x, y, size) of the first photo, given seed matches with their 2x2 maps. Keypoints near `known` points are skipped.

    Returns the indices of those found, their places in the second photo, and the correlations."""
    k, (h0, w0), (h1, w1) = np.asarray(keypoints), e0._pyr[0][0].shape, e1._pyr[0][0].shape
    X, Y, A = (np.asarray(v, np.float32).reshape(-1, c) for v, c in ((x, 2), (y, 2), (maps, 4)))
    none = np.zeros(0, np.int32), np.zeros((0, 2), np.float32), np.zeros(0, np.float32)
    if not len(X) or not len(k):
        return none
    R, far = reach * np.sqrt(h0 * w0), drift * np.sqrt(h1 * w1)
    far_from = lambda p, q: np.linalg.norm(p[closest_py(p, q)] - q, axis=1)
    todo = np.nonzero(far_from(np.asarray(known), k[:, :2]) >= SAME)[0] if len(known) else np.arange(len(k))
    if 0 < most < len(todo):
        todo = todo[((np.arange(most) + 0.5) * len(todo) / most).astype(int)]
    out = [none]
    for _ in range(rounds):
        if not len(todo):
            break
        s = closest_py(X, k[todo, :2])
        d = np.linalg.norm(X[s] - k[todo, :2], axis=1)
        p = Y[s] + np.einsum("nab,nb->na", A[s].reshape(-1, 2, 2), k[todo, :2] - X[s])
        ok = (d < R) & (p > BORDER).all(1) & (p[:, 0] < w1 - BORDER) & (p[:, 1] < h1 - BORDER)
        i, s, p, todo = todo[ok], s[ok], p[ok], todo[~ok]
        a, _, c = align_py(e0, e1, k[i, :2], p, k[i, 2], A[s], **WIDE)
        a, _, c = align_py(e0, e1, k[i, :2], np.where(c[:, None] > COARSE, a, p), k[i, 2], A[s], **FINE)
        ok = (c > correlation) & (np.linalg.norm(a - p, axis=1) < far)
        out.append((i[ok].astype(np.int32), a[ok], c[ok]))
        X, Y, A = np.concatenate([X, k[i[ok], :2]]), np.concatenate([Y, a[ok]]), np.concatenate([A, A[s[ok]]])
    return tuple(np.concatenate(v) for v in zip(*out))
