"""DASH in NumPy: the same algorithm as native/dash.cpp, for machines where the extension is not built.

Same interface as the C++ module, about 15 times slower. Results agree closely but not bit for bit, since the C++
code uses fast approximations of arctangent and reciprocal square root.
"""
from types import SimpleNamespace

import numpy as np

from .filters import blur, neighbour_max


P, NO = 16, 8
DARK, BRIGHT, SADDLE = 0, 1, 2


def Params():
    return SimpleNamespace(max_keypoints=0, threshold=0.012, intervals=3, sigma0=1.0, extra=3, edge_ratio=10.0, saddles=False, saddle_weight=0.7,
                           scale_power=0.25, balance=0.0, cell=48, ori_peak=0.8, upright=False, detector=0, upsample=False, threads=1, fast=False)


def _blur(img, sigma):
    r = min(12, max(1, int(np.ceil(3 * sigma))))
    k = np.exp(-0.5 * np.arange(-r, r + 1) ** 2 / sigma**2)
    k = (k / k.sum()).astype(np.float32)
    return blur(img, k)


def _top(key, n):
    """Indices of the n largest keys, ties to the lower index, returned in index order."""
    return np.sort(np.argsort(-key, kind="stable")[:n])


class Extractor:
    def __init__(self):
        self.params, self.model, self.scorer, self._pyr, self._raw = Params(), None, None, None, None

    # ---- model
    def set_model(self, support, pool, cart, mag_power, mean=None, proj=None):
        pool = np.asarray(pool, np.float32)
        raw = len(support) * len(pool) * NO
        if pool.shape[1] != P * P or (proj is not None and (np.shape(proj)[1] != raw or np.size(mean) != raw)):
            raise ValueError("projection does not match pooling layout")
        self.model = SimpleNamespace(support=[float(s) for s in support], pool=pool, cart=int(cart), power=float(mag_power), mean=mean, proj=proj, raw=raw)
        if proj is not None:  # in whole numbers, for params.fast: see round_projection in native/dash.cpp
            w, blocks = np.asarray(proj, np.float64), len(support) * ((cart > 0) + (len(pool) > cart))
            unit = np.maximum(np.maximum(abs(w).max(1) / 4096, np.sqrt((w * w).sum(1) * blocks) * 8192 / 2e9), 1e-30)
            whole = np.rint(w / unit[:, None])
            self.model.whole, self.model.scale, self.model.shift = whole, (unit / 8192).astype(np.float32), (unit * (whole @ np.asarray(mean, np.float64))).astype(np.float32)

    def set_scorer(self, w1, b1, w2):
        if w1.shape[1] != self.model.raw + 6:
            raise ValueError("scorer does not match the descriptor layout")
        self.scorer = (w1, b1, w2)

    def timing(self):
        return {}

    # ---- pyramid
    def _levels(self, o):
        return self.params.intervals + (0 if o else self.params.extra)

    def _sigma(self, o, i):
        p = self.params
        return p.sigma0 * 2.0 ** ((i + (p.extra if o else 0)) / p.intervals)

    def set_image(self, img):
        if img.ndim != 2 or min(img.shape) < 32 or img.dtype != np.uint8:
            raise ValueError("expected a 2-D uint8 image of at least 32x32")
        if self.params.upsample:
            raise NotImplementedError("upsample needs the C++ extension")
        n = 1
        while n < 8 and min(img.shape) >> n >= 16:
            n += 1
        self._raw = img.astype(np.float32) / 255
        self._pyr, base = [], _blur(self._raw, np.sqrt(max(0.01, self.params.sigma0**2 - 0.25)))
        for o in range(n):
            if o:
                base = np.ascontiguousarray(self._pyr[-1][self._levels(o - 1)][::2, ::2])
            L = [base]
            for i in range(1, self._levels(o) + 2):
                L.append(_blur(L[-1], np.sqrt(self._sigma(o, i) ** 2 - self._sigma(o, i - 1) ** 2)))
            self._pyr.append(L)

    # ---- detection
    def _response(self, L, s):
        d = np.zeros_like(L)
        a, b, c = L[:-2], L[1:-1], L[2:]
        if self.params.detector == 1:
            e = b[:, :-2] + b[:, 2:] + a[:, 1:-1] + c[:, 1:-1]
            q = a[:, :-2] + a[:, 2:] + c[:, :-2] + c[:, 2:]
            d[1:-1, 1:-1] = 0.5 * s * s * (2 / 3 * e + q / 6 - 10 / 3 * b[:, 1:-1])
            return d
        xx = b[:, :-2] + b[:, 2:] - 2 * b[:, 1:-1]
        yy = a[:, 1:-1] + c[:, 1:-1] - 2 * b[:, 1:-1]
        xy = 0.25 * (a[:, :-2] + c[:, 2:] - a[:, 2:] - c[:, :-2])
        d[1:-1, 1:-1] = s**4 * (xx * yy - xy * xy)
        return d

    def _extrema(self, D, l, sg, thr, B=4):
        """(y, x) where sg * response is above thr and above all 26 neighbours."""
        v = sg * D[l]
        ok = (v > thr) & (v > neighbour_max(v, centre=False)) & (v > neighbour_max(sg * D[l - 1])) & (v > neighbour_max(sg * D[l + 1]))
        ok[:B] = ok[-B:] = False
        ok[:, :B] = ok[:, -B:] = False
        return np.nonzero(ok)

    def _refine(self, D, l, y, x, sg, S, B=4):
        """Quadratic fit in x, y and scale, moving up to three times to a better grid point."""
        V = np.stack(D)
        H, W = V.shape[1:]
        n = len(y)
        cy, cx, cl = y.copy(), x.copy(), np.full(n, l)
        off, resp, good, live = np.zeros((n, 3)), np.zeros(n), np.zeros(n, bool), np.arange(n)
        for _ in range(4):
            if not len(live):
                break
            g = lambda a, b, c: sg[live] * V[cl[live] + a, cy[live] + b, cx[live] + c].astype(np.float64)
            m = g(0, 0, 0)
            G = np.stack([g(0, 0, 1) - g(0, 0, -1), g(0, 1, 0) - g(0, -1, 0), g(1, 0, 0) - g(-1, 0, 0)], 1) / 2
            xx, yy, ss = g(0, 0, 1) + g(0, 0, -1) - 2 * m, g(0, 1, 0) + g(0, -1, 0) - 2 * m, g(1, 0, 0) + g(-1, 0, 0) - 2 * m
            xy = (g(0, 1, 1) + g(0, -1, -1) - g(0, 1, -1) - g(0, -1, 1)) / 4
            xs = (g(1, 0, 1) + g(-1, 0, -1) - g(1, 0, -1) - g(-1, 0, 1)) / 4
            ys = (g(1, 1, 0) + g(-1, -1, 0) - g(1, -1, 0) - g(-1, 1, 0)) / 4
            A = np.stack([np.stack([xx, xy, xs], 1), np.stack([xy, yy, ys], 1), np.stack([xs, ys, ss], 1)], 1)
            ok = (m > 0) & (np.abs(np.linalg.det(A)) >= 1e-30)
            d = np.full((len(live), 3), 9.0)
            if ok.any():
                d[ok] = -np.linalg.solve(A[ok], G[ok][:, :, None])[:, :, 0]
            fin = (np.abs(d) <= 0.6).all(1)
            i = live[fin]
            off[i], resp[i], good[i] = d[fin], (m + 0.5 * (G * d).sum(1))[fin], True
            go = ~fin & (np.abs(d) < 4).all(1)
            live, step = live[go], np.where(d[go] > 0.6, 1, np.where(d[go] < -0.6, -1, 0))
            cx[live] += step[:, 0]
            cy[live] += step[:, 1]
            cl[live] += step[:, 2]
            live = live[(cl[live] >= 1) & (cl[live] <= S) & (cx[live] >= B) & (cy[live] >= B) & (cx[live] < W - B) & (cy[live] < H - B)]
        return cy[good], cx[good], cl[good], off[good], resp[good], np.nonzero(good)[0]

    def _detect(self, img):
        self.set_image(img)
        p, lap = self.params, self.params.detector == 1
        thr = p.threshold if lap else p.threshold**2
        er, K, T = p.edge_ratio, [], []
        for o, L in enumerate(self._pyr):
            if min(L[0].shape) < 10:
                break
            S = self._levels(o)
            D = [self._response(L[i], self._sigma(o, i)) for i in range(S + 2)]
            for l in range(1, S + 1):
                y, x = self._extrema(D, l, 1.0, thr)
                sg = np.ones(len(y))
                if lap or p.saddles:
                    y2, x2 = self._extrema(D, l, -1.0, thr)
                    y, x, sg = np.r_[y, y2], np.r_[x, x2], np.r_[sg, -np.ones(len(y2))]
                    i = np.lexsort((x, y))
                    y, x, sg = y[i], x[i], sg[i]
                cy, cx, cl, d, r, gi = self._refine(D, l, y, x, sg, S)
                sg = sg[gi]
                V = np.stack(L)
                g = lambda b, c: V[cl, cy + b, cx + c].astype(np.float64)
                xx, yy = g(0, 1) + g(0, -1) - 2 * g(0, 0), g(1, 0) + g(-1, 0) - 2 * g(0, 0)
                xy = (g(1, 1) + g(-1, -1) - g(1, -1) - g(-1, 1)) / 4
                tr, de = xx + yy, xx * yy - xy * xy
                blob = np.ones(len(sg), bool) if lap else sg > 0
                ok = (r > thr) & np.where(blob, (de > 0) & (tr * tr <= (er + 1) ** 2 / er * de), (de < 0) & (tr * tr <= -((er - 1) ** 2) / er * de))
                s = self._sigma(o, 0) * 2.0 ** ((cl + d[:, 2]) / p.intervals) * 2**o
                res = (r if lap else np.sqrt(np.maximum(r, 0))) * np.where(blob, 1, p.saddle_weight) * s**p.scale_power
                K.append(np.stack([(cx + d[:, 0]) * 2**o, (cy + d[:, 1]) * 2**o, s, np.zeros(len(s)), res], 1)[ok])
                T.append(np.where(blob, np.where(tr > 0, DARK, BRIGHT), SADDLE)[ok])
        k = np.concatenate(K).astype(np.float32) if K else np.zeros((0, 5), np.float32)
        t = np.concatenate(T).astype(np.int32) if T else np.zeros(0, np.int32)
        n = p.max_keypoints
        if 0 < n < len(k):
            key = k[:, 4].astype(np.float64)
            if p.balance > 0:
                gw = img.shape[1] // p.cell + 1
                c = (k[:, 1] // p.cell).astype(int) * gw + (k[:, 0] // p.cell).astype(int)
                count = {}
                for i in np.argsort(-key, kind="stable"):
                    count[c[i]] = count.get(c[i], 0) + 1
                    key[i] *= count[c[i]] ** -p.balance
            i = _top(key, n)
            k, t = k[i], t[i]
        return k, t

    def detect(self, img):
        k, t = self._detect(img)
        if not self.params.upright:
            k, t = self.orient(k, t)
            n = self.params.max_keypoints
            if 0 < n < len(k):
                i = _top(k[:, 4], n)
                k, t = k[i], t[i]
        return k, t

    # ---- patches
    def _sample(self, k, width, blur, ang, n):
        """(N, n, n) bilinear patches; `width` is the sample spacing in pixels, one value per keypoint."""
        p = self.params
        li = np.floor(p.intervals * np.log2(np.maximum(blur, p.sigma0) / p.sigma0) + 0.5).astype(int)
        o = np.where(li < p.extra + p.intervals, 0, np.minimum((li - p.extra) // p.intervals, len(self._pyr) - 1))
        out, q = np.empty((len(k), n, n), np.float32), np.arange(n) - (n - 1) / 2
        lev = np.where(o > 0, li - p.extra - o * p.intervals, li)
        lev = np.minimum(lev, np.array([len(L) - 1 for L in self._pyr])[o]) if len(k) else lev
        for oo, ll in {(int(a), int(b)) for a, b in zip(o, lev)}:
            m = np.nonzero((o == oo) & (lev == ll))[0]
            L, z = self._pyr[oo][ll], width[m] / 2**oo
            c, s = (np.cos(ang[m]) * z)[:, None, None], (np.sin(ang[m]) * z)[:, None, None]
            x = np.clip(k[m, 0, None, None] / 2**oo + c * q[None, None] - s * q[None, :, None], 0, L.shape[1] - 1.001)
            y = np.clip(k[m, 1, None, None] / 2**oo + s * q[None, None] + c * q[None, :, None], 0, L.shape[0] - 1.001)
            xi, yi = x.astype(int), y.astype(int)
            fx, fy = x - xi, y - yi
            top = L[yi, xi] * (1 - fx) + L[yi, xi + 1] * fx
            out[m] = top * (1 - fy) + (L[yi + 1, xi] * (1 - fx) + L[yi + 1, xi + 1] * fx) * fy
        return out

    def orient(self, k, t):
        if not len(k):
            return k, t
        im = self._sample(k, 0.56 * k[:, 2], k[:, 2], np.zeros(len(k)), P + 2)
        gx, gy = im[:, 1:-1, 2:] - im[:, 1:-1, :-2], im[:, 2:, 1:-1] - im[:, :-2, 1:-1]
        q = (np.arange(P) - 7.5) * 0.56
        r2 = q[None] ** 2 + q[:, None] ** 2
        w = np.where(r2 > 4.5**2, 0, np.exp(-r2 / (2 * 1.5**2)))
        NB, m = 36, (np.hypot(gx, gy) * w).reshape(len(k), -1)
        b = (np.arctan2(gy, gx).reshape(len(k), -1) % (2 * np.pi)) * NB / (2 * np.pi)
        f = b - np.floor(b)
        h, row = np.zeros((len(k), NB)), np.repeat(np.arange(len(k))[:, None], m.shape[1], 1)
        np.add.at(h, (row, b.astype(int) % NB), m * (1 - f))
        np.add.at(h, (row, (b.astype(int) + 1) % NB), m * f)
        for _ in range(2):
            h = (np.roll(h, 2, 1) + np.roll(h, -2, 1)) / 16 + (np.roll(h, 1, 1) + np.roll(h, -1, 1)) / 4 + h * 6 / 16
        l, r = np.roll(h, 1, 1), np.roll(h, -1, 1)
        peak = (h > l) & (h >= r) & (h >= self.params.ori_peak * h.max(1, keepdims=True))
        K, T = [], []
        for i in range(len(k)):
            j = np.nonzero(peak[i])[0]
            j = j[np.argsort(-h[i, j], kind="stable")][:2 if self.params.ori_peak <= 1 else 1]
            if not len(j):
                j = np.array([h[i].argmax()])
            for q in j:
                den = l[i, q] + r[i, q] - 2 * h[i, q]
                a = k[i].copy()
                a[3] = (q + (0.5 * (l[i, q] - r[i, q]) / den if den else 0)) * 2 * np.pi / NB
                K.append(a)
                T.append(t[i])
        return (np.array(K, np.float32), np.array(T, np.int32)) if K else (k, t)

    def raw(self, k):
        m, out = self.model, []
        if not len(k):
            return np.zeros((0, m.raw), np.float32)
        u = np.arange(P) - 7.5
        rx, ry = np.meshgrid(u, u)
        rn = np.hypot(rx, ry)
        rx, ry = rx / rn, ry / rn
        co, si = np.cos(np.arange(NO) * np.pi / 4), np.sin(np.arange(NO) * np.pi / 4)
        for wid in m.support:
            im = self._sample(k, wid * k[:, 2] / P, k[:, 2] * max(1.0, wid / 12), k[:, 3], P + 2)
            gx, gy = im[:, 1:-1, 2:] - im[:, 1:-1, :-2], im[:, 2:, 1:-1] - im[:, :-2, 1:-1]
            for polar, cells in ((False, m.pool[:m.cart]), (True, m.pool[m.cart:])):
                if not len(cells):
                    continue
                a, b = (gx * rx + gy * ry, gy * rx - gx * ry) if polar else (gx, gy)
                mag = np.sqrt(a * a + b * b + 1e-10)
                c = np.maximum(a[..., None] * co + b[..., None] * si, 0) ** 3 * mag[..., None] ** ((0.5 if m.power != 1 else 1.0) - 3)
                d = np.einsum("cp,npo->nco", cells, c.reshape(len(k), P * P, NO).astype(np.float32), optimize=True).reshape(len(k), len(cells) * NO)
                out.append(np.sqrt(d / (d.sum(1, keepdims=True) + 1e-9)))
        return np.concatenate(out, 1).astype(np.float32)

    def _project(self, raw):
        m = self.model
        d = (np.rint(raw * np.float32(8192)).astype(np.float64) @ m.whole.T).astype(np.float32) * m.scale - m.shift if self.params.fast else (raw - m.mean) @ m.proj.T
        return (d / np.sqrt((d * d).sum(1, keepdims=True) + 1e-12)).astype(np.float32)

    def describe(self, k, t):
        return self.raw(k) if self.model.proj is None else self._project(self.raw(k))

    @staticmethod
    def _i8(d):
        return np.clip(np.rint(d * 512), -127, 127).astype(np.int8)

    def detect_and_compute(self, img):
        if self.model is None or self.model.proj is None:
            raise RuntimeError("no projection loaded")
        k, t = self.detect(img)
        return k, t, self._i8(self._project(self.raw(k)))

    def select_scored(self, k, t, shape):
        from .kinds import context_py

        raw = self.raw(k)
        w1, b1, w2 = self.scorer
        x = np.concatenate([raw, context_py(k, shape), (t[:, None] == BRIGHT)], 1).astype(np.float32) if len(k) else np.zeros((0, w1.shape[1]), np.float32)
        s = np.maximum(x @ w1.T + b1, 0) @ w2
        i = np.argsort(-s, kind="stable")[: self.params.max_keypoints]
        k = k[i].copy()
        k[:, 4] = s[i]
        return k, t[i], self._i8(self._project(raw[i]))

    def detect_describe_scored(self, img, pool):
        if self.scorer is None:
            raise RuntimeError("no scorer loaded")
        n = self.params.max_keypoints
        self.params.max_keypoints = n * pool
        try:
            k, t = self.detect(img)
        finally:
            self.params.max_keypoints = n
        return self.select_scored(k, t, img.shape)


def vote_rotation(d):
    """Dominant angle among angle differences (radians) and the share of votes within 15 degrees of it."""
    d = np.asarray(d, np.float64)
    if not len(d):
        return 0.0, 0.0
    NB, h = 72, np.zeros(72)
    x = d / (2 * np.pi) % 1.0 * NB
    b, f = x.astype(int) % NB, x - np.floor(x)
    np.add.at(h, b, 1 - f)
    np.add.at(h, (b + 1) % NB, f)
    c = np.argmax(0.25 * np.roll(h, 1) + 0.5 * h + 0.25 * np.roll(h, -1)) * 2 * np.pi / NB
    for _ in range(2):
        near = np.cos(d - c) > 0.9659
        if near.any():
            c = np.arctan2(np.sin(d[near]).sum(), np.cos(d[near]).sum())
        share = near.mean()
    return float(c), float(share)


def match_pair(e0, e1, img0, img1, pool, ratio, votes, angle=None, consistent=False):
    """See native/dash.cpp: one rotation per photo pair. Returns both feature sets, matches, ratios, rotation, vote share and local maps."""
    from .adalam import consensus_py, nearest_py
    from .kinds import match_kinds_py

    K, E = [], (e0, e1)
    for e, im in zip(E, (img0, img1)):
        n = e.params.max_keypoints
        e.params.max_keypoints = n * max(1, pool)
        K.append(e._detect(im))
        e.params.max_keypoints = n
    share, fast = 1.0, e0.params.fast
    if angle is None:
        q = []
        for e, (k, t) in zip(E, K):
            i = np.argsort(-k[:, 4], kind="stable")[:votes]
            k, t = e.orient(k[i], t[i])
            q.append((k, t, e._i8(e._project(e.raw(k)))))
        i, j, _ = match_kinds_py(q[0][2], q[1][2], 0.9, q[0][1], q[1][1], 512.0**2, fast)
        angle, share = vote_rotation(q[1][0][j, 3] - q[0][0][i, 3])
    out = []
    for e, im, (k, t), a in zip(E, (img0, img1), K, (0.0, angle)):
        k = k.copy()
        k[:, 3] = a
        out.append(e.select_scored(k, t, im.shape) if pool else (k, t, e._i8(e._project(e.raw(k)))))
    if consistent:
        nn, q, mutual = nearest_py(*(x[2].astype(np.float32) for x in out), out[0][1], out[1][1], 512.0**2, fast)
        c, maps = consensus_py(out[0][0][:, :2], out[1][0][:, :2], nn, q, mutual, img0.shape[::-1], img1.shape[::-1], (out[0][0][:, 2], out[1][0][:, 2]))
        i = np.nonzero((c > 0) & mutual)[0]
        if len(i) >= 8:
            return *out, i, nn[i], q[i], angle, share, maps
    i, j, r = match_kinds_py(out[0][2], out[1][2], ratio, out[0][1], out[1][1], 512.0**2, fast)
    return *out, i, j, r, angle, share, np.zeros((0, 9), np.float32)
