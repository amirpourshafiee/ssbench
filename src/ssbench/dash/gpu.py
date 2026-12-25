"""DASH on a graphics processor, through PyTorch: NVIDIA (CUDA) and Apple (Metal, "mps") from the same code.

The same algorithm as native/dash.cpp, stage by stage: pyramid, detector, orientations, descriptors, keypoint scorer, rotation vote,
matching of 8-bit descriptors and the AdaLAM filter. Everything stays on the device from the photo to the matches.

The heaviest stages run as hand-written kernels instead (kernels.py, dash.metal), and on Metal AdaLAM runs in C++ where that is built.

How it differs in form from the C++:
- All pyramid levels live in one flat buffer, so keypoints of every octave are refined and sampled in one step, not level by level.
- Loops over keypoints, seeds and trial maps are array operations. Results come back in the order of the C++ version.
- Descriptors are stored and moved as 8-bit numbers. Their dot products use 32-bit floats, because PyTorch has no 8-bit matrix product for
  GPUs. Every sum is a whole number below 2^24, which such floats hold exactly, so the matches equal those of native/match_i8.cpp.

Keypoints and descriptors agree with the C++ closely, not bit for bit: that code uses fast approximations of arctangent and 1/sqrt.
"""
import os
import time
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from .. import adalam
from ..adalam import FLOOR
from ..adalam import Params as AdalamParams
from ..native import core
from .pure import BRIGHT, DARK, NO, SADDLE, P, Params, vote_rotation

B = 4  # border, in octave pixels, without keypoints
TAU = 2 * np.pi
MAX_CELLS = 1 << 25  # largest temporary array (elements) in matching and AdaLAM; more work is split
_offline = torch.inference_mode()


def pick_device(device=None):
    """The device asked for, or CUDA, or Metal. Asking for "cpu" is allowed (tests do); falling back to it silently is not."""
    if device is not None:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    raise RuntimeError('no CUDA or Metal device found; use backend="native", which is faster on a CPU than this version')


def wide(device):
    """The type for sums that the C++ code keeps in doubles. Metal has no doubles."""
    return torch.float32 if device.type == "mps" else torch.float64


def _sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elif dev.type == "mps":
        torch.mps.synchronize()


def _host(*x):
    return tuple(v.cpu().numpy() for v in x)


def _top(key, n):
    """Indices of the n largest keys, ties to the lower index, returned in index order."""
    return torch.sort(torch.sort(-key, stable=True).indices[:n]).values


class TorchExtractor:
    """Same interface as the C++ and NumPy extractors. Set `profile` to have timing() report milliseconds per stage (slower: it waits for the device)."""

    compresses = True  # whether views.py should compress photos on the device

    def __init__(self, device=None):
        self.dev = pick_device(device)
        self.params, self.model, self.scorer, self.profile = Params(), None, None, False
        self._time, self._kernels, self._plans = {}, {}, {}

    def _t(self, x, dtype=torch.float32):
        return torch.as_tensor(np.ascontiguousarray(x), dtype=dtype).to(self.dev)

    def _clock(self, name=None):
        if self.profile:
            _sync(self.dev)
            now = time.perf_counter()
            if name:
                self._time[name] = self._time.get(name, 0) + 1e3 * (now - self._mark)
            self._mark = now

    def timing(self):
        return dict(self._time)

    # ---- model
    def set_model(self, support, pool, cart, mag_power, mean=None, proj=None):
        pool = np.asarray(pool, np.float32)
        raw = len(support) * len(pool) * NO
        if pool.shape[1] != P * P or (proj is not None and (np.shape(proj)[1] != raw or np.size(mean) != raw)):
            raise ValueError("projection does not match pooling layout")
        u = np.arange(P) - (P - 1) / 2
        rx, ry = np.meshgrid(u, u)
        rn = np.hypot(rx, ry)
        a = np.arange(NO) * np.pi / 4
        q = u * 0.56
        r2 = q[None] ** 2 + q[:, None] ** 2
        bins = np.arange(36)
        self.model = SimpleNamespace(support=[float(s) for s in support], pool=self._t(pool), cart=int(cart), power=0.5 if mag_power != 1 else 1.0,
                                     mean=None if proj is None else self._t(mean), proj=None if proj is None else self._t(proj), raw=raw,
                                     rx=self._t(rx / rn), ry=self._t(ry / rn), co=self._t(np.cos(a)[: NO // 2]), si=self._t(np.sin(a)[: NO // 2]),
                                     window=self._t(np.where(r2 > 4.5**2, 0, np.exp(-r2 / (2 * 1.5**2)))), bins=self._t(bins))

    def set_scorer(self, w1, b1, w2):
        if np.shape(w1)[1] != self.model.raw + 6:
            raise ValueError("scorer does not match the descriptor layout")
        self.scorer = self._t(w1), self._t(b1), self._t(w2)

    # ---- pyramid
    def _levels(self, o):
        return self.params.intervals + (0 if o else self.params.extra)

    def _sigma(self, o, i):
        p = self.params
        return p.sigma0 * 2.0 ** ((i + (p.extra if o else 0)) / p.intervals)

    def _blur(self, x, sigma):
        k = self._kernels.get(sigma)
        if k is None:
            r = min(12, max(1, int(np.ceil(3 * sigma))))
            k = np.exp(-0.5 * np.arange(-r, r + 1) ** 2 / sigma**2)
            k = self._kernels[sigma] = self._t(k / k.sum())
        r = len(k) // 2
        x = F.conv2d(F.pad(x, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1))
        return F.conv2d(F.pad(x, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1))

    def _plan(self, shape):
        """Where each level of a photo of this shape sits in the flat buffer."""
        p = self.params
        key = (*shape, p.intervals, p.extra, p.sigma0)
        if key not in self._plans:
            n = 1
            while n < 8 and min(shape) >> n >= 16:
                n += 1
            (h, w), at, rows, first = shape, 0, [], []
            for o in range(n):
                if o:
                    h, w = (h + 1) // 2, (w + 1) // 2
                first.append(len(rows))
                for i in range(self._levels(o) + 2):
                    rows.append((at, h, w, o, i))
                    at += h * w
            c = np.array(rows, np.int64).T
            if len(self._plans) > 16:
                self._plans.clear()
            L = lambda v: self._t(v, torch.int64)
            s0, levels = np.array([self._sigma(o, 0) for o in range(n)]), np.array([self._levels(o) for o in range(n)])
            self._plans[key] = SimpleNamespace(n=n, off=L(c[0]), h=L(c[1]), w=L(c[2]), oct=L(c[3]), lev=L(c[4]), first=L(first), levels=L(levels), s0=self._t(s0), zoom=self._t(2.0 ** np.arange(n)))
        return self._plans[key]

    def _photo(self, img):
        """img as a tensor on the device: from a uint8 array, or a tensor there already with values from 0 to 255."""
        if not torch.is_tensor(img):
            if img.ndim != 2 or min(img.shape) < 32 or img.dtype != np.uint8:
                raise ValueError("expected a 2-D uint8 image of at least 32x32")
            img = torch.from_numpy(np.require(img, requirements=["C", "W"])).to(self.dev)
        if self.params.upsample:
            raise NotImplementedError("upsample needs the C++ extension")
        return img

    def set_image(self, img):
        img = self._photo(img)
        self.plan = self._plan(tuple(img.shape))
        self._pyr, base = [], self._blur(img[None, None].float() / 255, float(np.sqrt(max(0.01, self.params.sigma0**2 - 0.25))))
        for o in range(self.plan.n):
            if o:
                base = self._pyr[-1][self._levels(o - 1)][None, :, ::2, ::2]
            L = [base]
            for i in range(1, self._levels(o) + 2):
                L.append(self._blur(L[-1], float(np.sqrt(self._sigma(o, i) ** 2 - self._sigma(o, i - 1) ** 2))))
            self._pyr.append(torch.cat(L))  # levels x 1 x h x w
        self._flat = torch.cat([x.reshape(-1) for x in self._pyr])

    # ---- detection
    def _response(self, x, o):
        s = torch.tensor([self._sigma(o, i) for i in range(len(x))], dtype=torch.float32, device=self.dev).view(-1, 1, 1, 1)
        a, b, c = x[:, :, :-2], x[:, :, 1:-1], x[:, :, 2:]
        if self.params.detector == 1:
            e = b[..., :-2] + b[..., 2:] + a[..., 1:-1] + c[..., 1:-1]
            q = a[..., :-2] + a[..., 2:] + c[..., :-2] + c[..., 2:]
            d = 0.5 * s * s * (2 / 3 * e + q / 6 - 10 / 3 * b[..., 1:-1])
        else:
            m = 2 * b[..., 1:-1]
            xy = 0.25 * ((a[..., :-2] + c[..., 2:]) - (a[..., 2:] + c[..., :-2]))
            d = s**4 * ((b[..., :-2] + b[..., 2:] - m) * (a[..., 1:-1] + c[..., 1:-1] - m) - xy * xy)
        return F.pad(d, (1, 1, 1, 1))

    def _around(self, buf, lev, y, x, planes=(-1, 0, 1)):
        """Values of the 3 x 3 (x planes) neighbourhood of grid points, as N x planes x 3 x 3."""
        w, h, at = self.plan.w[lev], self.plan.h[lev], self.plan.off[lev]
        r = torch.arange(-1, 2, device=self.dev)
        z = torch.tensor(planes, device=self.dev)
        i = (at + y * w + x)[:, None, None, None] + z[None, :, None, None] * (h * w)[:, None, None, None] + r[None, None, :, None] * w[:, None, None, None] + r[None, None, None, :]
        return buf[i]

    def _detect(self, img):
        self._clock()
        self.set_image(img)
        self._clock("pyramid")
        p, lap, pl = self.params, self.params.detector == 1, self.plan
        thr = p.threshold if lap else p.threshold**2
        D, near = [], []
        for o, x in enumerate(self._pyr):
            d = self._response(x, o)
            D.append(d.reshape(-1))
            v = d[1:-1]
            ok = (v > thr) & (v == F.max_pool2d(v, 3, 1, 1))
            if lap or p.saddles:
                ok |= (v < -thr) & (-v == F.max_pool2d(-v, 3, 1, 1))
            near.append(F.pad(ok[..., B:-B, B:-B], (B, B, B, B, 0, 0, 1, 1)).reshape(-1))
        D = torch.cat(D)
        at = torch.nonzero(torch.cat(near)).squeeze(1)
        lev = torch.searchsorted(pl.off, at, right=True) - 1
        y, x = torch.div(at - pl.off[lev], pl.w[lev], rounding_mode="floor"), (at - pl.off[lev]) % pl.w[lev]
        V = self._around(D, lev, y, x).view(-1, 27)
        sg = torch.where(V[:, 13] > 0, 1.0, -1.0)
        V = V * sg[:, None]
        V[:, 13], peak = -torch.inf, V[:, 13].clone()
        i = torch.nonzero(peak > V.amax(1)).squeeze(1) if len(V) else at  # strictly above all 26 neighbours
        lev, cy, cx, off, resp, good = self._refine(D, lev[i], y[i], x[i], sg[i])
        sg = sg[i]
        L = self._around(self._flat, lev, cy, cx, (0,))[:, 0]
        xx, yy = L[:, 1, 2] + L[:, 1, 0] - 2 * L[:, 1, 1], L[:, 2, 1] + L[:, 0, 1] - 2 * L[:, 1, 1]
        xy = 0.25 * (L[:, 2, 2] + L[:, 0, 0] - L[:, 0, 2] - L[:, 2, 0])
        tr, de, er = xx + yy, xx * yy - xy * xy, p.edge_ratio
        blob = torch.ones_like(good) if lap else sg > 0
        shape = torch.where(blob, (de > 0) & (tr * tr <= (er + 1) ** 2 / er * de), (de < 0) & (tr * tr <= -((er - 1) ** 2) / er * de))
        o = pl.oct[lev]
        s = pl.s0[o] * torch.exp2((pl.lev[lev] + off[:, 2]) / p.intervals) * pl.zoom[o]
        res = (resp if lap else resp.clamp(min=0).sqrt()) * torch.where(blob, 1.0, p.saddle_weight) * s**p.scale_power
        t = torch.where(blob, torch.where(tr > 0, DARK, BRIGHT), SADDLE)
        k = torch.stack([(cx + off[:, 0]) * pl.zoom[o], (cy + off[:, 1]) * pl.zoom[o], s, torch.zeros_like(s), res, t.float()], 1)
        k = self._strongest(k[torch.nonzero(good & (resp > thr) & shape).squeeze(1)], img.shape)
        self._clock("detect")
        return k[:, :5], k[:, 5].long()

    def _strongest(self, k, shape):
        """The max_keypoints rows of k that rank highest."""
        p = self.params
        if 0 < p.max_keypoints < len(k):
            k = k[_top(self._balanced(k, shape) if p.balance > 0 else k[:, 4], p.max_keypoints)]
        return k

    def _balanced(self, k, shape):
        """Response, divided by (1 + rank within the keypoint's grid cell) ^ balance."""
        p, n = self.params, len(k)
        gw, gh = shape[1] // p.cell + 1, shape[0] // p.cell + 1
        c = (k[:, 1].long() // p.cell).clamp(0, gh - 1) * gw + (k[:, 0].long() // p.cell).clamp(0, gw - 1)
        i = torch.sort(-k[:, 4], stable=True).indices
        i = i[torch.sort(c[i], stable=True).indices]  # by cell, strongest first
        rank = torch.arange(n, device=self.dev) - torch.searchsorted(c[i], c[i])
        key = torch.empty(n, device=self.dev)
        key[i] = k[i, 4] * (1.0 + rank) ** -p.balance
        return key

    def _refine(self, D, lev, y, x, sg):
        """Quadratic fit in x, y and scale, moving up to three times to a better grid point."""
        pl, f = self.plan, wide(self.dev)
        n = len(y)
        off, resp = torch.zeros((n, 3), device=self.dev), torch.zeros(n, device=self.dev)
        good, live = torch.zeros(n, dtype=torch.bool, device=self.dev), torch.ones(n, dtype=torch.bool, device=self.dev)
        lev, y, x, top = lev.clone(), y.clone(), x.clone(), pl.levels[pl.oct[lev]]
        for _ in range(4):
            V = self._around(D, lev, y, x).to(f) * sg[:, None, None, None]
            m = V[:, 1, 1, 1].clone()
            V = V / torch.where(m > 0, m, 1.0).view(-1, 1, 1, 1)  # peak = 1 keeps the products below within the range of 32-bit floats
            gx, gy, gs = (V[:, 1, 1, 2] - V[:, 1, 1, 0]) / 2, (V[:, 1, 2, 1] - V[:, 1, 0, 1]) / 2, (V[:, 2, 1, 1] - V[:, 0, 1, 1]) / 2
            xx, yy, ss = V[:, 1, 1, 2] + V[:, 1, 1, 0] - 2, V[:, 1, 2, 1] + V[:, 1, 0, 1] - 2, V[:, 2, 1, 1] + V[:, 0, 1, 1] - 2
            xy = (V[:, 1, 2, 2] + V[:, 1, 0, 0] - V[:, 1, 2, 0] - V[:, 1, 0, 2]) / 4
            xs = (V[:, 2, 1, 2] + V[:, 0, 1, 0] - V[:, 2, 1, 0] - V[:, 0, 1, 2]) / 4
            ys = (V[:, 2, 2, 1] + V[:, 0, 0, 1] - V[:, 2, 0, 1] - V[:, 0, 2, 1]) / 4
            c00, c01, c02 = yy * ss - ys * ys, xs * ys - xy * ss, xy * ys - xs * yy
            c11, c12, c22 = xx * ss - xs * xs, xy * xs - xx * ys, xx * yy - xy * xy
            det = xx * c00 + xy * c01 + xs * c02
            solid = (m > 0) & (det.abs() > 1e-12)
            det = torch.where(solid, det, 1.0)
            d = -torch.stack([c00 * gx + c01 * gy + c02 * gs, c01 * gx + c11 * gy + c12 * gs, c02 * gx + c12 * gy + c22 * gs], 1) / det[:, None]
            live = live & solid
            fin = live & (d.abs() <= 0.6).all(1)
            off = torch.where(fin[:, None], d.float(), off)
            resp = torch.where(fin, (m * (1 + 0.5 * (gx * d[:, 0] + gy * d[:, 1] + gs * d[:, 2]))).float(), resp)
            good = good | fin
            live = live & ~fin & (d.abs() < 4).all(1)
            step = (d > 0.6).long() - (d < -0.6).long()
            nx, ny, nl = x + step[:, 0], y + step[:, 1], pl.lev[lev] + step[:, 2]
            live = live & (nl >= 1) & (nl <= top) & (nx >= B) & (ny >= B) & (nx < pl.w[lev] - B) & (ny < pl.h[lev] - B)
            x, y, lev = torch.where(live, nx, x), torch.where(live, ny, y), torch.where(live, lev + step[:, 2], lev)
        return lev, y, x, off, resp, good

    def _oriented(self, img):
        k, t = self._detect(img)
        if not self.params.upright:
            self._clock()
            k, t = self._orient(k, t)
            n = self.params.max_keypoints
            if 0 < n < len(k):
                i = _top(k[:, 4], n)
                k, t = k[i], t[i]
            self._clock("orient")
        return k, t

    # ---- patches
    def _sample(self, k, width, blur, n):
        """N x n x n bilinear patches at the angle of each keypoint; `width` is the sample spacing in pixels."""
        p, pl = self.params, self.plan
        li = torch.floor(p.intervals * torch.log2(blur.clamp(min=p.sigma0) / p.sigma0) + 0.5).long()
        o = torch.where(li < p.extra + p.intervals, 0, torch.div(li - p.extra, p.intervals, rounding_mode="floor").clamp(max=pl.n - 1))
        i = torch.minimum(torch.where(o > 0, li - p.extra - o * p.intervals, li), pl.levels[o] + 1)
        lev = pl.first[o] + i
        w, h, at = (v[lev][:, None, None] for v in (pl.w, pl.h, pl.off))
        z = width / pl.zoom[o]
        c, s = (torch.cos(k[:, 3]) * z)[:, None, None], (torch.sin(k[:, 3]) * z)[:, None, None]
        q = torch.arange(n, device=self.dev, dtype=torch.float32) - (n - 1) / 2
        inside = lambda v, size: torch.minimum(v.clamp(min=0), size.float() - 1.001)
        x = inside((k[:, 0] / pl.zoom[o])[:, None, None] + c * q[None, None] - s * q[None, :, None], w)
        y = inside((k[:, 1] / pl.zoom[o])[:, None, None] + s * q[None, None] + c * q[None, :, None], h)
        xi, yi = x.long(), y.long()
        fx, fy, j = x - xi, y - yi, at + yi * w + xi
        a, b = self._flat[j], self._flat[j + w]
        a = a + fx * (self._flat[j + 1] - a)
        b = b + fx * (self._flat[j + w + 1] - b)
        return a + fy * (b - a)

    @staticmethod
    def _gradients(im):
        return im[:, 1:-1, 2:] - im[:, 1:-1, :-2], im[:, 2:, 1:-1] - im[:, :-2, 1:-1]

    def _orient(self, k, t):
        """Dominant gradient direction of every keypoint, and a second one where it is nearly as strong (as an extra keypoint)."""
        if not len(k):
            return k, t
        k = torch.cat([k[:, :3], torch.zeros_like(k[:, 3:4]), k[:, 4:]], 1)
        a, second = self._angles(k)
        j = torch.nonzero(torch.stack([torch.ones_like(second), second], 1))
        out = k[j[:, 0]].clone()
        out[:, 3] = a[j[:, 0], j[:, 1]]
        return out, t[j[:, 0]]

    def _angles(self, k):
        """The two strongest directions of each keypoint, and whether the second one counts."""
        NB, m = 36, self.model
        H = []
        for q in k.split(4096):
            gx, gy = self._gradients(self._sample(q, 0.56 * q[:, 2], q[:, 2], P + 2))
            mag = (torch.sqrt(gx * gx + gy * gy) * m.window).view(len(q), -1)
            b = ((torch.atan2(gy, gx) % TAU) * (NB / TAU)).view(len(q), -1, 1)
            away = (b - m.bins).abs()
            vote = (1 - torch.minimum(away, NB - away)).clamp(min=0)  # linear split over the two nearest bins, around the circle
            H.append((mag[:, None] @ vote)[:, 0])
        h = torch.cat(H)
        roll = lambda v, s: torch.roll(v, s, 1)
        for _ in range(2):
            h = (roll(h, 2) + roll(h, -2)) / 16 + (roll(h, 1) + roll(h, -1)) / 4 + h * (6 / 16)
        l, r, mx = roll(h, 1), roll(h, -1), h.amax(1, keepdim=True)
        peak = (h > l) & (h >= r) & ((h >= self.params.ori_peak * mx) | (h == mx))
        a = (m.bins + torch.where(peak, 0.5 * (l - r) / torch.where(peak, l + r - 2 * h, 1.0), 0.0)) * (TAU / NB)
        v, i = torch.sort(torch.where(peak, h, -1.0), dim=1, descending=True, stable=True)
        return torch.where(v[:, :2] > 0, torch.gather(a, 1, i[:, :2]), 0.0), (v[:, 1] > 0) & (self.params.ori_peak <= 1)

    def _raw(self, k):
        m = self.model
        if not len(k):
            return torch.zeros((0, m.raw), device=self.dev)
        rows = []
        for q in k.split(4096):
            out = []
            for wid in m.support:
                gx, gy = self._gradients(self._sample(q, wid * q[:, 2] / P, q[:, 2] * max(1.0, wid / 12), P + 2))
                for polar, cells in ((False, m.pool[: m.cart]), (True, m.pool[m.cart :])):
                    if not len(cells):
                        continue
                    a, b = (gx * m.rx + gy * m.ry, gy * m.rx - gx * m.ry) if polar else (gx, gy)
                    # weight of a direction: max(0, cos)^3 times magnitude^power
                    g = (a * a + b * b + 1e-10) ** ((m.power - 3) / 2)
                    pr = a[:, None] * m.co.view(1, -1, 1, 1) + b[:, None] * m.si.view(1, -1, 1, 1)
                    cu = pr * pr * pr * g[:, None]
                    ch = torch.cat([cu.clamp(min=0), (-cu).clamp(min=0)], 1).view(-1, P * P)
                    d = (ch @ cells.T).view(len(q), NO, len(cells)).transpose(1, 2).reshape(len(q), -1)
                    out.append(torch.sqrt(d / (d.sum(1, keepdim=True) + 1e-9)))
            rows.append(torch.cat(out, 1))
        return torch.cat(rows)

    def _project(self, raw):
        d = (raw - self.model.mean) @ self.model.proj.T
        return d / torch.sqrt((d * d).sum(1, keepdim=True) + 1e-12)

    @staticmethod
    def _i8(d):
        return torch.round(d * 512).clamp(-127, 127).to(torch.int8)

    def _describe(self, k):
        self._clock()
        d = self._i8(self._project(self._raw(k)))
        self._clock("describe")
        return d

    def _select(self, k, t, shape):
        """Keeps the max_keypoints candidates that the learned scorer ranks highest, and describes them."""
        self._clock()
        n, raw = len(k), self._raw(k)
        w1, b1, w2 = self.scorer
        rank = torch.empty(n, device=self.dev)
        rank[torch.sort(-k[:, 4], stable=True).indices] = torch.arange(n, device=self.dev, dtype=torch.float32) / max(1, n - 1)
        sp = float(np.sqrt(shape[0] * shape[1] / max(1, n)))
        near = self._crowding(k, 1.5 * sp, 4.5 * sp)
        x = torch.cat([raw, torch.log(k[:, 2:3]), torch.log(k[:, 4:5] + 1e-6), torch.log1p(near), rank[:, None], (t[:, None] == BRIGHT).float()], 1)
        s = (x @ w1.T + b1).clamp(min=0) @ w2
        i = torch.sort(-s, stable=True).indices[: self.params.max_keypoints]
        k = k[i].clone()
        k[:, 4] = s[i]
        d = self._i8(self._project(raw[i]))
        self._clock("score")
        return k, t[i], d

    def _crowding(self, k, r1, r2):
        """How many keypoints lie within each of two radii of every keypoint, itself included."""
        xy, out = k[:, :2], [torch.zeros((0, 2), device=self.dev)]
        for q in xy.split(max(1, MAX_CELLS // max(1, 2 * len(k)))):
            d2 = ((q[:, None] - xy[None]) ** 2).sum(2)
            out.append(torch.stack([(d2 <= r**2).sum(1) for r in (r1, r2)], 1).float())
        return torch.cat(out)

    # ---- NumPy in, NumPy out
    def _in(self, k, t):
        return self._t(k), self._t(t, torch.int64)

    @staticmethod
    def _out(k, t, *d):
        r = _host(k, t.to(torch.int32), *d)
        return r

    @_offline
    def detect(self, img):
        self._time = {}
        return self._out(*self._oriented(img))

    @_offline
    def orient(self, k, t):
        return self._out(*self._orient(*self._in(k, t)))

    @_offline
    def describe(self, k, t):
        raw = self._raw(self._t(k))
        return (raw if self.model.proj is None else self._project(raw)).cpu().numpy()

    @_offline
    def detect_and_compute(self, img):
        if self.model is None or self.model.proj is None:
            raise RuntimeError("no projection loaded")
        self._time = {}
        k, t = self._oriented(img)
        return self._out(k, t, self._describe(k))

    @_offline
    def detect_describe_scored(self, img, pool):
        if self.scorer is None:
            raise RuntimeError("no scorer loaded")
        self._time, n = {}, self.params.max_keypoints
        self.params.max_keypoints = n * pool
        try:
            k, t = self._oriented(img)
        finally:
            self.params.max_keypoints = n
        return self._out(*self._select(k, t, img.shape))

    @_offline
    def compress(self, img, M, size, kernel):
        """views.compress on the device: img filtered with `kernel`, then moved by the 2x3 matrix M into a photo of `size` (width, height)."""
        x = torch.from_numpy(np.require(img, requirements=["C", "W"])).to(self.dev).float()
        h, w, r = *img.shape, len(kernel) // 2
        x = torch.round(F.conv2d(F.pad(x[None, None], (r, r, r, r), mode="replicate"), self._t(kernel)[None, None]))[0, 0].clamp(0, 255).reshape(-1)
        I = np.linalg.inv(M[:, :2])
        t = -I @ M[:, 2]
        u, v = torch.arange(size[0], device=self.dev, dtype=torch.float32)[None], torch.arange(size[1], device=self.dev, dtype=torch.float32)[:, None]
        sx, sy = (float(I[a, 0]) * u + float(I[a, 1]) * v + float(t[a]) for a in (0, 1))
        sx, sy = sx.clamp(0, w - 1), sy.clamp(0, h - 1)
        xi, yi = sx.long().clamp(max=w - 2), sy.long().clamp(max=h - 2)
        fx, fy, j = sx - xi, sy - yi, yi * w + xi
        a, b = x[j] + fx * (x[j + 1] - x[j]), x[j + w] + fx * (x[j + w + 1] - x[j + w])
        return torch.round(a + fy * (b - a))


def Extractor(device=None):
    """The extractor for a device: hand-written kernels on Metal and CUDA, PyTorch operations elsewhere."""
    from . import kernels

    dev = pick_device(device)
    if dev.type != "cpu" and dev.index is None:
        dev = torch.device(dev.type, torch.cuda.current_device() if dev.type == "cuda" else 0)  # as tensors report it
    return kernels.Extractor(dev) if kernels.wanted(dev) else TorchExtractor(dev)


# ---- matching
def _nearest(a, b, norm2=0.0):
    """Nearest and second nearest row of b for each row of a, nearest row of a for each row of b (ties to the lower index), and both squared distances.

    a and b are 8-bit (or whole-number) descriptors. Vectors of up to 256 dimensions give exact results: no sum reaches 2^24.
    """
    from . import kernels

    if kernels.wanted(a.device):
        return kernels.nearest(a, b, norm2)
    na, nb, dev = len(a), len(b), a.device
    a, b = a.float(), b.float()
    sa, sb = ((a * a).sum(1), (b * b).sum(1)) if not norm2 > 0 else (torch.full((na,), float(norm2), device=dev), torch.full((nb,), float(norm2), device=dev))
    cols = torch.arange(nb, device=dev, dtype=torch.int32)
    rows, step = torch.arange(na, device=dev, dtype=torch.int32), max(1, MAX_CELLS // nb)
    none = torch.tensor(2**31 - 1, dtype=torch.int32, device=dev)
    best, ba = torch.full((nb,), torch.inf, device=dev), torch.zeros(nb, dtype=torch.int64, device=dev)
    ab, d1, d2 = [], [], []
    for i in range(0, na, step):
        d = torch.mm(a[i : i + step], b.T).mul_(-2).add_(sa[i : i + step, None]).add_(sb).clamp_(min=0)
        c = d.amin(0)
        who = torch.where(d == c, rows[i : i + step, None], none).amin(0).long()
        better = c < best
        best, ba = torch.where(better, c, best), torch.where(better, who, ba)
        m = d.amin(1)
        j = torch.where(d == m[:, None], cols, none).amin(1).long()
        d.scatter_(1, j[:, None], torch.inf)
        ab.append(j)
        d1.append(m)
        d2.append(d.amin(1))
    return torch.cat(ab), ba, torch.cat(d1), torch.cat(d2)


def _by_kind(a, b, ka, kb, norm2):
    """For every row of a: nearest row of b of the same kind (-1 if there is none), distance ratio, and whether it is mutual."""
    n, dev = len(a), a.device
    nn, ratio, mutual = torch.full((n,), -1, dtype=torch.int64, device=dev), torch.ones(n, device=dev), torch.zeros(n, dtype=torch.bool, device=dev)
    for g in [None] if ka is None or kb is None else (DARK, BRIGHT, SADDLE):
        p, q = (torch.arange(len(v), device=dev) if g is None else torch.nonzero(k == g).squeeze(1) for v, k in ((a, ka), (b, kb)))
        if len(p) == 0 or len(q) < 2:
            continue
        ab, ba, d1, d2 = _nearest(a[p], b[q], norm2)
        x, y = d1.sqrt(), d2.sqrt()
        nn[p], mutual[p] = q[ab], ba[ab] == torch.arange(len(p), device=dev)
        ratio[p] = torch.where(y > 0, x / torch.where(y > 0, y, 1.0), 1.0)
    return nn, ratio, mutual


# ---- AdaLAM
def _groups(p):
    """A number for each row of p (N x 2 floats) that equal rows share."""
    i = p.contiguous().view(torch.int32).long()
    v, o = torch.sort(i[:, 0] * 2**32 + i[:, 1], stable=True)
    new = torch.zeros_like(v)
    new[1:] = v[1:] != v[:-1]
    out = torch.empty_like(v)
    out[o] = new.cumsum(0)
    return out


def _fits(A, x, u, first, valid, need, q):
    """Support, confidence and residual area of maps A (S x T x 2 x 2) over the neighbours of S seeds (S x K); see adalam._judge."""
    S, T = A.shape[:2]
    a, b, c = (A[:, :, 0] ** 2).sum(2), (A[:, :, 1] ** 2).sum(2), (A[:, :, 0] * A[:, :, 1]).sum(2)
    d, lim = torch.sqrt((a - b) ** 2 + 4 * c * c), q.max_scale**2
    ok = ((a + b - d) / 2 >= 1 / lim) & ((a + b + d) / 2 <= lim)
    R = _residual(A, x, u)
    R = torch.where(valid[:, None], R, torch.inf)
    count = (R <= 1 / q.min_confidence).sum(2)
    sup, conf, area = (torch.zeros((S, T), device=x.device) for _ in range(3))
    s, t = torch.nonzero(ok & (count >= q.min_inliers + 3), as_tuple=True)
    if not len(s):
        return sup, conf, area
    r, i = torch.sort(R[s, t].clamp(min=FLOOR), dim=1, stable=True)
    L = int(count[s, t].max())
    r, i, m = r[:, :L], i[:, :L], q.min_inliers
    ev = (torch.gather(first[s], 1, i).cumsum(1) - 3).clamp(min=0)
    n = need[s, None]  # evidence that chance allows per unit of area
    good = (r <= 1 / q.min_confidence) & (ev >= m) & (ev >= n * r)
    good[:, m:] &= ev[:, m:] - ev[:, :-m] >= n * (r[:, m:] - r[:, :-m]).clamp(min=FLOOR)
    last = (good * torch.arange(1, L + 1, device=x.device)).amax(1)
    k, has = (last - 1).clamp(min=0)[:, None], last > 0
    e, ar = torch.gather(ev, 1, k)[:, 0], torch.gather(r, 1, k)[:, 0]
    sup[s, t], conf[s, t], area[s, t] = torch.where(has, e, 0.0), torch.where(has, e * q.min_confidence / (need[s] * ar), 0.0), torch.where(has, ar, 0.0)
    return sup, conf, area


def _residual(A, x, u):
    e = A[:, :, 0, 0, None] * x[:, None, :, 0] + A[:, :, 0, 1, None] * x[:, None, :, 1] - u[:, None, :, 0]
    g = A[:, :, 1, 0, None] * x[:, None, :, 0] + A[:, :, 1, 1, None] * x[:, None, :, 1] - u[:, None, :, 1]
    return e * e + g * g


def _consensus(k0, k1, nn, ratio, mutual, size0, size1, scales=None, oris=None, q=AdalamParams()):
    """adalam.consensus on the device: (confidence of each match, local maps in the order of their seeds)."""
    if k0.device.type == "mps" and core is not None:
        # Its many small steps suit a processor better, and on Apple chips both share one memory (M1: 40 ms on the GPU, 20 in C++)
        c, m = adalam.consensus(*_host(k0, k1, nn.to(torch.int32), ratio, mutual), size0, size1, *(None if v is None else _host(*v) for v in (scales, oris)), q, n_threads=os.cpu_count())
        return torch.from_numpy(c).to(k0.device), torch.from_numpy(m)
    dev, f = k0.device, wide(k0.device)
    out, none = torch.zeros(len(k0), device=dev), torch.zeros((0, 9), device=dev)
    r0, r1 = (float(np.sqrt(w * h / q.area_ratio / np.pi)) for w, h in (size0, size1))
    order = torch.nonzero(nn >= 0).squeeze(1)
    cand = order[mutual[order] & (ratio[order] < q.seed_ratio)]
    order = order[torch.sort(ratio[order], stable=True).indices]
    if not len(cand):
        return out, none
    top = []
    for i in range(0, len(cand), step := max(1, MAX_CELLS // len(cand))):
        c = cand[i : i + step]
        d2 = ((k0[c, None] - k0[cand][None]) ** 2).sum(2)
        top.append(~((d2 < r0 * r0) & (ratio[cand] < ratio[c, None])).any(1))
    seeds = cand[torch.cat(top)]
    X, U = (k0[order][None] - k0[seeds, None]) / (q.expansion * r0), (k1[nn[order]][None] - k1[nn[seeds], None]) / (q.expansion * r1)
    near = ((X * X).sum(2) < 1) & ((U * U).sum(2) < 1)
    if scales is not None:
        rel = lambda i: scales[1][nn[i]] / scales[0][i]
        r = rel(seeds)[:, None] / rel(order)[None]
        near &= (r < q.scale_rate) & (r > 1 / q.scale_rate)
    if oris is not None:
        rel = lambda i: oris[1][nn[i]] - oris[0][i]
        near &= torch.cos(rel(order)[None] - rel(seeds)[:, None]) > float(np.cos(q.angle))
    count = near.sum(1)
    g0, g1 = _groups(k0[order]), _groups(k1[nn[order]])
    # pairs of neighbours in order of confidence: (0,1) (0,2) (1,2) (0,3) ...
    pj, pi = np.tril_indices(int(np.sqrt(2 * q.iters)) + 2, -1)
    pi, pj = (torch.as_tensor(v[: q.iters].copy()).to(dev) for v in (pi, pj))
    maps, conf = torch.zeros((len(seeds), 6), device=dev), torch.zeros(len(seeds), device=dev)
    # seeds with similar numbers of neighbours share a batch, so that little is wasted on padding
    n, batch = count.cpu().numpy(), []
    for s in np.argsort(-n, kind="stable"):
        if n[s] < q.min_inliers:
            break
        if not batch or (len(batch[-1]) + 1) * n[batch[-1][0]] * q.iters > MAX_CELLS:
            batch.append([])
        batch[-1].append(int(s))
    for ids in batch:
        K, at = int(n[ids[0]]), torch.tensor(ids, device=dev)
        S, m = len(ids), count[at]
        s, j = torch.nonzero(near[at], as_tuple=True)
        slot = torch.arange(len(s), device=dev) - (m.cumsum(0) - m)[s]
        who = torch.zeros((S, K), dtype=torch.int64, device=dev)
        who[s, slot] = j
        valid = torch.arange(K, device=dev)[None] < m[:, None]
        x, u = (torch.gather(v[at], 1, who[..., None].expand(-1, -1, 2)) for v in (X, U))
        # several neighbours may share one position in a photo: only the first, most confident one counts as evidence
        first = valid.clone()
        for g in (g0, g1):
            cell = s * len(order) + g[j]
            low = torch.full((S * len(order),), float(K), device=dev).scatter_reduce(0, cell, slot.float(), "amin")
            first[s, slot] &= low[cell] == slot
        first = first.float()
        need = first.sum(1).clamp(min=1) * q.min_confidence
        det = x[:, pi.clamp(max=K - 1), 0] * x[:, pj.clamp(max=K - 1), 1] - x[:, pj.clamp(max=K - 1), 0] * x[:, pi.clamp(max=K - 1), 1]
        usable = (pj[None] < m[:, None]) & (det.abs() > 1e-6)
        xi, xj, ui, uj = (v[:, w.clamp(max=K - 1)] for v in (x, u) for w in (pi, pj))
        det = torch.where(usable, det, 1.0)[..., None]
        A = torch.stack([(ui * xj[..., 1:] - uj * xi[..., 1:]) / det, (xi[..., :1] * uj - xj[..., :1] * ui) / det], 3)
        A = torch.where(usable[..., None, None], A, 0.0)  # the zero map fails the stretch test
        sup, cf, area = _fits(A, x, u, first, valid, need, q)
        cf = torch.where(sup == sup.amax(1, keepdim=True), cf, -1.0)
        t = torch.where(cf == cf.amax(1, keepdim=True), torch.arange(A.shape[1], device=dev), A.shape[1]).amin(1)
        row = torch.arange(S, device=dev)
        found, A, area = sup[row, t] > 0, A[row, t][:, None], area[row, t]
        w = ((_residual(A, x, u)[:, 0] <= area[:, None]) & valid).to(f)
        xd, ud = x.to(f), u.to(f)
        xx, xy, yy = (w * xd[..., 0] ** 2).sum(1), (w * xd[..., 0] * xd[..., 1]).sum(1), (w * xd[..., 1] ** 2).sum(1)
        ux = (w[..., None] * ud * xd[..., :1]).sum(1)
        uy = (w[..., None] * ud * xd[..., 1:]).sum(1)
        det = xx * yy - xy * xy
        found &= det > (1e-12 if f is torch.float64 else 1e-6 * xx * yy + 1e-12)
        det = torch.where(found, det, 1.0)
        A = torch.stack([(ux * yy[:, None] - uy * xy[:, None]) / det[:, None], (uy * xx[:, None] - ux * xy[:, None]) / det[:, None]], 2).float()
        A = torch.where(found[:, None, None], A, 0.0)[:, None]
        sup, cf, area = (v[:, 0] for v in _fits(A, x, u, first, valid, need, q))
        inside = (_residual(A, x, u)[:, 0] <= area[:, None]) & valid & (sup > 0)[:, None]
        out = out.scatter_reduce(0, order[who].reshape(-1), torch.where(inside, cf[:, None], 0.0).reshape(-1), "amax")
        maps[at], conf[at] = torch.cat([A[:, 0].reshape(S, 4) * (r1 / r0), torch.zeros((S, 2), device=dev)], 1), torch.where(sup > 0, cf, 0.0)
    i = torch.nonzero(conf > 0).squeeze(1)
    return out, torch.cat([k0[seeds[i]], k1[nn[seeds[i]]], maps[i, :4], conf[i, None]], 1)


class Matcher:
    """adalam.nearest and adalam.consensus on a device, NumPy in and out: what views.py needs for its extra passes."""

    def __init__(self, device):
        self.dev = device

    def _t(self, x, dtype=torch.float32):
        return None if x is None else torch.as_tensor(np.asarray(x), dtype=dtype).to(self.dev)

    @_offline
    def nearest(self, a, b, kind_a=None, kind_b=None, norm2=0.0, n_threads=None):
        nn, ratio, mutual = _by_kind(self._t(a, None), self._t(b, None), self._t(kind_a, torch.int64), self._t(kind_b, torch.int64), norm2)
        return _host(nn.to(torch.int32), ratio, mutual)

    @_offline
    def consensus(self, k0, k1, nn, ratio, mutual, size0, size1, scales=None, oris=None, params=AdalamParams(), n_threads=None):
        if len(k0) == 0 or len(k1) == 0:
            return np.zeros(len(k0), np.float32), np.zeros((0, 9), np.float32)
        two = lambda v: None if v is None else tuple(self._t(x) for x in v)
        return _host(*_consensus(self._t(k0), self._t(k1), self._t(nn, torch.int64), self._t(ratio), self._t(mutual, torch.bool), size0, size1, two(scales), two(oris), params))


@_offline
def match_pair(e0, e1, img0, img1, pool, ratio, votes, angle=None, consistent=False):
    """See native/dash.cpp: one rotation per photo pair. Returns both feature sets, matches, ratios, rotation, vote share and local maps."""
    K, E, norm2 = [], (e0, e1), 512.0**2
    for e, im in zip(E, (img0, img1)):
        e._time, n = {}, e.params.max_keypoints
        e.params.max_keypoints = n * max(1, pool)
        try:
            K.append(e._detect(im))
        finally:
            e.params.max_keypoints = n
    share = 1.0
    if angle is None:
        e0._clock()
        q = []
        for e, (k, t) in zip(E, K):
            i = torch.sort(-k[:, 4], stable=True).indices[:votes]
            k, t = e._orient(k[i], t[i])
            q.append((k, t, e._i8(e._project(e._raw(k)))))
        nn, r, mutual = _by_kind(q[0][2], q[1][2], q[0][1], q[1][1], norm2)
        i = torch.nonzero(mutual & (r < 0.9)).squeeze(1)
        angle, share = vote_rotation((q[1][0][nn[i], 3] - q[0][0][i, 3]).cpu().numpy())
        e0._clock("rotation")
    out = []
    for e, im, (k, t), a in zip(E, (img0, img1), K, (0.0, angle)):
        k = k.clone()
        k[:, 3] = a
        out.append(e._select(k, t, im.shape) if pool else (k, t, e._describe(k)))
    (k0, t0, d0), (k1, t1, d1) = out
    e0._clock()
    nn, r, mutual = _by_kind(d0, d1, t0, t1, norm2)
    e0._clock("match")
    maps, i = None, []
    if consistent and len(k0) and len(k1):
        c, maps = _consensus(k0[:, :2], k1[:, :2], nn, r, mutual, img0.shape[::-1], img1.shape[::-1], (k0[:, 2], k1[:, 2]))
        i = torch.nonzero((c > 0) & mutual).squeeze(1)
        e0._clock("adalam")
    if len(i) < 8:  # too few survivors: the ratio test decides
        maps, i = None, torch.nonzero(mutual & (r < ratio)).squeeze(1)
    f = [e._out(*x) for e, x in zip(E, out)]
    i, j, r = _host(i.to(torch.int32), nn[i].to(torch.int32), r[i])
    e0._clock("download")
    return *f, i, j, r, float(angle), share, np.zeros((0, 9), np.float32) if maps is None else maps.cpu().numpy()
