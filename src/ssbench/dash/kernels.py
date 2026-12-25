"""The heavy stages of gpu.py as hand-written kernels (dash.metal), for Apple graphics processors and, through cuda.py, NVIDIA ones.

gpu.Extractor returns this class on such a device; set SSBENCH_KERNELS=0 to use plain PyTorch operations instead. Pooling layouts with radial cells
(none of the shipped models has them) also go through plain PyTorch.
"""
import os
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from . import gpu
from .pure import P

CAPACITY = 1 << 19  # keypoints per photo before selection


@lru_cache(None)
def library(dev):
    source = (Path(__file__).parent / "dash.metal").read_text()
    if dev.type == "mps":
        return torch.mps.compile_shader(source)
    from .cuda import Library

    return Library(source, dev)


def wanted(dev):
    """Whether the kernels should and can run on this device. Without a compiler for them, plain PyTorch gives the same results more slowly."""
    if dev.type not in ("mps", "cuda") or os.environ.get("SSBENCH_KERNELS", "1") == "0":
        return False
    return _works(dev)


@lru_cache(None)
def _works(dev):
    try:
        library(dev)
        return True
    except (OSError, RuntimeError, AttributeError) as e:
        warnings.warn(f"the DASH kernels do not run on {dev}, so the slower PyTorch operations are used: {e}")
        return False


class Extractor(gpu.TorchExtractor):
    @property
    def compresses(self):
        return self.dev.type == "cuda"  # on an M1, OpenCV takes 3 to 6 ms and the GPU 18

    def __init__(self, device=None):
        super().__init__(device)
        self._tables = {}

    def set_model(self, *a, **kw):
        super().set_model(*a, **kw)
        m, w = self.model, self.model.pool.cpu().numpy()
        m.plain = m.cart < len(w) or len(w) > 16
        if not m.plain:  # for every pixel of the patch: the cells it feeds, and how strongly
            most = max(1, int((w != 0).sum(0).max()))
            table = np.zeros((P * P, most, 2), np.float32)
            for i in range(P * P):
                c = np.nonzero(w[:, i])[0]
                table[i, : len(c)] = np.stack([c, w[c, i]], 1)
            m.table, m.most = self._t(table), most

    def _sizes(self, shape):
        """Arguments of the pyramid and detector kernels for photos of this shape. They are kept, because copying numbers to the device makes it wait."""
        p = self.params
        key = (*shape, p.intervals, p.extra, p.sigma0, p.threshold, p.edge_ratio, p.saddle_weight, p.scale_power, p.detector, p.saddles)
        if key not in self._tables:
            if len(self._tables) > 16:
                self._tables.clear()
            I, F = lambda *v: self._t(np.array(v), torch.int32), lambda *v: self._t(np.array(v))
            rows = torch.stack([self.plan.off, self.plan.h, self.plan.w, self.plan.oct, self.plan.lev], 1).cpu().numpy().tolist()
            half = lambda sigma: F(*(lambda k: k / (2 * k.sum() - k[0]))(np.exp(-0.5 * np.arange(min(12, max(1, int(np.ceil(3 * sigma)))) + 1) ** 2 / sigma**2)))
            steps, peaks, lap = [], [], int(p.detector == 1)
            for j, (at, h, w, o, i) in enumerate(rows):
                if i == 0 and o:  # every second pixel of the last detection level before
                    a, _, u, _, _ = rows[j - 2]
                    steps.append(("halve", I(a, at, u, w), None, (w, h)))
                else:
                    s = np.sqrt(self._sigma(o, i) ** 2 - self._sigma(o, i - 1) ** 2) if i else np.sqrt(max(0.01, p.sigma0**2 - 0.25))
                    k = half(float(s))
                    steps.append(("blur", (I(rows[j - 1][0] if i else 0, 0, w, h, len(k) - 1), I(0, at, w, h, len(k) - 1)), k, (w, h)))
                S = self._levels(o)
                F_ = F(p.threshold if lap else p.threshold**2, p.edge_ratio, p.saddle_weight, p.scale_power, self._sigma(o, 0), p.intervals, 2.0**o)
                peaks.append((I(at, w, h, lap), F(self._sigma(o, i)), (w, h), (I(at, w, h, i, S, CAPACITY, lap, int(p.saddles)), F_, (w - 2 * gpu.B, h - 2 * gpu.B)) if 1 <= i <= S else None))
            octaves = [v for a, b in zip(self.plan.first.tolist(), self.plan.levels.tolist()) for v in (a, b)]
            table = I(self.plan.n, p.extra, p.intervals, *octaves, *(v for r in rows for v in r[:3]))
            self._tables[key] = steps, peaks, table, rows[-1][0] + rows[-1][1] * rows[-1][2]
        return self._tables[key]

    def set_image(self, img):
        img = self._photo(img)
        self.plan, L = self._plan(tuple(img.shape)), library(self.dev)
        steps, self._peaks, self._levels_table, total = self._sizes(tuple(img.shape))
        base, line, self._flat = img.float() / 255, torch.empty(img.numel(), device=self.dev), torch.empty(total, device=self.dev)
        for i, (what, at, k, size) in enumerate(steps):
            if what == "halve":
                L.halve(self._flat, self._flat, at, threads=size)
            else:
                L.blur_columns(self._flat if i else base, line, at[0], k, threads=size)
                L.blur_rows(line, self._flat, at[1], k, threads=size)

    def _detect(self, img):
        self._clock()
        self.set_image(img)
        self._clock("pyramid")
        L, D = library(self.dev), torch.empty_like(self._flat)
        for a, s, size, _ in self._peaks:
            L.response(self._flat, D, a, s, threads=size)
        out, key, count = torch.empty((CAPACITY, 6), device=self.dev), torch.empty(CAPACITY, dtype=torch.int32, device=self.dev), torch.zeros(1, dtype=torch.int32, device=self.dev)
        for *_, last in self._peaks:
            if last:
                L.extrema(self._flat, D, out, key, count, last[0], last[1], threads=last[2])
        n = int(count.item())
        if n > CAPACITY:
            raise RuntimeError(f"{n} keypoints above the threshold; at most {CAPACITY} fit. Raise the threshold")
        i = torch.sort(key[:n]).indices  # the kernel appends in any order; this is the order of the C++ version
        k = self._strongest(out[:n][i], img.shape)
        self._clock("detect")
        return k[:, :5].contiguous(), k[:, 5].long()

    def _sigma0(self):
        m = self.model
        if getattr(m, "sigma0", None) != self.params.sigma0:
            m.sigma0, m.numbers = self.params.sigma0, self._t(np.array([self.params.sigma0, float(m.power == 0.5), *m.support]))
        return m.numbers

    def _angles(self, k):
        out = torch.empty((len(k), 3), device=self.dev)
        library(self.dev).orientations(self._flat, k.contiguous(), out, self._levels_table, self._sigma0(), float(self.params.ori_peak), threads=len(k))
        return out[:, :2], out[:, 2] > 0

    def _raw(self, k):
        m = self.model
        if m.plain or not len(k):
            return super()._raw(k)
        out = torch.empty((len(k), m.raw), device=self.dev)
        library(self.dev).describe(self._flat, k.contiguous(), out, self._levels_table, self._sigma0(), m.table, float(len(m.pool)), float(m.most), float(len(m.support)), threads=(len(k), len(m.support)))
        return out

    def _crowding(self, k, r1, r2):
        out = torch.empty((len(k), 2), device=self.dev)
        if len(k):
            library(self.dev).crowding(k.contiguous(), out, float(len(k)), float(r1**2), float(r2**2), threads=len(k))
        return out


def nearest(a, b, norm2=0.0):
    """gpu._nearest with one pass over the dot products per direction."""
    na, nb, dev, L = len(a), len(b), a.device, library(a.device)
    a, b = a.float(), b.float()
    sa, sb = ((a * a).sum(1), (b * b).sum(1)) if not norm2 > 0 else (torch.full((na,), float(norm2), device=dev), torch.full((nb,), float(norm2), device=dev))
    ba, best = torch.zeros(nb, dtype=torch.int32, device=dev), torch.full((nb,), 1e30, device=dev)
    parts, step = [], max(1, gpu.MAX_CELLS // nb)
    for i in range(0, na, step):
        s = sa[i : i + step].contiguous()
        q, n = torch.mm(a[i : i + step], b.T).contiguous(), len(s)
        ab, d1, d2 = torch.empty(n, dtype=torch.int32, device=dev), torch.empty(n, device=dev), torch.empty(n, device=dev)
        L.best_in_rows(q, s, sb, ab, d1, d2, float(nb), threads=n)
        L.best_in_columns(q, s, sb, ba, best, float(n), float(nb), float(i), threads=nb)
        parts.append((ab, d1, d2))
    ab, d1, d2 = (torch.cat(v) for v in zip(*parts))
    return ab.long(), ba.long(), d1, d2
