"""DASH: a local feature without a neural network (det-Hessian detector, multi-support descriptor, partitioned matcher).

It runs on a CPU (C++, or NumPy where that is not built) and, with backend="gpu", on an NVIDIA or Apple graphics processor."""
import os

import numpy as np

from .native import core
from .native import threads as _threads
from . import pure
from .layout import LAYOUTS

__version__ = "0.1.0"
HERE = os.path.dirname(__file__)
DEFAULT_MODEL = os.path.join(HERE, "model.npz")
MODEL_3D = os.path.join(HERE, "model_3d.npz")  # upright photos: projection and keypoint scorer trained on posed 3D pairs
LAST = 1e-3  # response weight that ranks every saddle point behind every blob

def _module(backend):
    """The implementation behind a backend name: each has Extractor and match_pair. The GPU one is loaded only when asked for."""
    if backend == "native" and core is None: raise ImportError("the C++ extension is not built; run scripts/build_native.sh, or reinstall with pip")
    if backend == "gpu":
        from . import gpu
        return gpu
    if backend not in ("native", "python"): raise ValueError(f"backend must be native, python or gpu, not {backend!r}")
    return core if backend == "native" else pure


class DASH:
    """detect_and_compute(gray uint8) -> (keypoints [n x 5: x, y, sigma, angle, response], kind [n], int8 descriptors)."""
    def __init__(self, max_keypoints=0, model=DEFAULT_MODEL, pool=0, backend=None, device=None, **kw):
        """pool > 0 detects pool * max_keypoints candidates and keeps those the model's learned scorer ranks highest.
        backend: "native" (C++), "python", "gpu" (see gpu.py), or None for C++ when it is built, else Python.
        device: for "gpu" only: "cuda", "mps", "cuda:1", ... None takes the first GPU it finds.
        Other keywords set fields of Params (native/dash.hpp). fast=True describes faster on a CPU: one number in 20 comes out one higher or lower."""
        self.backend = backend or ("python" if core is None else "native")
        if device is not None and self.backend != "gpu": raise ValueError('device needs backend="gpu"')
        if kw.get("fast") and self.backend == "gpu": raise ValueError('fast=True is for the CPU, not for backend="gpu"')
        m = _module(self.backend); self.e = m.Extractor(device) if self.backend == "gpu" else m.Extractor(); p = self.e.params; p.max_keypoints = max_keypoints
        if model is not None and not isinstance(model, dict): model = dict(np.load(model))
        if model:
            for k, v in model.items():
                if k.startswith("p_"): setattr(p, k[2:], type(getattr(p, k[2:]))(v))
            self.e.set_model([float(s) for s in model["support"]], model["pool"], int(model["cart"]), float(model["mag_power"]), model.get("mean"), model.get("proj"))
        self.pool = pool
        if pool: self.e.set_scorer(model["s_w1"], model["s_b1"], model["s_w2"])
        for k, v in kw.items(): setattr(p, k, v)
    def detect_and_compute(self, img):
        if isinstance(img, np.ndarray): img = np.ascontiguousarray(img)  # the GPU backend also takes a tensor on its device
        return self.e.detect_describe_scored(img, self.pool) if self.pool else self.e.detect_and_compute(img)
    def detect(self, img): return self.e.detect(np.ascontiguousarray(img))
    def describe(self, k, t): return self.e.describe(k, t)
    def timing(self): return self.e.timing()

def match(d1, d2, kind1=None, kind2=None, ratio=0.9, norm2=512.0**2, threads=1, fast=False):
    """Mutual nearest neighbours with Lowe's ratio test, for vectors of one shared norm. Returns (m x 2 indices, m ratios).
    fast=True compares short lists only: see DashPairMatcher."""
    from .kinds import match_kinds

    a, b, r = match_kinds(d1, d2, ratio, kind1, kind2, norm2, threads, fast)
    return np.stack([a, b], 1), r


class DashPairMatcher:
    """Matches two photos directly. The rotation between them is found once per pair, so photos may be turned by any angle.

    angle=None finds it by voting: the strongest `votes` keypoints are matched with per-keypoint orientations, and the most common
    angle difference wins. angle=<radians> uses a known rotation (from gravity, say); angle=0 assumes upright photos.
    consistent=True keeps the matches that agree with their neighbours (AdaLAM, see adalam.py) instead of those that pass the ratio test.
    backend="gpu" does all of it on a graphics processor (device: "cuda", "mps", ...; None takes the first one found).
    views=True also detects again in photos compressed to each other's viewpoint (see views.py). It implies consistent=True.
    saddles=True fills the rest of max_keypoints with saddle points of the brightness where a photo has too few blobs. Where the blobs fill it, nothing changes.
    grow=True makes the matches more exact and looks for up to 2000 keypoints of each photo that have none, by lining up patches (see grow.py); grow=<number>
    sets another limit. It implies consistent=True and runs on the CPU with any backend. A grown match pairs a keypoint of one photo with a computed place in the
    other. In info, `grown` marks these matches; their ratio is given as 1, since no descriptors were compared.
    fast=True (CPU only) compares each keypoint with about 20 others instead of all: those whose descriptors differ from its own in the fewest signs. It also
    describes keypoints with 16-bit whole numbers. A pair takes about 20% less time (30 to 45% less without 8-bit dot products) and has up to 1% fewer matches.
    """
    def __init__(self, max_keypoints=8192, model=DEFAULT_MODEL, pool=0, ratio=0.8, votes=2048, threshold=0.004, threads=None, backend=None, consistent=False, views=False, device=None, saddles=False, grow=False, fast=False):
        kw = dict(model=model, pool=pool, threshold=threshold, threads=threads or _threads(), backend=backend, device=device, fast=fast, **(dict(saddles=True, saddle_weight=LAST) if saddles else {}))
        self.a, self.b, self.pool, self.ratio, self.votes = DASH(max_keypoints, **kw), DASH(max_keypoints, **kw), pool, ratio, votes
        self.consistent, self.views, self.grow, self.threads = consistent, views, grow, kw["threads"]
    def match(self, img0, img1, angle=None):
        """gray uint8 images -> (matched points in img0, in img1, info)."""
        f = _module(self.a.backend).match_pair
        img0, img1 = np.ascontiguousarray(img0), np.ascontiguousarray(img1)
        f0, f1, i, j, r, ang, share, maps = f(self.a.e, self.b.e, img0, img1, self.pool, self.ratio, self.votes, angle, self.consistent or self.views or self.grow)
        out, passes = (f0[0][i, :2], f1[0][j, :2], r), 0
        if self.views:
            from .views import extend

            out, passes = extend(self.a, img0, img1, f0, f1, out, maps, ang, self.threads)
        x, y, n = out[0], out[1], len(out[0])
        if self.grow:
            from . import grow

            e = grow.pyramids(self.a, self.b, img0, img1, used=passes > 0)
            x, y = grow.extend(*e, f0[0], f1[0], x, y, out[2], img0.shape[::-1], img1.shape[::-1], self.threads, None if self.grow is True else int(self.grow))
        ratios, grown = np.concatenate([out[2], np.ones(len(x) - n, np.float32)]), np.arange(len(x)) >= n
        return x, y, dict(rotation_deg=float(np.degrees(ang)), vote_share=float(share), ratios=ratios, n_keypoints=(len(f0[0]), len(f1[0])), view_passes=passes, grown=grown)
