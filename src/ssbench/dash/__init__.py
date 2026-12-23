"""DASH: a CPU local feature (det-Hessian detector, multi-support descriptor, partitioned matcher)."""
import os
import numpy as np

try:
    from . import _dash
except ImportError as e:
    raise ImportError("the DASH extension is not built; run scripts/build_dash.sh (x86-64 with AVX2 only)") from e
from .layout import LAYOUTS
HERE = os.path.dirname(__file__)
DEFAULT_MODEL = os.path.join(HERE, "model.npz")
MODEL_3D = os.path.join(HERE, "model_3d.npz")  # upright photos: projection and keypoint scorer trained on posed 3D pairs

class DASH:
    """detect_and_compute(gray uint8) -> (keypoints [n x 5: x, y, sigma, angle, response], kind [n], int8 descriptors)."""
    def __init__(self, max_keypoints=0, model=DEFAULT_MODEL, pool=0, **kw):
        """pool > 0 detects pool * max_keypoints candidates and keeps those the model's learned scorer ranks highest."""
        self.e = _dash.Extractor(); p = self.e.params; p.max_keypoints = max_keypoints
        if model is not None and not isinstance(model, dict): model = dict(np.load(model))
        if model:
            for k, v in model.items():
                if k.startswith("p_"): setattr(p, k[2:], type(getattr(p, k[2:]))(v))
            self.e.set_model([float(s) for s in model["support"]], model["pool"], int(model["cart"]), float(model["mag_power"]), model.get("mean"), model.get("proj"))
        self.pool = pool
        if pool: self.e.set_scorer(model["s_w1"], model["s_b1"], model["s_w2"])
        for k, v in kw.items(): setattr(p, k, v)
    def detect_and_compute(self, img):
        img = np.ascontiguousarray(img)
        return self.e.detect_describe_scored(img, self.pool) if self.pool else self.e.detect_and_compute(img)
    def detect(self, img): return self.e.detect(np.ascontiguousarray(img))
    def describe(self, k, t): return self.e.describe(k, t)
    def timing(self): return self.e.timing()

def match(d1, d2, kind1=None, kind2=None, ratio=0.9, norm2=512.0**2, threads=1):
    """Mutual nearest neighbours with Lowe's ratio test. Returns (m x 2 indices, m ratios)."""
    a, b, r = _dash.match(d1.astype(np.int16), kind1, d2.astype(np.int16), kind2, norm2, threads)
    k = r < ratio
    return np.stack([a[k], b[k]], 1), r[k]
