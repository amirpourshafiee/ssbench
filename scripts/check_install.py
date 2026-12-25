"""Checks an installed copy: python scripts/check_install.py [--python-only]. Run it outside the repository's src folder; needs nothing but the package."""
import importlib.util
import sys
from pathlib import Path

import numpy as np

import ssbench
from ssbench import native
from ssbench.dash import DASH, MODEL_3D, DashPairMatcher, match

HAS_CV = importlib.util.find_spec("cv2") is not None


def photo(seed=0, h=420, w=560):
    """Soft discs of many sizes, drawn with NumPy."""
    r, im = np.random.default_rng(seed), np.full((h, w), 110.0)
    y, x = np.mgrid[:h, :w]
    for _ in range(400):
        cx, cy, s, g = r.uniform(0, w), r.uniform(0, h), r.uniform(3, 18), r.uniform(-90, 90)
        im += g * np.exp(-(((x - cx) ** 2 + (y - cy) ** 2) / (2 * s * s)))
    return im.clip(0, 255).astype(np.uint8)


def check(**kw):
    a = photo()
    p, q, _ = DashPairMatcher(1000, threads=2, **kw).match(a, a[13:, 24:].copy(), angle=0.0)
    good = np.linalg.norm(p - q - [24, 13], axis=1) < 1
    assert len(p) > 100 and good.mean() > 0.95, (kw, len(p), good.mean())
    return len(p)


where = Path(ssbench.__file__).resolve()
assert "site-packages" in where.parts, f"this is not an installed copy: {where}"
if "--python-only" in sys.argv:
    assert native.core is None and HAS_CV
else:
    assert native.core is not None, "the C++ core is missing"
    print("C++ core", native.core.match_kernels(), check(), check(consistent=True))
    check(model=MODEL_3D, pool=3)
    f = DASH(500).detect_and_compute(photo())
    assert len(match(f[2], f[2], f[1], f[1])[0]) > 100
if HAS_CV:
    print("Python version", check(backend="python"), check(backend="python", model=MODEL_3D, pool=3), "viewpoint correction", check(views=True))
else:
    try:
        check(backend="python")
    except ImportError as e:
        assert "opencv" in str(e)
    else:
        raise AssertionError("the Python version ran without OpenCV")
assert "torch" not in sys.modules
print("ok", ssbench.__version__, sys.version.split()[0], "NumPy", np.__version__, "OpenCV" if HAS_CV else "no OpenCV")
