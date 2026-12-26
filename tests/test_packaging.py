"""What the pip package relies on. The package itself is built and checked by .github/workflows/packages.yml and scripts/check_install.py."""
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from dashcv import kinds, native

ROOT = Path(__file__).parents[1]


def run(code, **env):
    import os

    return subprocess.run([sys.executable, "-c", code], env={**os.environ, "PYTHONPATH": str(ROOT / "src"), **env}, capture_output=True, text=True)


SCENE = """
import sys, numpy as np
y, x = np.mgrid[:200, :260]; r = np.random.default_rng(0); im = np.full((200, 260), 110.)
for _ in range(120): im += r.uniform(-90, 90) * np.exp(-((x - r.uniform(0, 260))**2 + (y - r.uniform(0, 200))**2) / (2 * r.uniform(3, 9)**2))
im = im.clip(0, 255).astype(np.uint8)
from dashcv import DASH, DashPairMatcher, match
"""
NEEDS = SCENE + """
from dashcv import MODEL_3D
a, b = im, im[:, ::2].copy()  # compressed sideways, so that viewpoint correction has work to do
for kw in (dict(), dict(consistent=True), dict(model=MODEL_3D, pool=3), dict(views=True), dict(backend='python', views=True),
           dict(saddles=True, grow=True, views=True), dict(backend='python', saddles=True, grow=True), dict(fast=True, views=True), dict(backend='python', fast=True)):
    assert len(DashPairMatcher(300, **kw).match(im, im, angle=0.)[0]) > 30
    DashPairMatcher(300, **kw).match(a, b)
f = DASH(300).detect_and_compute(im); assert len(match(f[2], f[2], f[1], f[1])[0]) > 30
left = {k.split('.')[0] for k, v in sys.modules.items() if v is not None}
assert not left & {'cv2', 'torch', 'scipy', 'ssbench'}, left
"""


@pytest.mark.parametrize("use_core", ["0", "1"])
def test_dash_needs_nothing_but_numpy(use_core):
    r = run("import sys\nfor m in ('cv2', 'torch', 'scipy', 'scipy.spatial', 'ssbench'): sys.modules[m] = None\n" + NEEDS, DASHCV_NATIVE=use_core)
    assert r.returncode == 0, r.stderr


@pytest.mark.parametrize("flags, ok", [("fpu sse2 avx avx2 fma bmi2", True), ("fpu sse2 avx", False), ("avx2 sse2", False)])
def test_old_processors_get_the_python_version(tmp_path, flags, ok):
    f = tmp_path / "cpuinfo"
    f.write_text(f"processor : 0\nflags\t\t: {flags}\n")
    assert native.runs_here(f) == ok


def test_unknown_processors_are_trusted(tmp_path):
    assert native.runs_here(tmp_path / "missing")
    (tmp_path / "arm").write_text("processor : 0\nFeatures : fp asimd\n")
    assert native.runs_here(tmp_path / "arm")


def test_the_package_never_imports_the_benchmark():
    for f in (ROOT / "src/dashcv").glob("*.py"):
        assert not re.search(r"^\s*(from|import) (ssbench|cv2)\b", f.read_text(), re.M), f.name


def test_every_source_file_is_compiled():
    script = (ROOT / "scripts/build_native.sh").read_text()
    assert set(re.findall(r"native/(\w+\.cpp)", script)) == {f.name for f in (ROOT / "native").glob("*.cpp")}


@pytest.mark.parametrize("n", [1, 7, 1500])
def test_counts_without_scipy_are_the_same(n):
    p = np.random.default_rng(n).uniform(0, 300, (n, 2))
    for a, b in zip(kinds.radius_counts_py(p, (6, 25)), kinds.radius_counts_py(p, (6, 25), use_scipy=False)):
        assert np.array_equal(a, b)
