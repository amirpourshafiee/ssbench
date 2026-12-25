"""Builds the C++ core for pip. Everything else is in pyproject.toml. DASHCV_NATIVE=0 builds a package without it."""
import os
import platform
import subprocess
import sys
from pathlib import Path

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


class BuildExt(build_ext):
    def build_extension(self, ext):
        if platform.system() not in ("Linux", "Darwin"):
            raise RuntimeError("the C++ core builds on Linux and macOS only. Set DASHCV_NATIVE=0 to install the Python version, which is about 12 times slower.")
        out = Path(self.get_ext_fullpath(ext.name)).resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        env = {**os.environ, "PYTHON": sys.executable, "OUT": str(out)}
        if platform.system() == "Darwin":
            env.setdefault("MACOSX_DEPLOYMENT_TARGET", "11.0")
        try:
            subprocess.run(["bash", "scripts/build_native.sh"], env=env, check=True, cwd=Path(__file__).parent)
        except (OSError, subprocess.CalledProcessError) as e:
            raise RuntimeError("the C++ core did not build. It needs a C++17 compiler (macOS: xcode-select --install; Debian or Ubuntu: apt install g++), and on ARM git "
                               "and a connection to GitHub. Set DASHCV_NATIVE=0 to install the Python version, which is about 12 times slower.") from e


native = [] if os.environ.get("DASHCV_NATIVE") == "0" else [Extension("dashcv._native", sorted(str(f) for f in Path("native").glob("*.cpp")))]
setup(ext_modules=native, cmdclass={"build_ext": BuildExt})
