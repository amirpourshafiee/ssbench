"""The optional C++ extension (built by pip, or by scripts/build_native.sh). `core` is None when it is not built or SSBENCH_NATIVE=0.

Every function that uses it keeps a Python version with the suffix `_py`, which is also what the tests compare against.
"""
import os
import sys
import warnings



def runs_here(cpuinfo="/proc/cpuinfo"):
    """False on an x86 Linux processor without AVX2 and FMA (before about 2013): the extension would crash Python there. True when it cannot tell."""
    try:
        with open(cpuinfo) as f:
            flags = next((x.split() for x in f if x.startswith("flags")), None)
    except OSError:
        return True
    return flags is None or {"avx2", "fma"} <= set(flags)


core = None
if os.environ.get("SSBENCH_NATIVE", "1") != "0" and not runs_here():
    warnings.warn("this processor has no AVX2, so DASH uses its Python version, which is about 12 times slower", RuntimeWarning, stacklevel=2)
elif os.environ.get("SSBENCH_NATIVE", "1") != "0":
    try:
        from . import _native as core
    except ImportError:
        core = None


def threads() -> int:
    """PyTorch's thread count when it is loaded, so SSBENCH_THREADS and torch.set_num_threads apply here too."""
    t = sys.modules.get("torch")
    return t.get_num_threads() if t is not None and hasattr(t, "get_num_threads") else (os.cpu_count() or 1)
