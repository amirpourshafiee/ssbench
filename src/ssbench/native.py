"""The optional C++ extension (scripts/build_native.sh). `core` is None when it is not built or SSBENCH_NATIVE=0.

Every function that uses it keeps a Python version with the suffix `_py`, which is also what the tests compare against.
"""
import os
import sys

core = None
if os.environ.get("SSBENCH_NATIVE", "1") != "0":
    try:
        from . import _native as core
    except ImportError:
        core = None


def threads() -> int:
    """PyTorch's thread count when it is loaded, so SSBENCH_THREADS and torch.set_num_threads apply here too."""
    t = sys.modules.get("torch")
    return t.get_num_threads() if t is not None and hasattr(t, "get_num_threads") else (os.cpu_count() or 1)
