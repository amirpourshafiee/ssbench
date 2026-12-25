"""Runs src/ssbench/dash/dash.metal without a Mac: the Metal language is a C++ dialect, so with a few definitions g++ or clang++ compiles the same file.

It checks the logic of the kernels, not Apple's compiler or hardware. Threads run one after the other.
"""
import ctypes
import re
import subprocess
from pathlib import Path

import torch

PRELUDE = """
#include <algorithm>
#include <cmath>
#include <cstring>
typedef unsigned int uint; struct uint2 { uint x, y; }; struct atomic_uint { uint v; }; enum { memory_order_relaxed };
using std::max; using std::min; using std::sqrt; using std::fabs; using std::floor; using std::log2; using std::exp2; using std::exp; using std::pow; using std::cos; using std::sin; using std::atan2;
static inline float rsqrt(float x) { return 1 / std::sqrt(x); }
static inline float clamp(float x, float a, float b) { return std::min(std::max(x, a), b); }
static inline uint atomic_fetch_add_explicit(atomic_uint* p, uint n, int) { uint v = p->v; p->v += n; return v; }
static inline uint atomic_fetch_max_explicit(atomic_uint* p, uint n, int) { uint v = p->v; p->v = std::max(v, n); return v; }
template <class T, class U> static inline T as_type(U x) { T y; std::memcpy(&y, &x, sizeof y); return y; }
#define kernel static
#define device
#define thread
#define constant const
"""


class Library:
    def __init__(self, source: str, folder: Path):
        code = re.sub(r"#include <metal_stdlib>\nusing namespace metal;", PRELUDE, source)
        code = re.sub(r"\s*\[\[\w+(\(\d+\))?\]\]", "", code)
        self.kernels = {}
        for name, args in re.findall(r"kernel void (\w+)\((.*?)\) \{", code, re.S):
            args = [" ".join(x.split()) for x in args.split(",")]
            grid = args.pop()
            call = ", ".join(f"*(const float*)a[{i}]" if "&" in x else f"({re.sub(r'\w+$', '', x).replace('constant', 'const').replace('device', '')})a[{i}]" for i, x in enumerate(args))
            code += f'\nextern "C" void run_{name}(void** a, uint w, uint h) {{ for (uint y = 0; y < h; y++) for (uint x = 0; x < w; x++) {name}({call}, {"uint2{x, y}" if "uint2" in grid else "x"}); }}'
            self.kernels[name] = (len(args), "uint2" in grid)
        src, out = folder / "kernels.cpp", folder / "kernels.so"
        src.write_text(code)
        subprocess.run(["c++", "-std=c++17", "-O2", "-ffp-contract=off", "-shared", "-fPIC", "-o", str(out), str(src)], check=True)
        self.lib = ctypes.CDLL(str(out))

    def __getattr__(self, name):
        n, two = self.kernels[name]

        def run(*args, threads):
            assert len(args) == n, f"{name} takes {n} arguments"
            assert isinstance(threads, tuple) == two
            w, h = threads if two else (threads, 1)
            assert w > 0 and h > 0
            keep = [x if torch.is_tensor(x) else ctypes.c_float(x) for x in args]  # Metal receives Python floats as float
            assert all(torch.is_tensor(x) or isinstance(x, float) for x in args)
            assert all(x.is_contiguous() and x.dtype in (torch.float32, torch.int32) for x in args if torch.is_tensor(x))
            p = (ctypes.c_void_p * n)(*(x.data_ptr() if torch.is_tensor(x) else ctypes.addressof(x) for x in keep))
            getattr(self.lib, f"run_{name}")(p, ctypes.c_uint(w), ctypes.c_uint(h))

        return run
