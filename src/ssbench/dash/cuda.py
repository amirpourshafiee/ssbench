"""Runs the kernels of dash.metal on NVIDIA graphics processors.

The Metal language is a C++ dialect, so with a few definitions the same source is valid CUDA. It is compiled when first used (about a second) by NVRTC, the
runtime compiler that comes with PyTorch's CUDA builds, and started through the driver. No CUDA toolkit and no further package is needed.
"""
import ctypes
import re
import sys
from pathlib import Path

import torch

PRELUDE = """
typedef unsigned int uint; struct atomic_uint { uint v; }; enum { memory_order_relaxed };
#define sqrt sqrtf
#define rsqrt rsqrtf
#define fabs fabsf
#define floor floorf
#define log2 log2f
#define exp2 exp2f
#define exp expf
#define pow powf
#define cos cosf
#define sin sinf
#define atan2 atan2f
static __device__ __forceinline__ float clamp(float x, float a, float b) { return fminf(fmaxf(x, a), b); }
static __device__ __forceinline__ uint atomic_fetch_add_explicit(atomic_uint* p, uint n, int) { return atomicAdd(&p->v, n); }
static __device__ __forceinline__ uint atomic_fetch_max_explicit(atomic_uint* p, uint n, int) { return atomicMax(&p->v, n); }
template <class T, class U> static __device__ __forceinline__ T as_type(U x) { T y; memcpy(&y, &x, sizeof y); return y; }
"""


def translate(source):
    """(CUDA source, {kernel: ([is a number, not an array, for each argument], runs on a 2-D grid)})."""
    code = source.replace("#include <metal_stdlib>\nusing namespace metal;", PRELUDE)
    code = re.sub(r"\s*\[\[\w+(\(\d+\))?\]\]", "", code)
    found, wrappers = {}, []
    for name, args in re.findall(r"kernel void (\w+)\((.*?)\) \{", code, re.S):
        args = [" ".join(x.split()) for x in args.split(",")]
        flat, number = "uint2" not in args.pop(), ["&" in x for x in args]
        types = ["float" if n else re.sub(r"\w+$", "", x).replace("constant", "const").replace("device", "").strip() for x, n in zip(args, number)]
        take = ", ".join(f"{t} a{i}" for i, t in enumerate(types))
        give = ", ".join(f"a{i}" for i in range(len(types)))
        at = "x" if flat else "make_uint2(x, y)"
        wrappers.append(f'extern "C" __global__ void run_{name}({take}, uint w, uint h) {{ const uint x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y; if (x < w && y < h) {name}({give}, {at}); }}')
        found[name] = (number, not flat)
    code = re.sub(r"^constant (int|float) (\w+ = )", r"static constexpr \1 \2", code, flags=re.M)  # file-level numbers
    code = re.sub(r"^constant (?=float \w+\[)", "static __constant__ const ", code, flags=re.M)  # file-level tables
    code = re.sub(r"\bkernel void\b", "static __device__ void", code)
    code = re.sub(r"\binline (?=\w+ \w+\()", "__device__ __forceinline__ ", code)
    code = re.sub(r"\bconstant\b", "const", re.sub(r"\b(device|thread) (?=const |float|int|uint|atomic)", "", code))
    return code + "\n" + "\n".join(wrappers), found


def _nvrtc():
    names = ["libnvrtc*.so*"] if sys.platform != "win32" else ["nvrtc64_*.dll"]
    base = Path(torch.__file__).parent
    for folder in (base.parent / "nvidia", base / "lib"):
        for f in sorted(f for n in names for f in folder.rglob(n) if "builtins" not in f.name):
            try:
                return ctypes.CDLL(str(f))
            except OSError:
                pass
    return ctypes.CDLL("libnvrtc.so" if sys.platform != "win32" else "nvrtc64_120_0.dll")


def compile_cuda(code, arch):
    """Machine code for an architecture such as "sm_80". Raises RuntimeError with the compiler's messages."""
    lib, prog = _nvrtc(), ctypes.c_void_p()
    lib.nvrtcCreateProgram(ctypes.byref(prog), code.encode(), b"dash.cu", 0, None, None)
    options = (ctypes.c_char_p * 2)(f"--gpu-architecture={arch}".encode(), b"-std=c++17")
    bad, n = lib.nvrtcCompileProgram(prog, 2, options), ctypes.c_size_t()
    if bad:
        lib.nvrtcGetProgramLogSize(prog, ctypes.byref(n))
        log = ctypes.create_string_buffer(n.value)
        lib.nvrtcGetProgramLog(prog, log)
        raise RuntimeError(f"NVRTC could not compile the kernels for {arch}:\n{log.value.decode()}")
    lib.nvrtcGetCUBINSize(prog, ctypes.byref(n))
    out = ctypes.create_string_buffer(n.value)
    lib.nvrtcGetCUBIN(prog, out)
    lib.nvrtcDestroyProgram(ctypes.byref(prog))
    return out.raw


class Library:
    """The kernels on one device, called as library.name(tensor or float, ..., threads=n or (width, height)), like PyTorch's Metal libraries."""

    def __init__(self, source, device):
        code, self.kernels = translate(source)
        with torch.cuda.device(device):
            torch.zeros(1, device=device)  # makes PyTorch's context current, which the module is loaded into
            major, minor = torch.cuda.get_device_capability(device)
            binary = compile_cuda(code, f"sm_{major}{minor}")
            self.device, self.driver, self.module, self.functions = torch.device(device), ctypes.CDLL("libcuda.so.1" if sys.platform != "win32" else "nvcuda.dll"), ctypes.c_void_p(), {}
            self._check(self.driver.cuModuleLoadData(ctypes.byref(self.module), binary), "load the kernels")
            for name in self.kernels:
                f = ctypes.c_void_p()
                self._check(self.driver.cuModuleGetFunction(ctypes.byref(f), self.module, f"run_{name}".encode()), f"find {name}")
                self.functions[name] = f

    @staticmethod
    def _check(status, what):
        if status:
            raise RuntimeError(f"CUDA could not {what} (error {status})")

    def __getattr__(self, name):
        if name.startswith("_") or name not in self.kernels:
            raise AttributeError(name)
        number, two = self.kernels[name]

        def run(*args, threads):
            w, h = threads if two else (threads, 1)
            if len(args) != len(number):
                raise TypeError(f"{name} takes {len(number)} arguments")
            if w < 1 or h < 1:
                return
            values = [ctypes.c_float(a) if n else ctypes.c_void_p(a.data_ptr()) for a, n in zip(args, number)] + [ctypes.c_uint(w), ctypes.c_uint(h)]
            pointers = (ctypes.c_void_p * len(values))(*(ctypes.addressof(v) for v in values))
            bw, bh = (32, min(8, h)) if two else (128, 1)
            with torch.cuda.device(self.device):
                stream = ctypes.c_void_p(torch.cuda.current_stream(self.device).cuda_stream)  # PyTorch's own queue, so order and memory reuse stay right
                self._check(self.driver.cuLaunchKernel(self.functions[name], -(-w // bw), -(-h // bh), 1, bw, bh, 1, 0, stream, pointers, None), f"start {name}")

        return run
