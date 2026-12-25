"""The few image operations DASH needs, in NumPy and (for viewpoint correction) in C++, so that it depends on no image library.

DASH used OpenCV for these before. Its results change between versions, and its pip packages overwrite each other."""
from __future__ import annotations

import numpy as np

from .native import core, threads


def blur(img, k):
    """img (float32) filtered with the 1D kernel k along x, then along y. Borders are repeated."""
    r = len(k) // 2
    for axis in (1, 0):
        img = np.moveaxis(img, axis, 0)  # filter along the first axis
        p, n = np.concatenate([np.repeat(img[:1], r, 0), img, np.repeat(img[-1:], r, 0)]), len(img)
        out = k[r] * p[r:r + n]
        for i in range(r):  # the kernels here are symmetric
            out += k[i] * (p[i:i + n] + p[2 * r - i:2 * r - i + n])
        img = np.moveaxis(out, 0, axis)
    return np.ascontiguousarray(img)


def neighbour_max(v, centre=True):
    """Largest value in the 3 x 3 neighbourhood, with or without the pixel itself. Pixels outside the image do not count."""
    p = np.pad(v, 1, constant_values=-np.inf)
    h, w = v.shape
    out = v.copy() if centre else np.full_like(v, -np.inf)
    for y in range(3):
        for x in range(3):
            if (y, x) != (1, 1):
                np.maximum(out, p[y:y + h, x:x + w], out=out)
    return out


def sum_taps(img, dx, dy, weight, n_threads=None):
    """Weighted sum of copies of a uint8 photo shifted by whole pixels: a filter given by its non-zero entries. Borders are repeated."""
    dx, dy, weight = np.asarray(dx, np.int32), np.asarray(dy, np.int32), np.asarray(weight, np.float32)
    if core is None:
        return sum_taps_py(img, dx, dy, weight)
    return core.sum_taps(img, dx, dy, weight, n_threads or threads())


def sum_taps_py(img, dx, dy, weight):
    h, w = img.shape
    r = int(max(np.abs(dx).max(), np.abs(dy).max()))
    p, out = np.pad(img, r, mode="edge").astype(np.float32), np.full((h, w), 0.5, np.float32)
    for x, y, k in zip(dx, dy, weight):
        out += k * p[r + y:r + y + h, r + x:r + x + w]
    return out.clip(0, 255).astype(np.uint8)


def warp(img, M, size, n_threads=None):
    """The uint8 photo moved by the 2 x 3 matrix M (input pixel to output pixel) onto a canvas of `size` = (width, height), linear interpolation."""
    A = np.linalg.inv(M[:, :2])
    back = np.c_[A, -A @ M[:, 2]]
    if core is None:
        return warp_py(img, back, size)
    return core.warp(img, back, *size, n_threads or threads())


def warp_py(img, back, size):
    h, w = img.shape
    y, x = np.mgrid[:size[1], :size[0]]
    u = np.clip(back[0, 0] * x + back[0, 1] * y + back[0, 2], 0, w - 1)
    v = np.clip(back[1, 0] * x + back[1, 1] * y + back[1, 2], 0, h - 1)
    i, j = np.minimum(u.astype(int), max(0, w - 2)), np.minimum(v.astype(int), max(0, h - 2))
    s, t, i1, j1, f = (u - i).astype(np.float32), (v - j).astype(np.float32), np.minimum(i + 1, w - 1), np.minimum(j + 1, h - 1), img.astype(np.float32)
    return ((1 - t) * ((1 - s) * f[j, i] + s * f[j, i1]) + t * ((1 - s) * f[j1, i] + s * f[j1, i1]) + 0.5).astype(np.uint8)
