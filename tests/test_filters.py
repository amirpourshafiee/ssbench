"""The image operations of dashcv/filters.py: NumPy against C++, and both against OpenCV, which DASH used before."""
import cv2
import numpy as np
import pytest

from dashcv import filters as F
from dashcv import native, views

core = pytest.mark.skipif(native.core is None, reason="C++ extension not built")


def photo(h=160, w=211, seed=0):
    x = np.random.default_rng(seed).integers(0, 256, (h, w), np.uint8)
    return cv2.normalize(cv2.GaussianBlur(x, (0, 0), 1.5), None, 0, 255, cv2.NORM_MINMAX)


@pytest.mark.parametrize("r", [1, 3, 12])
@pytest.mark.parametrize("shape", [(160, 211), (9, 40), (40, 7)])
def test_blur_equals_opencv(r, shape):
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / (r / 3)) ** 2).astype(np.float32)
    k /= k.sum()
    im = photo(*shape).astype(np.float32) / 255
    np.testing.assert_allclose(F.blur(im, k), cv2.sepFilter2D(im, cv2.CV_32F, k, k, borderType=cv2.BORDER_REPLICATE), atol=1e-6)


@pytest.mark.parametrize("centre", [True, False])
def test_neighbour_max_equals_opencv(centre):
    v, ring = np.random.default_rng(1).normal(size=(50, 61)).astype(np.float32), np.ones((3, 3), np.uint8)
    ring[1, 1] = centre
    assert np.array_equal(F.neighbour_max(v, centre), cv2.dilate(v, ring))


def shear(deg, ratio):
    v = np.array([np.cos(np.radians(deg)), np.sin(np.radians(deg))])
    return np.outer(v, v) * (1 - 1 / ratio) + np.eye(2) / ratio


@pytest.mark.parametrize("deg", [0, 35, 90, 140])
@pytest.mark.parametrize("ratio", [1.3, 2, 6])
def test_compressed_view_is_within_rounding_of_opencv(deg, ratio):
    im, B = photo(), shear(deg, ratio)
    got, M = views.compress(im, B)
    _, S, Vt = np.linalg.svd(B)
    C = (Vt.T * (0.64 * np.maximum(1 / S**2 - 1, 0) + 0.01)) @ Vt
    r = min(25, int(3 * np.sqrt(C.max())) + 1)
    y, x = np.mgrid[-r:r + 1, -r:r + 1]
    k = np.exp(-0.5 * np.einsum("i...,ij,j...", np.stack([x, y]), np.linalg.inv(C), np.stack([x, y]))).astype(np.float32)
    cv = cv2.warpAffine(cv2.filter2D(im, -1, k / k.sum(), borderType=cv2.BORDER_REPLICATE), M, got.shape[::-1], flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    d = np.abs(got.astype(int) - cv)
    assert d.mean() < 0.5 and np.percentile(d, 99) <= 2


@core
@pytest.mark.parametrize("threads", [1, 3])
@pytest.mark.parametrize("shape", [(160, 211), (1, 30), (30, 1), (2, 2)])
def test_cpp_equals_numpy(threads, shape):
    im, r = photo(*shape) if min(shape) > 2 else np.random.default_rng(0).integers(0, 256, shape, np.uint8), np.random.default_rng(2)
    dx, dy, k = r.integers(-6, 7, 20), r.integers(-6, 7, 20), r.uniform(0, 1, 20)
    a, b = F.sum_taps(im, dx, dy, k / k.sum(), threads), F.sum_taps_py(im, dx, dy, (k / k.sum()).astype(np.float32))
    assert np.abs(a.astype(int) - b).max() <= 1 and (a != b).mean() < 0.01
    back = np.array([[1.3, -0.4, -3], [0.2, 0.9, 1.5]])
    a, b = native.core.warp(im, back, 90, 70, threads), F.warp_py(im, back, (90, 70))
    assert a.shape == (70, 90) and np.abs(a.astype(int) - b).max() <= 1 and (a != b).mean() < 0.01


@core
def test_bad_input_is_refused():
    im = photo()
    for call in (lambda: native.core.sum_taps(im, [0], [0, 1], [1.0], 1), lambda: native.core.sum_taps(im[None], [0], [0], [1.0], 1),
                 lambda: native.core.warp(im, np.eye(2), 5, 5, 1), lambda: native.core.warp(im, np.eye(3)[:2], 0, 5, 1)):
        with pytest.raises(ValueError):
            call()


def test_moving_by_whole_pixels_is_exact():
    im = photo()
    out = F.warp(im, np.array([[1.0, 0, -7], [0, 1.0, -4]]), (100, 90))
    assert np.array_equal(out, im[4:94, 7:107])


def test_alone_finds_points_without_company():
    r = np.random.default_rng(0)
    p, q = r.uniform(0, 100, (3000, 2)), r.uniform(0, 100, (700, 2))
    want = np.array([np.linalg.norm(q - a, axis=1).min() > views.SAME for a in p])
    assert np.array_equal(views.alone(p, q), want) and 0 < want.sum() < len(p)
