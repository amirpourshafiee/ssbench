import cv2
import numpy as np
import pytest
import skimage.data as sd

from ssbench import synth


def _img():
    return np.ascontiguousarray(sd.astronaut())


@pytest.mark.parametrize("category", synth.CATEGORIES)
def test_pairs_are_valid_and_reproducible(category):
    a = synth.make_pair(_img(), category, np.random.default_rng(5))
    b = synth.make_pair(_img(), category, np.random.default_rng(5))
    np.testing.assert_array_equal(a[1], b[1])
    img0, img1, H = a
    assert img0.shape == img1.shape and img0.dtype == np.uint8
    assert synth._is_valid(H, img0.shape[1], img0.shape[0])
    assert synth._covisible_fraction(H, img0.shape[1], img0.shape[0]) >= 0.25


def test_is_valid_rejects_reflection_and_degenerate_scale():
    assert synth._is_valid(np.eye(3), 100, 80)
    assert not synth._is_valid(np.diag([-1.0, 1.0, 1.0]), 100, 80)
    assert not synth._is_valid(synth.similarity(100, 80, 0.1), 100, 80)


def test_similarity_identity_and_center_fixed_point():
    np.testing.assert_allclose(synth.similarity(100, 80), np.eye(3), atol=1e-12)
    H = synth.similarity(100, 80, scale=2.0, angle_deg=30)
    c = synth.warp_points(np.array([[50.0, 40.0]]), H)
    np.testing.assert_allclose(c, [[50, 40]], atol=1e-9)


def test_corner_error_zero_for_truth_and_inf_for_none():
    H = synth.similarity(200, 100, 1.2, 10)
    assert synth.corner_error(H, H, 200, 100) == pytest.approx(0.0, abs=1e-9)
    assert synth.corner_error(None, H, 200, 100) == float("inf")


def test_corner_error_known_translation():
    H = np.eye(3)
    H2 = np.eye(3)
    H2[0, 2] = 3.0
    H2[1, 2] = 4.0
    assert synth.corner_error(H2, H, 100, 100) == pytest.approx(5.0)


def test_match_quality_counts_correct_matches():
    H = synth.similarity(200, 200, 1.0, 20, 5, -3)
    p0 = np.array([[50, 50], [100, 120], [150, 60]], dtype=np.float32)
    p1 = synth.warp_points(p0, H).astype(np.float32)
    p1[2] += 10  # one wrong match
    n, ok, _ = synth.match_quality(p0, p1, np.array([[0, 0], [1, 1], [2, 2]]), H, 200, 200)
    assert (n, ok) == (3, 2)


def test_repeatability_is_one_for_perfect_detector_and_zero_for_shifted():
    H = synth.similarity(300, 300, 1.0, 10)
    # A regular grid with 20 px spacing: shifting by 10 px puts every point 10 px from its nearest neighbour.
    gx, gy = np.meshgrid(np.arange(100, 200, 20), np.arange(100, 200, 20))
    p0 = np.c_[gx.ravel(), gy.ravel()].astype(np.float32)
    p1 = synth.warp_points(p0, H).astype(np.float32)
    assert synth.repeatability(p0, p1, H, 300, 300) == pytest.approx(1.0)
    shift = synth.warp_points(p0 + 10, H).astype(np.float32)
    assert synth.repeatability(p0, shift, H, 300, 300) == pytest.approx(0.0)


def test_homography_estimation_recovers_truth_with_outliers():
    rng = np.random.default_rng(1)
    H = synth.similarity(400, 300, 1.3, 25, 10, -5)
    p0 = rng.uniform(0, 300, (200, 2))
    p1 = synth.warp_points(p0, H) + rng.normal(0, 0.3, (200, 2))
    p1[:60] = rng.uniform(0, 400, (60, 2))
    for method in ("ransac", "magsac"):
        He = synth.estimate_homography(p0, p1, 3.0, method)
        assert synth.corner_error(He, H, 400, 300) < 3.0
