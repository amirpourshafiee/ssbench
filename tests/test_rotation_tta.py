import dataclasses

import cv2
import numpy as np
import pytest

from ssbench import rotation_tta as rt
from ssbench.features import Features


def _dots(h=120, w=200):
    img = np.zeros((h, w, 3), np.uint8)
    pts = [(30, 20), (170, 30), (100, 90), (15, 100), (180, 110)]
    for i, (x, y) in enumerate(pts):
        cv2.circle(img, (x, y), 2 + i, (255, 255, 255), -1)
    return img, np.array(pts, np.float32)


def _centroids(rot_img, n):
    g = cv2.cvtColor(rot_img, cv2.COLOR_RGB2GRAY)
    num, lab, stats, cen = cv2.connectedComponentsWithStats((g > 128).astype(np.uint8))
    return cen[1:], stats[1:, cv2.CC_STAT_AREA]


@pytest.mark.parametrize("angle", [0, 90, 180, 270, 30, -45, 77.5, 200])
def test_canvas_matrix_maps_points_to_where_the_content_lands(angle):
    img, pts = _dots()
    rot, M = rt.rotate_image(img, angle)
    cen, area = _centroids(rot, len(pts))
    assert len(cen) == len(pts)
    pred = pts @ M[:, :2].T + M[:, 2]
    # every predicted location has a blob centroid within 1 px
    d = np.linalg.norm(pred[:, None] - cen[None], axis=2).min(axis=1)
    assert d.max() < 1.0, (angle, d)
    assert rot.shape[0] >= 1 and (rot > 0).sum() > 0


@pytest.mark.parametrize("angle", [0, 90, 180, 270, 33.0, -120.0])
def test_roundtrip_to_original_frame(angle):
    img, pts = _dots()
    _, M = rt.rotate_image(img, angle)
    fwd = pts @ M[:, :2].T + M[:, 2]
    np.testing.assert_allclose(rt.to_original_frame(fwd.astype(np.float32), M), pts, atol=1e-3)


def test_rotation_by_90_is_lossless_and_canvas_swaps_sides():
    img = np.random.default_rng(0).integers(0, 255, (60, 100, 3), dtype=np.uint8)
    rot, M = rt.rotate_image(img, 90)
    assert rot.shape[:2] == (100, 60)
    np.testing.assert_array_equal(np.rot90(rot, -1), img)
    rot4, _ = rt.rotate_image(rot, 270)
    np.testing.assert_array_equal(rot4, img)


def test_canvas_contains_the_whole_rotated_image():
    for angle in (10, 45, 135, -60):
        M, (W, H) = rt.rotation_canvas(200, 120, angle)
        corners = np.array([[0, 0], [199, 0], [199, 119], [0, 119]], float)
        p = corners @ M[:, :2].T + M[:, 2]
        assert p.min() >= -1.01 and p[:, 0].max() <= W - 1 + 1.01 and p[:, 1].max() <= H - 1 + 1.01


class _FakeExtractor:
    """Reports the bright blobs as keypoints, descriptors = blob area (so descriptors depend on content, not position)."""

    def extract(self, rgb):
        cen, area = _centroids(rgb, 0)
        d = np.stack([area, area * 0 + 1], axis=1).astype(np.float32)
        return Features(cen.astype(np.float32), d / np.linalg.norm(d, axis=1, keepdims=True), np.ones(len(cen), np.float32),
                        (rgb.shape[1], rgb.shape[0]))


def test_variants_map_keypoints_back_to_the_original_image_for_every_variant():
    img, pts = _dots()
    vs = rt.extract_variants(_FakeExtractor(), img, base_angle=37.0, n_rot=4)
    assert [v.angle for v in vs] == [37.0, 127.0, 217.0, 307.0]
    for v in vs:
        d = np.linalg.norm(v.f_orig.keypoints[:, None] - pts[None], axis=2).min(axis=1)
        assert len(v.f_orig) == len(pts) and d.max() < 1.0
        _, (W, H) = rt.rotation_canvas(img.shape[1], img.shape[0], v.angle)
        assert v.f_rot.image_size == (W, H)  # the rotated frame is the canvas


def test_match_best_variant_prefers_the_variant_with_more_matches():
    f0 = Features(np.zeros((3, 2), np.float32), np.eye(3, dtype=np.float32), np.ones(3, np.float32), (10, 10))
    variants = [rt.Variant(a, f0, f0) for a in (0, 90, 180)]
    calls = iter([np.zeros((1, 2), int), np.zeros((4, 2), int), np.zeros((2, 2), int)])
    m, v, counts = rt.match_best_variant(f0, variants, lambda a, b: next(calls))
    assert counts == [1, 4, 2] and v.angle == 90 and len(m) == 4


@pytest.mark.parametrize("angle,scale", [(0, 0.5), (0, 0.35), (90, 0.5), (30, 0.7), (-120, 0.5), (45, 1.4), (0, 2.0)])
def test_scaled_canvas_matrix_maps_points_to_where_the_content_lands(angle, scale):
    img, pts = _dots(240, 400)
    rot, M = rt.rotate_image(img, angle, scale)
    cen, _ = _centroids(rot, len(pts))
    assert len(cen) == len(pts)
    pred = pts @ M[:, :2].T + M[:, 2]
    d = np.linalg.norm(pred[:, None] - cen[None], axis=2).min(axis=1)
    assert d.max() < 1.0, (angle, scale, d)
    expected = scale * max(img.shape[:2])
    assert max(rot.shape[:2]) >= expected - 2


def test_scaled_roundtrip_and_variant_order():
    img, pts = _dots(240, 400)
    vs = rt.extract_variants(_FakeExtractor(), img, base_angle=0.0, n_rot=2, scales=(1.0, 0.5))
    assert [(v.scale, v.angle) for v in vs] == [(1.0, 0.0), (1.0, 180.0), (0.5, 0.0), (0.5, 180.0)]
    for v in vs:
        d = np.linalg.norm(v.f_orig.keypoints[:, None] - pts[None], axis=2).min(axis=1)
        assert len(v.f_orig) == len(pts) and d.max() < 1.5, (v.scale, v.angle, d)


def test_search_pair_candidates_and_choice():
    f = Features(np.zeros((3, 2), np.float32), np.eye(3, dtype=np.float32), np.ones(3, np.float32), (10, 10))
    a = [rt.Variant(0, f, f, 1.0), rt.Variant(0, f, f, 0.5)]
    b = [rt.Variant(0, f, f, 1.0), rt.Variant(90, f, f, 1.0), rt.Variant(0, f, f, 0.5)]
    seen = []

    def selector(fa, fb):
        seen.append(1)
        n = len(seen)
        return np.zeros((10 if n == 5 else 1, 2), int)

    ba, bb, counts = rt.search_pair(a, b, selector)
    # a1 against 3 b variants, then a(0.5) against the two scale 1 b variants
    assert len(counts) == 5 and counts[4] == 10 and ba is a[1] and bb is b[1]
