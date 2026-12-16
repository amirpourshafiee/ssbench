import numpy as np
import pytest

from ssbench import steerer as st
from ssbench.features import Features
from ssbench.rotation_tta import Variant, rotate_image


def test_rot90_points_follows_np_rot90_pixel_for_pixel():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (7, 11))
    ys, xs = np.mgrid[0:7, 0:11]
    pts = np.stack([xs.ravel(), ys.ravel()], 1).astype(np.float32)
    for k in range(4):
        rot = np.rot90(img, k)
        q = st.rot90_points(pts, 11, 7, k).round().astype(int)
        assert np.array_equal(rot[q[:, 1], q[:, 0]], img[ys.ravel(), xs.ravel()])


def test_rot90_points_agrees_with_the_rotation_search_frame():
    img = np.zeros((40, 60, 3), np.uint8)
    pts = np.array([[3.0, 5.0], [50.0, 30.0]], np.float32)
    for k in (1, 2, 3):
        _, M = rotate_image(img, 90.0 * k)
        assert np.allclose(st.rot90_points(pts, 60, 40, k), pts @ M[:, :2].T + M[:, 2], atol=1e-4)


def test_fits_recover_a_known_rotation_steerer():
    rng = np.random.default_rng(1)
    d = 8
    # a true steerer of order 4: block-diagonal 90 degree rotations
    S = np.zeros((d, d))
    for i in range(0, d, 2):
        S[i:i + 2, i:i + 2] = [[0, -1], [1, 0]]
    X = st.normalize(rng.normal(size=(400, d)))
    pairs = {k: (X, X @ np.linalg.matrix_power(S, k).T) for k in (1, 2, 3)}
    for m in st.METHODS:
        Ms = st.build(m, pairs)
        assert all(np.allclose(Ms[k], np.linalg.matrix_power(S, k), atol=1e-6) for k in (1, 2, 3)), m
    per_image = {k: [(X[:50], pairs[k][1][:50])] for k in (1, 2, 3)}
    res = st.evaluate(st.build("procrustes_pow", pairs), per_image)
    assert res["mean"] == 1.0 and res["k2_unsteered"] < 0.2  # without steering, k=2 maps d to -d: nearest neighbour is wrong


def test_nn_accuracy_counts_same_index_matches():
    a = np.eye(3, dtype=np.float32)
    assert st.nn_accuracy(a, a) == 1.0
    assert st.nn_accuracy(a, a[[1, 0, 2]]) == pytest.approx(1 / 3)


def test_steered_variants_rotate_keypoints_exactly_and_keep_the_original_frame():
    kp = np.array([[1.0, 2.0], [9.0, 4.0]], np.float32)
    desc = st.normalize(np.array([[1.0, 0.0], [0.0, 1.0]]))
    f = Features(kp, desc, np.ones(2, np.float32), (10, 6))
    orig = Features(kp + 100, desc, np.ones(2, np.float32), (50, 50))
    Ms = {0: np.eye(2), 1: np.array([[0, -1], [1, 0.0]]), 2: -np.eye(2), 3: np.array([[0, 1], [-1, 0.0]])}
    vs = st.steered_variants(Variant(30.0, f, orig), Ms)
    assert [v.angle for v in vs] == [30.0, 120.0, 210.0, 300.0]
    assert vs[1].f_rot.image_size == (6, 10) and vs[2].f_rot.image_size == (10, 6)
    assert np.allclose(vs[1].f_rot.keypoints, st.rot90_points(kp, 10, 6, 1))
    assert np.allclose(vs[2].f_rot.descriptors, -desc)
    assert all(v.f_orig is orig for v in vs)


def test_save_and_load_round_trip(tmp_path):
    Ms = {k: np.eye(3) * k for k in (1, 2, 3)}
    st.save(tmp_path / "x.npz", Ms, {"a": 1})
    L = st.load(tmp_path / "x.npz")
    assert np.allclose(L[0], np.eye(3)) and np.allclose(L[2], 2 * np.eye(3))


@pytest.mark.slow
def test_describe_at_reproduces_the_models_own_descriptors_and_hybrid_of_one_model_is_that_model():
    from ssbench.features import get_extractor

    rng = np.random.default_rng(0)
    img = (rng.random((96, 128, 3)) * 255).astype(np.uint8)
    img = np.ascontiguousarray(np.repeat(np.repeat(img[::8, ::8], 8, 0), 8, 1))  # blocky texture with corners
    ext = get_extractor("aliked", 256)
    f = ext.extract(img)
    assert len(f) > 5
    assert np.allclose(ext.describe_at(img, f.keypoints), f.descriptors, atol=1e-4)
    h = get_extractor("alikedhyb_aliked__aliked", 256).extract(img)
    assert np.allclose(h.keypoints, f.keypoints) and np.allclose(h.descriptors, f.descriptors, atol=1e-4)


def test_pyramid_budget_is_proportional_to_area():
    from ssbench.features import pyramid_budget

    b = pyramid_budget(1000, (1.0, 0.5))
    assert b == [800, 200]


def test_multiscale_maps_keypoints_back_to_the_full_image():
    from ssbench.features import MultiScaleExtractor

    class Grid:
        max_kpts = 100

        def extract(self, rgb):  # a keypoint at every 16th pixel centre of whatever image it gets, with its pixel value as descriptor
            h, w = rgb.shape[:2]
            ys, xs = np.mgrid[8:h:16, 8:w:16]
            kp = np.stack([xs.ravel(), ys.ravel()], 1).astype(np.float32)[: self.max_kpts]
            return Features(kp, rgb[kp[:, 1].astype(int), kp[:, 0].astype(int), :1].astype(np.float32), np.ones(len(kp), np.float32), (w, h))

    img = np.zeros((128, 192, 3), np.uint8)
    img[:, :, 0] = np.arange(192)[None, :]  # value = x coordinate
    f = MultiScaleExtractor(Grid(), levels=(1.0, 0.5), name="ms").extract(img)
    assert f.image_size == (192, 128) and len(f) > 0
    assert np.all(np.abs(f.descriptors[:, 0] - f.keypoints[:, 0]) <= 1.5)  # each keypoint lands where its content is
    assert Grid.max_kpts == 100  # the base budget is restored
