import numpy as np
import pytest

from ssbench import diagnose as dg
from ssbench.features import Features


def _grid(n=8, size=96):
    g = np.linspace(20, size - 21, n)
    return np.array([[x, y] for x in g for y in g], np.float32)


def test_repeatability_is_one_for_perfectly_transformed_points_and_drops_with_noise():
    size = 96
    M = dg.similarity(size, 30, 1.0)
    kA = _grid()
    assert dg.repeatability(kA, dg.apply(M, kA), M, size) == 1.0
    rng = np.random.default_rng(0)
    noisy = dg.apply(M, kA) + rng.normal(0, 6, kA.shape).astype(np.float32)
    assert dg.repeatability(kA, noisy, M, size) < 0.6


def test_points_outside_the_shared_view_do_not_count():
    size = 96
    M = dg.similarity(size, 0, 2.0)  # zoom in: the outer part of A leaves B
    kA = _grid()
    a, _ = dg.visible_in_both(kA, kA, M, size)
    assert 0 < a.sum() < len(kA)
    kB = dg.apply(M, kA)[a]
    assert dg.repeatability(kA, kB, M, size) == 1.0  # B has only the visible ones, all exact


def test_matching_score_rewards_correct_descriptors_only():
    size = 96
    M = dg.similarity(size, 0, 1.0)
    kA = _grid()
    d = np.eye(len(kA), dtype=np.float32)
    fA = Features(kA, d, np.ones(len(kA)), (size, size))
    assert dg.matching_score(fA, Features(kA, d, np.ones(len(kA)), (size, size)), M, size) == 1.0
    shuffled = d[np.random.default_rng(0).permutation(len(kA))]
    assert dg.matching_score(fA, Features(kA, shuffled, np.ones(len(kA)), (size, size)), M, size) < 0.1


def test_mutual_nn_keeps_only_mutual_pairs():
    D = np.array([[0.0, 1.0], [0.5, 2.0]])  # row 1's best is column 0, but column 0's best is row 0
    assert dg.mutual_nn(D).tolist() == [[0, 0]]


def test_report_renders_from_merged_results():
    per = [{"m": {"rot:0": {"repeatability": 0.5, "descriptor_acc": 1.0, "matching_score": 0.4},
                  "steer:90": {"k": 1, "residual": 0, "steer": 0.8, "search": 1.0, "none": 0.1}}}]
    res = {"meta": {"n_images": {"src": 1}}, "sources": {"src": dg.merge(per)}}
    txt = dg.report(res)
    assert "| m | 50.0 |" in txt and "| m | steer | 80.0 |" in txt


def test_duplicate_positions_count_once():
    size = 96
    M = dg.similarity(size, 0, 1.0)
    kA = _grid()
    dup = np.concatenate([kA, kA])  # every position twice, as SIFT does with two orientations
    assert dg.repeatability(dup, kA, M, size) == 1.0
    d = np.eye(len(dup), dtype=np.float32)
    fA = Features(dup, d, np.ones(len(dup)), (size, size))
    assert dg.matching_score(fA, Features(dup, d, np.ones(len(dup)), (size, size)), M, size) == 1.0


def test_localisation_errors_are_zero_for_an_exact_detector_and_half_a_pixel_for_a_rounding_one():
    import cv2

    size = 64
    M = np.array([[1, 0, 0.5], [0, 1, 0.0]])  # half-pixel shift
    img = np.zeros((size, size, 3), np.uint8)

    class Exact:
        def __init__(self):
            self.n = 0

        def extract(self, im):  # the same grid, shifted by the true motion on the second call
            self.n += 1
            k = _grid(6, size)
            return Features(k if self.n % 2 else dg.apply(M, k), np.zeros((len(k), 2)), np.ones(len(k)), (size, size))

    class Rounding(Exact):
        def extract(self, im):
            f = super().extract(im)
            return Features(np.floor(f.keypoints), f.descriptors, f.scores, f.image_size)

    assert np.allclose(dg.localisation_errors(Exact(), [img], M, size), 0)
    assert np.allclose(dg.localisation_errors(Rounding(), [img], M, size), 0.5)
