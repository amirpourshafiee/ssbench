"""The rules behind the README's match pictures: what counts as correct, and which pair is taken."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location("match_figures", Path(__file__).parents[1] / "scripts" / "match_figures.py")
mf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mf)


@pytest.fixture
def scene():
    """Points seen by two cameras, the second one moved sideways and turned."""
    a = np.radians(12)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = [[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]], [-1, .1, .2]
    K0, K1 = np.array([[900., 0, 800], [0, 900, 500], [0, 0, 1]]), np.array([[1100., 0, 790], [0, 1100, 510], [0, 0, 1]])
    X = np.random.default_rng(0).uniform([-2, -1, 4], [2, 1, 9], (50, 3))
    p = lambda Y, K: (Y @ K.T)[:, :2] / Y[:, 2:]
    return T, K0, K1, p(X, K0), p(X @ T[:3, :3].T + T[:3, 3], K1)


def test_true_matches_lie_on_their_lines(scene):
    assert mf.line_distance(*scene).max() < 1e-6


def test_a_shift_across_the_line_is_wrong_and_one_along_it_is_not_seen(scene):
    T, K0, K1, a, b = scene
    t = T[:3, 3]
    X = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])
    line = np.c_[a, np.ones(50)] @ (np.linalg.inv(K1).T @ X @ T[:3, :3] @ np.linalg.inv(K0)).T
    n = line[:, :2] / np.linalg.norm(line[:, :2], axis=1, keepdims=True)
    assert (mf.line_distance(T, K0, K1, a, b + 10 * n) >= 10 - 1e-6).all()
    assert mf.line_distance(T, K0, K1, a, b + 40 * n[:, ::-1] * [1, -1]).max() < 1e-6  # the limit that the README states


def test_distance_does_not_depend_on_which_photo_is_first(scene):
    T, K0, K1, a, b = scene
    b = b + np.random.default_rng(1).normal(0, 5, b.shape)
    np.testing.assert_allclose(mf.line_distance(T, K0, K1, a, b), mf.line_distance(np.linalg.inv(T), K1, K0, b, a), rtol=1e-6)


def test_choose_takes_the_middle_of_the_pairs_that_pass():
    good = [(o, f"a{o}", "b", 50, 10, 0, 0) for o in (.25, .06, .12)]
    bad = [(.5, "x", "y", 50, 10, 0, 0), (.1, "x", "y", 29, 10, 0, 0), (.1, "x", "y", 50, 3, 0, 0), (.1, "x", "y", 50, 10, 0, -30)]
    assert mf.choose(bad + good)[0] == .12
    assert mf.choose(bad) is None


def test_straighten_without_distortion_only_resizes():
    im = np.full((600, 900, 3), 128, np.uint8)
    out, K = mf.straighten(im, 700., 450., 300., 0.)
    assert out.shape == (1067, 1600, 3) and (out == 128).all()
    assert K[0, 0] == pytest.approx(700 * 1600 / 900, rel=.005)  # enlarged slightly, since 1067 rows are a little more than 600 / 900 of 1600
