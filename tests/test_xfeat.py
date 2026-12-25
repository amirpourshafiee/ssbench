"""XFeat wrapper: identical to the authors' pipeline. Skipped without a clone of their repository (SSBENCH_XFEAT_DIR)."""
import os

import cv2
import numpy as np
import pytest

from ssbench import bench_xfeat, xfeat
from ssbench.features import Features, get_extractor

needs_clone = pytest.mark.skipif(not os.path.isfile(os.environ.get("SSBENCH_XFEAT_DIR", "") + "/modules/xfeat.py"), reason="no clone of XFeat")


@pytest.fixture(scope="module")
def pair():
    r = np.random.default_rng(0)
    im = cv2.resize(r.integers(0, 255, (60, 80, 3), np.uint8), (640, 480), interpolation=cv2.INTER_CUBIC)
    return im, np.roll(im, 16, axis=1)


@needs_clone
def test_sparse_and_dense_equal_the_authors_functions(pair):
    a, b = pair
    m = xfeat.model()
    e = get_extractor("xfeat", 1000)
    for x, y in zip(xfeat.match_mnn(e.extract(a), e.extract(b)), m.match_xfeat(a, b, top_k=1000)):
        assert len(x) > 100
        np.testing.assert_array_equal(x, y)
    e = get_extractor("xfeat_star", 2000)
    for x, y in zip(xfeat.match_star(e.extract(a), e.extract(b)), m.match_xfeat_star(a, b, top_k=2000)):
        np.testing.assert_allclose(x, y, atol=1e-3)


@needs_clone
def test_matching_twice_gives_the_same_points(pair):
    """Their refinement edits keypoints in place, which must not reach the cached features."""
    e = get_extractor("xfeat_star", 2000)
    f, g = map(e.extract, pair)
    first, second = xfeat.match_star(f, g), xfeat.match_star(f, g)
    np.testing.assert_array_equal(first[0], second[0])


@needs_clone
def test_lighterglue_matches_and_leaves_lightglue_settings_alone(pair):
    from kornia.feature import LightGlue

    before = dict(LightGlue.default_conf)
    e = get_extractor("xfeat", 1000)
    p, q = xfeat.match_lighterglue(*map(e.extract, pair))
    assert LightGlue.default_conf == before
    inside = p[:, 0] < 620
    assert len(p) > 100 and (np.abs(q - p - [16, 0])[inside].max(1) < 3).mean() > .8


@pytest.mark.parametrize("fn", ["mnn", "lighterglue"])
def test_empty_input(fn):
    e = Features(np.zeros((0, 2), np.float32), np.zeros((0, 64), np.float32), np.zeros(0, np.float32), (640, 480))
    p, q = bench_xfeat.MATCH[fn](e, e)
    assert p.shape == q.shape == (0, 2)


def test_missing_clone_is_explained(monkeypatch):
    monkeypatch.delenv("SSBENCH_XFEAT_DIR", raising=False)
    with pytest.raises(RuntimeError, match="accelerated_features"):
        xfeat.model.__wrapped__()


@pytest.mark.parametrize("iterations", [(20, 1000), (1000, 10000)])
def test_poselib_error_on_a_known_pose(iterations):
    pytest.importorskip("poselib")
    r = np.random.default_rng(0)
    K = np.array([[800.0, 0, 320], [0, 800, 240], [0, 0, 1]])
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(np.array([.05, .2, -.1]))[0]
    T[:3, 3] = [.5, .1, .05]
    X = r.uniform([-2, -1.5, 4], [2, 1.5, 9], (300, 3))
    p = lambda Y: ((Y @ K.T)[:, :2] / Y[:, 2:]).astype(np.float64)
    a, b = p(X), p(X @ T[:3, :3].T + T[:3, 3])
    b[:60] += r.uniform(-80, 80, (60, 2))
    assert bench_xfeat.poselib_error(T, a, b, K, K, 1.0, iterations) < .5
    assert bench_xfeat.poselib_error(T, a[:3], b[:3], K, K, 1.0) == 180
