"""Viewpoint correction (ssbench/dash/views.py) and the local maps it starts from."""
import cv2
import numpy as np
import pytest

from ssbench import adalam, native
from ssbench.dash import DashPairMatcher
from ssbench.dash import views as V


def texture(h=420, w=560, seed=0):
    r = np.random.default_rng(seed)
    g = sum(cv2.resize(r.normal(size=(h // s, w // s)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC) * a for s, a in ((3, 0.6), (6, 1), (14, 1.3), (30, 1.5)))
    return np.clip(128 + 30 * g, 0, 255).astype(np.uint8)


def axis_squeeze(theta, ratio):
    q = V.turn(theta)
    return q @ np.diag([1, 1 / ratio]) @ q.T


def tilted(img, theta, ratio, rotate=0.0):
    """img squeezed by `ratio` along the direction theta + 90 degrees, then turned. Returns the photo and the 2x3 map from img to it."""
    return V.compress(img, V.turn(rotate) @ axis_squeeze(theta, ratio))


def correct(x, y, M, tol=3.0):
    return np.linalg.norm(x @ M[:, :2].T + M[:, 2] - y, axis=1) < tol


def planar_matches(A, n=300, seed=0, wrong=0.3):
    r = np.random.default_rng(seed)
    p = r.uniform(0, 600, (n, 2)).astype(np.float32)
    q = ((p - 300) @ A.T + 300 + r.normal(0, 0.3, (n, 2))).astype(np.float32)
    bad = r.random(n) < wrong
    q[bad] = r.uniform(0, 600, (bad.sum(), 2))
    ratio = np.where(bad, r.uniform(0.7, 1, n), r.uniform(0.3, 0.9, n)).astype(np.float32)
    return dict(k0=p, k1=q, nn=np.arange(n, dtype=np.int32), ratio=ratio, mutual=np.ones(n, bool), size0=(600, 600), size1=(600, 600))


# ---- local maps
@pytest.mark.parametrize("version", [adalam.consensus, adalam.consensus_py])
def test_local_maps_recover_a_known_affine_map(version):
    A = V.turn(0.2) @ axis_squeeze(0.5, 1.6)
    conf, maps = version(**planar_matches(A))
    assert len(maps) >= 3 and (conf > 0).sum() > 100
    assert np.abs(np.median(maps[:, 4:8], 0) - A.ravel()).max() < 0.03
    assert np.linalg.norm((maps[:, :2] - 300) @ A.T + 300 - maps[:, 2:4], axis=1).max() < 5


@pytest.mark.skipif(native.core is None, reason="C++ extension not built")
def test_local_maps_agree_between_cpp_and_python():
    s = planar_matches(axis_squeeze(1.0, 1.5), seed=3)
    (c, a), (d, b) = adalam.consensus(**s), adalam.consensus_py(**s)
    assert a.shape == b.shape
    np.testing.assert_allclose(a[:, :8], b[:, :8], atol=2e-3, rtol=1e-4)
    np.testing.assert_allclose(a[:, 8], b[:, 8], rtol=0.02)


def test_no_matches_give_no_maps():
    e = np.zeros((0, 2), np.float32)
    conf, maps = adalam.consensus(e, e, np.zeros(0, int), np.zeros(0), np.zeros(0, bool), (9, 9), (9, 9))
    assert conf.shape == (0,) and maps.shape == (0, 9)


# ---- stretches
def as_maps(As):
    m = np.zeros((len(As), 9), np.float32)
    m[:, 4:8] = np.reshape(As, (-1, 4))
    return m


def test_dominant_stretches_finds_groups_in_order_of_size_and_ignores_the_rest():
    a, b = V.turn(0.4) @ axis_squeeze(0.3, 2.0), axis_squeeze(1.8, 1.7)
    out = V.dominant_stretches(as_maps([b] * 3 + [a] * 5 + [np.eye(2)] * 20 + [np.diag([1, -0.4])] * 9))  # no stretch; mirrored
    assert len(out) == 2
    np.testing.assert_allclose(out[0], a, atol=1e-5)
    np.testing.assert_allclose(out[1], b, atol=1e-5)
    assert V.dominant_stretches(as_maps([np.eye(2)] * 4)) == [] == V.dominant_stretches(np.zeros((0, 9)))


def test_opposite_signs_of_an_axis_are_one_group():
    assert len(V.dominant_stretches(as_maps([axis_squeeze(0.01, 2), axis_squeeze(np.pi - 0.01, 2)]))) == 1


def test_number_of_groups_is_capped():
    assert len(V.dominant_stretches(as_maps([axis_squeeze(t, 3) for t in np.linspace(0, np.pi, 9)[:-1]]))) == V.TOP


# ---- warping
def test_compress_puts_points_where_its_matrix_says():
    img = np.zeros((200, 300), np.uint8)
    cv2.circle(img, (220, 60), 6, 255, -1)
    g, M = V.compress(img, V.turn(0.5) @ axis_squeeze(0.7, 1.8))
    m = cv2.moments(g)
    np.testing.assert_allclose([m["m10"] / m["m00"], m["m01"] / m["m00"]], M @ [220, 60, 1], atol=0.3)


def test_compress_does_not_alias():
    img = np.tile(np.array([[0], [255]], np.uint8), (100, 200))  # 1-pixel stripes, squeezed 2x across them
    g, _ = V.compress(img, np.diag([1, 0.5]))
    assert np.ptp(g[10:-10, 10:-10].astype(int)) < 12


# ---- the matcher
@pytest.mark.parametrize("rotate, swap", [(0.0, False), (0.0, True), (2.0, False), (2.0, True)])
def test_views_recover_matches_on_a_slanted_plane(rotate, swap):
    img = texture()
    w, M = tilted(img, 0.6, 2.2, rotate)
    a, b = (w, img) if swap else (img, w)
    run = lambda **kw: DashPairMatcher(2048, threads=2, consistent=True, **kw).match(a, b, angle=None if rotate else 0.0)
    x, y, _ = run()
    u, v, info = run(views=True)
    ok = correct(v, u, M) if swap else correct(u, v, M)
    assert info["view_passes"] >= 1 and len(info["ratios"]) == len(u) == len(v)
    assert ok.mean() > 0.9
    assert ok.sum() > 1.3 * max(20, (correct(y, x, M) if swap else correct(x, y, M)).sum())


def test_added_matches_do_not_repeat_kept_ones():
    r = np.random.default_rng(0)
    x, y = r.uniform(0, 500, (50, 2)), r.uniform(0, 500, (50, 2))
    out = V.add((x, y, np.zeros(50)), (np.r_[x[:9] + 0.5, [[900, 900]]], np.r_[y[:9] + 0.5, [[900, 900]]], np.ones(10)))
    assert len(out[0]) == 51 and out[2][-1] == 1
    assert len(V.add((x[:0], y[:0], np.zeros(0)), (x, y, np.zeros(50)))[0]) == 50


def test_same_view_needs_no_extra_pass():
    img = texture(seed=1)
    x, y, info = DashPairMatcher(1024, threads=2, views=True).match(img, img, angle=0.0)
    assert info["view_passes"] == 0 and len(x) > 200
    np.testing.assert_allclose(x, y)


def test_unrelated_and_blank_photos_are_handled():
    m = DashPairMatcher(1024, threads=2, views=True)
    x, _, info = m.match(texture(seed=2), texture(seed=3), angle=0.0)
    assert len(x) < 20 and info["view_passes"] >= 4
    blank = np.full((200, 200), 90, np.uint8)
    x, y, _ = m.match(blank, blank, angle=0.0)
    assert x.shape == y.shape == (0, 2)


def test_views_off_by_default_and_settings_restored():
    img = texture()
    w, _ = tilted(img, 0.0, 2.0)
    m = DashPairMatcher(1024, threads=2)
    assert m.match(img, w, angle=0.0)[2]["view_passes"] == 0
    m = DashPairMatcher(1024, threads=2, views=True)
    m.match(img, w, angle=0.0)
    assert not m.a.e.params.upright and m.a.e.params.max_keypoints == 1024


def test_python_backend_matches_a_slanted_plane():
    img = texture(260, 320)
    w, M = tilted(img, 0.3, 2.0)
    x, y, info = DashPairMatcher(500, backend="python", views=True).match(img, w, angle=0.0)
    assert info["view_passes"] and len(x) > 40 and correct(x, y, M).mean() > 0.9
