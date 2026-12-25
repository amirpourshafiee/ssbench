"""Match growing (dashcv/grow.py, native/grow.cpp) and the saddles option of DashPairMatcher."""
import cv2
import numpy as np
import pytest
from test_views import correct, texture, tilted

from dashcv import DashPairMatcher
from dashcv import grow as G
from dashcv import pure
from dashcv.native import core

built = pytest.mark.skipif(core is None, reason="C++ extension not built")
BACKENDS = ["python", pytest.param("native", marks=built)]


def holder(backend, img):
    e = (pure if backend == "python" else core).Extractor()
    e.set_image(img)
    return e


def scene(backend, angle=0.3, ratio=1.3, n=250, off=1.5, seed=0):
    """Two photos of a plane, points of the first, their true places in the second, places `off` pixels wrong and maps a few percent wrong."""
    img, r = texture(), np.random.default_rng(seed)
    w, M = tilted(img, 0.5, ratio, angle)
    x = np.stack([r.uniform(60, 500, n), r.uniform(60, 360, n)], 1).astype(np.float32)
    true = x @ M[:, :2].T + M[:, 2]
    t = r.uniform(0, 2 * np.pi, n)
    start = (true + off * np.stack([np.cos(t), np.sin(t)], 1)).astype(np.float32)
    A = (M[:, :2] + r.normal(0, 0.03, (n, 2, 2))).reshape(-1, 4).astype(np.float32)
    return (holder(backend, img), holder(backend, w)), x, true, start, r.uniform(1.5, 5, n).astype(np.float32), A


def tools(backend):
    return (core.align, core.grow) if backend == "native" else (G.align_py, G.grow_py)


# ---- alignment
@pytest.mark.parametrize("backend", BACKENDS)
def test_align_finds_the_true_place_to_a_tenth_of_a_pixel(backend):
    e, x, true, start, size, A = scene(backend)
    z, before, after = tools(backend)[0](*e, x, start, size, A, half=10)
    err = np.linalg.norm(z - true, axis=1)
    assert np.median(err) < 0.1 and (err < 0.3).mean() > 0.9
    assert (after >= before).all() and np.median(after) > 0.95


@pytest.mark.parametrize("backend", BACKENDS)
def test_align_ignores_brightness_and_contrast(backend):
    e, x, _, start, size, A = scene(backend)
    w = tilted(texture(), 0.5, 1.3, 0.3)[0]
    dark = holder(backend, np.round(w * 0.5 + 10).astype(np.uint8))
    run = lambda b: tools(backend)[0](e[0], b, x, start, size, A)
    (z, _, c), (y, _, d) = run(e[1]), run(dark)
    ok = (c > 0.9) & (d > 0.9)
    assert ok.mean() > 0.8 and np.median(np.linalg.norm(z - y, axis=1)[ok]) < 0.05


@pytest.mark.parametrize("backend", BACKENDS)
def test_align_survives_flat_photos_edges_and_no_points(backend):
    align, grow = tools(backend)
    flat, img = holder(backend, np.full((90, 120), 128, np.uint8)), holder(backend, texture(90, 120))
    x = np.array([[0, 0], [119, 89], [-50, 400], [60, 45]], np.float32)
    A = np.tile(np.eye(2, dtype=np.float32).ravel(), (4, 1))
    for a, b in ((flat, flat), (flat, img), (img, flat), (img, img)):
        z, c, d = align(a, b, x, x, np.full(4, 3, np.float32), A)
        assert np.isfinite(z).all() and np.isfinite(d).all() and (d <= 1.0001).all()
    z, c, d = align(img, img, x[:0], x[:0], np.zeros(0, np.float32), A[:0])
    assert z.shape == (0, 2) and len(c) == len(d) == 0
    i, y, c = grow(img, img, x[:0], x[:0], A[:0], x[:0], np.zeros((5, 3), np.float32))
    assert len(i) == len(c) == 0 and y.shape == (0, 2)


@built
def test_align_and_grow_agree_between_cpp_and_python():
    (a, b), x, _, start, size, A = scene("native", n=400)
    c, d = scene("python", n=1)[0]
    for kw in (dict(), dict(half=10, iterations=12), dict(half=5, spacing=0.8, least=2.0, iterations=3)):
        (z, p, q), (y, r, s) = core.align(a, b, x, start, size, A, **kw), G.align_py(c, d, x, start, size, A, **kw)
        assert (np.linalg.norm(z - y, axis=1) < 0.02).mean() > 0.98
        np.testing.assert_allclose(p, r, atol=2e-3)
        assert (np.abs(q - s) < 2e-3).mean() > 0.98
    k = np.c_[np.random.default_rng(1).uniform(20, 400, (900, 2)), np.full(900, 3.0)].astype(np.float32)
    kw = dict(known=x[:30], keypoints=k)
    (i, y, _), (j, z, _) = core.grow(a, b, x[:30], start[:30], A[:30], **kw), G.grow_py(c, d, x[:30], start[:30], A[:30], **kw)
    both, m, n = np.intersect1d(i, j, return_indices=True)
    assert len(both) > 200 and len(both) > 0.97 * max(len(i), len(j))
    assert np.median(np.linalg.norm(y[m] - z[n], axis=1)) < 0.01


@pytest.mark.parametrize("version", [G.closest_py, pytest.param(lambda p, q: core.closest(p, q, 2), marks=built)])
def test_closest_point_is_the_closest(version):
    r = np.random.default_rng(0)
    spread = np.r_[r.uniform(0, 900, (300, 2)), r.normal(450, 2, (300, 2))]  # even, and in one heap
    for p, q in ((spread, r.uniform(-200, 1100, (5000, 2))), (spread[:1], spread), (np.ones((4, 2)), spread[:9]), (np.c_[spread[:, 0], np.zeros(600)], spread)):
        p, q = p.astype(np.float32), q.astype(np.float32)
        d = np.linalg.norm(q[:, None].astype(float) - p[None], axis=2)
        i = version(p, q)
        assert i.dtype == np.int32 and i.shape == (len(q),)
        np.testing.assert_allclose(d[np.arange(len(q)), i], d.min(1), atol=1e-3)
    assert version(p, q[:0]).shape == (0,)


@built
def test_two_extractors_with_photos_are_needed():
    e = holder("native", texture())
    x, A = np.ones((3, 2), np.float32), np.ones((3, 4), np.float32)
    with pytest.raises(RuntimeError, match="photo"):
        core.align(e, core.Extractor(), x, x, x[:, 0], A)
    with pytest.raises(ValueError):
        core.align(e, e, x, x[:2], x[:, 0], A)
    with pytest.raises(ValueError):
        core.align(e, e, x, x, x[:, 0], A, half=40)


# ---- growing
@pytest.mark.parametrize("backend", BACKENDS)
def test_grow_finds_keypoints_near_seeds_and_skips_known_ones(backend):
    e, x, true, _, _, A = scene(backend, n=400)
    k = np.c_[x, np.full(len(x), 3)].astype(np.float32)
    i, y, c = tools(backend)[1](*e, x[:20], true[:20].astype(np.float32), A[:20], x[:20], k)
    assert not set(i) & set(range(20)) and len(set(i)) == len(i) > 150
    assert np.median(np.linalg.norm(y - true[i], axis=1)) < 0.1 and (c > 0.8).all()
    assert len(tools(backend)[1](*e, x[:20], true[:20].astype(np.float32), A[:20], x[:20], k, reach=0.001)[0]) == 0
    few = tools(backend)[1](*e, x[:20], true[:20].astype(np.float32), A[:20], x[:20], k, most=50)[0]
    assert 0.5 * len(i) / 380 < len(few) / 50 <= 1 and np.ptp(few) > 250  # spread over the list, and found about as often as the rest


@built
def test_threads_do_not_change_the_result():
    e, x, true, start, size, A = scene("native", n=400)
    k = np.c_[x, size].astype(np.float32)
    for f in (lambda t: core.align(*e, x, start, size, A, threads=t), lambda t: core.grow(*e, x[:20], true[:20].astype(np.float32), A[:20], x[:20], k, threads=t)):
        for a, b in zip(f(1), f(3)):
            np.testing.assert_array_equal(a, b)


# ---- the matcher
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("rotate, ratio, views", [(0.0, 1.7, False), (2.0, 1.7, False), (0.0, 2.2, True)])
def test_matcher_grows_correct_matches(backend, rotate, ratio, views):
    img = texture()
    w, M = tilted(img, 0.6, ratio, rotate)
    run = lambda **kw: DashPairMatcher(1500, threads=2, consistent=True, backend=backend, views=views, **kw).match(img, w, angle=None if rotate else 0.0)
    x, y, info = run()
    u, v, more = run(grow=True)
    n = len(x)
    assert not info["grown"].any() and more["grown"].sum() == len(u) - n and not more["grown"][:n].any()
    assert len(u) == len(v) == len(more["ratios"]) == len(more["grown"])
    np.testing.assert_array_equal(more["ratios"][:n], info["ratios"])
    assert (more["ratios"][n:] == 1).all()
    np.testing.assert_array_equal(u[:n], x)  # points of the first photo stay; those of the second move
    err = lambda a, b: np.linalg.norm(a @ M[:, :2].T + M[:, 2] - b, axis=1)
    assert np.median(err(u, v)) < 0.1 < 0.2 < np.median(err(x, y))
    assert correct(u, v, M, 1.0).mean() > 0.98 and correct(u, v, M, 1.0).sum() > 1.4 * correct(x, y, M, 1.0).sum()


@pytest.mark.parametrize("backend", BACKENDS)
def test_matcher_grows_nothing_from_nothing(backend):
    m = DashPairMatcher(800, threads=1, grow=True, backend=backend)
    for b in (texture(seed=5), np.full((420, 560), 90, np.uint8)):
        x, y, info = m.match(texture(), b, angle=0.0)
        assert len(x) == len(y) == len(info["ratios"]) == len(info["grown"]) < 40


def test_too_few_matches_are_returned_as_they_are():
    k = np.zeros((9, 5), np.float32)
    for n, k0, k1 in ((5, k, k), (0, k, k), (30, k[:0], k), (30, k, k[:0])):
        x = np.random.default_rng(0).uniform(0, 100, (n, 2)).astype(np.float32)
        a, b = G.extend(None, None, k0, k1, x, x + 1, np.full(n, 0.5), (100, 100), (100, 100))
        np.testing.assert_array_equal(a, x)
        np.testing.assert_array_equal(b, x + 1)


def test_grow_takes_a_limit():
    img = texture()
    w, _ = tilted(img, 0.6, 1.7)
    n = {g: DashPairMatcher(3000, threads=2, grow=g).match(img, w, angle=0.0)[2]["grown"].sum() for g in (100, True, 10**6)}
    assert 40 < n[100] <= 200 < n[True] <= n[10**6]


@pytest.mark.parametrize("views", [False, True])
def test_grow_on_the_gpu_backend_uses_cpu_pyramids(views):
    pytest.importorskip("torch")
    img = texture()
    w, M = tilted(img, 0.6, 1.7)
    x, y, info = DashPairMatcher(1000, threads=1, backend="gpu", device="cpu", saddles=True, grow=True, views=views).match(img, w, angle=0.0)
    assert info["grown"].sum() > 200 and correct(x, y, M, 1.0).mean() > 0.9


# ---- saddles
@pytest.mark.parametrize("backend", BACKENDS)
def test_saddles_add_matches_on_saddle_points(backend):
    img = texture()
    w, M = tilted(img, 0.6, 1.2)
    out = {}
    for on in (False, True):
        m = DashPairMatcher(9000, threads=1, consistent=True, backend=backend, saddles=on)
        x, y, _ = m.match(img, w, angle=0.0)
        k, kinds, _ = m.a.detect_and_compute(img)
        assert (kinds == pure.SADDLE).any() == on
        out[on] = correct(x, y, M)
    assert out[True].sum() > 1.3 * out[False].sum() and out[True].mean() > 0.9
    blobs = (kinds != pure.SADDLE).sum()
    for budget, saddles in ((500, 0), (blobs + 70, 70)):  # blobs come first, whatever their response
        m.a.e.params.max_keypoints = int(budget)
        kinds = m.a.detect_and_compute(img)[1]
        assert len(kinds) == budget and (kinds == pure.SADDLE).sum() == saddles


def test_both_options_are_off_by_default():
    img = texture()
    w, _ = tilted(img, 0.6, 1.3)
    a, b = DashPairMatcher(1000, threads=1).match(img, w, angle=0.0), DashPairMatcher(1000, threads=1, saddles=False, grow=False).match(img, w, angle=0.0)
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])
    m = DashPairMatcher()
    assert not m.a.e.params.saddles and not m.b.e.params.saddles and not m.grow
