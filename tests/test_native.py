"""Every C++ function against its Python twin, and the pure Python DASH against the C++ one."""
import os
import subprocess
import sys

import cv2
import numpy as np
import pytest

from dashcv import native
from ssbench import analysis, dash_train, detector, geometry, matching, metrics, refine
from dashcv import DASH, MODEL_3D, DashPairMatcher, pure

needs_core = pytest.mark.skipif(native.core is None, reason="C++ extension not built (scripts/build_native.sh)")
rng = lambda s=0: np.random.default_rng(s)


def scene(h=420, w=560, seed=0):
    r, im = rng(seed), np.full((h, w), 110, np.uint8)
    for _ in range(350):
        c = tuple(int(v) for v in r.integers(0, w, 2))
        s, g = int(r.integers(3, 22)), int(r.integers(0, 255))
        if r.random() < .5:
            cv2.circle(im, c, s, g, -1, cv2.LINE_AA)
        else:
            cv2.fillPoly(im, [np.int32(c + r.normal(0, s, (4, 2)))], g, cv2.LINE_AA)
    return cv2.GaussianBlur(im, (0, 0), .8)


@needs_core
@pytest.mark.parametrize("na,nb,dim", [(1, 2, 128), (5, 15, 128), (203, 157, 128), (64, 33, 37), (700, 1201, 256)])
@pytest.mark.parametrize("mutual", [True, False])
@pytest.mark.parametrize("threads", [1, 2, 3])
def test_match_ratio(na, nb, dim, mutual, threads):
    r = rng(na)
    b = r.normal(size=(nb, dim)).astype(np.float32)
    a = (b[r.integers(0, nb, na)] + r.normal(0, .6, (na, dim))).astype(np.float32)  # not unit length on purpose
    i, j, q = native.core.match_ratio(a, b, .9, mutual, threads=threads)
    exp = matching.match_ratio_mnn_py(a, b, .9, mutual)
    assert np.array_equal(np.stack([i, j], 1), exp)
    d = np.sort(np.linalg.norm(a[i][:, None] - b[None], axis=2), 1) if len(i) else np.zeros((0, 2))
    np.testing.assert_allclose(q, d[:, 0] / d[:, 1], rtol=2e-3)


@needs_core
def test_match_by_kind_and_ties():
    r = rng(1)
    q = lambda n: r.integers(-60, 60, (n, 128)).astype(np.int8)
    a, b = q(211), q(140)
    b[:70] = a[:70]
    b[70:75] = b[:5]  # exact duplicates: distance ratio 0 / 0 must never pass
    ka, kb = r.integers(0, 3, 211), r.integers(0, 3, 140)
    kb[:75] = np.r_[ka[:70], ka[:5]]
    x, y = matching.match_kinds(a, b, .95, ka, kb), matching.match_kinds_py(a, b, .95, ka, kb)
    assert np.array_equal(x[0], y[0]) and np.array_equal(x[1], y[1]) and len(x[0]) >= 60 and not set(range(5)) & set(x[0].tolist())
    np.testing.assert_allclose(x[2], y[2], atol=1e-4)


@needs_core
def test_nearest_points_anms_and_context():
    r = rng(2)
    a, b = r.uniform(0, 300, (331, 2)), r.uniform(0, 300, (277, 2))
    for x, y in zip(geometry.nearest_points(a, b), geometry.nearest_points_py(a, b)):
        np.testing.assert_allclose(x, y, atol=1e-9)
    p, s = r.uniform(0, 500, (1500, 2)).astype(np.float32), np.sort(r.random(1500).astype(np.float32))[::-1].copy()
    for robust in (1.0, 1.1):
        x, y = native.core.anms_radius(p, s, robust, 2), detector.anms_radius_py(p, s, robust)
        fin = np.isfinite(y)
        np.testing.assert_allclose(x[fin], y[fin], rtol=1e-4)
        assert (x[~fin] > 1e30).all()
    k = np.c_[r.uniform(0, 500, (900, 2)), r.uniform(1, 9, 900), np.zeros(900), r.random(900)].astype(np.float32)
    np.testing.assert_allclose(dash_train.context(k, (400, 500)), dash_train.context_py(k, (400, 500)), atol=1e-5)


@needs_core
def test_bootstrap_auc_is_exact():
    r = rng(3)
    e = np.r_[r.exponential(8, 300), np.full(9, np.inf), np.zeros(3), np.full(4, 5.0)]
    idx = r.integers(0, len(e), (50, len(e)))
    np.testing.assert_allclose(metrics.resampled_auc(e, idx, (5, 10, 20)), metrics.resampled_auc_py(e, idx, (5, 10, 20)), atol=1e-12)
    a, b = e, np.roll(e, 5)
    x = analysis.paired_bootstrap_diff(a, b, n_boot=100)
    assert x[1] <= x[0] + .1 and x[2] >= x[0] - .1


@needs_core
@pytest.mark.parametrize("mode", ["global", "local"])
def test_refine_matches_python(mode):
    im = np.repeat(scene()[..., None], 3, 2)
    M = cv2.getRotationMatrix2D((280, 210), 20, 1.1)
    B = cv2.warpAffine(im, M, (560, 420), flags=cv2.INTER_CUBIC)
    r = rng(4)
    ka = r.uniform([90, 80], [470, 340], (150, 2))
    true = ka @ M[:, :2].T + M[:, 2]
    kb = true + r.uniform(-1.2, 1.2, (150, 2))
    x, mx = refine.refine_matches(im, B, ka, kb, mode=mode)
    y, my = refine.refine_matches(im, B, ka, kb, mode=mode, force_python=True)
    assert (mx == my).mean() > .97 and mx.sum() > 60
    both = mx & my
    assert np.median(np.linalg.norm(x[both] - y[both], axis=1)) < .02  # cv2.remap rounds positions to 1/32 pixel
    before, after = (np.median(np.linalg.norm(v[both] - true[both], axis=1)) for v in (kb, x))
    assert after < .5 * before


# ---- DASH


@needs_core
@pytest.mark.parametrize("kw", [dict(), dict(upright=True), dict(saddles=True), dict(detector=1), dict(max_keypoints=300, balance=.5)])
def test_python_dash_agrees_with_native(kw):
    im = scene()
    kw = dict(dict(max_keypoints=0, threshold=.01), **kw)
    k0, t0, d0 = DASH(**kw, backend="native").detect_and_compute(im)
    k1, t1, d1 = DASH(**kw, backend="python").detect_and_compute(im)
    assert abs(len(k0) - len(k1)) <= .02 * len(k0) and len(k0) > 100
    turn = np.abs((k0[:, None, 3] - k1[None, :, 3] + np.pi) % (2 * np.pi) - np.pi)
    d = np.linalg.norm(k0[:, None, :3] - k1[None, :, :3], axis=2) + 20 * turn
    j = d.argmin(1)
    ok = d.min(1) < .5
    assert ok.mean() > .97 and (t0[ok] == t1[j[ok]]).all()
    cos = (d0[ok].astype(int) * d1[j[ok]]).sum(1) / np.linalg.norm(d0[ok].astype(float), axis=1) / np.linalg.norm(d1[j[ok]].astype(float), axis=1)
    assert np.median(cos) > .999 and (cos > .98).mean() > .97


@needs_core
def test_python_scorer_agrees_with_native():
    im = scene()
    a, b = (DASH(200, model=MODEL_3D, pool=2, threshold=.002, upright=True, backend=x).detect_and_compute(im)[0] for x in ("native", "python"))
    d = np.linalg.norm(a[:, None, :2] - b[None, :, :2], axis=2).min(1)
    assert len(a) == len(b) == 200 and (d < .2).mean() > .95


def test_vote_rotation():
    r = rng(5)
    d = np.r_[np.radians(170) + r.normal(0, .08, 40), r.uniform(-7, 7, 60)]
    for f in [pure.vote_rotation] + ([native.core.vote_rotation] if native.core else []):
        a, s = f(d.astype(np.float32))
        assert abs((np.degrees(a) - 170 + 180) % 360 - 180) < 3 and .35 < s < .7
        assert f(np.zeros(0, np.float32)) == (0.0, 0.0)


@pytest.mark.parametrize("backend", ["python", pytest.param("native", marks=needs_core)])
@pytest.mark.parametrize("model,pool", [(None, 0), (MODEL_3D, 2)])
@pytest.mark.parametrize("deg", [0, 37, 90, -160])
def test_pair_matcher_finds_the_rotation(backend, model, pool, deg):
    im = scene()
    M = cv2.getRotationMatrix2D((280, 210), deg, .9)
    M[:, 2] += [70, 140]
    w = cv2.warpAffine(im, M, (700, 700), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REFLECT)
    kw = dict(model=model) if model else {}
    m = DashPairMatcher(500, pool=pool, backend=backend, threads=2, **kw)
    p, q, info = m.match(im, w)
    # image y points down, so cv2's counter-clockwise turn is a negative angle here
    assert abs((info["rotation_deg"] + deg + 180) % 360 - 180) < 3
    e = np.linalg.norm(p @ M[:, :2].T + M[:, 2] - q, axis=1)
    assert len(p) > 100 and (e < 3).mean() > .9
    known = m.match(im, w, angle=np.radians(-deg))
    assert len(known[0]) > .9 * len(p) and known[2]["vote_share"] == 1


@pytest.mark.parametrize("model,pool", [(None, 0), (MODEL_3D, 2)])
def test_pair_matcher_with_adalam(model, pool):
    im = scene()
    M = cv2.getRotationMatrix2D((280, 210), 37, .9)
    M[:, 2] += [70, 140]
    w = cv2.warpAffine(im, M, (700, 700), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REFLECT)
    pairs = []
    for backend in ["python"] + ["native"] * (native.core is not None):
        kw = dict(model=model) if model else {}
        p, q, _ = DashPairMatcher(500, pool=pool, backend=backend, threads=2, consistent=True, **kw).match(im, w)
        assert len(p) > 100 and (np.linalg.norm(p @ M[:, :2].T + M[:, 2] - q, axis=1) < 3).mean() > .95
        pairs.append({tuple(x) for x in np.round(p)})
    assert len(pairs[0] & pairs[-1]) > .9 * len(pairs[0] | pairs[-1])


@needs_core
def test_thread_count_does_not_change_the_pair_result():
    a, b = scene(), scene(seed=0)[20:, 15:].copy()
    r = [DashPairMatcher(400, threads=t).match(a, b) for t in (1, 2, 4)]
    for x in r[1:]:
        assert np.array_equal(r[0][0], x[0]) and np.array_equal(r[0][1], x[1])


def test_everything_works_without_the_extension():
    code = ("import numpy as np; from ssbench import matching, metrics; from dashcv import DASH, native; assert native.core is None;"
            "im = (np.random.default_rng(0).random((200, 200)) * 255).astype(np.uint8); d = DASH(50); assert d.backend == 'python' and len(d.detect_and_compute(im)[0]) == 50;"
            "a = np.eye(4, 8, dtype=np.float32); assert len(matching.match_ratio_mnn(a, a)) == 4; metrics.bootstrap_auc([1., 2.], n_boot=5)")
    env = dict(os.environ, DASHCV_NATIVE="0", PYTHONPATH=os.pathsep.join(sys.path))
    subprocess.run([sys.executable, "-c", code], check=True, env=env, timeout=120)


def _child(q, im):
    q.put(len(DASH(200, threads=2).detect_and_compute(im)[0]))


@needs_core
def test_thread_pool_survives_fork():
    import multiprocessing as mp

    im = scene()  # made here: OpenCV itself must not be called in a forked process on macOS
    DASH(200, threads=2).detect_and_compute(im)  # starts the pool in the parent
    ctx = mp.get_context("fork")
    q = ctx.Queue()
    p = ctx.Process(target=_child, args=(q, im))
    p.start()
    try:
        assert q.get(timeout=30) == 200
    finally:
        p.terminate()


@pytest.mark.parametrize("backend", ["python", pytest.param("native", marks=needs_core)])
@pytest.mark.parametrize("kw", [dict(), dict(model=MODEL_3D, pool=2), dict(consistent=True)])
def test_blank_photo_gives_no_matches(backend, kw):
    m = DashPairMatcher(100, backend=backend, **kw)
    p, q, info = m.match(np.full((120, 140), 90, np.uint8), scene())
    assert p.shape == q.shape == (0, 2) and info["n_keypoints"][0] == 0
