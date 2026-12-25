"""AdaLAM filter: behaviour on synthetic scenes, C++ against NumPy, and both against kornia's implementation."""
import numpy as np
import pytest
import torch

from ssbench import adalam
from ssbench.features import Features
from ssbench.native import core

SIZE = (1000, 800)
needs_native = pytest.mark.skipif(core is None, reason="native extension not built")


def scene(seed=0, n_in=300, n_out=300, noise=.5, turn=0.0):
    """n_in matches that follow one affine map, then n_out matches between random places."""
    r = np.random.default_rng(seed)
    c, s = np.cos(turn), np.sin(turn)
    A = np.array([[c, -s], [s, c]]) @ np.array([[1.1, .1], [-.05, .95]])
    k0 = (r.random((n_in + n_out, 2)) * SIZE).astype(np.float32)
    k1 = ((k0 - 400) @ A.T + 400 + r.normal(0, noise, k0.shape)).astype(np.float32)
    k1[n_in:] = r.random((n_out, 2)) * SIZE
    ratio = np.where(np.arange(len(k0)) < n_in, r.uniform(.4, .95, len(k0)), r.uniform(.7, 1, len(k0))).astype(np.float32)
    s0 = r.uniform(2, 8, len(k0)).astype(np.float32)
    o0 = r.uniform(-np.pi, np.pi, len(k0)).astype(np.float32)
    return dict(k0=k0, k1=k1, nn=np.arange(len(k0), dtype=np.int32), ratio=ratio, mutual=r.random(len(k0)) < .8, size0=SIZE, size1=SIZE,
                scales=(s0, (s0 * r.uniform(.95, 1.05, len(k0))).astype(np.float32)), oris=(o0, (o0 + turn).astype(np.float32)))


IMPL = [pytest.param(adalam.confidence, id="cpp", marks=needs_native), pytest.param(adalam.confidence_py, id="python")]


@pytest.mark.parametrize("fn", IMPL)
def test_keeps_consistent_matches_and_drops_random_ones(fn):
    keep = fn(**scene()) > 0
    assert keep[:300].mean() > .9 and keep[300:].mean() < .05


@pytest.mark.parametrize("fn", IMPL)
def test_keeps_matches_that_fail_the_ratio_test(fn):
    s = scene()
    weak = (s["ratio"] > .9) & (np.arange(600) < 300)
    assert weak.sum() > 10 and (fn(**s) > 0)[weak].mean() > .8


@pytest.mark.parametrize("fn", IMPL)
def test_random_matches_find_no_consensus(fn):
    assert (fn(**scene(n_in=0, n_out=600)) > 0).mean() < .02


@pytest.mark.parametrize("fn", IMPL)
def test_many_points_on_one_target_are_not_evidence(fn):
    """Repeated texture sends many points to one place, which a collapsed map would otherwise fit exactly."""
    s = scene(n_in=0, n_out=200)
    s["k1"][:] = 400
    assert not fn(**s).any()


@pytest.mark.parametrize("fn", IMPL)
def test_angles_wrap_around(fn):
    s = scene(turn=np.pi - .01)
    s["oris"] = (s["oris"][0], np.angle(np.exp(1j * s["oris"][1])).astype(np.float32))
    assert (fn(**s) > 0)[:300].mean() > .9


@pytest.mark.parametrize("fn", IMPL)
def test_wrong_scales_are_rejected(fn):
    s = scene(n_out=0)
    s["scales"][1][:100] *= np.exp(np.random.default_rng(1).choice([-1, 1], 100) * np.linspace(.6, 3, 100)).astype(np.float32)  # a minority, each with its own error
    keep = fn(**s) > 0
    assert keep[100:].mean() > .8 and keep[:100].mean() < .2


@pytest.mark.parametrize("fn", IMPL)
@pytest.mark.parametrize("n", [0, 1, 5])
def test_too_few_points(fn, n):
    s = scene()
    cut = {k: s[k][:n] for k in ("k0", "k1", "nn", "ratio", "mutual")}
    assert not fn(**cut, size0=SIZE, size1=SIZE).any()


@needs_native
@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("extras", [(), ("scales",), ("scales", "oris")])
def test_cpp_equals_python(seed, extras):
    s = scene(seed, noise=1.5)
    for k in {"scales", "oris"} - set(extras):
        del s[k]
    a, b = adalam.confidence(**s), adalam.confidence_py(**s)
    assert ((a > 0) == (b > 0)).mean() > .995
    both = (a > 0) & (b > 0)
    assert np.median(np.abs(a[both] / b[both] - 1)) < 1e-3


@needs_native
def test_thread_count_does_not_change_the_result():
    s = scene(3)
    assert np.array_equal(adalam.confidence(**s, n_threads=1), adalam.confidence(**s, n_threads=4))


@pytest.mark.parametrize("fn", IMPL)
def test_agrees_with_kornia(fn):
    K = pytest.importorskip("kornia.feature.adalam")
    s, T = scene(1), torch.from_numpy
    cfg = {**K.get_adalam_default_config(), "orientation_difference_threshold": None}
    m = K.AdalamFilter(cfg).filter_matches(T(s["k0"]), T(s["k1"]), T(s["nn"]).long(), T(s["ratio"]) ** 2, mnn=T(s["mutual"]), im1shape=SIZE, im2shape=SIZE,
                                          s1=T(s["scales"][0]), s2=T(s["scales"][1]))
    del s["oris"]
    ours, ref = set(np.nonzero(fn(**s))[0]), set(m[:, 0].tolist())
    assert len(ours & ref) / len(ours | ref) > .9  # kornia versions differ slightly in how they judge a consensus


@needs_native
@pytest.mark.parametrize("kinds", [False, True])
def test_nearest_equals_python(kinds):
    r = np.random.default_rng(0)
    a, b = r.integers(-90, 90, (300, 128)).astype(np.float32), r.integers(-90, 90, (280, 128)).astype(np.float32)
    k = (r.integers(0, 2, 300).astype(np.int32), r.integers(0, 2, 280).astype(np.int32)) if kinds else (None, None)
    x, y = adalam.nearest(a, b, *k), adalam.nearest_py(a, b, *k)
    assert np.array_equal(x[0], y[0]) and np.array_equal(x[2], y[2])
    np.testing.assert_allclose(x[1], y[1], rtol=1e-5)


@needs_native
def test_bad_input_raises():
    s = scene()
    s["nn"] = s["nn"] + 1000
    with pytest.raises(IndexError):
        adalam.confidence(**s)
    s = scene()
    with pytest.raises(ValueError):
        adalam.confidence(**{**s, "ratio": s["ratio"][:5]})


def features(k, d):
    return Features(k, d, np.ones(len(k), np.float32), SIZE)


def test_match_adalam_end_to_end_and_fallback():
    r, s = np.random.default_rng(0), scene(n_out=0)
    d = r.normal(size=(300, 64)).astype(np.float32)
    f, g = features(s["k0"], d), features(s["k1"], d + .1)
    m = adalam.match_adalam(f, g)
    assert len(m) > 270 and (m[:, 0] == m[:, 1]).all()
    few = adalam.match_adalam(features(s["k0"][:7], d[:7]), features(s["k1"][:7], d[:7] + .1))  # too few for any consensus: ratio test
    assert len(few) == 7
    assert adalam.match_adalam(features(s["k0"][:0], d[:0]), g).shape == (0, 2)
