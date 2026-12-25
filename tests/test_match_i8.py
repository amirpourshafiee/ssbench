"""The 8-bit matcher must return exactly what the float matcher returns, with every kernel this processor has."""
import numpy as np
import pytest

from dashcv import adalam, native
from ssbench import matching
from dashcv import DashPairMatcher

core = native.core
pytestmark = pytest.mark.skipif(core is None, reason="C++ extension not built")
KERNELS = core.match_kernels() if core else []


@pytest.fixture(autouse=True)
def restore():
    was = core.match_kernel()
    yield
    core.use_match_kernel(was)


def related(na, nb, dim, seed=0, noise=25):
    """8-bit vectors in which many rows of a have a near copy in b."""
    r = np.random.default_rng(seed)
    b = np.clip(r.normal(0, 45, (nb, dim)), -127, 127)
    a = np.clip(b[r.integers(0, nb, na)] + r.normal(0, noise, (na, dim)), -127, 127)
    return a.round().astype(np.int8), b.round().astype(np.int8)


def same(x, y):
    assert len(x) == len(y)
    for p, q in zip(x, y):
        assert np.array_equal(p, q)


def both(a, b, ka=None, kb=None, norm2=0.0, threads=1):
    f = lambda t: (core.nearest_by_kind(a.astype(t), b.astype(t), ka, kb, norm2, threads), core.match_ratio(a.astype(t), b.astype(t), 0.9, True, ka, kb, norm2, threads))
    for x, y in zip(f(np.int8), f(np.float32)):
        same(x, y)
    return f(np.int8)


@pytest.mark.parametrize("kernel", KERNELS)
@pytest.mark.parametrize("norm2", [0.0, 512.0**2])
@pytest.mark.parametrize("threads", [1, 3])
@pytest.mark.parametrize("na, nb, dim", [(1, 2, 128), (5, 15, 128), (13, 16, 128), (203, 157, 128), (64, 33, 37), (25, 300, 3), (700, 1201, 256)])
def test_equals_the_float_matcher(kernel, na, nb, dim, threads, norm2):
    core.use_match_kernel(kernel)
    both(*related(na, nb, dim, seed=na), norm2=norm2, threads=threads)


@pytest.mark.parametrize("kernel", KERNELS)
def test_equals_the_float_matcher_with_kinds(kernel):
    core.use_match_kernel(kernel)
    a, b = related(500, 430, 128)
    r = np.random.default_rng(1)
    ka, kb = r.integers(0, 3, 500).astype(np.int32), r.integers(0, 2, 430).astype(np.int32)  # kind 2 has no partner
    (nn, _, _), (i, j, _) = both(a, b, ka, kb, 512.0**2, 2)
    assert (nn[ka == 2] == -1).all() and (ka[i] == kb[j]).all() and len(i) > 100


@pytest.mark.parametrize("kernel", KERNELS)
def test_extreme_values_do_not_overflow(kernel):
    core.use_match_kernel(kernel)
    r = np.random.default_rng(0)
    for values in ([-128, 127], [-128], [127], [-128, 0, 127]):
        both(r.choice(values, (40, 128)).astype(np.int8), r.choice(values, (50, 128)).astype(np.int8))


@pytest.mark.parametrize("kernel", KERNELS)
def test_ties_go_to_the_lower_index(kernel):
    core.use_match_kernel(kernel)
    a, b = related(30, 40, 128)
    a, b = np.r_[a, a], np.r_[b, b, b]
    (nn, ratio, _), _ = both(a, b, threads=2)
    assert (nn < 40).all()
    np.testing.assert_allclose(ratio, 1, atol=1e-6)


@pytest.mark.parametrize("kernel", KERNELS)
def test_odd_norm_uses_floats(kernel):
    core.use_match_kernel(kernel)
    both(*related(50, 60, 128), norm2=1000.5)


@pytest.mark.parametrize("kernel", KERNELS)
def test_agrees_with_numpy(kernel):
    core.use_match_kernel(kernel)
    a, b = related(300, 280, 128)
    x, y = adalam.nearest(a, b), adalam.nearest_py(a, b)
    assert np.array_equal(x[0], y[0]) and np.array_equal(x[2], y[2])
    np.testing.assert_allclose(x[1], y[1], rtol=1e-6)
    i, j, _ = matching.match_kinds(a, b, 0.8)
    p, q, _ = matching.match_kinds_py(a, b, 0.8)
    assert np.array_equal(i, p) and np.array_equal(j, q)


@pytest.mark.parametrize("angle", [0.0, None])
@pytest.mark.parametrize("consistent", [False, True])
def test_pair_matcher_does_not_depend_on_the_kernel(angle, consistent):
    from test_native import scene

    im, out = scene(), []
    for k in KERNELS:
        core.use_match_kernel(k)
        out.append(DashPairMatcher(800, threads=2, consistent=consistent).match(im, im[15:, 20:].copy(), angle=angle))
    assert len(out[0][0]) > 100
    for o in out[1:]:
        same(out[0][:2], o[:2])
        assert np.array_equal(out[0][2]["ratios"], o[2]["ratios"])


def test_unknown_kernel_is_refused():
    assert KERNELS[-1] == "float" and core.match_kernel() == KERNELS[0]
    with pytest.raises(ValueError):
        core.use_match_kernel("abacus")
