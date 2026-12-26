"""fast=True: short-list matching (native/match_fast.cpp) and the 16-bit projection (native/dash.cpp), against their NumPy versions and the exact ones."""
import cv2
import numpy as np
import pytest

import dashcv
from dashcv import DASH, DEFAULT_MODEL, MODEL_3D, DashPairMatcher, adalam, kinds, native, pure
from test_match_i8 import related, same
from test_native import scene

core = native.core
needs_core = pytest.mark.skipif(core is None, reason="C++ extension not built")
KERNELS = core.fast_kernels() if core else []
NORM2 = 512.0**2
MODELS = [dict(), dict(model=MODEL_3D)]


@pytest.fixture(autouse=True)
def restore():
    yield
    if core:
        core.use_fast_kernel(KERNELS[0])


def search(a, b, ka=None, kb=None, norm2=0.0, threads=1, fast=True):
    return *core.nearest_by_kind(a, b, ka, kb, norm2, threads, fast), *core.match_ratio(a, b, 0.9, True, ka, kb, norm2, threads, fast)


def equals_numpy(a, b, ka=None, kb=None, norm2=0.0, threads=1):
    x = search(a, b, ka, kb, norm2, threads)
    y = *adalam.nearest_py(a, b, ka, kb, norm2, fast=True), *kinds.match_kinds_py(a, b, 0.9, ka, kb, norm2, fast=True)
    for p, q in zip(x, y):
        assert len(p) == len(q)
        (np.testing.assert_allclose if p.dtype.kind == "f" else np.testing.assert_array_equal)(p, q, *([1e-5] if p.dtype.kind == "f" else []))
    return x


# ---- the short list


@needs_core
@pytest.mark.parametrize("kernel", KERNELS)
@pytest.mark.parametrize("norm2", [0.0, NORM2])
@pytest.mark.parametrize("threads", [1, 3])
@pytest.mark.parametrize("na, nb, dim", [(1, 2, 128), (5, 15, 128), (13, 17, 128), (203, 157, 128), (64, 128, 64), (64, 129, 37), (25, 300, 3), (90, 960, 128), (90, 961, 128),
                                         (150, 5000, 128), (60, 1500, 248), (40, 50, 249)])
def test_equals_numpy(kernel, na, nb, dim, threads, norm2):
    """Sizes around whole panels of 128 columns, words of 64, the length of the list, and the size from which a sample is taken first."""
    core.use_fast_kernel(kernel)
    equals_numpy(*related(na, nb, dim, seed=na), norm2=norm2, threads=threads)


@needs_core
@pytest.mark.parametrize("kernel", KERNELS)
def test_equals_numpy_with_kinds(kernel):
    core.use_fast_kernel(kernel)
    a, b = related(500, 430, 128)
    r = np.random.default_rng(1)
    ka, kb = r.integers(0, 3, 500).astype(np.int32), r.integers(0, 2, 430).astype(np.int32)  # kind 2 has no partner
    nn, _, _, i, j, _ = equals_numpy(a, b, ka, kb, NORM2, 2)
    assert (nn[ka == 2] == -1).all() and (ka[i] == kb[j]).all() and len(i) > 100


@needs_core
@pytest.mark.parametrize("kernel", KERNELS)
@pytest.mark.parametrize("values", [[-128, 127], [-128], [127], [-1, 0], [0]])
def test_extreme_values(kernel, values):
    core.use_fast_kernel(kernel)
    r = np.random.default_rng(0)
    equals_numpy(r.choice(values, (40, 128)).astype(np.int8), r.choice(values, (1300, 128)).astype(np.int8))


@needs_core
@pytest.mark.parametrize("kernel", KERNELS)
def test_ties(kernel):
    """Every copy that ties for the last place is on the list, and equal distances go to the lower index."""
    core.use_fast_kernel(kernel)
    a, b = related(60, 40, 128)
    nn, ratio, *_ = equals_numpy(np.r_[a, a], np.r_[(b,) * 50], threads=2)
    assert (nn < 40).all()
    np.testing.assert_allclose(ratio, 1, atol=1e-6)


@needs_core
@pytest.mark.parametrize("nb", [2, 7, 16])
def test_a_list_of_everything_is_the_exact_search(nb):
    assert nb <= kinds.LIST
    a, b = related(200, nb, 128)
    same(search(a, b), search(a, b, fast=False))


@needs_core
def test_more_than_248_numbers_are_compared_exactly():
    a, b = related(80, 90, 256)
    same(search(a, b), search(a, b, fast=False))


@needs_core
def test_neither_threads_nor_kernels_change_the_result():
    a, b = related(1000, 2600, 128, noise=40)
    out = []
    for k in KERNELS:
        core.use_fast_kernel(k)
        out += [search(a, b, norm2=NORM2, threads=t) for t in (1, 2, 5)]
    for x in out[1:]:
        same(out[0], x)


@needs_core
@pytest.mark.parametrize("noise, least", [(20, 0.999), (35, 0.98)])
def test_finds_nearly_all_near_neighbours(noise, least):
    a, b = related(1500, 3000, 128, noise=noise)
    (nn, r, mutual), (n2, r2, m2) = (core.nearest_by_kind(a, b, None, None, 0.0, 2, f) for f in (False, True))
    clear = mutual & (r < 0.8)
    assert clear.sum() > 500 and (n2 == nn)[clear].mean() >= least and m2[clear & (n2 == nn)].all()
    assert (r2 <= r + 1e-6)[n2 == nn].all()  # the second nearest may be missed, which can only lower the ratio


@pytest.mark.parametrize("use_core", [False, pytest.param(True, marks=needs_core)])
def test_only_8_bit_descriptors(use_core, monkeypatch):
    if not use_core:
        for m in (adalam, kinds):
            monkeypatch.setattr(m, "core", None)
    a, b = related(50, 60, 128)
    for f in (lambda x, y: dashcv.match(x, y, fast=True), lambda x, y: adalam.nearest(x, y, fast=True)):
        assert len(f(a, b)[0])
        with pytest.raises(ValueError, match="8-bit"):
            f(a.astype(np.float32), b.astype(np.float32))


@needs_core
def test_the_c_plus_plus_core_refuses_floats_and_unknown_kernels():
    x = np.ones((3, 8), np.float32)
    for f in (lambda: core.nearest_by_kind(x, x, None, None, 0.0, 1, True), lambda: core.match_ratio(x, x, 0.9, fast=True), lambda: core.use_fast_kernel("abacus")):
        with pytest.raises(ValueError):
            f()


@pytest.mark.parametrize("na, nb", [(0, 5), (5, 0), (5, 1), (0, 0)])
def test_too_few_descriptors(na, nb):
    a, b = np.ones((na, 128), np.int8), np.ones((nb, 128), np.int8)
    nn, r, mutual = adalam.nearest(a, b, fast=True)
    assert len(nn) == len(r) == len(mutual) == na and (nn == -1).all() and not mutual.any()
    assert len(dashcv.match(a, b, fast=True)[0]) == 0


# ---- the projection


def model_of(proj, mean=None, base=DEFAULT_MODEL):
    m = {k: v for k, v in np.load(base).items() if k in ("support", "pool", "cart", "mag_power")}
    return {**m, "proj": np.asarray(proj, np.float32), "mean": np.zeros(proj.shape[1], np.float32) if mean is None else mean}


def described(model, n=400, **kw):
    """Descriptors of the same keypoints: projected as always, with fast=True, and by NumPy from the raw values of the C++ code."""
    im = scene()
    m = dict(np.load(model)) if isinstance(model, str) else model
    k, t = DASH(n, model=m, upright=True, threads=2).detect(im)
    out = []
    for f in (False, True):
        d = DASH(n, model=m, upright=True, threads=2, fast=f, **kw)
        d.e.set_image(im)
        out.append(pure.Extractor._i8(d.describe(k, t)).astype(int))
    d = DASH(n, model={q: v for q, v in m.items() if q not in ("mean", "proj")}, upright=True, threads=2)
    d.e.set_image(im)
    e = DASH(n, model=m, backend="python", fast=True).e
    return *out, e._i8(e._project(d.describe(k, t))).astype(int)


@needs_core
@pytest.mark.parametrize("model", [DEFAULT_MODEL, MODEL_3D])
def test_projection_in_16_bits(model):
    now, fast, numpy = described(model)
    assert len(now) > 200 and abs(fast - now).max() <= 1 and (fast != now).mean() < 0.08
    assert abs(fast - numpy).max() <= 1 and (fast != numpy).mean() < 0.001


@needs_core
def test_projection_with_other_sizes_and_weights():
    r = np.random.default_rng(0)
    p = np.load(DEFAULT_MODEL)
    for proj, mean in ((p["proj"][:50], p["mean"]), (r.normal(size=(17, 384)), None), (r.choice([-1.0, 1.0], (32, 384)), None), (r.normal(size=(128, 384)) * 1e-6, None)):
        now, fast, numpy = described(model_of(proj, mean))
        assert fast.shape == (len(now), len(proj)) and abs(fast - now).max() <= 1 and abs(fast - numpy).max() <= 1


@needs_core
@pytest.mark.parametrize("supports", [1, 3, 8])
def test_sums_stay_below_2_to_the_31(supports):
    """The largest sum there can be: all weights equal, and as many numbers as possible in the raw descriptor. Eight supports need smaller weights."""
    m = {k: v for k, v in np.load(DEFAULT_MODEL).items() if k in ("pool", "cart", "mag_power")}
    m.update(support=np.linspace(8, 40, supports, dtype=np.float32), proj=np.ones((2, 128 * supports), np.float32) * [[1], [-1]], mean=np.zeros(128 * supports, np.float32))
    now, fast, numpy = described(m)
    assert abs(fast - now).max() <= 1 and abs(fast - numpy).max() <= 1
    e = DASH(5, model=m, backend="python").e.model
    assert np.sqrt((e.whole**2).sum(1)).max() * 8192 * np.sqrt(supports) < 2**31 and abs(e.whole).max() <= 4096


@needs_core
@pytest.mark.parametrize("n", [1, 5, 6, 7, 13])
def test_projection_does_not_depend_on_the_batch(n):
    im = scene()
    d = DASH(300, upright=True, fast=True)
    k, t = d.detect(im)
    assert np.array_equal(d.describe(k, t)[:n], d.describe(k[:n], t[:n])) and np.array_equal(d.describe(k, t)[n:n + 1], d.describe(k[n:n + 1], t[n:n + 1]))
    assert d.describe(k[:0], t[:0]).shape == (0, 128)


@needs_core
@pytest.mark.parametrize("threads", [1, 3])
def test_scored_keypoints_are_the_same(threads):
    (k0, t0, d0), (k1, t1, d1) = (DASH(200, model=MODEL_3D, pool=2, upright=True, threads=threads, fast=f).detect_and_compute(scene()) for f in (False, True))
    assert np.array_equal(k0, k1) and np.array_equal(t0, t1) and abs(d0.astype(int) - d1).max() <= 1 and (d0 != d1).any()


# ---- whole pairs


def turned(im):
    M = cv2.getRotationMatrix2D((280, 210), 37, 0.9)
    M[:, 2] += [70, 140]
    return M, cv2.warpAffine(im, M, (700, 700), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REFLECT)


@pytest.mark.parametrize("backend", ["python", pytest.param("native", marks=needs_core)])
@pytest.mark.parametrize("kw", [dict(), dict(consistent=True), dict(model=MODEL_3D, pool=2, consistent=True), dict(consistent=True, views=True), dict(saddles=True, grow=True)])
def test_pairs(backend, kw):
    im = scene()
    M, w = turned(im)
    found = []
    for fast in (False, True):
        p, q, info = DashPairMatcher(500, backend=backend, threads=2, fast=fast, **kw).match(im, w)
        assert abs(info["rotation_deg"] + 37) < 3
        assert len(p) > 100 and (np.linalg.norm(p @ M[:, :2].T + M[:, 2] - q, axis=1) < 3).mean() > 0.9
        found.append(p)
    near = np.linalg.norm(found[0][:, None] - found[1][None], axis=2).min(1) < 0.5
    assert len(found[1]) > 0.9 * len(found[0]) and near.mean() > 0.85


@needs_core
def test_python_and_native_pairs_agree():
    im = scene()
    M, w = turned(im)
    a, b = ({tuple(x) for x in np.round(DashPairMatcher(500, backend=k, threads=2, consistent=True, fast=True).match(im, w)[0])} for k in ("python", "native"))
    assert len(a & b) > 0.9 * len(a | b)


@needs_core
def test_threads_do_not_change_a_fast_pair():
    a, b = scene(), scene()[20:, 15:].copy()
    r = [DashPairMatcher(400, threads=t, consistent=True, fast=True).match(a, b) for t in (1, 2, 4)]
    for x in r[1:]:
        assert np.array_equal(r[0][0], x[0]) and np.array_equal(r[0][1], x[1])


@pytest.mark.parametrize("backend", ["python", pytest.param("native", marks=needs_core)])
def test_blank_photo(backend):
    p, q, _ = DashPairMatcher(100, backend=backend, consistent=True, fast=True).match(np.full((120, 140), 90, np.uint8), scene())
    assert p.shape == q.shape == (0, 2)


def test_off_unless_asked_for():
    for b in ["python"] + ["native"] * (core is not None):
        assert DASH(5, backend=b).e.params.fast is False and DashPairMatcher(5, backend=b).a.e.params.fast is False
        m = DashPairMatcher(5, backend=b, fast=True)
        assert m.a.e.params.fast is True and m.b.e.params.fast is True


def test_not_for_graphics_processors():
    for f in (DASH, DashPairMatcher):
        with pytest.raises(ValueError, match="CPU"):
            f(100, backend="gpu", fast=True)
