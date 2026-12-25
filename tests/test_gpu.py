"""The GPU version of DASH against the C++ one, on every device this machine has.

"cpu" runs the PyTorch operations on PyTorch's CPU device, and "metal kernels" the hand-written Metal programs compiled as C++ (metal_shim.py). Both check
the algorithm, not the hardware. On a machine with a GPU, "mps" or "cuda" is the real thing, and "plain" the PyTorch operations on the same GPU.
"""
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from metal_shim import Library
from test_match_i8 import related
from test_native import scene
from test_views import axis_squeeze, correct, planar_matches, texture, tilted

from ssbench import adalam, native
from ssbench.dash import DASH, MODEL_3D, DashPairMatcher, gpu
from ssbench.dash import kernels as K
from ssbench.dash import views as V

DEVICES = ["cpu", "metal kernels"] + ["cuda", "cuda, plain"] * torch.cuda.is_available() + ["mps", "mps, plain"] * torch.backends.mps.is_available()
pytestmark = [pytest.mark.skipif(native.core is None, reason="C++ extension not built"), pytest.mark.parametrize("dev", DEVICES, indirect=True)]


@pytest.fixture(scope="session")
def kernels(tmp_path_factory):
    return Library((Path(K.__file__).parent / "dash.metal").read_text(), tmp_path_factory.mktemp("metal"))


@pytest.fixture
def dev(request, monkeypatch):
    if request.param == "metal kernels":
        lib = request.getfixturevalue("kernels")
        monkeypatch.setattr(K, "library", lambda device: lib)
        monkeypatch.setattr(K, "wanted", lambda device: True)
        return "cpu"
    if "plain" in request.param:
        monkeypatch.setenv("SSBENCH_KERNELS", "0")
    return request.param.split(",")[0]


@pytest.fixture(params=["double", "single"])
def precision(request, monkeypatch):
    """Metal has no doubles; "single" runs that path on any device."""
    if request.param == "single":
        monkeypatch.setattr(gpu, "wide", lambda device: torch.float32)


def matcher(dev):
    return gpu.Matcher(torch.device(dev))


def same_features(a, b, near=0.97):
    """Two feature sets describe the same keypoints, in place, size, angle, kind and descriptor."""
    (k0, t0, d0), (k1, t1, d1) = a, b
    assert abs(len(k0) - len(k1)) <= 0.02 * len(k0) and len(k0) > 100
    turn = np.abs((k0[:, None, 3] - k1[None, :, 3] + np.pi) % (2 * np.pi) - np.pi)
    d = np.linalg.norm(k0[:, None, :3] - k1[None, :, :3], axis=2) + 20 * turn
    j, ok = d.argmin(1), d.min(1) < 0.1
    assert ok.mean() > near and (t0[ok] == t1[j[ok]]).all()
    p, q = d0[ok].astype(float), d1[j[ok]].astype(float)
    cos = (p * q).sum(1) / np.linalg.norm(p, axis=1) / np.linalg.norm(q, axis=1)
    assert np.median(cos) > 0.9999 and (cos > 0.98).mean() > near


# ---- features
@pytest.mark.parametrize("kw", [dict(), dict(upright=True), dict(saddles=True), dict(detector=1), dict(max_keypoints=300, balance=0.5), dict(ori_peak=2.0), dict(extra=0)])
def test_features_agree_with_cpp(dev, kw, precision):
    kw = dict(dict(max_keypoints=0, threshold=0.01), **kw)
    im = scene()
    same_features(DASH(**kw).detect_and_compute(im), DASH(**kw, backend="gpu", device=dev).detect_and_compute(im))


def test_keypoint_order_is_that_of_cpp(dev):
    im = scene()
    a, b = (DASH(0, upright=True, threshold=0.02, **k).detect(im) for k in ({}, dict(backend="gpu", device=dev)))
    d = np.linalg.norm(a[0][:, None, :3] - b[0][None, :, :3], axis=2)
    j = d.argmin(1)[d.min(1) < 0.05]  # a keypoint right at the threshold may be missing on one side
    assert abs(len(a[0]) - len(b[0])) <= 2 and len(j) >= len(a[0]) - 2 > 100 and (np.diff(j) >= 0).mean() > 0.99  # two starts that met in one keypoint may swap


def test_scored_features_agree_with_cpp(dev):
    im = scene()
    kw = dict(model=MODEL_3D, pool=2, threshold=0.002, upright=True)
    a, b = (DASH(200, **kw, **k).detect_and_compute(im) for k in ({}, dict(backend="gpu", device=dev)))
    assert len(a[0]) == len(b[0]) == 200
    same_features(a, b, near=0.95)
    gap = np.abs(a[0][:, 4] - b[0][:, 4])  # single precision can shift a poorly defined keypoint by some 0.03 pixels, and its score with it
    assert (gap < 0.01).mean() >= 0.98 and gap.max() < 0.05


@pytest.mark.parametrize("h, w", [(32, 32), (33, 47), (420, 561), (97, 640)])
def test_odd_photo_sizes(dev, h, w):
    im = texture(480, 700)[:h, :w]
    a, b = (DASH(0, upright=True, **k).detect_and_compute(im) for k in ({}, dict(backend="gpu", device=dev)))
    assert abs(len(a[0]) - len(b[0])) <= max(1, 0.02 * len(a[0]))
    f = DASH(0, upright=True, backend="gpu", device=dev)  # one extractor, two sizes in turn
    f.detect_and_compute(texture())
    assert np.array_equal(f.detect_and_compute(im)[2], b[2])


def test_flat_photo_gives_nothing(dev):
    flat = np.full((100, 100), 77, np.uint8)
    k, t, d = DASH(backend="gpu", device=dev).detect_and_compute(flat)
    assert k.shape == (0, 5) and d.shape == (0, 128) and d.dtype == np.int8
    for kw in ({}, dict(consistent=True), dict(views=True), dict(pool=2, model=MODEL_3D)):
        for angle in (0.0, None):
            p, q, info = DashPairMatcher(500, backend="gpu", device=dev, **kw).match(flat, scene(), angle=angle)
            assert p.shape == q.shape == (0, 2) and len(info["ratios"]) == 0


def test_same_input_gives_the_same_output(dev):
    im = scene()
    a, b = (DASH(400, backend="gpu", device=dev).detect_and_compute(im) for _ in range(2))
    for x, y in zip(a, b):
        assert np.array_equal(x, y)


def test_photo_views_and_read_only_arrays(dev):
    im = scene()[10:300, 20:400]
    fixed = im.copy()
    fixed.setflags(write=False)
    f = DASH(200, backend="gpu", device=dev)
    assert np.array_equal(f.detect_and_compute(im)[2], f.detect_and_compute(fixed)[2])


# ---- the 8-bit matcher
def equal(x, y):
    assert np.array_equal(x[0], y[0]) and np.array_equal(x[2], y[2])
    np.testing.assert_allclose(x[1], y[1], rtol=3e-7)


@pytest.mark.parametrize("norm2", [0.0, 512.0**2])
@pytest.mark.parametrize("cells", [1 << 25, 4000])
@pytest.mark.parametrize("na, nb, dim", [(1, 2, 128), (13, 16, 128), (203, 157, 128), (64, 33, 37), (700, 1201, 256)])
def test_matches_equal_the_8_bit_cpp_matcher(dev, na, nb, dim, cells, norm2, monkeypatch):
    monkeypatch.setattr(gpu, "MAX_CELLS", cells)  # small: the work is split into many parts
    a, b = related(na, nb, dim, seed=na)
    equal(matcher(dev).nearest(a, b, norm2=norm2), native.core.nearest_by_kind(a, b, None, None, norm2, 1))


def test_matches_equal_with_kinds_ties_and_extreme_values(dev, monkeypatch):
    r = np.random.default_rng(1)
    a, b = related(500, 430, 128)
    ka, kb = r.integers(0, 3, 500).astype(np.int32), r.integers(0, 2, 430).astype(np.int32)
    cases = [(a, b, ka, kb), (np.r_[a, a], np.r_[b, b, b], None, None)]
    cases += [(r.choice(v, (40, 128)).astype(np.int8), r.choice(v, (50, 128)).astype(np.int8), None, None) for v in ([-128, 127], [-128], [127], [-128, 0, 127])]
    for cells in (1 << 25, 9000):
        monkeypatch.setattr(gpu, "MAX_CELLS", cells)
        for x, y, p, q in cases:
            for norm2 in (0.0, 512.0**2):
                equal(matcher(dev).nearest(x, y, p, q, norm2), native.core.nearest_by_kind(x, y, p, q, norm2, 1))


# ---- AdaLAM
@pytest.mark.parametrize("cells", [1 << 25, 200000])
@pytest.mark.parametrize("extra", [False, True])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_adalam_agrees_with_cpp(dev, precision, seed, extra, cells, monkeypatch):
    monkeypatch.setattr(gpu, "MAX_CELLS", cells)
    r = np.random.default_rng(seed)
    s = planar_matches(V.turn(0.2) @ axis_squeeze(0.5, 1.6), n=900, seed=seed, wrong=0.5)
    s["k1"][5:9] = s["k1"][4]  # several matches onto one point count once
    s["k0"][20:23] = s["k0"][19]
    s["nn"][30:40] = -1
    s["mutual"] = r.random(900) < 0.8
    if extra:
        s["scales"] = (r.uniform(1, 2, 900).astype(np.float32), r.uniform(1, 2, 900).astype(np.float32))
        s["oris"] = (r.uniform(0, 0.4, 900).astype(np.float32), r.uniform(0, 0.4, 900).astype(np.float32))
    (c, m), (d, n) = adalam.consensus(**s), matcher(dev).consensus(**s)
    assert ((c > 0) == (d > 0)).mean() > 0.99 and (c > 0).sum() > 100
    assert abs(len(m) - len(n)) <= 0.05 * len(m) + 1
    gap = np.linalg.norm(m[:, None, :4] - n[None, :, :4], axis=2)
    j, ok = gap.argmin(1), gap.min(1) == 0
    assert ok.mean() > 0.9
    assert np.median(np.abs(m[ok, 4:8] - n[j[ok], 4:8])) < 1e-3


def test_too_many_keypoints_are_reported(dev, monkeypatch):
    monkeypatch.setattr(K, "CAPACITY", 50)
    f = DASH(0, backend="gpu", device=dev)
    if isinstance(f.e, K.Extractor):
        with pytest.raises(RuntimeError, match="Raise the threshold"):
            f.detect(scene())


def test_radial_cells_use_plain_pytorch(dev):
    from ssbench.dash.layout import LAYOUTS

    pool, cart = LAYOUTS["both"]
    model = dict(support=[8.0, 18.0], pool=pool, cart=cart, mag_power=0.5)
    im = scene()
    k, t = DASH(200).detect(im)
    d = []
    for kw in ({}, dict(backend="gpu", device=dev)):
        f = DASH(200, model=model, **kw)
        f.e.set_image(im)
        d.append(f.describe(k, t))
    assert d[0].shape == d[1].shape and np.abs(d[0] - d[1]).max() < 0.02


def test_repeated_positions_count_once(dev):
    """Forty copies of a few matches are no more evidence than the few."""
    r = np.random.default_rng(0)
    s = planar_matches(np.eye(2), n=120, wrong=1.0)
    p = r.uniform(280, 320, (4, 2)).astype(np.float32)
    s["k0"][:40], s["k1"][:40] = np.tile(p, (10, 1)), np.tile(p + 5, (10, 1))
    s["ratio"][:40] = np.linspace(0.3, 0.6, 40)
    (c, m), (d, n) = adalam.consensus(**s), matcher(dev).consensus(**s)
    assert not c[:40].any() and not d[:40].any() and len(m) == len(n)


@pytest.mark.parametrize("use", ["", "scales", "oris", "scales oris"])
@pytest.mark.parametrize("wrong", [0.3, 0.8, 0.93])
def test_adalam_equals_cpp_in_detail(dev, use, wrong):
    """The same matches kept with the same confidence, and the same local maps: also with few good matches, and with scales and angles that rule many out."""
    r = np.random.default_rng(5)
    s = planar_matches(V.turn(0.2) @ axis_squeeze(0.5, 1.6), n=2500, seed=5, wrong=wrong)
    s["k1"] += r.normal(0, 1.5, s["k1"].shape).astype(np.float32)
    s["mutual"] = r.random(2500) < 0.8
    if "scales" in use:
        s["scales"] = tuple(np.exp(r.normal(0, 0.3, 2500)).astype(np.float32) for _ in range(2))
    if "oris" in use:
        s["oris"] = tuple(r.normal(0, 0.4, 2500).astype(np.float32) for _ in range(2))
    (c, m), (d, n) = adalam.consensus(**s), matcher(dev).consensus(**s)
    if (wrong, use) != (0.93, "scales oris"):
        assert (c > 0).sum() > 40
    both = (c > 0) & (d > 0)
    assert ((c > 0) != (d > 0)).sum() <= 0.01 * (c > 0).sum() + 1
    if both.any():
        assert (np.abs(c[both] / d[both] - 1) < 1e-3).mean() > 0.97
        assert abs(len(m) - len(n)) <= 1
    if len(m) == len(n) and len(m):
        np.testing.assert_array_equal(m[:, :4], n[:, :4])
        assert np.median(np.abs(m[:, 4:8] - n[:, 4:8])) < 1e-4


def test_adalam_without_anything_to_agree_on(dev):
    s = planar_matches(np.eye(2), n=100, wrong=1.0)
    c, m = matcher(dev).consensus(**s)
    assert (c > 0).sum() <= 10 and m.shape[1] == 9
    s["mutual"][:] = False
    c, m = matcher(dev).consensus(**s)
    assert not c.any() and m.shape == (0, 9)
    c, m = matcher(dev).consensus(s["k0"][:0], s["k1"], s["nn"][:0], s["ratio"][:0], s["mutual"][:0], (9, 9), (9, 9))
    assert len(c) == 0 and m.shape == (0, 9)


# ---- whole pairs
@pytest.mark.parametrize("kw", [dict(), dict(consistent=True), dict(pool=2, model=MODEL_3D, consistent=True)])
@pytest.mark.parametrize("angle", [0, 35, 180])
def test_pairs_agree_with_cpp(dev, kw, angle):
    im = scene()
    M = cv2.getRotationMatrix2D((280, 210), -angle, 0.9)  # clockwise in the picture is a positive angle in image coordinates
    M[:, 2] += [70, 90]
    w = cv2.warpAffine(im, M, (700, 600), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REFLECT)
    a, b = (DashPairMatcher(800, **kw, **k).match(im, w) for k in ({}, dict(backend="gpu", device=dev)))
    for p, q, info in (a, b):
        assert correct(p, q, M).mean() > 0.9
        assert abs((info["rotation_deg"] - angle + 180) % 360 - 180) < 2
    assert len(a[0]) > 100 and abs(len(a[0]) - len(b[0])) <= 0.03 * len(a[0])


def test_viewpoint_correction_agrees_with_cpp(dev):
    im = texture()
    w, M = tilted(im, 0.4, 2.2)
    a, b = (DashPairMatcher(1500, views=True, **k).match(im, w, angle=0.0) for k in ({}, dict(backend="gpu", device=dev)))
    plain = DashPairMatcher(1500, consistent=True, backend="gpu", device=dev).match(im, w, angle=0.0)
    assert b[2]["view_passes"] > 0 and abs(len(a[0]) - len(b[0])) <= 0.1 * len(a[0])
    assert correct(b[0], b[1], M).sum() > 1.2 * correct(*plain[:2], M).sum() and correct(b[0], b[1], M).mean() > 0.9


def test_compressed_photo_equals_opencv(dev):
    im = texture()
    f = DASH(backend="gpu", device=dev)
    for S in (axis_squeeze(0.3, 2.0) * 0.999, V.turn(0.5) @ axis_squeeze(1.1, 1.4)):
        (x, M), (y, N) = V.compress(im, S), V.compress(im, S, f.e)
        y = y.cpu().numpy()
        assert x.shape == y.shape and np.array_equal(M, N)
        assert np.abs(x.astype(float) - y).mean() < 0.5 and np.abs(x.astype(float) - y).max() <= 6


# ---- interface
def test_backend_names_and_devices(dev):
    with pytest.raises(ValueError, match="backend must be"):
        DASH(backend="abacus")
    with pytest.raises(ValueError, match="needs backend"):
        DASH(backend="native", device=dev)
    assert DASH().backend == "native"  # a GPU is used only when asked for
    with pytest.raises(ValueError, match="uint8"):
        DASH(backend="gpu", device=dev).detect(np.zeros((10, 10), np.uint8))
    with pytest.raises(NotImplementedError):
        DASH(backend="gpu", device=dev, upsample=True).detect(scene())


def test_no_silent_fall_back_to_the_cpu(dev, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="no CUDA or Metal"):
        DashPairMatcher(backend="gpu")


def test_timing_has_every_stage(dev):
    m = DashPairMatcher(300, consistent=True, backend="gpu", device=dev)
    m.a.e.profile = True
    m.match(scene(), scene())
    assert set(m.a.timing()) == {"pyramid", "detect", "rotation", "describe", "match", "adalam", "download"}
    assert all(v > 0 for v in m.a.timing().values())


def test_kernels_run_on_a_gpu(dev, request):
    """The kernels must not fall back to plain PyTorch unnoticed."""
    if dev != "cpu" and "plain" not in request.node.callspec.id:
        assert K.wanted(torch.device(dev)) and isinstance(DASH(backend="gpu", device=dev).e, K.Extractor)


def test_kernels_compile_for_nvidia(dev):
    """NVRTC compiles without a GPU, so this runs wherever it is installed (pip install nvidia-cuda-nvrtc)."""
    from ssbench.dash import cuda

    try:
        cuda._nvrtc()
    except OSError:
        pytest.skip("no NVRTC")
    code, found = cuda.translate((Path(K.__file__).parent / "dash.metal").read_text())
    assert len(found) == 19 and len(cuda.compile_cuda(code, "sm_75")) > 1000
    with pytest.raises(RuntimeError, match="error"):
        cuda.compile_cuda(code + " nonsense", "sm_75")


def test_without_a_compiler_plain_pytorch_takes_over(monkeypatch, dev):
    def broken(device):
        raise RuntimeError("no compiler")

    K._works.cache_clear()
    monkeypatch.setattr(K, "library", broken)
    with pytest.warns(UserWarning, match="slower PyTorch"):
        assert not K._works(torch.device("cpu"))
    K._works.cache_clear()
