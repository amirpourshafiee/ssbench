import cv2
import numpy as np
import pytest

pytest.importorskip("ssbench.dash", reason="DASH extension not built (scripts/build_dash.sh)", exc_type=ImportError)
from ssbench.bench_rotated import matcher_table, modes_for
from ssbench.dash import DASH, match
from ssbench.features import get_extractor, sift_keypoints, to_rootsift
from ssbench.matching import LightGlueMatcher, lightglue_family, match_ratio_mnn


@pytest.fixture(scope="module")
def img():
    r = np.random.default_rng(0); im = np.full((420, 560), 110, np.uint8)
    for _ in range(350):
        c = tuple(int(v) for v in r.integers(0, 560, 2)); s = int(r.integers(3, 22)); g = int(r.integers(0, 255))
        if r.random() < .5: cv2.circle(im, c, s, g, -1, cv2.LINE_AA)
        else: cv2.fillPoly(im, [np.int32(c + r.normal(0, s, (4, 2)))], g, cv2.LINE_AA)
    return cv2.GaussianBlur(im, (0, 0), .8)

def test_output_contract(img):
    k, t, d = DASH(500).detect_and_compute(img)
    assert k.shape == (len(d), 5) and d.dtype == np.int8 and d.shape[1] == 128 and len(t) == len(d) and 100 < len(d) <= 500
    assert (k[:, 0] >= 0).all() and (k[:, 0] < 560).all() and (k[:, 1] < 420).all() and np.isfinite(k).all()

@pytest.mark.parametrize("n", [1, 50, 300])
def test_budget_is_a_hard_cap(img, n): assert len(DASH(n).detect_and_compute(img)[0]) == n

def test_deterministic_and_thread_invariant(img):
    a, b = DASH(400).detect_and_compute(img), DASH(400, threads=2).detect_and_compute(img)
    s = lambda k, d: np.c_[k, d][np.lexsort(k.T)]
    assert np.array_equal(s(a[0], a[2]), s(b[0], b[2]))
    c = DASH(400).detect_and_compute(img); assert np.array_equal(a[2], c[2])

def test_finds_a_gaussian_blob_with_right_position_scale_and_sign():
    y, x = np.mgrid[:160, :200]; g = np.exp(-((x - 90.3) ** 2 + (y - 70.6) ** 2) / (2 * 6.0**2))
    for sign, kind in ((1, 1), (-1, 0)):
        k, t = DASH(0, upright=True).detect((128 + sign * 100 * g).astype(np.uint8)); i = k[:, 4].argmax()
        assert np.hypot(k[i, 0] - 90.3, k[i, 1] - 70.6) < .25 and abs(k[i, 2] / 6.0 - 1) < .15 and t[i] == kind

def test_flat_image_gives_nothing():
    k, t, d = DASH().detect_and_compute(np.full((100, 100), 77, np.uint8)); assert len(k) == 0 and d.shape == (0, 128)

def test_bad_input_raises():
    with pytest.raises(ValueError): DASH().detect_and_compute(np.zeros((10, 10), np.uint8))

def test_strided_view_matches_copy(img): assert np.array_equal(DASH(200).detect_and_compute(img[10:300, 20:400])[2], DASH(200).detect_and_compute(img[10:300, 20:400].copy())[2])

def test_no_nan_on_saturated_steps():
    """Regression: -ffast-math sqrt returned NaN for denormal bin values."""
    r = np.random.default_rng(1); im = (cv2.resize(r.random((20, 20)).astype(np.float32), (300, 300), interpolation=cv2.INTER_NEAREST) > .5).astype(np.uint8) * 255
    f = DASH(0, threshold=.002); k, t = f.detect(im); d = f.describe(k, t); assert len(k) > 50 and np.isfinite(d).all() and np.allclose(np.linalg.norm(d, axis=1), 1, atol=1e-3)

def test_int8_stays_close_to_float(img):
    f = DASH(300); k, t, q = f.detect_and_compute(img); f.e.set_image(img); d = f.describe(k, t); q = q.astype(np.float32) / 512
    assert np.abs(q - np.clip(d, -127 / 512, 127 / 512)).max() < 2e-3

@pytest.mark.parametrize("ang", [30, 90, 180])
@pytest.mark.parametrize("scale", [.6, 1.0, 1.5])
def test_matches_survive_rotation_and_scale(img, ang, scale):
    M = cv2.getRotationMatrix2D((280, 210), ang, scale); M[:, 2] += [70, 90]; w = cv2.warpAffine(img, M, (700, 600), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REFLECT)
    f = DASH(800); k1, t1, d1 = f.detect_and_compute(img); k2, t2, d2 = f.detect_and_compute(w); m, _ = match(d1, d2, t1, t2, .85)
    e = np.linalg.norm(k1[m[:, 0], :2] @ M[:, :2].T + M[:, 2] - k2[m[:, 1], :2], axis=1); assert len(m) > 60 and (e < 3).mean() > .85

@pytest.mark.parametrize("part", [False, True])
def test_matcher_equals_brute_force(part):
    r = np.random.default_rng(2); q = lambda n: np.round(512 * (lambda x: x / np.linalg.norm(x, axis=1, keepdims=True))(r.normal(size=(n, 128)))).astype(np.int8)
    a, b = q(203), q(157); b[:80] = a[:80]; ta, tb = r.integers(0, 3, 203), r.integers(0, 3, 157); tb[:80] = ta[:80]
    S = a.astype(int) @ b.T.astype(int)
    if part: S = np.where(ta[:, None] == tb[None], S, -10**9)
    j = S.argmax(1); exp = {(i, j[i]) for i in range(203) if S[:, j[i]].argmax() == i}
    for th in (1, 2):
        m, ratio = match(a, b, ta if part else None, tb if part else None, ratio=9, threads=th); assert {tuple(x) for x in m} == exp
    s2 = np.sort(S, 1)[:, -2]; g = np.sqrt(np.maximum(0, 2 * 512**2 - 2 * S[m[:, 0], m[:, 1]]) / (2 * 512**2 - 2 * s2[m[:, 0]])); ok = s2[m[:, 0]] > -10**8; assert np.allclose(ratio[ok], g[ok], atol=1e-5)

def test_equal_budget_more_correct_matches_than_rootsift(img):
    H = np.array([[.8, .15, 40], [-.1, .75, 60], [2e-4, 3e-4, 1]]); w = cv2.warpPerspective(img, H, (560, 420), borderMode=cv2.BORDER_REFLECT); n = 400
    ok = lambda p, q: (np.linalg.norm(cv2.perspectiveTransform(p[None].astype(np.float64), H)[0] - q, axis=1) < 3).sum()
    f = DASH(n); k1, t1, d1 = f.detect_and_compute(img); k2, t2, d2 = f.detect_and_compute(w); m, _ = match(d1, d2, t1, t2, .9)
    s = cv2.SIFT_create(n, contrastThreshold=.005); a, x = s.detectAndCompute(img, None); b, y = s.detectAndCompute(w, None); z = lambda v: np.round(8192 * np.sqrt(v / v.sum(1, keepdims=True))).astype(np.int16)
    g, _ = match(z(x), z(y), ratio=.9, norm2=8192.0**2); P = lambda k, i: np.float32([k[j].pt for j in i])
    assert ok(k1[m[:, 0], :2], k2[m[:, 1], :2]) > ok(P(a, g[:, 0]), P(b, g[:, 1]))


# ---- ssbench integration


@pytest.mark.parametrize("name", ["dash", "dash_rootsift"])
def test_extractor_contract(img, name):
    f = get_extractor(name, 400).extract(np.repeat(img[..., None], 3, 2))
    assert 100 < len(f) <= 400 and f.descriptors.shape == (len(f), 128) and f.descriptors.dtype == np.float32
    assert f.image_size == (560, 420) and len(f.scales) == len(f.oris) == len(f.scores) == len(f)
    np.testing.assert_allclose(np.linalg.norm(f.descriptors, axis=1), 1, atol=0.02)


def test_extractor_handles_flat_image():
    for name in ("dash", "dash_rootsift"): assert len(get_extractor(name, 100).extract(np.full((80, 90, 3), 50, np.uint8))) == 0


def test_float_matcher_agrees_with_native_matcher(img):
    f = DASH(300); k1, t1, a = f.detect_and_compute(img); k2, t2, b = f.detect_and_compute(cv2.GaussianBlur(img, (0, 0), 1.2))
    m = {tuple(x) for x in match(a, b, ratio=.9)[0]}; g = {tuple(x) for x in match_ratio_mnn(a.astype(np.float32), b.astype(np.float32), .9)}
    assert len(m) > 50 and len(m ^ g) <= .03 * len(m)  # int8 vectors are not exactly unit length, so borderline ratios may differ


def test_sift_keypoint_encoding_reproduces_opencv_descriptors(img):
    """Re-encode OpenCV's own keypoints from (x, y, sigma, angle) and describe them again: the descriptors must barely change."""
    s = cv2.SIFT_create(300); k, d = s.detectAndCompute(img, None)
    r = np.array([(p.pt[0], p.pt[1], p.size / 2, np.deg2rad(p.angle), p.response) for p in k])
    _, e = s.compute(img, sift_keypoints(r)); sim = (to_rootsift(d) * to_rootsift(e)).sum(1)
    assert np.median(sim) > .995 and (sim > .95).mean() > .95


def test_dash_is_treated_as_rotation_invariant_with_its_own_ratio():
    assert modes_for("dash") == ("plain",) and list(matcher_table("dash", {})) == ["ratio0.9"] and list(matcher_table("sift", {})) == ["ratio0.8"]
    assert lightglue_family("dash") is None and lightglue_family("dash_rootsift") == "sift"


@pytest.mark.slow
def test_lightglue_accepts_dash_keypoints(img):
    e = get_extractor("dash_rootsift", 400); g = np.repeat(img[..., None], 3, 2); a, b = e.extract(g), e.extract(np.roll(g, 7, 1)); m = LightGlueMatcher("sift").match(a, b)
    d = b.keypoints[m[:, 1]] - a.keypoints[m[:, 0]]; assert len(m) > 60 and np.median(d, 0) == pytest.approx([7, 0], abs=.3)


def test_native_scorer_matches_the_training_code(img):
    """The C++ scorer must pick the keypoints that the Python training code would pick."""
    from ssbench.dash import MODEL_3D
    from ssbench.dash_train import context, score, scorer_input

    m = dict(np.load(MODEL_3D)); n = 250; o = dict(threshold=.002, upright=True)
    k, t, d = DASH(n, model=MODEL_3D, pool=2, **o).detect_and_compute(img)
    f = DASH(2 * n, model={a: b for a, b in m.items() if a not in ("mean", "proj")}, **o); q, u = f.detect(img); raw = f.describe(q, u)
    s = score(m, scorer_input(raw, context(q, img.shape), u)); i = np.argsort(-s)[:n]
    a, b = {tuple(np.round(x, 3)) for x in k[:, :3].tolist()}, {tuple(np.round(x, 3)) for x in q[i, :3].tolist()}
    assert len(k) == n and len(a & b) >= .98 * n and np.allclose(np.sort(k[:, 4]) + m["s_b2"], np.sort(s[i]), atol=.005)  # the constant bias is dropped in C++
    v = (raw[i[0]] - m["mean"]) @ m["proj"].T; assert np.abs(d[0] / 512 - np.clip(v / np.linalg.norm(v), -127 / 512, 127 / 512)).max() < 5e-3


def test_upright_variants_ignore_orientation(img):
    for name in ("dash_upright", "dash3d"):
        f = get_extractor(name, 300).extract(np.repeat(img[..., None], 3, 2)); assert len(f) == 300 and (f.oris == 0).all()


def test_transfer_recovers_a_known_plane_shift():
    from ssbench.dash_train import transfer

    K = np.array([[100., 0, 50], [0, 100, 40], [0, 0, 1]]); W1 = np.eye(4); W1[0, 3] = .2; d = np.full((80, 100), 2., np.float32); p = np.array([[30., 20], [95, 40]])
    q, ok = transfer(p, d, d, K, np.eye(4), K, W1); np.testing.assert_allclose(q[0], [40, 20], atol=1e-6); assert ok.tolist() == [True, False]
    near = d.copy(); near[20, 40] = 1.0; assert not transfer(p, d, near, K, np.eye(4), K, W1)[1][0]  # occluded
