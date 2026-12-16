import numpy as np
import pytest

from ssbench import detector as zd


def blob(h, w, cx, cy, sigma=2.0, amp=1.0, sx=None, sy=None):
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float64)
    sx, sy = sx or sigma, sy or sigma
    return (amp * np.exp(-((xs - cx) ** 2 / (2 * sx * sx) + (ys - cy) ** 2 / (2 * sy * sy)))).astype(np.float32)


def test_subpixel_finds_an_off_grid_peak():
    sm = blob(40, 40, 20.3, 17.7)
    ys, xs = zd.local_maxima(sm, threshold=0.1)
    ox, oy = zd.subpixel_offsets(sm, ys, xs)
    assert abs(xs[0] + ox[0] - 20.3) < 0.1 and abs(ys[0] + oy[0] - 17.7) < 0.1


def test_edge_rejection_keeps_blobs_and_drops_ridges():
    sm = np.maximum(blob(60, 60, 15, 15), blob(60, 60, 42, 40, sx=12.0, sy=1.5))  # a round blob and an elongated ridge
    ys, xs = zd.local_maxima(sm, threshold=0.1)
    keep = zd.edge_mask(sm, ys, xs, r=10.0)
    pts = {(int(x), int(y)): k for x, y, k in zip(xs, ys, keep)}
    assert pts[(15, 15)] and not pts[(42, 40)]


def test_anms_spreads_points_instead_of_taking_one_cluster():
    rng = np.random.default_rng(0)
    cluster = rng.normal([20, 20], 2, (50, 2))
    spread = np.array([[80, 80], [20, 90], [90, 15]], float)
    pts = np.concatenate([cluster, spread])
    scores = np.concatenate([np.linspace(1.0, 0.9, 50), [0.5, 0.5, 0.5]])
    top = set(np.argsort(-scores)[:4])
    chosen = set(zd.anms(pts, scores, 4))
    assert top <= set(range(50))  # plain top-k takes four from the cluster
    assert {50, 51, 52} <= chosen  # ANMS keeps the strongest cluster point and the three isolated ones


def test_c4_pooling_makes_the_score_map_exactly_equivariant_to_90_degree_rotations():
    rng = np.random.default_rng(1)
    w = rng.normal(size=(3, 3)).astype(np.float32)

    def score_fn(img):  # an orientation-sensitive filter
        import cv2
        return cv2.filter2D(img[:, :, 0].astype(np.float32), -1, w)

    img = (rng.random((24, 32, 3)) * 255).astype(np.uint8)
    d = zd.ZigguratDetector(score_fn, None, c4=True)
    a = d.score_map(img)
    b = d.score_map(np.ascontiguousarray(np.rot90(img, 1)))
    assert np.allclose(np.rot90(a, 1), b, atol=1e-4)
    assert not np.allclose(np.rot90(score_fn(img), 1), score_fn(np.ascontiguousarray(np.rot90(img, 1))), atol=1e-2)


def test_level_coordinates_round_trip():
    p = np.array([[0.0, 0.0], [10.5, 3.25]])
    assert np.allclose(zd.from_level(zd.to_level(p, 0.5), 0.5), p)


class _BlobImage:
    """Score function that turns bright pixels of channel 0 into a smooth score map (a stand-in for a network)."""

    def __call__(self, img):
        import cv2
        return cv2.GaussianBlur(img[:, :, 0].astype(np.float32) / 255.0, (0, 0), 1.5)


class _Describer:
    def describe_at(self, img, pts):
        return np.tile(np.asarray(pts, np.float32).sum(1, keepdims=True), (1, 128)) if len(pts) else np.zeros((0, 128), np.float32)


def _dots_img(h=96, w=128, r=3):
    img = np.zeros((h, w, 3), np.uint8)
    pts = [(20, 20), (60, 30), (100, 70), (30, 75)]
    for x, y in pts:
        img[y - r:y + r + 1, x - r:x + r + 1] = 255
    return img, np.array(pts, np.float32)


@pytest.mark.parametrize("preset", list(zd.PRESETS))
def test_every_preset_finds_the_blobs_in_full_image_coordinates(preset):
    img, pts = _dots_img()
    d = zd.ZigguratDetector(_BlobImage(), _Describer(), max_kpts=50, threshold=0.05, **zd.PRESETS[preset])
    f = d.extract(img)
    assert f.image_size == (128, 96) and f.descriptors.shape == (len(f), 128)
    dist = np.linalg.norm(pts[:, None] - f.keypoints[None], axis=2).min(1)
    assert dist.max() < 2.5, (preset, dist)


def test_scale_selection_keeps_a_blob_only_at_its_best_level():
    img, _ = _dots_img(r=6)  # larger blobs respond best at a coarser level
    d = zd.ZigguratDetector(_BlobImage(), _Describer(), max_kpts=200, threshold=0.05, levels=(1.0, 0.5), scale_select=False)
    n_all = len(d.extract(img))
    d.scale_select = True
    n_sel = len(d.extract(img))
    assert n_sel < n_all  # duplicates of one blob across levels are reduced
