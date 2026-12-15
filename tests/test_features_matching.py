import numpy as np
import pytest
import skimage.data as sd

from ssbench import synth
from ssbench.features import Features, SiftExtractor, get_extractor, to_rootsift
from ssbench.matching import LightGlueMatcher, match_ratio_mnn


def _pair(category="scale", seed=3):
    return synth.make_pair(np.ascontiguousarray(sd.astronaut()), category, np.random.default_rng(seed))


def test_rootsift_is_unit_l2_nonnegative_and_preserves_count():
    rng = np.random.default_rng(0)
    d = rng.uniform(0, 255, (20, 128)).astype(np.float32)
    r = to_rootsift(d)
    assert r.shape == d.shape and (r >= 0).all()
    np.testing.assert_allclose(np.linalg.norm(r, axis=1), 1.0, atol=1e-4)


def test_sift_features_are_inside_image_and_capped():
    img0, _, _ = _pair()
    f = SiftExtractor(max_kpts=300).extract(img0)
    h, w = img0.shape[:2]
    assert 50 < len(f) <= 300
    assert (f.keypoints[:, 0] >= 0).all() and (f.keypoints[:, 0] < w).all()
    assert (f.keypoints[:, 1] >= 0).all() and (f.keypoints[:, 1] < h).all()
    assert f.descriptors.shape == (len(f), 128) and f.scales.shape == (len(f),) and f.oris.shape == (len(f),)
    assert f.image_size == (w, h)


def test_ratio_matcher_identical_sets_match_identity_and_mutual_check():
    rng = np.random.default_rng(0)
    d = rng.normal(size=(100, 32)).astype(np.float32)
    m = match_ratio_mnn(d, d, ratio=0.8)
    assert len(m) == 100 and (m[:, 0] == m[:, 1]).all()


def test_ratio_matcher_rejects_ambiguous_duplicates_and_handles_tiny_input():
    d = np.random.default_rng(0).normal(size=(10, 16)).astype(np.float32)
    dup = np.concatenate([d, d])  # every descriptor has an exact twin, so the ratio test must reject all
    assert len(match_ratio_mnn(d, dup, ratio=0.8)) == 0
    assert match_ratio_mnn(d[:0], d).shape == (0, 2)
    assert match_ratio_mnn(d, d[:1]).shape == (0, 2)


@pytest.mark.parametrize("name,min_correct", [("sift", 20), ("rootsift", 20)])
def test_classical_pipeline_finds_correct_matches_on_scale_change(name, min_correct):
    img0, img1, H = _pair("scale", seed=3)
    ext = get_extractor(name, 1500)
    f0, f1 = ext.extract(img0), ext.extract(img1)
    m = match_ratio_mnn(f0.descriptors, f1.descriptors, ratio=0.85)
    h, w = img1.shape[:2]
    n, ok, _ = synth.match_quality(f0.keypoints, f1.keypoints, m, H, w, h)
    assert ok >= min_correct and ok / max(n, 1) > 0.5


def test_sift_end_to_end_homography_accuracy_on_rotation():
    img0, img1, H = _pair("rotation", seed=11)
    ext = get_extractor("rootsift", 1500)
    f0, f1 = ext.extract(img0), ext.extract(img1)
    m = match_ratio_mnn(f0.descriptors, f1.descriptors, ratio=0.85)
    He = synth.estimate_homography(f0.keypoints[m[:, 0]], f1.keypoints[m[:, 1]], 3.0, "magsac")
    h, w = img0.shape[:2]
    assert synth.corner_error(He, H, w, h) < 5.0


def test_lightglue_sift_requires_scales_and_orientations():
    f = Features(np.zeros((5, 2), np.float32), np.zeros((5, 128), np.float32), np.zeros(5, np.float32), (100, 100))
    with pytest.raises(ValueError):
        LightGlueMatcher("sift")._pack(f)


@pytest.mark.slow
@pytest.mark.parametrize("name", ["disk", "aliked", "keynet", "dedode"])
def test_learned_extractors_keypoints_are_pixel_aligned(name):
    """Keypoints must land on the right pixels: a pure 3 px shift must be recovered to sub-pixel accuracy."""
    img0, _, _ = _pair("illumination", seed=2)
    shifted = np.zeros_like(img0)
    shifted[:, 3:] = img0[:, :-3]
    ext = get_extractor(name, 1000)
    f0, f1 = ext.extract(img0), ext.extract(shifted)
    m = match_ratio_mnn(f0.descriptors, f1.descriptors, ratio=0.9)
    assert len(m) > 30
    shift = np.median(f1.keypoints[m[:, 1]] - f0.keypoints[m[:, 0]], axis=0)
    assert shift == pytest.approx([3.0, 0.0], abs=0.6)


@pytest.mark.slow
@pytest.mark.parametrize("name,lg", [("rootsift", "sift"), ("disk", "disk"), ("aliked", "aliked")])
def test_lightglue_matches_are_mostly_correct(name, lg):
    img0, img1, H = _pair("illumination", seed=4)
    ext = get_extractor(name, 1000)
    f0, f1 = ext.extract(img0), ext.extract(img1)
    m = LightGlueMatcher(lg).match(f0, f1)
    h, w = img1.shape[:2]
    n, ok, _ = synth.match_quality(f0.keypoints, f1.keypoints, m, H, w, h)
    assert n >= 30 and ok / n > 0.7


def test_configure_threads_reads_the_environment_and_leaves_torch_alone_when_unset(monkeypatch):
    import torch

    from ssbench import features

    before = torch.get_num_threads()
    try:
        monkeypatch.delenv("SSBENCH_THREADS", raising=False)
        assert features.configure_threads() is None and torch.get_num_threads() == before
        monkeypatch.setenv("SSBENCH_THREADS", "")
        assert features.configure_threads() is None
        monkeypatch.setenv("SSBENCH_THREADS", "0")
        assert features.configure_threads() is None
        monkeypatch.setenv("SSBENCH_THREADS", "1")
        assert features.configure_threads() == 1 and torch.get_num_threads() == 1
        assert features.configure_threads("2") == 2 and torch.get_num_threads() == 2  # explicit value wins over the environment
    finally:
        torch.set_num_threads(before)


def test_lightglue_family_mapping():
    from ssbench.matching import lightglue_family

    assert lightglue_family("rootsift") == "sift" and lightglue_family("sift") is None  # LightGlue-SIFT wants RootSIFT
    assert lightglue_family("disk") == "disk"
    assert lightglue_family("aliked") == lightglue_family("aliked_rot") == lightglue_family("alikedft_v1") == "aliked"
    assert lightglue_family("keynet") is None and lightglue_family("dedode") is None


@pytest.mark.slow
def test_aliked_rot_and_checkpoint_loading(tmp_path, monkeypatch):
    import skimage.data as sd
    import torch

    from ssbench.features import get_extractor

    img = np.ascontiguousarray(sd.astronaut()[:256, :256])
    rot = get_extractor("aliked_rot", 200)
    base = get_extractor("aliked", 200)
    fr, fb = rot.extract(img), base.extract(img)
    assert 20 < len(fr) <= 200 and fr.descriptors.shape[1] == 128
    assert not np.allclose(fr.descriptors[:5], fb.descriptors[:5]) or len(fr) != len(fb)  # different weights

    # a checkpoint holding the base model's weights reproduces the base extractor exactly
    torch.save({"model": base.model.state_dict()}, tmp_path / "same.pt")
    monkeypatch.setenv("SSBENCH_CKPT_DIR", str(tmp_path))
    ft = get_extractor("alikedft_same", 200)
    ff = ft.extract(img)
    np.testing.assert_allclose(ff.keypoints, fb.keypoints, atol=1e-5)
    np.testing.assert_allclose(ff.descriptors, fb.descriptors, atol=1e-5)
    assert ft.name == "alikedft_same"
