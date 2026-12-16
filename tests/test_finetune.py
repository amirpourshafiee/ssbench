import cv2
import numpy as np
import pytest
import torch

from ssbench import finetune as ft


def _blob_image(h=600, w=800, n=60, seed=0):
    rng = np.random.default_rng(seed)
    img = np.full((h, w), 0.3, np.float32)
    for x, y in zip(rng.uniform(20, w - 20, n), rng.uniform(20, h - 20, n)):
        cv2.circle(img, (int(x), int(y)), 3, 1.0, -1)
    img = cv2.GaussianBlur(img, (0, 0), 1.5)
    return (np.repeat(img[:, :, None], 3, axis=2) * 255).astype(np.uint8)


def _local_maxima(gray, thr):
    dil = cv2.dilate(gray, np.ones((7, 7), np.uint8))
    ys, xs = np.nonzero((gray == dil) & (gray > thr))
    return np.c_[xs, ys].astype(np.float64)


def test_sample_homography_ranges_and_rotation_mix():
    rng = np.random.default_rng(0)
    angles, scales = [], []
    for _ in range(400):
        H, a, s = ft.sample_homography(rng, 256)
        assert H.shape == (3, 3) and np.isfinite(H).all()
        angles.append(a), scales.append(s)
    angles, scales = np.array(angles), np.array(scales)
    assert 1 / 3 - 1e-9 <= scales.min() and scales.max() <= 3 + 1e-9
    assert np.log(scales).mean() == pytest.approx(0.0, abs=0.15)  # zoom in and out equally often
    assert 0.75 < (np.abs(angles) > 15).mean() < 0.95  # about 85% of pairs use the full rotation range
    assert angles.min() < -150 and angles.max() > 150


def test_wide_scale_range_is_used_with_the_requested_probability():
    rng = np.random.default_rng(0)
    scales = np.array([ft.sample_homography(rng, 256, scale_range=(0.9, 1.1), wide_scale_range=(0.5, 2.0), wide_prob=0.5)[2] for _ in range(2000)])
    assert scales.min() >= 0.5 - 1e-9 and scales.max() <= 2.0 + 1e-9
    wide = ((scales < 0.9) | (scales > 1.1)).mean()
    assert 0.40 < wide < 0.52  # about half the draws come from the wide range, minus the part of it that overlaps the narrow one
    assert np.log(scales).mean() == pytest.approx(0.0, abs=0.08)
    plain = np.array([ft.sample_homography(rng, 256, scale_range=(0.9, 1.1))[2] for _ in range(200)])
    assert plain.min() >= 0.9 - 1e-9 and plain.max() <= 1.1 + 1e-9


def test_warp_points_matches_opencv_perspective_transform():
    rng = np.random.default_rng(1)
    H, _, _ = ft.sample_homography(rng, 256)
    pts = rng.uniform(0, 255, (20, 2))
    ref = cv2.perspectiveTransform(pts[None].astype(np.float64), H)[0]
    np.testing.assert_allclose(ft.warp_points_np(H, pts), ref, atol=1e-9)


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4, 5])
def test_ground_truth_homography_matches_image_content(seed):
    """Blobs found in A must appear at H(p) in B. This is the property every loss relies on."""
    rng = np.random.default_rng(seed)
    pair = ft.make_training_pair(_blob_image(seed=seed), rng, 256, rot_prob=1.0, scale_range=(0.7, 1.4), persp=0.03)
    A, B, H, valid = pair["A"], pair["B"], pair["H"], pair["valid"]
    pts = _local_maxima(A.mean(axis=2), thr=A.mean() + 0.25)
    assert len(pts) >= 5
    warped = ft.warp_points_np(H, pts)
    good = tested = 0
    for (x, y) in warped:
        xi, yi = int(round(x)), int(round(y))
        if 6 <= xi < 250 and 6 <= yi < 250 and valid[yi - 3:yi + 4, xi - 3:xi + 4].all():
            tested += 1
            win = B.mean(axis=2)[yi - 2:yi + 3, xi - 2:xi + 3]
            good += int(win.max() > B.mean() + 0.12)
    assert tested >= 3 and good / tested > 0.8, (good, tested)


def test_valid_mask_marks_the_uncovered_area_of_a_zoom_out_and_nothing_for_a_gentle_view():
    img = _blob_image()
    rng = np.random.default_rng(0)
    out = ft.make_training_pair(img, rng, 256, rot_prob=1.0, scale_range=(0.34, 0.34), persp=0.0)
    assert out["valid"].mean() < 0.7
    gentle = ft.make_training_pair(img, rng, 256, rot_prob=0.0, scale_range=(1.0, 1.0), persp=0.0, max_shift=0.0)
    assert gentle["valid"].mean() > 0.99


def test_pair_sampler_is_deterministic_in_seed_and_step(tmp_path):
    for i in range(3):
        cv2.imwrite(str(tmp_path / f"{i}.jpg"), cv2.cvtColor(_blob_image(seed=i), cv2.COLOR_RGB2BGR))
    s1, s2 = ft.PairSampler(sorted(tmp_path.glob("*.jpg")), 128, seed=3), ft.PairSampler(sorted(tmp_path.glob("*.jpg")), 128, seed=3)
    a, b = s1.batch(7, 2), s2.batch(7, 2)
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x["A"], y["A"]); np.testing.assert_array_equal(x["H"], y["H"])
    assert not np.array_equal(s1.batch(8, 1)[0]["H"], a[0]["H"])


def test_norm_px_roundtrip():
    px = torch.tensor([[0.0, 0.0], [255.0, 255.0], [100.5, 37.25]])
    np.testing.assert_allclose(ft.norm_to_px(ft.px_to_norm(px, 256), 256).numpy(), px.numpy(), atol=1e-5)
    assert ft.px_to_norm(torch.tensor([[0.0, 255.0]]), 256).tolist() == [[-1.0, 1.0]]


def test_info_nce_prefers_matching_rows():
    torch.manual_seed(0)
    k = torch.nn.functional.normalize(torch.randn(64, 128), dim=1)
    same = ft.info_nce(k, k)
    other = ft.info_nce(torch.nn.functional.normalize(torch.randn(64, 128), dim=1), k)
    assert same < 0.05 < 1.0 < other
    assert other == pytest.approx(np.log(64), abs=0.6)


def test_peak_target_height_overlap_and_bounds():
    t = ft.peak_target(np.array([[10.0, 10.0], [11.0, 10.0], [-50.0, 5.0], [30.0, 30.0]]), np.array([0.9, 0.5, 0.9, 0.7]), 64)
    assert t[10, 10] == pytest.approx(0.9) and t[10, 11] > 0.5  # max where two peaks overlap
    assert t[30, 30] == pytest.approx(0.7)
    assert t[0:5, 0:5].max() < 1e-3 and np.isfinite(t).all()  # the far outside point is ignored


def test_score_loss_zero_at_target_and_ignores_invalid_pixels():
    tgt = torch.zeros(1, 1, 16, 16); tgt[0, 0, 8, 8] = 0.8
    valid = torch.ones(1, 1, 16, 16)
    assert ft.score_loss(tgt.clone(), tgt, valid) == 0
    wrong = tgt.clone(); wrong[0, 0, 0, 0] = 1.0
    assert ft.score_loss(wrong, tgt, valid) > 0
    valid[0, 0, 0, 0] = 0
    assert ft.score_loss(wrong, tgt, valid) == 0


def test_score_loss_punishes_a_collapsed_map_far_more_than_a_slightly_noisy_one():
    """Regression test for the first attempt, where an L1 loss let the whole score map shrink and detections vanished."""
    tgt = torch.zeros(1, 1, 32, 32); tgt[0, 0, 5, 5] = 0.9; tgt[0, 0, 20, 12] = 0.6
    valid = torch.ones_like(tgt)
    noisy = tgt + 0.01 * torch.randn_like(tgt).abs()
    shrunk = tgt * 0.3
    assert ft.score_loss(shrunk, tgt, valid) > 10 * ft.score_loss(noisy, tgt, valid)
    assert ft.score_loss(torch.zeros_like(tgt), tgt, valid) > ft.score_loss(shrunk, tgt, valid)
    # gradient pushes a collapsed peak back up
    p = shrunk.clone().requires_grad_(True)
    ft.score_loss(p, tgt, valid).backward()
    assert p.grad[0, 0, 5, 5] < 0 and p.grad[0, 0, 20, 12] < 0


@pytest.mark.slow
def test_normalisation_convention_matches_the_aliked_forward():
    import skimage.data as sd
    from kornia.feature import ALIKED

    m = ALIKED.from_pretrained("aliked-n16").eval()
    x = torch.from_numpy(np.ascontiguousarray(sd.astronaut()[:256, :256])).permute(2, 0, 1)[None].float() / 255
    with torch.no_grad():
        out = m(x)[0]
        fm, sm = m.extract_dense_map(x)
        kps, scs, _ = m.dkd(sm)
        desc, _ = m.desc_head(fm, kps)
    np.testing.assert_allclose(ft.norm_to_px(kps[0], 256).numpy(), out.keypoints.numpy(), atol=1e-3)
    np.testing.assert_allclose(desc[0].numpy(), out.descriptors.numpy(), atol=1e-4)
    # re-sampling descriptors at the pixel coordinates mapped back to normalised ones reproduces them
    with torch.no_grad():
        desc2, _ = m.desc_head(fm, [ft.px_to_norm(ft.norm_to_px(kps[0], 256), 256)])
    np.testing.assert_allclose(desc2[0].numpy(), desc[0].numpy(), atol=1e-4)


@pytest.mark.slow
def test_training_step_gradients_freeze_batchnorm_and_overfit_a_tiny_batch():
    student, teacher = ft.build_models()
    ft.freeze_batchnorm(student.train())
    bn_before = {k: v.clone() for k, v in student.state_dict().items() if "running" in k}
    rng = np.random.default_rng(0)
    items = [ft.make_training_pair(_blob_image(seed=i), rng, 128) for i in range(2)]
    opt = torch.optim.AdamW(student.parameters(), lr=1e-4)
    losses = []
    for _ in range(8):
        loss, info = ft.training_step(student, teacher, items, 128, max_kpts=64)
        assert np.isfinite(float(loss.detach()))
        opt.zero_grad(); loss.backward()
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in student.parameters())
        assert all(p.grad is None for p in teacher.parameters())
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step(); losses.append(float(loss.detach()))
    assert losses[-1] < losses[0] - 0.3, losses
    for k, v in student.state_dict().items():
        if "running" in k:
            assert torch.equal(v, bn_before[k])


@pytest.mark.slow
def test_validate_runs_and_reports_buckets():
    student, teacher = ft.build_models()
    rng = np.random.default_rng(1)
    items = [ft.make_training_pair(_blob_image(seed=i), rng, 128) for i in range(3)]
    out = ft.validate(teacher, items, 128)
    assert "all" in out and 0 <= out["all"]["precision"] <= 1 and out["all"]["correct"] >= 0 and out["all"]["kpts"] > 0


@pytest.mark.slow
def test_desc_only_step_uses_the_frozen_detectors_points_and_has_no_score_term():
    from kornia.feature import ALIKED

    student, teacher = ft.build_models("aliked-n16rot", "aliked-n16")
    pm = ALIKED.from_pretrained("aliked-n16rot").eval()
    rng = np.random.default_rng(2)
    items = [ft.make_training_pair(_blob_image(seed=i), rng, 128) for i in range(2)]
    A = torch.from_numpy(np.stack([it["A"] for it in items])).permute(0, 3, 1, 2).contiguous()
    kps_pm, _, _, _ = ft.teacher_targets(teacher, A, 64, pm)
    with torch.no_grad():
        kps_own, _, _ = pm.dkd(pm.extract_dense_map(A)[1])
    assert torch.allclose(torch.sort(kps_pm[0][:, 0])[0], torch.sort(kps_own[0][:, 0])[0])  # same points as the frozen detector
    loss, info = ft.training_step(student, teacher, items, 128, max_kpts=64, point_model=pm, desc_only=True)
    assert info["score"] == 0.0 and info["anchor_score"] == 0.0 and np.isfinite(info["loss"])
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for n, p in student.named_parameters() if "desc_head" in n)
    out = ft.validate(student, items, 128, point_model=pm)
    assert out["all"]["kpts"] > 0
