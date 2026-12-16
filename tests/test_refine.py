import cv2
import numpy as np
import pytest

from ssbench import refine as rf


def _texture(h=200, w=240, seed=0):
    rng = np.random.default_rng(seed)
    img = cv2.GaussianBlur((rng.random((h, w)) * 255).astype(np.float32), (0, 0), 2.0)
    img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return np.dstack([img] * 3)


def _pair(angle=25.0, scale=1.1, shift=(3.3, -2.7)):
    A = _texture()
    c = (A.shape[1] / 2, A.shape[0] / 2)
    M = cv2.getRotationMatrix2D(c, angle, scale)
    M[:, 2] += shift
    B = cv2.warpAffine(A, M, (A.shape[1], A.shape[0]), flags=cv2.INTER_CUBIC)
    g = np.linspace(60, 140, 6)
    ka = np.array([[x + 20, y] for x in g for y in g], np.float64)
    kb_true = ka @ M[:, :2].T + M[:, 2]
    return A, B, ka, kb_true, M


@pytest.mark.parametrize("name", list(rf.SETTINGS))
def test_refinement_pulls_perturbed_keypoints_back_to_the_truth(name):
    A, B, ka, kb_true, _ = _pair()
    rng = np.random.default_rng(1)
    kb_noisy = kb_true + rng.uniform(-1.5, 1.5, kb_true.shape)
    kb_ref, moved = rf.refine_matches(A, B, ka, kb_noisy, **rf.SETTINGS[name])
    before = np.linalg.norm(kb_noisy - kb_true, axis=1)
    after = np.linalg.norm(kb_ref - kb_true, axis=1)
    assert moved.mean() > 0.9
    assert np.median(after) < 0.2 and np.median(after) < 0.25 * np.median(before)


def test_low_correlation_points_are_left_alone():
    A, _, ka, kb_true, _ = _pair()
    B = _texture(seed=5)  # unrelated image: nothing should correlate
    kb, moved = rf.refine_matches(A, B, ka, kb_true, min_ncc=0.9)
    assert moved.mean() < 0.1 and np.allclose(kb[~moved], kb_true[~moved])


def test_local_linear_map_recovers_the_warp():
    _, _, ka, kb_true, M = _pair()
    J = rf.local_linears(ka, kb_true, 12, np.eye(2))
    assert np.allclose(J, M[:, :2], atol=1e-6)
    assert np.allclose(rf.global_linear(ka, kb_true), M[:, :2], atol=1e-3)


def test_refined_records_map_back_to_the_original_frame():
    from ssbench import bench_rotated as br
    from ssbench.features import Features
    from ssbench.rotation_tta import rotate_image

    A, B, ka, kb_true, M = _pair(angle=10, scale=1.0, shift=(1.2, 0.8))
    theta = 40.0
    Brot, R = rotate_image(B, theta)
    # keypoints of the second image in its original frame, with 1 px of error
    f0 = Features(ka.astype(np.float32), np.zeros((len(ka), 2), np.float32), np.ones(len(ka)), (A.shape[1], A.shape[0]))
    f1 = Features((kb_true + 1.0).astype(np.float32), np.zeros((len(ka), 2), np.float32), np.ones(len(ka)), (B.shape[1], B.shape[0]))
    m = np.stack([np.arange(len(ka))] * 2, 1)
    got = {}

    def score(fa, fb, mm):
        got["kb"] = fb.keypoints[mm[:, 1]]
        return {"err": 0.0}

    out = br.refined_records(f0, f1, m, A, B, theta, score, ["refL"])
    assert out[0][0] == "refL" and out[0][1]["moved"] > 0.9
    assert np.median(np.linalg.norm(got["kb"] - kb_true, axis=1)) < 0.25  # refined in the rotated image, back in the original frame
