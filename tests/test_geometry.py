import cv2
import numpy as np
import pytest

from ssbench.geometry import angle_error_mat, angle_error_vec, estimate_relative_pose, pair_pose_error, relative_pose_error


def _scene(n=300, outlier_frac=0.3, noise=0.2, seed=0):
    """Two views with a wide enough baseline that the translation direction is well constrained.

    (With a baseline of 0.4 against depths of 4 to 9 even an oracle inlier set gave 2 to 3 degrees of
    translation error at 0.3 px noise, which made a 2 degree assertion test the scene, not the estimator.)
    """
    rng = np.random.default_rng(seed)
    K = np.array([[800.0, 0, 320], [0, 800.0, 240], [0, 0, 1]])
    R, _ = cv2.Rodrigues(np.array([0.05, -0.12, 0.04]))
    t = np.array([1.5, 0.1, 0.2])
    X = np.c_[rng.uniform(-2, 2, n), rng.uniform(-1.5, 1.5, n), rng.uniform(4, 9, n)]
    def proj(P):
        p = (K @ P.T).T
        return p[:, :2] / p[:, 2:3]
    p0 = proj(X)
    p1 = proj((R @ X.T).T + t) + rng.normal(0, noise, (n, 2))
    n_out = int(outlier_frac * n)
    p1[:n_out] = rng.uniform([0, 0], [640, 480], (n_out, 2))
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t / np.linalg.norm(t)
    return p0, p1, K, T


def test_angle_helpers():
    assert angle_error_mat(np.eye(3), np.eye(3)) == pytest.approx(0.0, abs=1e-6)
    R90, _ = cv2.Rodrigues(np.array([0, 0, np.pi / 2]))
    assert angle_error_mat(np.eye(3), R90) == pytest.approx(90.0, abs=1e-4)
    assert angle_error_vec(np.array([1.0, 0, 0]), np.array([0, 1.0, 0])) == pytest.approx(90.0)


def test_translation_error_is_sign_agnostic():
    T = np.eye(4)
    T[:3, 3] = [1, 0, 0]
    err_t, err_R = relative_pose_error(T, np.eye(3), np.array([-1.0, 0, 0]))
    assert err_t == pytest.approx(0.0, abs=1e-4)
    assert err_R == pytest.approx(0.0, abs=1e-4)


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("method", ["ransac", "magsac"])
def test_pose_recovery_with_30_percent_outliers(method, seed):
    p0, p1, K, T = _scene(seed=seed)
    err = pair_pose_error(T, p0, p1, K, K, thresh_px=1.0, method=method)
    assert err < 1.5


@pytest.mark.parametrize("method", ["ransac", "magsac"])
def test_estimator_returns_inlier_mask_dominated_by_true_inliers(method):
    p0, p1, K, T = _scene(outlier_frac=0.3)
    R, t, mask = estimate_relative_pose(p0, p1, K, K, 1.0, method)
    assert mask.shape == (len(p0),)
    assert mask[90:].mean() > 0.9  # the non-outlier part
    assert mask[:90].mean() < 0.2  # injected outliers rejected


def test_too_few_matches_gives_inf_error():
    p0, p1, K, T = _scene(n=300)
    assert pair_pose_error(T, p0[:4], p1[:4], K, K) == float("inf")
