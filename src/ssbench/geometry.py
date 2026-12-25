"""Relative pose estimation from 2D matches and the standard pose error metrics.

Conventions follow the LoFTR / SuperGlue / LightGlue evaluation code:
the pose error of a pair is max(rotation error, translation direction error) in degrees,
and the translation direction error is sign agnostic (min(e, 180 - e)).
"""

from __future__ import annotations

import cv2
import numpy as np

from dashcv.native import core, threads

# RANSAC: Random Sample Consensus. MAGSAC++: Marginalizing Sample Consensus (OpenCV USAC_MAGSAC).
ESTIMATORS = {"ransac": cv2.RANSAC, "magsac": cv2.USAC_MAGSAC}


def angle_error_mat(R1: np.ndarray, R2: np.ndarray) -> float:
    """Angle in degrees of the rotation R1^T R2."""
    cos = (np.trace(R1.T @ R2) - 1.0) / 2.0
    return float(np.rad2deg(np.abs(np.arccos(np.clip(cos, -1.0, 1.0)))))


def angle_error_vec(v1: np.ndarray, v2: np.ndarray) -> float:
    """Angle in degrees between two vectors."""
    denom = np.linalg.norm(v1) * np.linalg.norm(v2)
    if denom == 0:
        return 180.0
    return float(np.rad2deg(np.arccos(np.clip(np.dot(v1, v2) / denom, -1.0, 1.0))))


def relative_pose_error(T_0to1: np.ndarray, R: np.ndarray, t: np.ndarray) -> tuple[float, float]:
    """Return (translation direction error, rotation error) in degrees."""
    t_gt = T_0to1[:3, 3]
    err_t = angle_error_vec(np.asarray(t).reshape(3), t_gt)
    err_t = min(err_t, 180.0 - err_t)  # essential matrix sign ambiguity
    err_R = angle_error_mat(R, T_0to1[:3, :3])
    return err_t, err_R


def normalize_points(kpts: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Pixel coordinates to normalized camera coordinates."""
    return (kpts - K[[0, 1], [2, 2]]) / K[[0, 1], [0, 1]]


def estimate_relative_pose(
    kpts0: np.ndarray,
    kpts1: np.ndarray,
    K0: np.ndarray,
    K1: np.ndarray,
    thresh_px: float = 1.0,
    method: str = "magsac",
    prob: float = 0.99999,
):
    """Estimate (R, t, inlier_mask) from matched pixel keypoints, or None on failure.

    thresh_px is the inlier threshold in pixels, converted to normalized coordinates with the mean focal length.
    """
    if len(kpts0) < 5:
        return None
    f_mean = float(np.mean([K0[0, 0], K1[1, 1], K0[0, 0], K1[1, 1]]))
    n0 = normalize_points(kpts0, K0).astype(np.float64)
    n1 = normalize_points(kpts1, K1).astype(np.float64)
    E, mask = cv2.findEssentialMat(
        n0, n1, np.eye(3), method=ESTIMATORS[method], prob=prob, threshold=thresh_px / f_mean
    )
    if E is None or mask is None:
        return None
    best = None
    best_n = 0
    for E_i in np.split(E, len(E) // 3):
        n_ok, R, t, _ = cv2.recoverPose(E_i, n0, n1, np.eye(3), 1e9, mask=mask.copy())
        if n_ok > best_n:
            best_n = n_ok
            best = (R, t.reshape(3), mask.ravel().astype(bool))
    return best


def pair_pose_error(T_0to1, kpts0, kpts1, K0, K1, thresh_px=1.0, method="magsac") -> float:
    """Pose error of one pair in degrees; inf if no pose could be estimated."""
    est = estimate_relative_pose(kpts0, kpts1, K0, K1, thresh_px, method)
    if est is None:
        return float("inf")
    R, t, _ = est
    err_t, err_R = relative_pose_error(T_0to1, R, t)
    return max(err_t, err_R)


def nearest_points(a: np.ndarray, b: np.ndarray):
    """Nearest neighbours between two non-empty 2-D point sets: (index in b for each a, index in a for each b, distance for each a)."""
    if core is None:
        return nearest_points_py(a, b)
    return core.nearest_2d(a, b, threads())


def nearest_points_py(a, b):
    d = np.linalg.norm(np.asarray(a, np.float64)[:, None] - np.asarray(b, np.float64)[None], axis=2)
    j = d.argmin(1)
    return j, d.argmin(0), d[np.arange(len(j)), j]
