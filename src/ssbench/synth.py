"""Controlled image pairs with an exact ground-truth homography, plus homography-level metrics.

Categories stress one thing at a time:
  scale        uniform zoom between 2x and 4x, in either direction, with a small rotation
  rotation     in-plane rotation, uniform in [-180, 180] degrees
  viewpoint    perspective tilt from random corner displacement
  illumination gamma, contrast, brightness, noise and blur on top of a small similarity warp

Limits to keep in mind: both images come from the same photo, so there is no occlusion, no real 3D parallax and
no appearance change beyond what is synthesized here. It tests invariances, not real-world robustness.
"""

from __future__ import annotations

import cv2
import numpy as np

CATEGORIES = ("scale", "rotation", "viewpoint", "illumination")


def similarity(w: int, h: int, scale: float = 1.0, angle_deg: float = 0.0, tx: float = 0.0, ty: float = 0.0) -> np.ndarray:
    """3x3 homography: rotate by angle and scale about the image centre, then translate."""
    c = np.array([w / 2.0, h / 2.0])
    a = np.deg2rad(angle_deg)
    R = scale * np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    H = np.eye(3)
    H[:2, :2] = R
    H[:2, 2] = c - R @ c + np.array([tx, ty])
    return H


def random_crop(img: np.ndarray, rng: np.random.Generator, min_frac: float = 0.75) -> np.ndarray:
    h, w = img.shape[:2]
    fh, fw = rng.uniform(min_frac, 1.0, size=2)
    ch, cw = int(h * fh), int(w * fw)
    y0 = int(rng.integers(0, h - ch + 1))
    x0 = int(rng.integers(0, w - cw + 1))
    return np.ascontiguousarray(img[y0 : y0 + ch, x0 : x0 + cw])


def _warp(img: np.ndarray, H: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    s = float(np.sqrt(abs(np.linalg.det(H[:2, :2]))))
    src = img
    if s < 1.0:  # anti-alias before shrinking
        src = cv2.GaussianBlur(img, (0, 0), sigmaX=0.5 / s)
    interp = cv2.INTER_CUBIC if s > 1.0 else cv2.INTER_LINEAR
    return cv2.warpPerspective(src, H, (w, h), flags=interp, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def _photometric(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    x = img.astype(np.float32) / 255.0
    x = np.power(x, rng.uniform(0.3, 3.0))
    x = (x - 0.5) * rng.uniform(0.4, 1.6) + 0.5 + rng.uniform(-0.15, 0.15)
    x = x + rng.normal(0, rng.uniform(0.02, 0.10), size=x.shape).astype(np.float32)
    x = np.clip(x, 0, 1)
    out = (x * 255).astype(np.uint8)
    sigma = rng.uniform(0.0, 2.0)
    if sigma > 0.3:
        out = cv2.GaussianBlur(out, (0, 0), sigmaX=sigma)
    return out


def _coverage(H: np.ndarray, w: int, h: int) -> float:
    """Fraction of a w x h frame covered by the frame warped with H."""
    quad = cv2.perspectiveTransform(np.array([[[0, 0], [w, 0], [w, h], [0, h]]], dtype=np.float32), H)[0]
    mask = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(mask, np.round(quad).astype(np.int32), 1)
    return float(mask.mean())


def _covisible_fraction(H: np.ndarray, w: int, h: int) -> float:
    """Smaller of: share of image 1 covered by image 0, share of image 0 visible in image 1."""
    return min(_coverage(H, w, h), _coverage(np.linalg.inv(H), w, h))


def _is_valid(H: np.ndarray, w: int, h: int) -> bool:
    """The warped image rectangle must stay a convex, non-reflected quadrilateral of sane size."""
    quad = cv2.perspectiveTransform(np.array([[[0, 0], [w, 0], [w, h], [0, h]]], dtype=np.float64), H)[0]
    if not np.isfinite(quad).all():
        return False
    edges = np.roll(quad, -1, axis=0) - quad
    cross = edges[:, 0] * np.roll(edges[:, 1], -1) - edges[:, 1] * np.roll(edges[:, 0], -1)
    if not (cross > 0).all():
        return False
    area = 0.5 * abs(np.dot(quad[:, 0], np.roll(quad[:, 1], -1)) - np.dot(quad[:, 1], np.roll(quad[:, 0], -1)))
    return 0.05 <= area / (w * h) <= 20.0


def _random_homography(category: str, w: int, h: int, rng: np.random.Generator) -> np.ndarray:
    if category == "scale":
        s = float(np.exp(rng.uniform(np.log(2.0), np.log(4.0))))
        s = s if rng.random() < 0.5 else 1.0 / s
        return similarity(w, h, s, rng.uniform(-15, 15), rng.uniform(-0.05, 0.05) * w, rng.uniform(-0.05, 0.05) * h)
    if category == "rotation":
        return similarity(w, h, 1.0, rng.uniform(-180, 180), rng.uniform(-0.03, 0.03) * w, rng.uniform(-0.03, 0.03) * h)
    if category == "illumination":
        return similarity(w, h, rng.uniform(0.95, 1.05), rng.uniform(-5, 5), rng.uniform(-0.02, 0.02) * w, rng.uniform(-0.02, 0.02) * h)
    if category == "viewpoint":
        j = 0.28 * min(w, h)
        src = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
        dst = src + rng.uniform(-j, j, size=(4, 2)).astype(np.float32)
        return cv2.getPerspectiveTransform(src, dst).astype(np.float64)
    raise ValueError(category)


def make_pair(img: np.ndarray, category: str, rng: np.random.Generator):
    """Return (img0, img1, H_0to1). img is an RGB uint8 photo; img0 is a random crop of it."""
    for _ in range(50):
        img0 = random_crop(img, rng)
        h, w = img0.shape[:2]
        H = _random_homography(category, w, h, rng)
        if not _is_valid(H, w, h) or _covisible_fraction(H, w, h) < 0.05:
            continue
        img1 = _warp(img0, H)
        if category == "illumination":
            img1 = _photometric(img1, rng)
        return img0, img1, H
    raise RuntimeError(f"could not draw a valid {category} pair")


# ----------------------------------------------------------------------------- metrics


def corner_error(H_est, H_gt: np.ndarray, w: int, h: int) -> float:
    """Mean distance in pixels between the image corners moved by the estimated and by the true homography."""
    if H_est is None:
        return float("inf")
    corners = np.array([[[0, 0], [w, 0], [w, h], [0, h]]], dtype=np.float64)
    a = cv2.perspectiveTransform(corners, np.asarray(H_est, dtype=np.float64))[0]
    b = cv2.perspectiveTransform(corners, H_gt)[0]
    err = float(np.linalg.norm(a - b, axis=1).mean())
    return err if np.isfinite(err) else float("inf")


def estimate_homography(kpts0: np.ndarray, kpts1: np.ndarray, thresh_px: float = 3.0, method: str = "magsac"):
    if len(kpts0) < 4:
        return None
    flag = {"ransac": cv2.RANSAC, "magsac": cv2.USAC_MAGSAC}[method]
    H, _ = cv2.findHomography(kpts0.astype(np.float64), kpts1.astype(np.float64), flag, thresh_px, maxIters=10000, confidence=0.9999)
    return H


def warp_points(pts: np.ndarray, H: np.ndarray) -> np.ndarray:
    if len(pts) == 0:
        return pts.reshape(0, 2).astype(np.float64)
    return cv2.perspectiveTransform(pts.reshape(1, -1, 2).astype(np.float64), H)[0]


def match_quality(kpts0, kpts1, matches, H_gt, w, h, thr: float = 3.0):
    """(number of matches, number within thr pixels of the ground truth, mean signed residual in x and y)."""
    if len(matches) == 0:
        return 0, 0, (0.0, 0.0)
    p0 = warp_points(kpts0[matches[:, 0]], H_gt)
    p1 = kpts1[matches[:, 1]].astype(np.float64)
    res = p1 - p0
    inside = (p0[:, 0] >= 0) & (p0[:, 0] < w) & (p0[:, 1] >= 0) & (p0[:, 1] < h)
    ok = inside & (np.linalg.norm(res, axis=1) < thr)
    mean_res = tuple(res[ok].mean(axis=0)) if ok.any() else (0.0, 0.0)
    return len(matches), int(ok.sum()), mean_res


def repeatability(kpts0, kpts1, H_gt, w, h, thr: float = 3.0) -> float:
    """Detector repeatability: mutual nearest neighbours within thr pixels among keypoints visible in both images."""
    if len(kpts0) == 0 or len(kpts1) == 0:
        return 0.0
    p0 = warp_points(kpts0, H_gt)
    in1 = (p0[:, 0] >= 0) & (p0[:, 0] < w) & (p0[:, 1] >= 0) & (p0[:, 1] < h)
    p1_back = warp_points(kpts1, np.linalg.inv(H_gt))
    in0 = (p1_back[:, 0] >= 0) & (p1_back[:, 0] < w) & (p1_back[:, 1] >= 0) & (p1_back[:, 1] < h)
    a, b = p0[in1], kpts1[in0].astype(np.float64)
    if len(a) == 0 or len(b) == 0:
        return 0.0
    d = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
    nn_ab = d.argmin(axis=1)
    nn_ba = d.argmin(axis=0)
    mutual = nn_ba[nn_ab] == np.arange(len(a))
    close = d[np.arange(len(a)), nn_ab] < thr
    return float((mutual & close).sum() / min(len(a), len(b)))
