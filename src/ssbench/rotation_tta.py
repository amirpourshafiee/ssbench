"""Test-time rotation search: describe the second image of a pair at several in-plane rotations and keep the best.

A learned descriptor that tolerates a relative rotation of +-R degrees covers the whole circle if the second image is
also tried at multiples of 360 / n_rot degrees. With n_rot = 4 the residual rotation is at most 45 degrees, and rotating
by multiples of 90 degrees is lossless. The variant with the most matches wins (no geometry needed to choose).

Each variant keeps two sets of keypoints. Matchers that use positions (LightGlue) get the rotated-canvas frame, which is
the frame the descriptors were computed in. Geometry (pose, homography) gets the keypoints mapped back to the frame of
the original image, so the pipeline downstream is unchanged.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import cv2
import numpy as np

from .features import Features


def rotation_canvas(w: int, h: int, angle_deg: float):
    """Affine 2x3 matrix M mapping original pixel coordinates into a canvas that holds the whole rotated image, and the
    canvas size (W, H). Positive angles rotate counter-clockwise on screen (cv2.getRotationMatrix2D convention)."""
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    M = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)
    c, s = abs(M[0, 0]), abs(M[0, 1])
    W = int(np.ceil(h * s + w * c - 1e-6))
    H = int(np.ceil(h * c + w * s - 1e-6))
    M[0, 2] += (W - 1) / 2.0 - cx
    M[1, 2] += (H - 1) / 2.0 - cy
    return M, (W, H)


def rotate_image(img: np.ndarray, angle_deg: float):
    """Rotate about the centre onto an expanded black canvas. Returns (rotated image, M). Multiples of 90 are exact."""
    h, w = img.shape[:2]
    M, (W, H) = rotation_canvas(w, h, angle_deg)
    k = angle_deg / 90.0
    if abs(k - round(k)) < 1e-9:
        return np.ascontiguousarray(np.rot90(img, int(round(k)) % 4)), M
    return cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0), M


def to_original_frame(keypoints: np.ndarray, M: np.ndarray) -> np.ndarray:
    """Map keypoints from the rotated canvas back to the original image."""
    A = np.vstack([M, [0, 0, 1]])
    inv = np.linalg.inv(A)
    k = keypoints.astype(np.float64)
    return (k @ inv[:2, :2].T + inv[:2, 2]).astype(np.float32)


@dataclass
class Variant:
    angle: float  # rotation applied to the image, degrees
    f_rot: Features  # keypoints in the rotated canvas
    f_orig: Features  # same features, keypoints mapped back to the original image


def extract_variants(extractor, img: np.ndarray, base_angle: float = 0.0, n_rot: int = 4) -> list[Variant]:
    out = []
    for k in range(n_rot):
        angle = base_angle + k * 360.0 / n_rot
        rot, M = rotate_image(img, angle)
        f = extractor.extract(rot)
        out.append(Variant(angle, f, dataclasses.replace(f, keypoints=to_original_frame(f.keypoints, M))))
    return out


def match_best_variant(f0: Features, variants: list[Variant], matcher):
    """Run `matcher(f0, variant.f_rot)` on every variant. Returns (matches, chosen variant, number of matches per variant)."""
    results = [matcher(f0, v.f_rot) for v in variants]
    counts = [len(m) for m in results]
    best = int(np.argmax(counts))
    return results[best], variants[best], counts
