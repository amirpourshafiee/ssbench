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


def rotation_canvas(w: int, h: int, angle_deg: float, scale: float = 1.0):
    """Affine 2x3 matrix M mapping original pixel coordinates into a canvas that holds the whole rotated (and scaled) image,
    and the canvas size (W, H). Positive angles rotate counter-clockwise on screen (cv2.getRotationMatrix2D convention)."""
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    M = cv2.getRotationMatrix2D((cx, cy), angle_deg, scale)
    c, s = abs(M[0, 0]), abs(M[0, 1])
    W = int(np.ceil(h * s + w * c - 1e-6))
    H = int(np.ceil(h * c + w * s - 1e-6))
    M[0, 2] += (W - 1) / 2.0 - cx
    M[1, 2] += (H - 1) / 2.0 - cy
    return M, (W, H)


def _affine3(M: np.ndarray) -> np.ndarray:
    return np.vstack([M, [0.0, 0.0, 1.0]])


def rotate_image(img: np.ndarray, angle_deg: float, scale: float = 1.0):
    """Scale (cv2.resize, INTER_AREA when shrinking), then rotate about the centre onto an expanded black canvas.
    Returns (image, M) with M mapping original pixel coordinates to the result. Rotations by multiples of 90 are exact."""
    h, w = img.shape[:2]
    S = np.eye(3)
    if abs(scale - 1.0) > 1e-9:
        nw, nh = max(2, int(round(w * scale))), max(2, int(round(h * scale)))
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        sx, sy = nw / w, nh / h  # actual factors after rounding; pixel centres map x' = (x + 0.5) * s - 0.5
        S = np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1.0]])
        h, w = nh, nw
    M, (W, H) = rotation_canvas(w, h, angle_deg)
    k = angle_deg / 90.0
    if abs(k - round(k)) < 1e-9:
        out = np.ascontiguousarray(np.rot90(img, int(round(k)) % 4))
    else:
        out = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return out, (_affine3(M) @ S)[:2]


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
    scale: float = 1.0  # scale factor applied before the rotation


def extract_variants(extractor, img: np.ndarray, base_angle: float = 0.0, n_rot: int = 4, scales=(1.0,)) -> list[Variant]:
    """Features of `img` at every combination of scale and rotation base_angle + k * 360 / n_rot. Order: scale-major."""
    out = []
    for sc in scales:
        for k in range(n_rot):
            angle = base_angle + k * 360.0 / n_rot
            rot, M = rotate_image(img, angle, sc)
            f = extractor.extract(rot)
            out.append(Variant(angle, f, dataclasses.replace(f, keypoints=to_original_frame(f.keypoints, M)), sc))
    return out


def match_best_variant(f0: Features, variants: list[Variant], matcher):
    """Run `matcher(f0, variant.f_rot)` on every variant. Returns (matches, chosen variant, number of matches per variant)."""
    results = [matcher(f0, v.f_rot) for v in variants]
    counts = [len(m) for m in results]
    best = int(np.argmax(counts))
    return results[best], variants[best], counts


def search_pair(a_variants: list[Variant], b_variants: list[Variant], selector):
    """Joint rotation and scale search. `a_variants` holds the first image at several scales (no rotation), `b_variants` the
    second image at several scales and rotations; the first entry of `a_variants` must be the unscaled image. Candidate pairs:
    every b variant against the unscaled a, and every a variant against the unscaled, unrotated-or-rotated b variants (scale 1).
    `selector(fa, fb)` returns match indices; the candidate with the most matches wins. Returns (a variant, b variant, counts)."""
    a1 = a_variants[0]
    cands = [(a1, b) for b in b_variants]
    cands += [(a, b) for a in a_variants[1:] for b in b_variants if b.scale == 1.0]
    counts = [len(selector(a.f_rot, b.f_rot)) for a, b in cands]
    best = int(np.argmax(counts))
    return cands[best][0], cands[best][1], counts
