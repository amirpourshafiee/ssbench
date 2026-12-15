"""MegaDepth-1500 pair files (the glue-factory "pairs_calibrated.txt" format).

Each line: name0 name1 K0 (9 numbers) K1 (9 numbers) pose (12 numbers: R then t, or 16 numbers: a 4x4 matrix).
The pose maps camera 0 coordinates to camera 1 coordinates.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Pair:
    name0: str
    name1: str
    K0: np.ndarray  # 3x3, original image resolution
    K1: np.ndarray
    T_0to1: np.ndarray  # 4x4


def parse_pair_line(line: str) -> Pair:
    parts = line.split()
    name0, name1 = parts[:2]
    K0 = np.array(parts[2:11], dtype=np.float64).reshape(3, 3)
    K1 = np.array(parts[11:20], dtype=np.float64).reshape(3, 3)
    pose = np.array(parts[20:], dtype=np.float64)
    T = np.eye(4)
    if pose.size == 12:
        T[:3, :3] = pose[:9].reshape(3, 3)
        T[:3, 3] = pose[9:12]
    elif pose.size == 16:
        T = pose.reshape(4, 4)
    else:
        raise ValueError(f"cannot interpret a pose with {pose.size} numbers")
    return Pair(name0, name1, K0, K1, T)


def load_pairs(pairs_file) -> list[Pair]:
    with open(pairs_file) as f:
        return [parse_pair_line(line) for line in f if line.strip()]


def subsample(pairs: list, n: int | None, seed: int = 0) -> list:
    """Deterministic random subset, keeping the original order. n=None or n>=len keeps everything."""
    if n is None or n >= len(pairs):
        return list(pairs)
    idx = np.sort(np.random.default_rng(seed).choice(len(pairs), size=n, replace=False))
    return [pairs[i] for i in idx]


def scale_intrinsics(K: np.ndarray, scale_xy) -> np.ndarray:
    """Intrinsics after resizing an image by (sx, sy)."""
    S = np.diag([scale_xy[0], scale_xy[1], 1.0])
    return S @ K


def find_pairs_file(root) -> Path:
    root = Path(root)
    for cand in ("pairs_calibrated.txt", "megadepth1500/pairs_calibrated.txt"):
        if (root / cand).exists():
            return root / cand
    raise FileNotFoundError(f"no pairs_calibrated.txt under {root}")
