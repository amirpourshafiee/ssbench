"""ETH3D high-resolution photos (25 scenes, indoor and outdoor) as a pair list in the format of the MegaDepth and ScanNet benchmarks.

  python -m ssbench.eth3d --src <folder with one folder per scene> --out <root> [--per-scene 100] [--scenes a b]
Each scene folder holds cameras.txt, images.txt, points3D.txt (COLMAP text files of <scene>_dslr_undistorted.7z from https://www.eth3d.net) and images/, which may be
reduced copies of the photos. Camera positions come from ETH3D, which aligned the photos to laser scans.
Pairs are drawn with a fixed seed from those that share 0.05 to 0.3 of their 3D points and are turned against each other by at most 30 degrees in the image plane,
because the methods compared assume upright photos and some of these were taken with the camera on its side.
"""
import argparse
import os
import zlib
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np

OVERLAP, MAX_ROLL = (0.05, 0.3), 30.0


def rotation(q):
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def read_model(d):
    """{photo name: (K at full size, (width, height), world-to-camera 4x4, ids of the 3D points it sees)}"""
    rows = lambda f: [x for x in Path(d, f).read_text().splitlines() if not x.startswith("#")]
    cams = {}
    for x in rows("cameras.txt"):
        if x.strip():
            i, model, w, h, *p = x.split()
            if model != "PINHOLE":
                raise ValueError(f"camera model {model}; use the undistorted photos")
            fx, fy, cx, cy = map(float, p)
            # COLMAP puts the centre of the first pixel at (0.5, 0.5), OpenCV and this benchmark at (0, 0)
            cams[i] = np.array([[fx, 0, cx - 0.5], [0, fy, cy - 0.5], [0, 0, 1]]), (int(w), int(h))
    out, L = {}, rows("images.txt")
    for a, b in zip(L[::2], L[1::2]):  # a photo without points has an empty second line
        t = a.split()
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = rotation([float(v) for v in t[1:5]]), [float(v) for v in t[5:8]]
        out[Path(t[9]).stem] = (*cams[t[8]], T, {int(v) for v in b.split()[2::3]} - {-1})
    return out


def overlap(a, b):
    return len(a & b) / max(1, min(len(a), len(b)))


def roll(T0, T1):
    """In-plane rotation from one camera to the other, degrees."""
    R = T1[:3, :3] @ T0[:3, :3].T
    return float(np.degrees(np.arctan2(R[1, 0] - R[0, 1], R[0, 0] + R[1, 1])))


def convert(src, out, per_scene=100, scenes=None):
    """Writes <out>/pairs_calibrated.txt and links the photos. Returns {scene: (pairs drawn, pairs with enough overlap, of those turned too far)}."""
    out, lines, count = Path(out), [], {}
    for d in sorted(p for p in Path(src).iterdir() if (p / "images.txt").exists() and (not scenes or p.name in scenes)):
        M = read_model(d)
        files = {f.stem: f for f in (d / "images").iterdir()}
        near = [(a, b) for a, b in combinations(sorted(M), 2) if OVERLAP[0] <= overlap(M[a][3], M[b][3]) <= OVERLAP[1]]
        good = [(a, b) for a, b in near if abs(roll(M[a][2], M[b][2])) <= MAX_ROLL]
        pick = sorted(np.random.default_rng(zlib.crc32(d.name.encode())).permutation(len(good))[:per_scene])
        (out / "images" / d.name).mkdir(parents=True, exist_ok=True)
        size = {}
        for a, b in (good[i] for i in pick):
            K = []
            for x in (a, b):
                if x not in size:
                    size[x] = cv2.imread(str(files[x])).shape[1::-1]
                    link = out / "images" / d.name / files[x].name
                    if not link.exists():
                        os.symlink(files[x].resolve(), link)
                sx, sy = size[x][0] / M[x][1][0], size[x][1] / M[x][1][1]
                k = M[x][0].copy()
                k[0], k[1] = [k[0, 0] * sx, 0, (k[0, 2] + 0.5) * sx - 0.5], [0, k[1, 1] * sy, (k[1, 2] + 0.5) * sy - 0.5]
                K.append(k)
            T = M[b][2] @ np.linalg.inv(M[a][2])
            lines.append(f"{d.name}/{files[a].name} {d.name}/{files[b].name} " + " ".join(f"{v:.10g}" for v in np.concatenate([K[0].ravel(), K[1].ravel(), T.ravel()])))
        count[d.name] = len(pick), len(near), len(near) - len(good)
    (out / "pairs_calibrated.txt").write_text("\n".join(lines) + "\n")
    return count


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-scene", type=int, default=100)
    ap.add_argument("--scenes", nargs="*")
    a = ap.parse_args()
    n = convert(a.src, a.out, a.per_scene, a.scenes)
    for s, c in n.items():
        print(s, *c)
    print("total", sum(c[0] for c in n.values()))
