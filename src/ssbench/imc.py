"""Image Matching Challenge 2021 (PhotoTourism, PragueParks) as pair lists in the format of the MegaDepth and ScanNet benchmarks.

  python -m ssbench.imc --src <unpacked archive> --out <root> [--per-scene 200] [--scenes a b]
Pairs are drawn with a fixed seed from the challenge's own list of pairs with at least 0.1 co-visibility.
Archives: https://www.cs.ubc.ca/research/image-matching-challenge/2021/data/
"""
import argparse
import os
import zlib
from pathlib import Path

import numpy as np


def read_calibration(path):
    import h5py

    with h5py.File(path) as h:
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = h["R"][()], np.ravel(h["T"][()])
        return h["K"][()].astype(float), T


def convert(src, out, per_scene=200, scenes=None):
    """Writes <out>/pairs_calibrated.txt and links the photos under <out>/images/<scene>/. Returns the number of pairs per scene."""
    out, lines, count = Path(out), [], {}
    out.mkdir(parents=True, exist_ok=True)
    for d in sorted(Path(src).rglob("new-vis-pairs")):
        d = d.parent
        s = next(p for p in (d.parent.name, d.name) if not p.startswith("set_"))
        if scenes and s not in scenes:
            continue
        keys = sorted(str(k) for k in np.load(d / "new-vis-pairs" / "keys-th-0.1.npy"))
        files = {f.stem: f for f in (d / "images").iterdir() if not f.name.startswith(".")}
        keys = [k for k in keys if all(x in files for x in k.split("-"))]  # six photos are missing from the PhotoTourism test archive
        pick = np.random.default_rng(zlib.crc32(s.encode())).permutation(len(keys))[:per_scene]
        (out / "images" / s).mkdir(parents=True, exist_ok=True)
        cal, n = {}, 0
        for k in (keys[i] for i in sorted(pick)):
            a, b = k.split("-")
            for x in (a, b):
                if x not in cal:
                    cal[x] = read_calibration(d / "calibration" / f"calibration_{x}.h5")
                    link = out / "images" / s / files[x].name
                    if not link.exists():
                        os.symlink(files[x].resolve(), link)
            (K0, T0), (K1, T1) = cal[a], cal[b]
            v = np.concatenate([K0.ravel(), K1.ravel(), (T1 @ np.linalg.inv(T0)).ravel()])
            lines.append(f"{s}/{files[a].name} {s}/{files[b].name} " + " ".join(f"{x:.10g}" for x in v))
            n += 1
        count[s] = n
    (out / "pairs_calibrated.txt").write_text("\n".join(lines) + "\n")
    return count


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-scene", type=int, default=200)
    ap.add_argument("--scenes", nargs="*")
    a = ap.parse_args()
    print(convert(a.src, a.out, a.per_scene, a.scenes))
