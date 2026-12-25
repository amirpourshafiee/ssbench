"""Whole-pair CPU time of DASH and XFeat on the same machine and threads: PYTHONPATH=src python scripts/time_xfeat.py --root <megadepth1500> --scannet <scannet1500>

Medians over 8 pairs, best of 3 repeats each. XFeat is the authors' PyTorch code. Pose estimation (MAGSAC++) is timed separately.
"""
import argparse
import json
import time

import numpy as np
import torch

from dashcv import adalam
from ssbench import xfeat
from ssbench.data import find_pairs_file, load_pairs, scale_intrinsics, subsample
from ssbench.features import get_extractor, load_image
from ssbench.geometry import pair_pose_error
from ssbench.matching import LightGlueMatcher

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--scannet", required=True)
ap.add_argument("--out", default="results/xfeat_timing.json")
a = ap.parse_args()
AD = lambda f, g: (lambda m: (f.keypoints[m[:, 0]], g.keypoints[m[:, 1]]))(adalam.match_adalam(f, g, use_angle=False))
AL = LightGlueMatcher("aliked")
M = {"lightglue": lambda f, g: (lambda m: (f.keypoints[m[:, 0]], g.keypoints[m[:, 1]]))(AL.match(f, g)), "mnn": xfeat.match_mnn, "adalam": AD, "star": xfeat.match_star, "lighterglue": xfeat.match_lighterglue}


def best(fn, n=3):
    T = []
    for _ in range(n):
        t = time.perf_counter()
        r = fn()
        T.append(1e3 * (time.perf_counter() - t))
    return min(T), r


out = {"threads": torch.get_num_threads(), "times_ms": {}}
for root, runs in ((a.scannet, [("dash_upright", 640, 2048, "adalam"), ("dash_upright", 640, 4096, "adalam"), ("xfeat", 640, 4096, "mnn"), ("xfeat", 640, 4096, "adalam"),
                                ("xfeat_star", 640, 10000, "star"), ("xfeat", 640, 4096, "lighterglue"),
                                ("dash_upright", 1296, 4096, "adalam"), ("xfeat", 1296, 4096, "mnn"), ("xfeat_star", 1296, 10000, "star"), ("xfeat", 1296, 4096, "lighterglue")]),
                   (a.root, [("dash_upright", 1200, 4096, "adalam"), ("dash_upright", 1600, 8192, "adalam"), ("dash3d", 1600, 2048, "adalam"), ("xfeat", 1200, 4096, "mnn"),
                             ("xfeat", 1600, 8192, "adalam"), ("xfeat_star", 1600, 10000, "star"), ("xfeat", 1600, 4096, "lighterglue"), ("rootsift", 1600, 2048, "adalam"), ("aliked", 1600, 2048, "lightglue")])):
    P = subsample(load_pairs(find_pairs_file(root)), 8, 7)
    for name, size, k, how in runs:
        e, R = get_extractor(name, k), []
        for p in P:
            (x, s), (y, u) = (load_image(f"{root}/images/{n}", size) for n in (p.name0, p.name1))
            t0, f = best(lambda: e.extract(x))
            t1, g = best(lambda: e.extract(y))
            t2, (q0, q1) = best(lambda: M[how](f, g))
            t3, _ = best(lambda: pair_pose_error(p.T_0to1, q0, q1, scale_intrinsics(p.K0, s), scale_intrinsics(p.K1, u), .25, "magsac"))
            R.append((t0 + t1, t2, t3, t0 + t1 + t2))
        r = np.median(R, 0)
        key = f"{name}_{size}_{k}|{how}"
        out["times_ms"][key] = dict(extract_two=r[0], match=r[1], pose=r[2], features_and_match=r[3])
        print(f"{key:36s} two photos {r[0]:6.0f}  match {r[1]:6.0f}  sum {r[3]:6.0f}  pose {r[2]:5.0f} ms", flush=True)
json.dump(out, open(a.out, "w"), indent=1)
