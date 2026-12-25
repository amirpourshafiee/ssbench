"""LightGlue on DASH descriptors against the stock learned matchers, on MegaDepth-1500 (cached features from bench_megadepth).

  python -m ssbench.bench_lightglue_dash --root <dir> --cache <cache> --out r.json --warm warm.npz --weights ckpt.npz [--step 5]
Poses are averaged over match orders, as in bench_adalam. Resumable.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from dashcv import adalam
from . import lg_train
from .bench_megadepth import _cache_path, load_features
from .data import find_pairs_file, load_pairs, scale_intrinsics
from .geometry import pair_pose_error
from .matching import LightGlueMatcher


class DashLightGlue(LightGlueMatcher):
    """LightGlue for DASH descriptors: the SIFT network behind a fitted linear map, or weights trained by lg_train."""

    def __init__(self, warm=None, weights=None):
        self.features, self.model = "sift", lg_train.new_model()
        if weights:
            self.model.load_state_dict({k: torch.from_numpy(v).float() for k, v in np.load(weights).items()})
        elif warm:
            z = np.load(warm)
            lg_train.apply_warm_start(self.model, z["A"], z["b"])
        self.model.eval()


def main():
    ap = argparse.ArgumentParser()
    for k in ("root", "cache", "out"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--warm")
    ap.add_argument("--weights")
    ap.add_argument("--name", default="dash3d+lightglue trained")
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--orders", type=int, default=3)
    ap.add_argument("--stock", action="store_true", help="also run ALIKED and RootSIFT on DASH keypoints with their own LightGlue weights")
    ap.add_argument("--res", type=int, default=1600, help="image size of the cached features: 640 for ScanNet")
    ap.add_argument("--only", default="", help="only the methods whose name contains this")
    ap.add_argument("--skip", default="", help="leave out the methods whose name contains this")
    a = ap.parse_args()
    lg = lambda m: lambda f, g: m.match(f, g)
    M = {"dash3d+adalam": (f"dash3d_{a.res}_2048", lambda f, g: adalam.match_adalam(f, g, use_angle=False))}
    if a.warm:
        M["dash3d+lightglue warm start"] = (f"dash3d_{a.res}_2048", lg(DashLightGlue(warm=a.warm)))
    if a.weights:
        M[a.name] = (f"dash3d_{a.res}_2048", lg(DashLightGlue(weights=a.weights)))
    if a.stock:
        M["aliked+lightglue"] = (f"aliked_{a.res}_2048", lg(LightGlueMatcher("aliked")))
        M["aliked low threshold+lightglue"] = (f"aliked_low_{a.res}_2048", M["aliked+lightglue"][1])
        M["dash_rootsift+lightglue"] = (f"dash_rootsift_{a.res}_2048", lg(LightGlueMatcher("sift")))
    M = {k: v for k, v in M.items() if a.only in k and (not a.skip or a.skip not in k)}
    pairs, out = load_pairs(find_pairs_file(a.root)), Path(a.out)
    res = json.loads(out.read_text()) if out.exists() else {}
    cv2.setNumThreads(1)
    ids = range(0, len(pairs), a.step)
    for n, i in enumerate(ids):
        p = pairs[i]
        for name, (cfg, match) in M.items():
            if str(i) in res.setdefault(name, {}):
                continue
            (f, s), (g, u) = (load_features(_cache_path(Path(a.cache) / cfg, x)) for x in (p.name0, p.name1))
            K0, K1, m = scale_intrinsics(p.K0, s), scale_intrinsics(p.K1, u), match(f, g)
            e = []
            for o in range(a.orders):
                q = m[np.random.default_rng([o, i]).permutation(len(m))]
                e.append(float(pair_pose_error(p.T_0to1, f.keypoints[q[:, 0]], g.keypoints[q[:, 1]], K0, K1, .25, "magsac")))
            res[name][str(i)] = [len(m), *e]
        if n % 10 == 9 or n == len(ids) - 1:
            out.write_text(json.dumps(res))
            print(n + 1, len(ids), flush=True)


if __name__ == "__main__":
    main()
