"""Does AdaLAM (local consistency filter) beat the ratio test for relative pose? Every feature gets the same treatment.

  python -m ssbench.bench_adalam --root <dir> --cache <cache> --out r.json --configs dash_upright_1600_8192 aliked_1600_2048 [--scene 0015] [--step 2]
The cache is the --cache-dir folder that bench_megadepth filled. Each pose is estimated from several shuffles of the matches and
the AUC (area under the pose error curve) is averaged, because MAGSAC++ depends on match order. Resumable.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import torch

from dashcv import adalam
from .bench_megadepth import _cache_path, load_features
from .data import find_pairs_file, load_pairs, scale_intrinsics
from .geometry import pair_pose_error
from .matching import match_ratio_mnn

D = adalam.Params()
VARIANTS = {
    "ratio 0.8": .8, "ratio 0.9": .9,
    "adalam": {}, "adalam mutual": dict(mutual_only=True), "adalam no scale": dict(use_scale=False),
    "adalam conf 100": dict(params=replace(D, min_confidence=100)), "adalam conf 400": dict(params=replace(D, min_confidence=400)),
    "adalam area 50": dict(params=replace(D, area_ratio=50)), "adalam area 200": dict(params=replace(D, area_ratio=200)),
    "adalam seeds 0.9": dict(params=replace(D, seed_ratio=.9)),
    "adalam mutual fallback 0.9": dict(mutual_only=True, fallback=.9),
}


def matches(f, g, variant):
    v = VARIANTS[variant]
    if isinstance(v, float):
        return match_ratio_mnn(f.descriptors, g.descriptors, v)
    return adalam.match_adalam(f, g, use_angle=False, n_threads=1, **{"mutual_only": False, **v})  # angles off: these features are upright


def run(a):
    root, cache, cfg, names, orders, items = a
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    out = []
    for i, p in items:
        (f, s), (g, u) = (load_features(_cache_path(Path(cache) / cfg, n)) for n in (p.name0, p.name1))
        K0, K1 = scale_intrinsics(p.K0, s), scale_intrinsics(p.K1, u)
        for v in names:
            m, e = matches(f, g, v), []
            for o in range(orders):
                q = m[np.random.default_rng([o, i]).permutation(len(m))]
                e.append(pair_pose_error(p.T_0to1, f.keypoints[q[:, 0]], g.keypoints[q[:, 1]], K0, K1, .25, "magsac"))
            out.append((f"{cfg}|{v}", i, len(m), [float(x) for x in e]))
    return out


def main():
    ap = argparse.ArgumentParser()
    for k in ("root", "cache", "out"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
    ap.add_argument("--scene", default="")
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--orders", type=int, default=3)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    items = [(i, p) for i, p in enumerate(load_pairs(find_pairs_file(a.root))) if a.scene in p.name0][::a.step]
    out = Path(a.out)
    res = json.loads(out.read_text()) if out.exists() else {}
    with ProcessPoolExecutor(a.workers) as ex:
        jobs = []
        for c in a.configs:
            names = [v for v in a.variants if len(set(res.get(f"{c}|{v}", {})) & {str(i) for i, _ in items}) < len(items)]
            jobs += [ex.submit(run, (a.root, a.cache, c, names, a.orders, items[j::40])) for j in range(40) if names]
        for n, j in enumerate(as_completed(jobs), 1):
            for k, i, m, e in j.result():
                res.setdefault(k, {})[str(i)] = [m, *e]
            if n % 10 == 0 or n == len(jobs):
                out.write_text(json.dumps(res))
                print(n, len(jobs), flush=True)


if __name__ == "__main__":
    main()
