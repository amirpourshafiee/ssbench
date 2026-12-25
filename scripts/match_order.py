"""How much does the order of the matches change pose scores? MAGSAC++ samples by index, so it does.

Each pair's matches are shuffled 5 times; the same shuffles are used for every method.
PYTHONPATH=src python scripts/match_order.py --megadepth <dir> --scannet <dir> --md-cache <cache> --sn-cache <cache>
The caches are the --cache-dir folders that bench_megadepth filled.
"""
import argparse
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import torch

from ssbench.bench_megadepth import _cache_path, load_features
from ssbench.data import find_pairs_file, load_pairs, scale_intrinsics
from ssbench.geometry import pair_pose_error
from ssbench.matching import match_ratio_mnn
from ssbench.metrics import pose_auc

ORDERS = 5
SETS = {"ScanNet": [("dash_upright_640_2048", .9), ("dash3d_640_2048", .8), ("aliked_640_2048", .9)],
        "MegaDepth": [("dash_upright_1600_8192", .8), ("dash3d_1600_2048", .8), ("aliked_1600_2048", .9)]}


def run(a):
    root, cache, cfg, ratio, idx = a
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    pairs, out = load_pairs(find_pairs_file(root)), []
    for i in idx:
        p = pairs[i]
        (f, s), (g, u) = (load_features(_cache_path(Path(cache) / cfg, n)) for n in (p.name0, p.name1))
        m = match_ratio_mnn(f.descriptors, g.descriptors, ratio)
        K0, K1 = scale_intrinsics(p.K0, s), scale_intrinsics(p.K1, u)
        e = []
        for o in range(ORDERS):
            q = m[np.random.default_rng([o, i]).permutation(len(m))]
            e.append(pair_pose_error(p.T_0to1, f.keypoints[q[:, 0]], g.keypoints[q[:, 1]], K0, K1, .25, "magsac"))
        out.append((i, e))
    return out


def mean_auc(E):
    return 100 * float(np.mean([pose_auc(E[:, o])[0] for o in range(E.shape[1])]))


def main():
    ap = argparse.ArgumentParser()
    for k in ("megadepth", "scannet", "md-cache", "sn-cache"):
        ap.add_argument("--" + k, required=True)
    a = ap.parse_args()
    where = {"ScanNet": (a.scannet, a.sn_cache), "MegaDepth": (a.megadepth, a.md_cache)}
    with Pool(2) as pool:
        for name, cfgs in SETS.items():
            n, R = len(load_pairs(find_pairs_file(where[name][0]))), {}
            for cfg, r in cfgs:
                rows = pool.imap_unordered(run, [(*where[name], cfg, r, range(j, n, 30)) for j in range(30)])
                R[cfg] = E = np.array([e for _, e in sorted(x for y in rows for x in y)])
                auc = [100 * pose_auc(E[:, o])[0] for o in range(ORDERS)]
                print(f"{name} {cfg} ratio {r}: AUC@5 per order {np.round(auc, 1)}, mean {np.mean(auc):.1f}, sd {np.std(auc, ddof=1):.2f}", flush=True)
            ref = R[cfgs[2][0]]
            for cfg, _ in cfgs[:2]:
                rng = np.random.default_rng(0)
                B = [mean_auc(R[cfg][i]) - mean_auc(ref[i]) for i in (rng.integers(0, n, n) for _ in range(1000))]
                print(f"{name} {cfg} minus ALIKED: {mean_auc(R[cfg]) - mean_auc(ref):+.1f} [{np.percentile(B, 2.5):+.1f}, {np.percentile(B, 97.5):+.1f}]", flush=True)


if __name__ == "__main__":
    main()
