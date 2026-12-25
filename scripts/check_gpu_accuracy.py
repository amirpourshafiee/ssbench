"""Pose accuracy of the GPU version against the C++ version, pair by pair, on MegaDepth-1500 or ScanNet-1500.

PYTHONPATH=src python scripts/check_gpu_accuracy.py --root <megadepth1500 dir> --pairs 200 [--device cuda] [--views] --out results/gpu_accuracy.json

Both versions get the same photos; poses come from PoseLib at 2.5 px, averaged over 5 shuffles of the matches. Resumable. Without a GPU, --device cpu runs
the same code on PyTorch's CPU device: right for accuracy, meaningless for speed.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from ssbench.bench_pair_rotation import difference, mean_auc
from ssbench.bench_xfeat import poselib_error
from ssbench.dash import DashPairMatcher
from ssbench.data import find_pairs_file, load_pairs, scale_intrinsics, subsample
from ssbench.features import load_image

ORDERS = 5
ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--device")
ap.add_argument("--pairs", type=int, default=200)
ap.add_argument("--side", type=int, default=1600)
ap.add_argument("--kpts", type=int, default=8192)
ap.add_argument("--views", action="store_true")
a = ap.parse_args()
meta = dict(data=Path(a.root).name, pairs=a.pairs, side=a.side, kpts=a.kpts, views=a.views, orders=ORDERS, estimator="poselib 2.5", device=a.device)
out = Path(a.out)
res = json.loads(out.read_text()) if out.exists() else dict(meta=meta, rows=[])
if res["meta"] != meta:
    raise SystemExit(f"{out} was made with other settings")
m = {"cpp": DashPairMatcher(a.kpts, consistent=True, views=a.views, backend="native"), "gpu": DashPairMatcher(a.kpts, consistent=True, views=a.views, backend="gpu", device=a.device)}
pairs = subsample(load_pairs(find_pairs_file(a.root)), a.pairs, 11)
for i in range(len(res["rows"]), len(pairs)):
    p = pairs[i]
    I = [load_image(Path(a.root) / "images" / n, a.side) for n in (p.name0, p.name1)]
    g, K = [cv2.cvtColor(x, cv2.COLOR_RGB2GRAY) for x, _ in I], [scale_intrinsics(k, s) for k, (_, s) in zip((p.K0, p.K1), I)]
    row, M = {}, {}
    for name, f in m.items():
        x, y, _ = M[name] = f.match(*g, angle=0.0)
        orders = [np.random.default_rng([o, i]).permutation(len(x)) for o in range(ORDERS)]
        row[name] = dict(n=len(x), err=[poselib_error(p.T_0to1, x[q].astype(float), y[q].astype(float), *K, 2.5) for q in orders])
    (x, y, _), (u, v, _) = M["cpp"], M["gpu"]
    d = np.maximum(np.linalg.norm(x[:, None] - u[None], axis=2), np.linalg.norm(y[:, None] - v[None], axis=2)) if len(x) and len(u) else np.full((max(1, len(x)), max(1, len(u))), 9.0)
    row["shared"] = float(((d.min(1) < 0.5).mean() + (d.min(0) < 0.5).mean()) / 2)
    res["rows"].append(row)
    if (i + 1) % 10 == 0 or i + 1 == len(pairs):
        out.write_text(json.dumps(res))
        print(f"{i + 1}/{len(pairs)}", flush=True)
E_ = {k: np.array([r[k]["err"] for r in res["rows"]]) for k in m}
for k in m:
    print(k, "AUC@5/10/20", " / ".join(f"{100 * mean_auc(E_[k], t):.1f}" for t in (5, 10, 20)), "matches", round(np.mean([r[k]["n"] for r in res["rows"]]), 1))
print("GPU minus C++ at 5 degrees [95%]", "{:+.2f} [{:+.2f}, {:+.2f}]".format(*(100 * np.array(difference(E_["gpu"], E_["cpp"])))))
print("shared matches", round(np.mean([r["shared"] for r in res["rows"]]), 4))
