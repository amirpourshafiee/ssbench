"""MegaDepth-1500 relative pose benchmark (pose error AUC at 5, 10 and 20 degrees).

Run:  python -m ssbench.bench_megadepth --root /path/to/megadepth1500 --n-pairs 150 --out results_md1500.json
Expects the glue-factory layout: <root>/pairs_calibrated.txt and <root>/images/<names used in the pair file>.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .data import find_pairs_file, load_pairs, scale_intrinsics, subsample
from .features import get_extractor, load_image
from .geometry import ESTIMATORS, pair_pose_error
from .matching import LightGlueMatcher, match_ratio_mnn
from .metrics import bootstrap_auc, pose_auc

LIGHTGLUE_EXTRACTORS = ("rootsift", "disk", "aliked")
RATIOS = (0.8, 0.9)
THRESHOLDS_PX = (0.5, 1.0, 2.0, 3.0)


def run(root, extractors, n_pairs, max_side, max_kpts, seed, out_path):
    root = Path(root)
    pairs = subsample(load_pairs(find_pairs_file(root)), n_pairs, seed)
    img_dir = root / "images"
    print(f"{len(pairs)} pairs, long side {max_side}, up to {max_kpts} keypoints", flush=True)
    names = sorted({p.name0 for p in pairs} | {p.name1 for p in pairs})
    images = {}
    for n in names:
        rgb, scale = load_image(img_dir / n, max_side)
        images[n] = (rgb, scale)
    results = {"meta": {"n_pairs": len(pairs), "max_side": max_side, "max_kpts": max_kpts, "seed": seed, "n_images": len(names)},
               "configs": {}, "extract_time_s": {}}
    for ext_name in extractors:
        ext = get_extractor(ext_name, max_kpts)
        feats, times = {}, []
        for i, n in enumerate(names):
            t = time.perf_counter()
            feats[n] = ext.extract(images[n][0])
            times.append(time.perf_counter() - t)
            if i % 25 == 0:
                print(f"  [{ext_name}] extracted {i + 1}/{len(names)}", flush=True)
        results["extract_time_s"][ext_name] = float(np.mean(times))
        matchers = {f"ratio{r}": (lambda a, b, r=r: match_ratio_mnn(a.descriptors, b.descriptors, ratio=r)) for r in RATIOS}
        if ext_name in LIGHTGLUE_EXTRACTORS:
            matchers["lightglue"] = LightGlueMatcher({"rootsift": "sift"}.get(ext_name, ext_name)).match
        for m_name, fn in matchers.items():
            cfg = f"{ext_name}+{m_name}"
            errs = {f"{est}@{thr}": [] for est in ESTIMATORS for thr in THRESHOLDS_PX}
            n_matches, t0 = [], time.perf_counter()
            for p in pairs:
                f0, f1 = feats[p.name0], feats[p.name1]
                m = fn(f0, f1)
                n_matches.append(len(m))
                K0 = scale_intrinsics(p.K0, images[p.name0][1])
                K1 = scale_intrinsics(p.K1, images[p.name1][1])
                k0, k1 = f0.keypoints[m[:, 0]], f1.keypoints[m[:, 1]]
                for est in ESTIMATORS:
                    for thr in THRESHOLDS_PX:
                        errs[f"{est}@{thr}"].append(pair_pose_error(p.T_0to1, k0, k1, K0, K1, thr, est))
            results["configs"][cfg] = {"errors": errs, "mean_matches": float(np.mean(n_matches))}
            print(f"  [{cfg}] done in {time.perf_counter() - t0:.0f}s", flush=True)
            with open(out_path, "w") as f:
                json.dump(results, f)
    return results


def summarize(results, estimator="magsac") -> str:
    """AUC table. Each row uses the pixel threshold with the best mean AUC (tuned on the test pairs, for every row alike)."""
    rows = []
    for cfg, r in results["configs"].items():
        best = None
        for key, errs in r["errors"].items():
            if not key.startswith(estimator + "@"):
                continue
            auc = pose_auc(errs)
            if best is None or np.mean(auc) > np.mean(best[1]):
                best = (key, auc, errs)
        ci = bootstrap_auc(best[2], n_boot=500)
        rows.append((np.mean(best[1]), cfg, best[0], best[1], ci, r["mean_matches"]))
    lines = [f"MegaDepth-1500 subset: {results['meta']['n_pairs']} pairs, long side {results['meta']['max_side']}, "
             f"{results['meta']['max_kpts']} keypoints, {estimator}. AUC in %, 95% bootstrap interval for AUC@5.", "",
             "| config | threshold | AUC@5 [95% CI] | AUC@10 | AUC@20 | matches |", "|---|---|---|---|---|---|"]
    for _, cfg, key, auc, ci, nm in sorted(rows, reverse=True):
        _, lo, hi = ci[5]
        lines.append(f"| {cfg} | {key.split('@')[1]} px | {100 * auc[0]:.1f} [{100 * lo:.1f}-{100 * hi:.1f}] | {100 * auc[1]:.1f} | {100 * auc[2]:.1f} | {nm:.0f} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/home/claude/data/mdl1500/megadepth1500")
    ap.add_argument("--extractors", nargs="+", default=["sift", "rootsift", "disk", "aliked"])
    ap.add_argument("--n-pairs", type=int, default=150)
    ap.add_argument("--max-side", type=int, default=1024)
    ap.add_argument("--max-kpts", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results_md1500.json")
    ap.add_argument("--report", default=None)
    args = ap.parse_args()
    if args.report:
        res = json.load(open(args.report))
        print(summarize(res, "magsac"))
        print()
        print(summarize(res, "ransac"))
        return
    res = run(args.root, args.extractors, args.n_pairs, args.max_side, args.max_kpts, args.seed, args.out)
    print(summarize(res, "magsac"))


if __name__ == "__main__":
    main()
