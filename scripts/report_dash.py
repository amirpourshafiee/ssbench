"""Merge the DASH run with the stored full run (same 1500 pairs) and write the report.

PYTHONPATH=src python scripts/report_dash.py --root <megadepth1500 dir> > results/md1500_full_1600_dash_report.md

DASH was developed on scene 0015 (ratio threshold, support sizes), so scene 0022 is the held-out result.
"""
import argparse
import json

import numpy as np

from ssbench.analysis import keys_for, paired_bootstrap_diff, split_half_errors
from ssbench.data import find_pairs_file, load_pairs
from ssbench.metrics import bootstrap_auc, pose_auc

COMPARE = [("dash+ratio0.9", "rootsift+ratio0.8"), ("dash+ratio0.9", "rootsift+ratio0.9"), ("dash+ratio0.9", "aliked+ratio0.9"),
           ("dash+ratio0.9", "disk+ratio0.8"), ("dash+ratio0.9", "rootsift+lightglue"), ("dash+ratio0.9", "aliked+lightglue"),
           ("dash_rootsift+ratio0.8", "rootsift+ratio0.8"), ("dash_rootsift+lightglue", "rootsift+lightglue"),
           ("dash_rootsift+lightglue", "aliked+lightglue")]


def merge(old, new):
    """Configs of both runs. A config present in both keeps the stored one; its re-run is returned separately as a check."""
    for k in ("n_pairs", "max_side", "max_kpts", "seed", "n_images", "magsac_thresholds"):
        if old["meta"][k] != new["meta"][k]:
            raise ValueError(f"runs differ in {k}")
    rerun = {k: v for k, v in new["configs"].items() if k in old["configs"]}
    return {**new["configs"], **old["configs"]}, rerun


def errors(cfg):
    return split_half_errors({k: cfg["errors"][k] for k in keys_for(cfg["errors"], "magsac")}, "magsac")[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--old", default="results/md1500_full_1600.json")
    ap.add_argument("--new", default="results/md1500_full_1600_dash.json")
    a = ap.parse_args()
    cfgs, rerun = merge(json.load(open(a.old)), json.load(open(a.new)))
    scene = np.array([p.name0.split("/")[0] for p in load_pairs(find_pairs_file(a.root))])
    E = {c: errors(v) for c, v in cfgs.items()}
    held = scene == "0022"
    print(f"# DASH on MegaDepth-1500\n\nLong side 1600, 2048 keypoints, MAGSAC++, threshold tuned on the other half of the pairs. AUC in %.\n"
          f"DASH was developed on scene 0015, so scene 0022 ({held.sum()} pairs) is its held-out result.\n")
    print("| config | 0022 AUC@5 [95% CI] | 0022 AUC@10 | 0015 AUC@5 (seen by DASH) | all AUC@5 | matches/pair |\n|---|---|---|---|---|---|")
    for c in sorted(E, key=lambda c: -pose_auc(E[c][held])[0]):
        u, lo, hi = pose_auc(E[c][held]), *bootstrap_auc(E[c][held], n_boot=500)[5][1:]
        print(f"| {c} | {100*u[0]:.1f} [{100*lo:.1f}-{100*hi:.1f}] | {100*u[1]:.1f} | {100*pose_auc(E[c][~held])[0]:.1f} | {100*pose_auc(E[c])[0]:.1f} | {cfgs[c]['mean_matches']:.0f} |")
    print("\nPaired bootstrap of AUC@5 differences in points, 2000 resamples.\n\n| comparison | scene 0022 [95% CI] | all pairs [95% CI] |\n|---|---|---|")
    f = lambda t: f"{100*t[0]:+.1f} [{100*t[1]:+.1f}, {100*t[2]:+.1f}]"
    for x, y in COMPARE:
        if x in E and y in E:
            print(f"| {x} vs {y} | {f(paired_bootstrap_diff(E[x][held], E[y][held]))} | {f(paired_bootstrap_diff(E[x], E[y]))} |")
    for c, v in rerun.items():
        print(f"\nReproduction check, {c}: stored AUC@5 {100*pose_auc(E[c])[0]:.1f}, re-run here {100*pose_auc(errors(v))[0]:.1f}; "
              f"matches {cfgs[c]['mean_matches']:.1f} and {v['mean_matches']:.1f}.")


if __name__ == "__main__":
    main()
