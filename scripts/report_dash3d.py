"""Report for the 3D-trained DASH: MegaDepth-1500 at two budgets and ScanNet-1500, paired against ALIKED.

PYTHONPATH=src python scripts/report_dash3d.py --root <megadepth1500 dir> > results/dash3d_report.md
Both ratio thresholds are shown for every method; the paired comparison uses each method's better one.
"""
import argparse
import json

import numpy as np

from ssbench.analysis import keys_for, paired_bootstrap_diff, split_half_errors
from ssbench.data import find_pairs_file, load_pairs
from ssbench.metrics import pose_auc

FILES = [("MegaDepth-1500, 1600 px, 2048 keypoints", "results/md1500_upright_2048.json", ["results/md1500_full_1600_dash.json"]),
         ("MegaDepth-1500, 1600 px, 8192 keypoints", "results/md1500_budget_8192.json", []),
         ("ScanNet-1500, 640 px, 2048 keypoints (never used for any choice)", "results/scannet1500_640_dash.json", [])]


def errors(cfg):
    e = {k: cfg["errors"][k] for k in keys_for(cfg["errors"], "magsac")}
    return split_half_errors(e, "magsac")[0]


def best_ratio(E, name):
    c = [k for k in E if k.split("+")[0] == name and "ratio" in k]
    return max(c, key=lambda k: pose_auc(E[k])[0]) if c else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    a = ap.parse_args()
    scene = np.array([p.name0.split("/")[0] for p in load_pairs(find_pairs_file(a.root))])
    print("# DASH trained on posed 3D pairs, against ALIKED\n\nPose AUC in %, MAGSAC++, pixel threshold tuned on the other half of the pairs, ratio-test matching.")
    for title, f, extra in FILES:
        C = json.load(open(f))["configs"]
        for x in extra:
            C = {**{k: v for k, v in json.load(open(x))["configs"].items() if "lightglue" not in k}, **C}
        E = {k: errors(v) for k, v in C.items()}
        md = title.startswith("Mega")
        print(f"\n## {title}\n\n| config | AUC@5 | AUC@10 | AUC@20 |" + (" 0015 AUC@5 | 0022 AUC@5 |" if md else "") + " matches |\n|---|---|---|---|" + ("---|---|" if md else "") + "---|")
        for k in sorted(E, key=lambda k: -pose_auc(E[k])[0]):
            print(f"| {k} | " + " | ".join(f"{100 * v:.1f}" for v in pose_auc(E[k])) + " | " + ("".join(f"{100 * pose_auc(E[k][scene == s])[0]:.1f} | " for s in ("0015", "0022")) if md else "") + f"{C[k]['mean_matches']:.0f} |")
        print("\n| paired AUC@5 difference | points [95% CI] |\n|---|---|")
        for x, y in (("dash3d", "aliked"), ("dash3d", "aliked_low"), ("dash_upright", "aliked"), ("dash_upright", "aliked_low"), ("dash3d", "dash_upright"), ("dash_upright", "dash"), ("dash3d", "rootsift")):
            p, q = best_ratio(E, x), best_ratio(E, y)
            if p and q:
                d = paired_bootstrap_diff(E[p], E[q])
                print(f"| {p} vs {q} | {100 * d[0]:+.1f} [{100 * d[1]:+.1f}, {100 * d[2]:+.1f}] |")
    L = [json.load(open(f))["configs"] for _, f, _ in FILES[:2]]
    print("\n## Each method at its best MegaDepth setting, whatever the budget\n\n| paired AUC@5 difference | points [95% CI] |\n|---|---|")
    top = {}
    for n in ("dash3d", "dash_upright", "aliked"):
        c = [(pose_auc(e)[0], f"{k} @{b}", e) for b, C in zip((2048, 8192), L) for k, v in C.items() if k.split("+")[0] in ((n, "aliked_low") if n == "aliked" else (n,)) for e in [errors(v)]]
        top[n] = max(c, key=lambda t: t[0])
    for n in ("dash3d", "dash_upright"):
        d = paired_bootstrap_diff(top[n][2], top["aliked"][2])
        print(f"| {top[n][1]} ({100 * top[n][0]:.1f}) vs {top['aliked'][1]} ({100 * top['aliked'][0]:.1f}) | {100 * d[0]:+.1f} [{100 * d[1]:+.1f}, {100 * d[2]:+.1f}] |")


if __name__ == "__main__":
    main()
