"""Tables for bench_adalam runs. The ratio threshold and the AdaLAM variant are the ones chosen on MegaDepth scene 0015.

PYTHONPATH=src python scripts/report_adalam.py results/adalam_md0022.json results/adalam_scannet.json > results/adalam_report.md
"""
import json
import sys

import numpy as np

from ssbench.metrics import resampled_auc

RATIO = {"dash_upright": "ratio 0.8", "dash3d": "ratio 0.8", "aliked": "ratio 0.9", "aliked_low": "ratio 0.9", "rootsift": "ratio 0.8"}
FILTER = "adalam mutual"


def boot(E, n=1000):
    """AUC@5 averaged over match orders: the full sample, then n resamples of the pairs (the same ones for every method)."""
    r = np.random.default_rng(0)
    idx = np.stack([np.arange(len(E))] + [r.integers(0, len(E), len(E)) for _ in range(n)])
    return 100 * np.mean([resampled_auc(E[:, o].copy(), idx, (5, 10, 20)) for o in range(E.shape[1])], axis=0)


def diff(a, b):
    d = (a - b)[:, 0]
    return f"{d[0]:+.1f} [{np.percentile(d[1:], 2.5):+.1f}, {np.percentile(d[1:], 97.5):+.1f}]"


for path in sys.argv[1:]:
    R = json.load(open(path))
    N = max(len(v) for v in R.values())
    A = {k: np.array([v[i] for i in sorted(v, key=int)]) for k, v in R.items() if len(v) == N}  # complete runs only
    B = {k: boot(v[:, 1:]) for k, v in A.items()}
    cfgs = list(dict.fromkeys(k.split("|")[0] for k in A))
    print(f"## {path.split('/')[-1]}: {len(next(iter(A.values())))} pairs, {next(iter(A.values())).shape[1] - 1} match orders\n")
    print("| features | ratio test: AUC@5 / 10 / 20 | AdaLAM: AUC@5 / 10 / 20 | gain at 5 [95%] | matches |\n|---|---|---|---|---|")
    for c in cfgs:
        r, f = f"{c}|{RATIO[c.rsplit('_', 2)[0]]}", f"{c}|{FILTER}"
        s = lambda k: " / ".join(f"{x:.1f}" for x in B[k][0])
        print(f"| {c} | {s(r)} | {s(f)} | {diff(B[f], B[r])} | {np.median(A[r][:, 0]):.0f} to {np.median(A[f][:, 0]):.0f} |")
    print("\nDASH with AdaLAM against ALIKED's best score under any setting here (picked on these pairs, which favours ALIKED), AUC@5:\n")
    al = [k for k in B if k.startswith("aliked") and len(A[k]) == len(next(iter(A.values())))]
    top = max(al, key=lambda k: B[k][0, 0])
    for c in cfgs:
        if c.startswith("dash"):
            print(f"- {c} minus {top.replace('|', ', ')}: {diff(B[f'{c}|{FILTER}'], B[top])}")
    print("\nAll variants, AUC@5: " + "; ".join(f"{k} {v[0, 0]:.1f}" for k, v in B.items()) + "\n")
