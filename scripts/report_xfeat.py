"""Tables for bench_xfeat: every method at its own best estimator and threshold (highest mean of the three AUCs on these pairs).

PYTHONPATH=src python scripts/report_xfeat.py results/xfeat_md1500.json results/xfeat_scannet.json > results/xfeat_report.md
"""
import json
import sys

import numpy as np

from ssbench.metrics import resampled_auc

for path in sys.argv[1:]:
    R = json.load(open(path))
    N = max(map(len, R.values()))
    A = {k: np.array([v[str(i)] for i in range(N)]) for k, v in R.items() if len(v) == N}
    r = np.random.default_rng(0)
    idx = np.stack([np.arange(N)] + [r.integers(0, N, N) for _ in range(1000)])
    auc = lambda k, ix: 100 * np.mean([resampled_auc(A[k][:, o].copy(), ix, (5, 10, 20)) for o in range(1, A[k].shape[1])], axis=0)
    pick = {}
    for k in A:
        m, s = auc(k, idx[:1])[0].mean(), k.rsplit("|", 1)[0]
        if m > pick.get(s, (0, ""))[0]:
            pick[s] = (m, k)
    print(f"## {path.split('/')[-1]}: {N} pairs, 3 match orders\n\n| method | best setting | AUC@5 / 10 / 20 | matches |\n|---|---|---|---|")
    B = {s: auc(k, idx) for s, (_, k) in pick.items()}
    for s, b in B.items():
        print(f"| {s.replace('|', ', ')} | {pick[s][1].rsplit('|', 1)[1]} px | {' / '.join(f'{x:.1f}' for x in b[0])} | {np.median(A[pick[s][1]][:, 0]):.0f} |")
    print()
    top = max((s for s in B if s.startswith("dash")), key=lambda s: pick[s][0])
    for s in B:
        if not s.startswith("dash"):
            d = (B[top] - B[s])
            t = [f"{d[0, j]:+.1f} [{np.percentile(d[1:, j], 2.5):+.1f}, {np.percentile(d[1:, j], 97.5):+.1f}]" for j in (0, 2)]
            print(f"- {top.replace('|', ', ')} minus {s.replace('|', ', ')}: {t[0]} at 5, {t[1]} at 20")
    small = max((s for s in B if s.startswith("dash") and "_2048|" in s), key=lambda s: pick[s][0], default=None)
    for s in B if small else []:
        if s.startswith("aliked"):  # the same keypoint budget on both sides
            d = (B[small] - B[s])[:, 0]
            print(f"- {small.replace('|', ', ')} minus {s.replace('|', ', ')}: {d[0]:+.1f} [{np.percentile(d[1:], 2.5):+.1f}, {np.percentile(d[1:], 97.5):+.1f}] at 5")
    print()
