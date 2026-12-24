"""Table for bench_lightglue_dash runs, with paired 95% intervals. Several files are merged; later ones win.

PYTHONPATH=src python scripts/report_lightglue_dash.py [--only-new] results/lightglue_dash_md1500.json
--only-new drops every fifth pair: the 300 on which the weights were first compared.
"""
import json
import sys

import numpy as np

from ssbench.metrics import resampled_auc

args = [a for a in sys.argv[1:] if a != "--only-new"]
R = {}
for p in args:
    for k, v in json.load(open(p)).items():
        if len(v) >= len(R.get(k, {})):
            R[k] = v
N = max(len(v) for v in R.values())
ids = [i for i in range(N) if "--only-new" not in sys.argv or i % 5]
A = {k: np.array([v[str(i)] for i in ids]) for k, v in R.items() if len(v) == N}
r = np.random.default_rng(0)
idx = np.stack([np.arange(len(ids))] + [r.integers(0, len(ids), len(ids)) for _ in range(1000)])
B = {k: 100 * np.mean([resampled_auc(v[:, o].copy(), idx, (5, 10, 20)) for o in range(1, v.shape[1])], axis=0) for k, v in A.items()}
print(f"{len(ids)} pairs, mean over 3 match orders\n\n| | AUC@5 / 10 / 20 | matches |\n|---|---|---|")
for k, b in B.items():
    print(f"| {k} | {' / '.join(f'{x:.1f}' for x in b[0])} | {np.median(A[k][:, 0]):.0f} |")
print()
K = list(B)
for i, a in enumerate(K):
    for c in K[i + 1:]:
        d = (B[c] - B[a])[:, 0]
        print(f"- {c} minus {a}: {d[0]:+.1f} [{np.percentile(d[1:], 2.5):+.1f}, {np.percentile(d[1:], 97.5):+.1f}]")
