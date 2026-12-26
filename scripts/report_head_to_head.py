"""Tables from the GPU head-to-head: PYTHONPATH=src python scripts/report_head_to_head.py <eth3d test> results/gpu_head_to_head_{t4,a10,a100}.json"""
import json
import sys

import numpy as np

from report_eth3d import auc, compare, resamples, verdict
from ssbench.data import find_pairs_file, load_pairs

TOP = "DASH, viewpoint correction, 16384"


def report(P, R):
    L = ["Median time per pair in ms, 21 pairs, 1600 px, best of 3 runs.", "", "| | " + " | ".join(r["gpu"] for r in R) + " |", "|---" * (len(R) + 1) + "|"]
    for m in R[0]["times"]:
        L.append(f"| {m} | " + " | ".join(f"{r['times'][m]['median_ms']:.0f}" for r in R) + " |")
    L += ["", "Of which ALIKED itself: " + "; ".join(f"{r['gpu']} " + ", ".join(f"{k.split(' + ')[0].split()[1]}{' fast' if 'fast' in k else ''} {v:.0f}" for k, v in r["aliked_ms"].items()) for r in R)]
    S = np.array([p.name0.split("/")[0] for p in P])
    for r in R:
        if not r["errors"]:
            continue
        E = {k: np.array(v) for k, v in r["errors"].items()}
        assert all(len(e) == len(P) for e in E.values())
        pairs, whole = resamples(S)
        L += ["", f"Accuracy on {r['gpu']}, {len(P)} pairs, {len(set(S))} scenes, 3 match orders. Differences: over pairs, then over whole scenes.", "",
              "| | AUC@5 / 10 / 20 | '" + TOP + "' minus it, AUC@5 | verdict |", "|---|---|---|---|"]
        for k, e in E.items():
            c = compare(E, TOP, k, pairs, whole)
            L.append(f"| {k} | {' / '.join(f'{x:.1f}' for x in auc(e, pairs)[0])} | " + ("" if k == TOP else "{:+.1f} [{:+.1f}, {:+.1f}], [{:+.1f}, {:+.1f}]".format(c[0], *c[1], *c[2])) + f" | {'' if k == TOP else verdict(c[1])} |")
    return "\n".join(L)


if __name__ == "__main__":
    print(report(load_pairs(find_pairs_file(sys.argv[1])), [json.load(open(x)) for x in sys.argv[2:]]))
