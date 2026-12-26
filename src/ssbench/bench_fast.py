"""DashPairMatcher(fast=True), scored like the methods of bench_views.py, whose stored results supply the same methods without it.

  python -m ssbench.bench_fast --root <dir> --side 1600 --kpts 8192 --estimators "poselib10k 2.5" --out results/fast_imc_pt.json --against results/imc_pt_views.json
  python -m ssbench.bench_fast --report results/fast_imc_pt.json --against results/imc_pt_views.json

Before scoring, the methods without fast=True are run again on 24 pairs, and have to give the stored pose errors. Resumable.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .bench_grow import aucs, difference, errors
from .bench_views import CONFIGS as STORED
from .bench_views import run, run_chunk
from .data import find_pairs_file, load_pairs

CONFIGS = {"DASH + AdaLAM, fast": dict(fast=True), "twice the keypoints, fast": dict(budget=2, fast=True)}
BASE = {"DASH + AdaLAM, fast": "DASH + AdaLAM", "twice the keypoints, fast": "twice the keypoints"}


def reproduces(root, old, n=24):
    """How many of the stored scores of n pairs, spread over the set, come out the same now, and of how many."""
    m, pairs = old["meta"], load_pairs(find_pairs_file(root))
    items = [(int(i), pairs[int(i)]) for i in np.linspace(0, len(pairs) - 1, n)]
    now = run_chunk((str(root), m["side"], m["kpts"], {c: STORED[c] for c in BASE.values()}, m["estimators"], items))
    same = [bool(np.allclose(r["err"][e], old["configs"][c][str(i)]["err"][e], atol=1e-6)) for c, i, r in now for e in m["estimators"]]
    return sum(same), len(same)


def report(new, old):
    a, b = new["meta"], old["meta"]
    if any(a[k] != b[k] for k in ("data", "n_pairs", "side", "kpts", "orders", "scene", "estimators")):
        raise ValueError("the two files are not about the same pairs and settings")
    n, S, show = a["n_pairs"], a["scene"], lambda x: "{:+.2f} [{:+.2f}, {:+.2f}]".format(*x)
    L = [f"## {a['data']}: {n} pairs, long side {a['side']}, {a['kpts']} keypoints", "",
         "| method | pose estimator, px | AUC@5 without | with fast=True | difference [95%, pairs] | [95%, whole scenes] | matches | median time per pair, 1 thread |", "|---|---|---|---|---|---|---|---|"]
    for e in a["estimators"]:
        E = {**errors(old, e), **errors(new, e)}
        A, G = aucs(E), aucs(E, S) if len(set(S)) >= 3 else None
        for c, o in BASE.items():
            x, y = ([r["configs"][k][str(i)] for i in range(n)] for r, k in ((old, o), (new, c)))
            L.append(f"| {o} | {e} | {A[o][0, 0]:.1f} | {A[c][0, 0]:.1f} | {show(difference(A, c, o))} | {show(difference(G, c, o)) if G else 'too few scenes'} | "
                     f"{np.mean([r['n'] for r in x]):.0f} to {np.mean([r['n'] for r in y]):.0f} | {np.median([r['ms'] for r in y]):.0f} ms |")
    return "\n".join(L + [""])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root")
    ap.add_argument("--out")
    ap.add_argument("--side", type=int, default=1600)
    ap.add_argument("--kpts", type=int, default=8192)
    ap.add_argument("--estimators", nargs="+", default=["poselib 2.5"])
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--against", required=True)
    ap.add_argument("--report")
    a = ap.parse_args()
    old = json.loads(Path(a.against).read_text())
    if a.report:
        return print(report(json.loads(Path(a.report).read_text()), old))
    same, n = reproduces(a.root, old)
    print(f"{same} of {n} stored scores come out the same", flush=True)
    if same < n:
        raise SystemExit("the stored baselines are not those of this code")
    run(a.root, a.out, a.side, a.kpts, a.estimators, a.workers, list(CONFIGS), CONFIGS)


if __name__ == "__main__":
    main()
