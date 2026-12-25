"""python scripts/time_grow.py --root <megadepth1500 dir> --out results/grow_timing.json
Milliseconds per pair of DashPairMatcher with match growing and saddle points: 1600 px, upright, best of 3, mean over the pairs, for 1 and 2 threads. Run it with nothing else running."""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from ssbench.bench_grow import CONFIGS
from ssbench.bench_views import CONFIGS as STORED
from dashcv import DashPairMatcher
from ssbench.data import find_pairs_file, load_pairs
from ssbench.features import load_image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pairs", type=int, default=20)
    ap.add_argument("--kpts", type=int, default=8192)
    a = ap.parse_args()
    P = load_pairs(find_pairs_file(a.root))
    P = [P[i] for i in np.random.default_rng(0).permutation(len(P))[: a.pairs]]
    photos = [[cv2.cvtColor(load_image(Path(a.root) / "images" / n, 1600)[0], cv2.COLOR_RGB2GRAY) for n in (p.name0, p.name1)] for p in P]
    out = {}
    for threads in (1, 2):
        cv2.setNumThreads(threads)
        M = {c: DashPairMatcher(int(a.kpts * o.get("budget", 1)), threads=threads, consistent=True, **{k: v for k, v in o.items() if k != "budget"}) for c, o in {**STORED, **CONFIGS}.items()}
        ms, n = {c: np.full(len(photos), np.inf) for c in M}, {}
        for _ in range(3):  # methods take turns, so that a slow spell of the machine does not hit one of them alone
            for i, g in enumerate(photos):
                for c, m in M.items():
                    s = time.perf_counter()
                    x, _, _ = m.match(*g, angle=0.0)
                    ms[c][i], n[c, i] = min(ms[c][i], 1000 * (time.perf_counter() - s)), len(x)
        for c in M:
            mean, matches = float(ms[c].mean()), float(np.mean([n[c, i] for i in range(len(photos))]))
            out[f"{c}, {threads} thread{'s' * (threads > 1)}"] = dict(ms=round(mean, 1), matches=round(matches))
            print(f"{threads} {c:46s} {mean:6.0f} ms  {matches:6.0f} matches", flush=True)
    Path(a.out).write_text(json.dumps(dict(pairs=a.pairs, kpts=a.kpts, side=1600, results=out), indent=1))


if __name__ == "__main__":
    main()
