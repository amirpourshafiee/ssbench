"""python scripts/time_fast.py --root <megadepth1500 dir> --out results/fast_timing.json
Milliseconds per pair of DashPairMatcher with and without fast=True: 1600 px, upright, AdaLAM, best of 3, mean over the pairs. Each kind of processor whose
instructions this one has is timed too. Run it with nothing else running."""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from dashcv import DashPairMatcher, native
from dashcv.adalam import nearest
from ssbench.data import find_pairs_file, load_pairs
from ssbench.features import load_image

CONFIGS = {"8192 keypoints": dict(max_keypoints=8192), "16384 keypoints": dict(max_keypoints=16384),
           "16384, saddle points, growing": dict(max_keypoints=16384, saddles=True, grow=True),
           "16384, viewpoint correction, saddle points, growing": dict(max_keypoints=16384, views=True, saddles=True, grow=True)}
# (exact matcher, short-list matcher) of each kind of processor
PROCESSORS = {"AVX-512": ("avx512vnni", "avx512bitalg"), "AVX-VNNI": ("avxvnni", "avx2"), "AVX2 only": ("float", "avx2"), "ARM": ("sdot", "neon")}


def best(f, n=3):
    r = []
    for _ in range(n):
        s = time.perf_counter()
        out = f()
        r.append(1000 * (time.perf_counter() - s))
    return min(r), out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pairs", type=int, default=12)
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 2])
    a = ap.parse_args()
    core, P = native.core, load_pairs(find_pairs_file(a.root))
    P = [P[i] for i in np.random.default_rng(0).permutation(len(P))[: a.pairs]]
    photos = [[cv2.cvtColor(load_image(Path(a.root) / "images" / n, 1600)[0], cv2.COLOR_RGB2GRAY) for n in (p.name0, p.name1)] for p in P]
    here = {p: k for p, k in PROCESSORS.items() if k[0] in core.match_kernels() and k[1] in core.fast_kernels()}
    out = {}
    for proc, (exact, short) in here.items():
        core.use_match_kernel(exact)
        core.use_fast_kernel(short)
        for threads in a.threads:
            cv2.setNumThreads(threads)
            for name, kw in CONFIGS.items():
                if proc != next(iter(here)) and "saddle" in name:
                    continue
                row = {}
                for fast in (False, True):
                    m, r = DashPairMatcher(threads=threads, consistent=True, fast=fast, **kw), []
                    for g in photos:
                        ms, (x, _, _) = best(lambda: m.match(*g, angle=0.0))
                        t = [m.a.timing(), m.b.timing()]
                        r.append((ms, sum(q["describe"] for q in t), len(x)))
                    row["fast" if fast else "exact"] = dict(zip(("ms", "describe", "matches"), np.mean(r, 0).round(1).tolist()))
                if "saddle" not in name:  # matching alone, on the descriptors of these photos
                    m, r = DashPairMatcher(threads=threads, consistent=True, **kw), []
                    for g in photos:
                        (_, t0, d0), (_, t1, d1) = m.a.detect_and_compute(g[0]), m.b.detect_and_compute(g[1])
                        r.append([best(lambda: nearest(d0, d1, t0, t1, 512.0**2, threads, fast=f), 5)[0] for f in (False, True)])
                    row["exact"]["match"], row["fast"]["match"] = np.mean(r, 0).round(1).tolist()
                out[f"{proc}, {threads} thread{'s' * (threads > 1)}, {name}"] = row
                print(f"{proc:10s} {threads} {name:52s}", "  ".join(f"{k}: {v['ms']:6.0f} ms (describe {v['describe']:5.0f}, match {v.get('match', float('nan')):5.0f}), {v['matches']:.0f} matches" for k, v in row.items()), flush=True)
    core.use_match_kernel(core.match_kernels()[0])
    core.use_fast_kernel(core.fast_kernels()[0])
    Path(a.out).write_text(json.dumps(dict(pairs=a.pairs, side=1600, results=out), indent=1))


if __name__ == "__main__":
    main()
