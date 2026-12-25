"""python scripts/report_imc.py choose <validation.json> <choices.json>       the size and threshold of every method
python scripts/report_imc.py test <root> <test.json> <choices.json>        the table and the comparisons of docs/imc_protocol.md"""
import json
import re
import sys

import numpy as np

from ssbench.data import find_pairs_file, load_pairs
from ssbench.metrics import resampled_auc

family = lambda m: re.sub(r"_(1024|1600)_", "_", m)
load = lambda R, k: np.array([R[k][i] for i in sorted(R[k], key=int)])


def auc(E, ix):
    return 100 * np.mean([resampled_auc(E[:, o].copy(), ix, (5, 10, 20)) for o in range(1, E.shape[1])], axis=0)


if sys.argv[1] == "choose":
    R, best = json.load(open(sys.argv[2])), {}
    N = max(map(len, R.values()))
    for k in R:
        assert len(R[k]) == N, f"{k} is incomplete"
        m, t = k.rsplit("|", 1)
        s = auc(load(R, k), np.arange(N)[None])[0].mean()
        if s > best.get(family(m), (-1,))[0]:
            best[family(m)] = (s, m, t.split()[-1])
    json.dump({f: v[1:] for f, v in best.items()}, open(sys.argv[3], "w"), indent=1)
    for f, v in best.items():
        print(f"{f:32s} {v[1]:34s} {v[2]} px   mean AUC on validation {v[0]:.1f}")
else:
    P, R, C = load_pairs(find_pairs_file(sys.argv[2])), json.load(open(sys.argv[3])), json.load(open(sys.argv[4]))
    sc = np.array([p.name0.split("/")[0] for p in P])
    names, N, r = sorted(set(sc)), len(P), np.random.default_rng(0)
    ix = np.stack([np.arange(N)] + [r.integers(0, N, N) for _ in range(1000)])
    by = [np.nonzero(sc == s)[0] for s in names]
    equal = len({len(b) for b in by}) == 1
    sx = np.stack([np.arange(N)] + [np.concatenate([by[j] for j in r.integers(0, len(by), len(by))]) for _ in range(1000)]) if equal else None
    A = {f: load(R, f"{m}|poselib10k {t}") for f, (m, t) in C.items()}
    assert all(len(a) == N for a in A.values())
    B, S = {f: auc(a, ix) for f, a in A.items()}, {f: auc(a, sx) for f, a in A.items()} if equal else None
    print(f"{N} pairs, {len(names)} scenes, 3 match orders\n\n| method | size, threshold | AUC@5 / 10 / 20 | matches |\n|---|---|---|---|")
    for f in A:
        print(f"| {f.replace('|', ', ')} | {re.search('_(1024|1600)_', C[f][0])[1]}, {C[f][1]} px | {' / '.join(f'{x:.1f}' for x in B[f][0])} | {np.median(A[f][:, 0]):.0f} |")
    ci = lambda d: f"[{np.percentile(d[1:], 2.5):+.1f}, {np.percentile(d[1:], 97.5):+.1f}]"
    top = "dash_upright_8192|adalam"
    print("\nDASH (8192) minus the others, AUC@5; interval over pairs, then over whole scenes:\n")
    for f in A:
        if f != top:
            d = (B[top] - B[f])[:, 0]
            print(f"- {f.replace('|', ', ')}: {d[0]:+.1f} {ci(d)}" + (f", {ci((S[top] - S[f])[:, 0])}" if equal else ""))
    print("\nPer scene, AUC@5:\n\n| method | " + " | ".join(names) + " |\n|---" * 1 + "|---" * len(names) + "|")
    for f in A:
        print(f"| {f.replace('|', ', ')} | " + " | ".join(f"{auc(A[f][b], np.arange(len(b))[None])[0, 0]:.1f}" for b in by) + " |")
