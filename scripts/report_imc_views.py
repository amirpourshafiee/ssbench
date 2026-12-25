"""python scripts/report_imc_views.py <root> <views.json> <test.json> <choices.json>
Second look at the unseen photos: viewpoint correction against plain DASH, twice the keypoints and the methods of the first look."""
import json
import sys

import numpy as np

from ssbench.data import find_pairs_file, load_pairs
from ssbench.metrics import resampled_auc


def table(P, V, R, C):
    """P pairs, V bench_views result, R and C first-look errors and choices. Returns the report as text."""
    N, (est,) = len(P), V["meta"]["estimators"]
    assert N == V["meta"]["n_pairs"]
    E = {c: np.array([v[str(i)]["err"][est] for i in range(N)]) for c, v in V["configs"].items()}
    for f, (m, t) in C.items():
        r = R[f"{m}|poselib10k {t}"]
        E["first look: " + f.replace("|", ", ")] = np.array([r[str(i)][1:] for i in range(N)])
    g = np.random.default_rng(0)
    ix = np.stack([np.arange(N)] + [g.integers(0, N, N) for _ in range(1000)])
    A = {c: 100 * np.mean([resampled_auc(e[:, o].copy(), ix, (5, 10, 20)) for o in range(e.shape[1])], axis=0) for c, e in E.items()}
    L = [f"{N} pairs, {V['meta']['side']} px, {est} px", "", "| method | AUC@5 / 10 / 20 | viewpoint correction minus it, AUC@5 [95%] |", "|---|---|---|"]
    top = A["viewpoint correction"]
    for c, a in A.items():
        d = (top - a)[:, 0]
        L.append(f"| {c} | {' / '.join(f'{x:.1f}' for x in a[0])} | " + ("" if c == "viewpoint correction" else f"{d[0]:+.1f} [{np.percentile(d[1:], 2.5):+.1f}, {np.percentile(d[1:], 97.5):+.1f}]") + " |")
    S = np.array([p.name0.split("/")[0] for p in P])
    L += ["", "| scene, AUC@5 | " + " | ".join(V["configs"]) + " |", "|---|" + "---|" * len(V["configs"])]
    for s in sorted(set(S)):
        k = np.nonzero(S == s)[0]
        L.append(f"| {s} | " + " | ".join(f"{100 * np.mean([resampled_auc(E[c][k, o].copy(), np.arange(len(k))[None], (5,))[0, 0] for o in range(E[c].shape[1])]):.1f}" for c in V["configs"]) + " |")
    L += [""] + [f"Median time per pair, one thread, two pairs at a time, {c}: {np.median([r['ms'] for r in v.values()]):.0f} ms" for c, v in V["configs"].items()]
    return "\n".join(L)


if __name__ == "__main__":
    root, *f = sys.argv[1:]
    print(table(load_pairs(find_pairs_file(root)), *(json.load(open(x)) for x in f)))
