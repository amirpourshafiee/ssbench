"""python scripts/report_eth3d.py views_choices <n> <out.json> <tuning views 1024.json> <tuning views 1600.json>     size and threshold of each DashPairMatcher row
python scripts/report_eth3d.py report <test root> <test.json> <choices.json> <views choices.json> <test views json> ...     the tables of docs/eth3d_protocol.md"""
import json
import sys

import numpy as np

from ssbench.data import find_pairs_file, load_pairs
from ssbench.metrics import resampled_auc

MAIN = ["DASH + AdaLAM", "twice the keypoints", "viewpoint correction", "both", "ALIKED + LightGlue", "XFeat + LighterGlue", "ALIKED, ratio test", "RootSIFT", "DSP-SIFT", "ORB"]
TOP, REF = "both", "step 4: + DASH descriptor = DASH"


def auc(E, ix, t=(5, 10, 20)):
    return 100 * np.mean([resampled_auc(E[:, o].copy(), ix, t) for o in range(E.shape[1])], axis=0)


def views_choices(n, files):
    """Best size and threshold of every row over the tuning files, by the mean of AUC@5, 10 and 20."""
    best = {}
    for f in files:
        V = json.load(open(f))
        for c, v in V["configs"].items():
            for e in V["meta"]["estimators"]:
                s = auc(np.array([v[str(i)]["err"][e] for i in range(n)]), np.arange(n)[None])[0].mean()
                if s > best.get(c, (0, 0, -1))[2]:
                    best[c] = (V["meta"]["side"], e.split()[1], round(float(s), 2))
    return best


def resamples(scenes, n=1000, seed=0):
    g, N = np.random.default_rng(seed), len(scenes)
    by = [np.nonzero(scenes == s)[0] for s in sorted(set(scenes))]
    pairs = np.stack([np.arange(N)] + [g.integers(0, N, N) for _ in range(n)])
    whole = [np.arange(N)] + [np.concatenate([by[j] for j in g.integers(0, len(by), len(by))]) for _ in range(n)]  # scenes differ in size
    return pairs, whole


def compare(E, a, b, pairs, whole):
    """Difference a - b in AUC@5, its interval over pairs, and over whole scenes."""
    d = auc(E[a], pairs, (5,))[:, 0] - auc(E[b], pairs, (5,))[:, 0]
    one = lambda e, ix: auc(e[ix], np.arange(len(ix))[None], (5,))[0, 0]  # scenes differ in size, so these resamples differ in length
    s = np.array([one(E[a], ix) - one(E[b], ix) for ix in whole])
    q = lambda x: tuple(np.percentile(x[1:], [2.5, 97.5]))
    return d[0], q(d), q(s)


def verdict(over_pairs):
    lo, hi = over_pairs
    w = [x for x, yes in (("level", -3 <= lo and hi <= 3), ("better", lo > 0), ("worse", hi < 0)) if yes]
    return " and ".join(w) or "undecided"


def load(n, R, C, VC, views):
    E = {r: np.array([R[f"{m}|poselib10k {t}"][str(i)][1:] for i in range(n)], float) for r, (m, t, _) in C.items()}
    how = {r: m.split("|")[0].rsplit("_", 2)[1:] + [m.split("|")[1], t] for r, (m, t, _) in C.items()}
    ms = {}
    for V in views:
        for c, v in V["configs"].items():
            side, t, _ = VC[c]
            if V["meta"]["side"] == side and f"poselib10k {t}" in V["meta"]["estimators"]:
                E[c] = np.array([v[str(i)]["err"][f"poselib10k {t}"] for i in range(n)])
                how[c], ms[c] = [str(side), "16384" if c in ("both", "twice the keypoints") else "8192", "adalam", t], np.median([v[str(i)]["ms"] for i in range(n)])
    return E, how, ms


def report(P, R, C, VC, views):
    n = len(P)
    E, how, ms = load(n, R, C, VC, views)
    S = np.array([p.name0.split("/")[0] for p in P])
    pairs, whole = resamples(S)
    A = {r: auc(e, pairs) for r, e in E.items()}
    f = lambda c: "{:+.1f} [{:+.1f}, {:+.1f}], [{:+.1f}, {:+.1f}]".format(c[0], *c[1], *c[2])
    L = [f"{n} pairs, {len(set(S))} scenes, 3 match orders. Intervals: over pairs, then over whole scenes.", "", "## Methods", "",
         f"| method | size, keypoints, matcher, threshold | AUC@5 / 10 / 20 | '{TOP}' minus it, AUC@5 |", "|---|---|---|---|"]
    row = lambda r, last: f"| {r} | {how[r][0]} px, {how[r][1]}, {how[r][2]}, {how[r][3]} px | {' / '.join(f'{x:.1f}' for x in A[r][0])} | {last} |"
    res = {}
    for r in MAIN:
        if r != TOP:
            res[r] = compare(E, TOP, r, pairs, whole)
        L.append(row(r, "" if r == TOP else f(res[r])))
    L += ["", f"By the rules: 'both' against viewpoint correction alone: {'a gain' if res['viewpoint correction'][1][0] > 0 else 'no gain shown'}; "
          f"against ALIKED + LightGlue: {verdict(res['ALIKED + LightGlue'][1])}.", "", "## What each part contributes", "",
          "| | size, keypoints, matcher, threshold | AUC@5 / 10 / 20 | change in AUC@5 |", "|---|---|---|---|"]
    steps = [r for r in C if r.startswith("step")]
    for i, r in enumerate(steps):
        L.append(row(r, "" if i == 0 else "from the step before: " + f(compare(E, r, steps[i - 1], pairs, whole))))
    for r in C:
        if r.startswith("DASH, "):
            L.append(row(r, "from DASH: " + f(compare(E, r, REF, pairs, whole))))
    for r in ("twice the keypoints", "viewpoint correction", "both"):
        L.append(row(r, "from DASH: " + f(compare(E, r, "DASH + AdaLAM", pairs, whole))))
    show = ["DASH + AdaLAM", "viewpoint correction", "both", "ALIKED + LightGlue", "DSP-SIFT"]
    L += ["", "## Scenes, AUC@5", "", "| scene | pairs | " + " | ".join(show) + " |", "|---" * (len(show) + 2) + "|"]
    for s in sorted(set(S)):
        k = np.nonzero(S == s)[0]
        L.append(f"| {s} | {len(k)} | " + " | ".join(f"{auc(E[r][k], np.arange(len(k))[None])[0, 0]:.1f}" for r in show) + " |")
    L += [""] + [f"Median time per pair, one thread, two pairs at a time, {r}: {v:.0f} ms" for r, v in ms.items()]
    return "\n".join(L)


if __name__ == "__main__":
    what, *a = sys.argv[1:]
    if what == "views_choices":
        c = views_choices(int(a[0]), a[2:])
        json.dump(c, open(a[1], "w"), indent=1)
        print(json.dumps(c, indent=1))
    else:
        print(report(load_pairs(find_pairs_file(a[0])), *(json.load(open(x)) for x in a[1:4]), [json.load(open(x)) for x in a[4:]]))
