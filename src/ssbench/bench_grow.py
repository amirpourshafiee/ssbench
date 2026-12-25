"""Saddle points and match growing (DashPairMatcher(saddles=True, grow=True)), scored like viewpoint correction in bench_views.py.

  python -m ssbench.bench_grow --root <dir> --side 1600 --kpts 8192 --estimators "poselib 1" --plain-estimators "poselib 2.5" --out grow.json [--configs growing "twice, saddles, growing"]
  python -m ssbench.bench_grow --report grow.json --against results/views_md1500.json [--estimator "magsac 0.25"]
      [--also "ALIKED + LightGlue=results/xfeat_md1500.json=aliked_1600_2048|lightglue|poselib 2.5"]

Plain DASH, twice the keypoints and viewpoint correction come from the stored results of bench_views.py for the same pairs, other methods from those of
bench_xfeat.py (--also label=file=key). "both" is viewpoint correction with twice the keypoints, as in round sixteen. Resumable.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .bench_views import CONFIGS as STORED
from .bench_views import run
from .metrics import resampled_auc

TOP = dict(budget=2, saddles=True)
CONFIGS = {"growing": dict(grow=True), "twice, saddles": TOP, "twice, saddles, growing": dict(TOP, grow=True), "twice, saddles, growing, viewpoint correction": dict(TOP, grow=True, views=True)}
MAIN, PLAIN, TWICE, ALL = "twice, saddles, growing", "DASH + AdaLAM", "twice the keypoints", "twice, saddles, growing, viewpoint correction"
BOTH = "both"


def used(rec, estimator=None):
    """The pose estimator to read from a record: the one asked for, else the first that the method was scored with."""
    return estimator or next(iter(rec["err"]))


def errors(res, estimator=None):
    """Pose errors (pairs x match orders) of every method."""
    n = res["meta"]["n_pairs"]
    return {c: np.array([v[str(i)]["err"][used(v["0"], estimator)] for i in range(n)]) for c, v in res["configs"].items()}


def aucs(E, groups=None, boots=1000):
    """AUC@5/10/20 in percent of every method: row 0 for all pairs, the other rows for resamples of the pairs (or, given a group per pair, of whole groups)."""
    n, g = len(next(iter(E.values()))), np.random.default_rng(0)
    if groups is None:
        ix = [g.integers(0, n, n) for _ in range(boots)]
    else:
        at = [np.nonzero(np.asarray(groups) == s)[0] for s in sorted(set(groups))]
        ix = [np.concatenate([at[k] for k in g.integers(0, len(at), len(at))]) for _ in range(boots)]
        if len({len(i) for i in at}) > 1:  # groups of unequal size give resamples of unequal length, so these are scored one by one
            one = lambda e, i: 100 * np.mean([resampled_auc(e[i, o].copy(), np.arange(len(i))[None], (5, 10, 20))[0] for o in range(e.shape[1])], axis=0)
            return {c: np.array([one(e, i) for i in [np.arange(n), *ix]]) for c, e in E.items()}
    ix = np.stack([np.arange(n), *ix])
    return {c: 100 * np.mean([resampled_auc(e[:, o].copy(), ix, (5, 10, 20)) for o in range(e.shape[1])], axis=0) for c, e in E.items()}


def difference(A, a, b, t=0):
    d = A[a][:, t] - A[b][:, t]
    return d[0], np.percentile(d[1:], 2.5), np.percentile(d[1:], 97.5)


def report(new, old, also=None, estimator=None):
    """new: results of this module; old: results of bench_views.py for the same pairs; also: {label: {pair: [matches, error per match order]}}, from bench_xfeat.py."""
    a, b = new["meta"], old["meta"]
    if [a[k] for k in ("data", "n_pairs", "side", "kpts", "orders", "scene")] != [b[k] for k in ("data", "n_pairs", "side", "kpts", "orders", "scene")]:
        raise ValueError("the two files are not about the same pairs and settings")
    E = {**errors(old, estimator), **errors(new, estimator)}
    R, also = {**old["configs"], **new["configs"]}, also or {}
    O = {c: np.array([v[str(i)][1:] for i in range(a["n_pairs"])], float) for c, v in also.items()}
    A, show = aucs({**E, **O}), lambda x: "{:+.1f} [{:+.1f}, {:+.1f}]".format(*x)
    L = [f"## {a['data']}: {a['n_pairs']} pairs, long side {a['side']}, {a['kpts']} keypoints (twice as many where it says so), mean over {a['orders']} match orders", "",
         "| | AUC@5 / 10 / 20 | minus plain, AUC@5 [95%] | minus twice the keypoints | pose estimator, px | matches | median time per pair, 1 thread |", "|---|---|---|---|---|---|---|"]
    for c in E:
        r = [R[c][str(i)] for i in range(a["n_pairs"])]
        L.append(f"| {c} | " + " / ".join(f"{x:.1f}" for x in A[c][0]) + f" | {'' if c == PLAIN else show(difference(A, c, PLAIN))} | {'' if c == TWICE else show(difference(A, c, TWICE))} | {used(r[0], estimator)} | "
                 f"{np.mean([x['n'] for x in r]):.0f} | {np.median([x['ms'] for x in r]):.0f} ms{'' if c in new['configs'] else ' (stored)'} |")
    for c, v in also.items():
        L.append(f"| {c} | " + " / ".join(f"{x:.1f}" for x in A[c][0]) + f" | {show(difference(A, c, PLAIN))} | {show(difference(A, c, TWICE))} | as stored | {np.mean([v[str(i)][0] for i in range(a['n_pairs'])]):.0f} | |")
    S, extra = np.array(a["scene"]), []
    extra += [f"{c.capitalize()} minus {o}: {show(difference(A, c, o))}." for o in O for c in (MAIN, ALL) if c in E]
    if ALL in E:
        extra.append(f"{ALL.capitalize()} minus viewpoint correction alone (half the keypoints): {show(difference(A, ALL, 'viewpoint correction'))}.")
    if ALL in E and BOTH in E:
        extra += [f"{ALL.capitalize()} minus the same without saddles and growing (both): {show(difference(A, ALL, BOTH))}."] + [f"Both minus {o}: {show(difference(A, BOTH, o))}." for o in O]
    if "twice, saddles" in E and MAIN in E:
        extra.append(f"Growing on top of twice the keypoints and saddles: {show(difference(A, MAIN, 'twice, saddles'))}.")
    if len(set(S)) >= 3 and MAIN in E:
        G = aucs({**{c: E[c] for c in (PLAIN, TWICE, MAIN, ALL, BOTH) if c in E}, **O}, S)
        for c in (MAIN, ALL, BOTH):
            if c in E:
                extra.append(f"{c.capitalize()} with whole scenes resampled: minus plain {show(difference(G, c, PLAIN))}, minus twice the keypoints {show(difference(G, c, TWICE))}" + "".join(f", minus {o} {show(difference(G, c, o))}" for o in [*O, *([BOTH] if c == ALL and BOTH in E else [])]) + ".")
    L += [""] + [f"- {x}" for x in extra]
    if 1 < len(set(S)) <= 20:
        L += ["", "| scene, AUC@5 | " + " | ".join(E) + " |", "|---|" + "---|" * len(E)]
        for s in sorted(set(S)):
            L.append(f"| {s} ({(S == s).sum()}) | " + " | ".join(f"{aucs({'x': v[S == s]}, boots=1)['x'][0, 0]:.1f}" for v in E.values()) + " |")
    return "\n".join(L + [""])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root")
    ap.add_argument("--out")
    ap.add_argument("--side", type=int, default=1600)
    ap.add_argument("--kpts", type=int, default=8192)
    ap.add_argument("--estimators", nargs="+", default=["poselib 1"])
    ap.add_argument("--plain-estimators", nargs="+", help="for the methods without growing (default: the same)")
    ap.add_argument("--configs", nargs="+", default=[*CONFIGS, "both"], choices=[*STORED, *CONFIGS])
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--report")
    ap.add_argument("--against")
    ap.add_argument("--also", nargs="+", default=[], metavar="LABEL=FILE=KEY")
    ap.add_argument("--estimator", help="which of the scored pose estimators the report is about (default: the first)")
    a = ap.parse_args()
    if a.report:
        read = lambda f: json.loads(Path(f).read_text())
        return print(report(read(a.report), read(a.against), {n: read(f)[k] for n, f, k in (x.split("=", 2) for x in a.also)}, a.estimator))
    configs = {**STORED, **CONFIGS}
    if a.plain_estimators:
        configs = {c: o if "grow" in o else dict(o, estimators=a.plain_estimators) for c, o in configs.items()}
    run(a.root, a.out, a.side, a.kpts, a.estimators, a.workers, a.configs, configs)


if __name__ == "__main__":
    main()
