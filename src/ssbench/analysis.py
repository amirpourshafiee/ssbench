"""Analysis of MegaDepth-1500 results: honest threshold selection, paired differences, independent AUC cross-check.

The main problem with a sweep of inlier thresholds is that the best threshold per row is picked on the same pairs it is
scored on. Here the pairs are split in two interleaved halves (even and odd position in the pair file, so both halves
contain both scenes). The threshold is chosen on one half and scored on the other, and the two scores are averaged.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .metrics import pose_auc

THRESHOLDS = (5, 10, 20)


def keys_for(errors_by_key: dict, estimator: str) -> list[str]:
    return [k for k in errors_by_key if k.startswith(estimator + "@")]


def best_key(errors_by_key: dict, estimator: str, idx=None) -> str:
    """Key (e.g. 'magsac@0.5') with the best mean AUC over (5, 10, 20), optionally on the pair subset idx."""
    best, best_score = None, -1.0
    for k in keys_for(errors_by_key, estimator):
        e = np.asarray(errors_by_key[k], dtype=float)
        if idx is not None:
            e = e[idx]
        score = float(np.mean(pose_auc(e, THRESHOLDS)))
        if score > best_score:
            best, best_score = k, score
    if best is None:
        raise KeyError(f"no {estimator} results")
    return best


def halves(n: int):
    idx = np.arange(n)
    return idx[idx % 2 == 0], idx[idx % 2 == 1]


def split_half_errors(errors_by_key: dict, estimator: str):
    """Pose errors with the threshold chosen on the other half. Returns (errors in pair order, chosen keys)."""
    n = len(next(iter(errors_by_key.values())))
    a, b = halves(n)
    out = np.empty(n)
    chosen = []
    for tune, test in ((a, b), (b, a)):
        k = best_key(errors_by_key, estimator, tune)
        chosen.append(k)
        out[test] = np.asarray(errors_by_key[k], dtype=float)[test]
    return out, chosen


def step_auc(errors, t: float) -> float:
    """Exact area under the recall step function on [0, t], divided by t.

    Independent of metrics.pose_auc, which follows the SuperGlue trapezoid protocol (the two differ by a small amount).
    """
    e = np.sort(np.asarray(errors, dtype=float))
    n = len(e)
    e = e[e < t]
    # recall is k/n between the k-th and (k+1)-th error, and 0 before the first one
    edges = np.r_[e, t]
    widths = np.diff(np.r_[0.0, edges])
    recall = np.r_[0.0, np.arange(1, len(e) + 1) / n]
    return float(np.sum(widths * recall) / t)


def paired_bootstrap_diff(err_a, err_b, t: float = 5.0, n_boot: int = 2000, seed: int = 0):
    """AUC@t(A) - AUC@t(B) with a 95% interval, resampling pairs jointly so the pairing is kept."""
    a, b = np.asarray(err_a, dtype=float), np.asarray(err_b, dtype=float)
    assert len(a) == len(b)
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, len(a), len(a))
        diffs[i] = pose_auc(a[idx], (t,))[0] - pose_auc(b[idx], (t,))[0]
    point = pose_auc(a, (t,))[0] - pose_auc(b, (t,))[0]
    return float(point), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def failure_rate(errors) -> float:
    return float(np.mean(~np.isfinite(np.asarray(errors, dtype=float))))


def load(path) -> dict:
    return json.load(open(path))


def table(results: dict, estimator: str, n_boot: int = 500) -> list[dict]:
    """One row per config: oracle-threshold AUCs (tuned on all pairs) and split-half AUCs (tuned out of sample)."""
    from .metrics import bootstrap_auc

    rows = []
    for cfg, r in results["configs"].items():
        eb = r["errors"]
        if not keys_for(eb, estimator):
            continue
        k_all = best_key(eb, estimator)
        sh, chosen = split_half_errors(eb, estimator)
        ci = bootstrap_auc(sh, n_boot=n_boot)
        rows.append({
            "config": cfg, "estimator": estimator, "oracle_key": k_all,
            "oracle_auc": pose_auc(eb[k_all], THRESHOLDS), "split_auc": pose_auc(sh, THRESHOLDS),
            "split_ci5": (ci[5][1], ci[5][2]), "chosen": chosen, "fail": failure_rate(sh),
            "mean_matches": r["mean_matches"], "split_errors": sh,
        })
    rows.sort(key=lambda x: -np.mean(x["split_auc"]))
    return rows


def markdown(rows: list[dict], header: str) -> str:
    lines = [header, "", "| config | AUC@5 [95% CI] | AUC@10 | AUC@20 | thresholds chosen (px) | no-pose pairs | matches/pair | oracle AUC@5 |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        a = r["split_auc"]
        lo, hi = r["split_ci5"]
        ch = "/".join(c.split("@")[1] for c in r["chosen"])
        lines.append(f"| {r['config']} | {100 * a[0]:.1f} [{100 * lo:.1f}-{100 * hi:.1f}] | {100 * a[1]:.1f} | {100 * a[2]:.1f} | "
                     f"{ch} | {100 * r['fail']:.1f}% | {r['mean_matches']:.0f} | {100 * r['oracle_auc'][0]:.1f} |")
    return "\n".join(lines)


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--pairs-of", default=None, help="restrict to pairs of another results file is not supported; kept simple")
    args = ap.parse_args()
    res = load(args.results)
    m = res["meta"]
    for est in ("magsac", "ransac"):
        rows = table(res, est)
        print(markdown(rows, f"{m['n_pairs']} pairs, long side {m['max_side']}, {m['max_kpts']} keypoints, {est}; threshold tuned on the other half of the pairs."))
        print()


if __name__ == "__main__":
    main()
