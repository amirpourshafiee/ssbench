"""Pose accuracy metrics: AUC (Area Under the Curve) of the cumulative pose error, with bootstrap intervals."""

from __future__ import annotations

import numpy as np

from dashcv.native import core, threads

_trapezoid = getattr(np, "trapezoid", None) or getattr(np, "trapz")


def pose_auc(errors, thresholds=(5, 10, 20)) -> list[float]:
    """Area under the recall curve of pose errors, normalized by each threshold (SuperGlue protocol)."""
    errors = np.asarray(errors, dtype=np.float64)
    if errors.size == 0:
        return [0.0 for _ in thresholds]
    errors = np.sort(errors)
    recall = (np.arange(len(errors)) + 1) / len(errors)
    errors = np.r_[0.0, errors]
    recall = np.r_[0.0, recall]
    out = []
    for t in thresholds:
        last = np.searchsorted(errors, t)
        r = np.r_[recall[:last], recall[last - 1]]
        e = np.r_[errors[:last], t]
        out.append(float(_trapezoid(r, x=e) / t))
    return out


def resampled_auc(errors, idx, thresholds):
    """pose_auc of errors[row] for every row of the index matrix idx. Returns (rows, thresholds)."""
    errors, idx = np.asarray(errors, dtype=np.float64), np.asarray(idx)
    if core is None or errors.size == 0:
        return resampled_auc_py(errors, idx, thresholds)
    order = np.argsort(errors, kind="stable")
    rank = np.empty(len(order), np.int64)
    rank[order] = np.arange(len(order))
    return core.bootstrap_auc(errors[order], rank, idx, np.asarray(thresholds, np.float64), threads())


def resampled_auc_py(errors, idx, thresholds):
    return np.array([pose_auc(errors[row], thresholds) for row in idx]).reshape(len(idx), len(thresholds))


def bootstrap_auc(errors, thresholds=(5, 10, 20), n_boot=1000, seed=0):
    """Mean and 95% percentile interval of the AUC under resampling of pairs.

    Returns {threshold: (mean, low, high)} with values in [0, 1].
    """
    errors = np.asarray(errors, dtype=np.float64)
    rng = np.random.default_rng(seed)
    samples = resampled_auc(errors, np.stack([rng.integers(0, len(errors), len(errors)) for _ in range(n_boot)]), thresholds)
    return {
        t: (float(samples[:, j].mean()), float(np.percentile(samples[:, j], 2.5)), float(np.percentile(samples[:, j], 97.5)))
        for j, t in enumerate(thresholds)
    }
