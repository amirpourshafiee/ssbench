"""Figures that compare the rotation results. Data extraction is separate from drawing so it can be tested without a display.

    python -m ssbench.figures --md results/rot_md_fresh.json --synth results/rot2_synth_fresh_sim.json results/rot2_synth_fresh_sift.json --out results/figures
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .metrics import bootstrap_auc, pose_auc

# (config name in the results file, label shown). The order is the order drawn.
ROTATED_BARS = [
    ("sift+ratio0.8+plain", "SIFT + ratio test"),
    ("aliked+lightglue+plain", "ALIKED + LightGlue, no rotation search"),
    ("aliked+lightglue+tta4", "ALIKED + LightGlue + rotation search"),
    ("aliked_rot+lightglue+tta4", "authors' rotation weights + LightGlue + search"),
    ("alikedft_rot3+lightglue+tta4", "my v1 fine-tune + LightGlue + search"),
    ("alikedft_rot4+lightglue+tta4", "my v2 fine-tune + LightGlue + search"),
]
THRESHOLD_LINES = [
    ("sift+ratio0.8+plain", "SIFT + ratio test"),
    ("aliked_rot+lightglue+tta4", "authors' weights + LightGlue + search"),
    ("alikedft_rot4+lightglue+tta4", "v2 + LightGlue + search"),
    ("aliked+lightglue+tta4", "stock ALIKED + LightGlue + search"),
    ("alikedft_rot4+ratio0.9+tta4", "v2 + ratio test + search"),
]
SYNTH_ROWS = [
    ("sift+ratio0.8+plain", "SIFT + ratio test"),
    ("aliked_rot+lightglue+sim", "authors' weights + LightGlue + joint search"),
    ("alikedft_rot4+lightglue+sim", "v2 + LightGlue + joint search"),
]
CATEGORIES = ("scale", "rotation", "viewpoint", "illumination")


def _errs(recs, t):
    return [r["err"][str(t)] for r in recs]


def rotated_bars(res, threshold, bars=ROTATED_BARS, n_boot=1000):
    """[(label, AUC@5 %, low %, high %)] for each wanted config, at one shared MAGSAC++ threshold."""
    out = []
    for cfg, label in bars:
        e = _errs(res["configs"][cfg], threshold)
        mean, lo, hi = bootstrap_auc(e, n_boot=n_boot)[5]
        out.append((label, 100 * pose_auc(e)[0], 100 * lo, 100 * hi))
    return out


def threshold_curves(res, lines=THRESHOLD_LINES):
    """({label: [AUC@5 % at each threshold]}, thresholds)."""
    ts = res["meta"]["thresholds_px"]
    return {label: [100 * pose_auc(_errs(res["configs"][cfg], t))[0] for t in ts] for cfg, label in lines}, ts


def synthetic_by_category(results, rows=SYNTH_ROWS):
    """{label: {category: success %}} where success is a mean corner error of at most 5 px (MAGSAC++). `results` is a list of results
    dicts (SIFT and the learned configs come from different files)."""
    configs = {}
    for r in results:
        configs.update(r["configs"])
    out = {}
    for cfg, label in rows:
        recs = configs[cfg]
        out[label] = {c: 100 * float(np.mean([x["err_magsac"] <= 5.0 for x in recs if x["category"] == c])) for c in CATEGORIES}
    return out


def draw(md, synth_results, threshold, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []

    bars = rotated_bars(md, threshold)
    fig, ax = plt.subplots(figsize=(8.5, 3.9))
    y = np.arange(len(bars))[::-1]
    vals = [b[1] for b in bars]
    colors = ["#888888", "#c9c9c9", "#7fb2d9", "#1f6fb2", "#e0a458", "#d9822b"]
    ax.barh(y, vals, xerr=[[b[1] - b[2] for b in bars], [b[3] - b[1] for b in bars]], color=colors, capsize=3, ecolor="#444444")
    ax.set_yticks(y, [b[0] for b in bars])
    for yi, b in zip(y, bars):
        ax.text(b[3] + 1.2, yi, f"{b[1]:.1f}", va="center", fontsize=9)  # to the right of the interval, so the number is never under a whisker
    ax.set_xlabel("pose AUC@5 (%), higher is better; bars show the 95% bootstrap interval")
    ax.set_title(f"Randomly rotated second image, 60 fresh MegaDepth pairs (MAGSAC++ {threshold:g} px)", fontsize=10)
    ax.set_xlim(0, 75)
    fig.tight_layout()
    paths.append(out_dir / "rotated_fresh_auc5.png")
    fig.savefig(paths[-1], dpi=150)
    plt.close(fig)

    curves, ts = threshold_curves(md)
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for label, v in curves.items():
        ax.plot(ts, v, marker="o", label=label)
    ax.axvline(threshold, color="#999999", ls="--", lw=1)
    ax.set_ylim(5, 72)
    ax.text(threshold * 1.03, 0.03, "threshold fixed on\ndevelopment pairs", fontsize=8, va="bottom", color="#666666", transform=ax.get_xaxis_transform())
    ax.set_xscale("log", base=2)
    ax.set_xticks(ts, [f"{t:g}" for t in ts])
    ax.set_xlabel("MAGSAC++ inlier threshold (px)")
    ax.set_ylabel("pose AUC@5 (%)")
    ax.set_title("How much the pixel threshold matters (same 60 fresh pairs)", fontsize=10)
    ax.legend(fontsize=8, loc="upper center", ncol=2)
    fig.tight_layout()
    paths.append(out_dir / "threshold_sensitivity.png")
    fig.savefig(paths[-1], dpi=150)
    plt.close(fig)

    data = synthetic_by_category(synth_results)
    fig, ax = plt.subplots(figsize=(8, 5.0))
    w = 0.26
    x = np.arange(len(CATEGORIES))
    for i, (label, vals) in enumerate(data.items()):
        ax.bar(x + (i - 1) * w, [vals[c] for c in CATEGORIES], w, label=label)
    ax.set_xticks(x, CATEGORIES)
    ax.set_ylabel("pairs with corner error up to 5 px (%)")
    ax.set_ylim(0, 112)
    ax.set_title("Synthetic pairs with exact homographies (160 fresh pairs, 40 per category)", fontsize=10)
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=1, frameon=False)
    fig.tight_layout()
    paths.append(out_dir / "synthetic_by_category.png")
    fig.savefig(paths[-1], dpi=150)
    plt.close(fig)
    return paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", required=True, help="rotated MegaDepth results of the fresh pairs")
    ap.add_argument("--synth", nargs="+", required=True, help="synthetic results files (learned rows and the SIFT row may be in different files)")
    ap.add_argument("--threshold", type=float, default=0.25, help="shared MAGSAC++ threshold (the one chosen on the development pairs)")
    ap.add_argument("--out", default="results/figures")
    a = ap.parse_args()
    for p in draw(json.load(open(a.md)), [json.load(open(f)) for f in a.synth], a.threshold, a.out):
        print(p)


if __name__ == "__main__":
    main()
