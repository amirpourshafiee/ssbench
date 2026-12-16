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


def main_final(argv=None):
    from .bench_rotated import merge_results, merge_synth

    ap = argparse.ArgumentParser(description="README front-page figures")
    ap.add_argument("--md", nargs="+", required=True, help="rotated MegaDepth fresh-pair results (merged; same pairs)")
    ap.add_argument("--synth", nargs="+", required=True, help="synthetic scale-category results (merged; same pairs)")
    ap.add_argument("--out", default="results/figures")
    a = ap.parse_args(argv)
    md = merge_results([json.load(open(f)) for f in a.md])
    sy = merge_synth([json.load(open(f)) for f in a.synth])
    for p in draw_final(md, sy, a.out):
        print(p)


def main():
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "final":
        return main_final(sys.argv[2:])
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", required=True, help="rotated MegaDepth results of the fresh pairs")
    ap.add_argument("--synth", nargs="+", required=True, help="synthetic results files (learned rows and the SIFT row may be in different files)")
    ap.add_argument("--threshold", type=float, default=0.25, help="shared MAGSAC++ threshold (the one chosen on the development pairs)")
    ap.add_argument("--out", default="results/figures")
    a = ap.parse_args()
    for p in draw(json.load(open(a.md)), [json.load(open(f)) for f in a.synth], a.threshold, a.out):
        print(p)



# ----------------------------------------------------------------------------- final figures (README front page)

FAMILY_COLOR = {"aliked": "#257de0", "sift": "#f47230", "authors": "#00b894", "v3": "#f2a600"}  # dataviz default slots 1-4, validated
FAMILY_NAME = {"aliked": "stock ALIKED", "sift": "SIFT", "authors": "authors' rotation weights", "v3": "v3 (this repo)"}
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
V3 = "alikedhyb_aliked_rot__alikedft_rot5"
FINAL_BARS = [
    ("sift+ratio0.8+plain", "SIFT + ratio test", "sift"),
    ("aliked+lightglue+plain", "ALIKED, no rotation handling", "aliked"),
    ("aliked+lightglue+tta4", "ALIKED + 4x rotation search", "aliked"),
    ("aliked_rot+lightglue+tta4", "authors' weights + 4x search", "authors"),
    ("aliked_rot+lightglue+steer2", "authors' weights + steer2 (2 passes)", "authors"),
    (f"{V3}+lightglue+tta4", "v3 + 4x search", "v3"),
    (f"{V3}+lightglue+steer2", "v3 + steer2 (2 passes)", "v3"),
]
FINAL_DIFFS = [
    ("Against SIFT", f"{V3}+lightglue+tta4", "sift+ratio0.8+plain", "v3 + search vs SIFT"),
    ("Against SIFT", "aliked_rot+lightglue+tta4", "sift+ratio0.8+plain", "authors' weights + search vs SIFT"),
    ("Rotation handling", "aliked+lightglue+tta4", "aliked+lightglue+plain", "4x search vs none (stock ALIKED)"),
    ("Rotation handling", f"{V3}+lightglue+steer2", f"{V3}+lightglue+tta4", "steer2 vs 4x search (v3)"),
    ("Rotation handling", "aliked_rot+lightglue+steer2", "aliked_rot+lightglue+tta4", "steer2 vs 4x search (authors')"),
    ("This repo vs the authors", f"{V3}+lightglue+tta4", "aliked_rot+lightglue+tta4", "v3 descriptor vs authors' (both search)"),
    ("Did not help", "alikedzig_full__alikedft_rot5+lightglue+tta4", f"{V3}+lightglue+tta4", "Ziggurat detector vs stock (round 5)"),
    ("Did not help", f"{V3}+lightglue+tta4+refG", f"{V3}+lightglue+tta4", "patch refinement vs none (round 6)"),
]
SCALE_BARS = [
    ("sift+ratio0.8+plain", "SIFT + ratio test", "sift"),
    ("aliked+lightglue+tta4", "ALIKED + LightGlue", "aliked"),
    ("alikedms_aliked+ratio0.9+tta4", "ALIKED pyramid + ratio test", "aliked"),
    ("aliked_rot+lightglue+tta4", "authors' weights + LightGlue", "authors"),
    (f"{V3}+lightglue+tta4", "v3 + LightGlue", "v3"),
    (f"{V3}+ratio0.9+tta4", "v3 + ratio test", "v3"),
]


def final_bar_rows(md, threshold=0.25, bars=FINAL_BARS, n_boot=2000):
    out = []
    for cfg, label, fam in bars:
        e = _errs(md["configs"][cfg], threshold)
        _, lo, hi = bootstrap_auc(e, n_boot=n_boot)[5]
        out.append((label, fam, 100 * pose_auc(e)[0], 100 * lo, 100 * hi))
    return out


def final_diff_rows(md, threshold=0.25, diffs=FINAL_DIFFS, n_boot=2000):
    from .analysis import paired_bootstrap_diff

    out = []
    for group, a, b, label in diffs:
        d, lo, hi = paired_bootstrap_diff(_errs(md["configs"][a], threshold), _errs(md["configs"][b], threshold), n_boot=n_boot)
        out.append((group, label, 100 * d, 100 * lo, 100 * hi))
    return out


def scale_rows(synth, bars=SCALE_BARS, n_boot=4000, seed=0, t=5.0):
    rng = np.random.default_rng(seed)
    out = []
    for cfg, label, fam in bars:
        x = np.array([r["err_magsac"] <= t for r in synth["configs"][cfg] if r["category"] == "scale"], float)
        bs = x[rng.integers(0, len(x), (n_boot, len(x)))].mean(1)
        out.append((label, fam, 100 * x.mean(), 100 * np.percentile(bs, 2.5), 100 * np.percentile(bs, 97.5)))
    return out


def _style(ax):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#c2c2c2")
    ax.tick_params(colors=INK2, length=0)
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def _hbars(ax, rows, xlabel, xmax):
    y = np.arange(len(rows))[::-1]
    for yi, (label, fam, v, lo, hi) in zip(y, rows):
        ax.barh(yi, v, height=0.62, color=FAMILY_COLOR[fam], edgecolor="white", linewidth=2)
        ax.plot([lo, hi], [yi, yi], color=INK, lw=1.2)
        ax.plot([lo, lo], [yi - 0.12, yi + 0.12], color=INK, lw=1.2)
        ax.plot([hi, hi], [yi - 0.12, yi + 0.12], color=INK, lw=1.2)
        ax.text(hi + 1.2, yi, f"{v:.1f}", va="center", fontsize=9, color=INK)
    ax.set_yticks(y, [r[0] for r in rows], color=INK, fontsize=9)
    ax.set_xlim(0, xmax)
    ax.set_xlabel(xlabel, color=INK2, fontsize=9)
    _style(ax)
    fams = list(dict.fromkeys(r[1] for r in rows))
    from matplotlib.patches import Patch

    ax.legend([Patch(color=FAMILY_COLOR[f]) for f in fams], [FAMILY_NAME[f] for f in fams], fontsize=8, frameon=False,
              loc="upper center", bbox_to_anchor=(0.4, -0.16), ncol=len(fams), labelcolor=INK2)


def draw_final(md, synth, out_dir, threshold=0.25):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []

    rows = final_bar_rows(md, threshold)
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    _hbars(ax, rows, "pose AUC@5 (%), whiskers: 95% bootstrap interval", 80)
    up = 100 * pose_auc(_errs(md["configs"]["aliked+lightglue+upright"], threshold))[0]
    ax.axvline(up, color=INK2, ls="--", lw=1)
    ax.text(up + 0.8, len(rows) - 1.35, f"stock ALIKED\non the unrotated\npair: {up:.1f}", fontsize=8, color=INK2, va="bottom")
    ax.set_title("Second image rotated at random: 60 fresh MegaDepth-1500 pairs (LightGlue unless named)", fontsize=10, color=INK, loc="left")
    fig.tight_layout()
    paths.append(out_dir / "final_rotated_auc5.png")
    fig.savefig(paths[-1], dpi=150)
    plt.close(fig)

    drows = final_diff_rows(md, threshold)
    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    labels, ys, items, pos, prev = [], [], [], 0.0, None
    for r in drows:  # a heading row before each group
        if r[0] != prev:
            labels.append(r[0]); ys.append(-pos); pos += 1; prev = r[0]
        labels.append(r[1]); ys.append(-pos); items.append((-pos,) + r); pos += 1
    for yi, g, label, d, lo, hi in items:
        sep = lo > 0 or hi < 0
        ax.plot([lo, hi], [yi, yi], color=INK if sep else INK2, lw=2 if sep else 1.2)
        ax.plot(d, yi, "o", ms=7, color=INK if sep else "white", mec=INK if sep else INK2, mew=1.5)
        ax.text(46, yi, f"{d:+.1f} [{lo:+.1f}, {hi:+.1f}]", va="center", fontsize=8.5, color=INK)
    ax.axvline(0, color="#c2c2c2", lw=1)
    ax.set_yticks(ys, labels, fontsize=9, color=INK)
    heads = {r[0] for r in drows}
    for t in ax.get_yticklabels():
        if t.get_text() in heads:
            t.set_fontweight("bold"); t.set_color(INK2)
    ax.set_ylim(-pos + 0.4, 0.6)
    ax.set_xlim(-25, 68)
    ax.set_xlabel("difference in pose AUC@5 (points), same 60 pairs; filled = interval excludes zero", color=INK2, fontsize=9)
    _style(ax)
    ax.set_title("What each change is worth (paired bootstrap, 95% intervals)", fontsize=10, color=INK, loc="left")
    fig.tight_layout()
    paths.append(out_dir / "final_paired_differences.png")
    fig.savefig(paths[-1], dpi=150)
    plt.close(fig)

    srows = scale_rows(synth)
    fig, ax = plt.subplots(figsize=(8.6, 3.9))
    _hbars(ax, srows, "pairs with corner error up to 5 px (%), whiskers: 95% bootstrap interval", 112)
    ax.set_title("Large zoom (synthetic pairs zoomed 2x to 4x in or out, 40 pairs): SIFT still wins", fontsize=10, color=INK, loc="left")
    fig.tight_layout()
    paths.append(out_dir / "final_scale.png")
    fig.savefig(paths[-1], dpi=150)
    plt.close(fig)
    return paths


if __name__ == "__main__":
    main()
