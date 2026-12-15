"""Synthetic invariance benchmark: exact ground-truth homographies for scale, rotation, viewpoint and illumination.

Run:  python -m ssbench.bench_synth --per-source 6 --out results_synth.json
Report only:  python -m ssbench.bench_synth --report results_synth.json
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time
from collections import defaultdict

import cv2
import numpy as np

from . import synth
from .features import get_extractor
from .matching import LightGlueMatcher, match_ratio_mnn

SOURCES = ("astronaut", "coffee", "chelsea", "rocket", "camera")
LIGHTGLUE_EXTRACTORS = ("rootsift", "disk", "aliked")
RATIOS = (0.8, 0.9)
ESTIMATORS = ("ransac", "magsac")
HOMOGRAPHY_THRESH_PX = 3.0


def load_sources():
    import skimage.data as sd

    out = []
    for name in SOURCES:
        img = getattr(sd, name)()
        if img.ndim == 2:
            img = np.stack([img] * 3, axis=-1)
        out.append((name, np.ascontiguousarray(img[..., :3])))
    return out


def build_pairs(per_source: int, seed: int = 0):
    pairs = []
    for si, (src_name, img) in enumerate(load_sources()):
        for ci, cat in enumerate(synth.CATEGORIES):
            for k in range(per_source):
                rng = np.random.default_rng([seed, si, ci, k])
                img0, img1, H = synth.make_pair(img, cat, rng)
                pairs.append({"category": cat, "source": src_name, "img0": img0, "img1": img1, "H": H})
    return pairs


def _eval_matches(f0, f1, matches, pair):
    h, w = pair["img1"].shape[:2]
    n, n_ok, mean_res = synth.match_quality(f0.keypoints, f1.keypoints, matches, pair["H"], w, h)
    rec = {"n_matches": n, "n_correct": n_ok, "mean_res": [float(mean_res[0]), float(mean_res[1])]}
    h0, w0 = pair["img0"].shape[:2]
    for est in ESTIMATORS:
        if len(matches):
            H_est = synth.estimate_homography(f0.keypoints[matches[:, 0]], f1.keypoints[matches[:, 1]], HOMOGRAPHY_THRESH_PX, est)
        else:
            H_est = None
        rec[f"err_{est}"] = synth.corner_error(H_est, pair["H"], w0, h0)
    return rec


def to_original_coords(f, upscale: float):
    """Keypoints of an image enlarged by `upscale` (cv2.resize, pixel centres at integers) back in the original frame."""
    if upscale == 1:
        return f
    return dataclasses.replace(f, keypoints=((f.keypoints + 0.5) / upscale - 0.5).astype(np.float32))


def run(extractors, per_source, max_kpts, seed, out_path, upscale: float = 1.0):
    pairs = build_pairs(per_source, seed)
    print(f"{len(pairs)} pairs ({per_source} per source x {len(SOURCES)} sources x {len(synth.CATEGORIES)} categories)", flush=True)
    results = {"meta": {"per_source": per_source, "max_kpts": max_kpts, "seed": seed, "cv2": cv2.__version__,
                        "homography_thresh_px": HOMOGRAPHY_THRESH_PX, "upscale": upscale}, "configs": {}, "extract_time_s": {}, "repeatability": {}}
    for ext_name in extractors:
        ext = get_extractor(ext_name, max_kpts)
        feats, times = [], []
        for i, p in enumerate(pairs):
            i0, i1 = p["img0"], p["img1"]
            if upscale != 1:
                i0 = cv2.resize(i0, None, fx=upscale, fy=upscale, interpolation=cv2.INTER_CUBIC)
                i1 = cv2.resize(i1, None, fx=upscale, fy=upscale, interpolation=cv2.INTER_CUBIC)
            t = time.perf_counter()
            f0 = ext.extract(i0)
            f1 = ext.extract(i1)
            times.append((time.perf_counter() - t) / 2)
            feats.append((f0, f1))
            if i % 20 == 0:
                print(f"  [{ext_name}] extracted {i + 1}/{len(pairs)}", flush=True)
        results["extract_time_s"][ext_name] = float(np.mean(times))
        results["repeatability"][ext_name] = [
            {"category": p["category"], "rep": synth.repeatability(to_original_coords(f0, upscale).keypoints, to_original_coords(f1, upscale).keypoints, p["H"], *p["img1"].shape[1::-1]),
             "n0": len(f0), "n1": len(f1)} for p, (f0, f1) in zip(pairs, feats)]
        matchers = {f"ratio{r}": (lambda a, b, r=r: match_ratio_mnn(a.descriptors, b.descriptors, ratio=r)) for r in RATIOS}
        if ext_name in LIGHTGLUE_EXTRACTORS:
            lg = LightGlueMatcher({"rootsift": "sift"}.get(ext_name, ext_name))
            matchers["lightglue"] = lg.match
        for m_name, fn in matchers.items():
            cfg = f"{ext_name}+{m_name}"
            recs = []
            t0 = time.perf_counter()
            for p, (f0, f1) in zip(pairs, feats):
                matches = fn(f0, f1)
                rec = _eval_matches(to_original_coords(f0, upscale), to_original_coords(f1, upscale), matches, p)
                rec.update(category=p["category"], source=p["source"])
                recs.append(rec)
            results["configs"][cfg] = recs
            print(f"  [{cfg}] done in {time.perf_counter() - t0:.0f}s", flush=True)
            with open(out_path, "w") as f:
                json.dump(results, f)
    return results


# ----------------------------------------------------------------------------- reporting


def _acc(errs, t=5.0):
    errs = np.asarray(errs, dtype=float)
    return float((errs <= t).mean()) if len(errs) else float("nan")


def _acc_ci(errs, t=5.0, n_boot=1000, seed=0):
    errs = np.asarray(errs, dtype=float)
    ind = (errs <= t).astype(float)
    rng = np.random.default_rng(seed)
    boots = [ind[rng.integers(0, len(ind), len(ind))].mean() for _ in range(n_boot)]
    return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def summarize(results, est="magsac", t=5.0) -> str:
    cats = synth.CATEGORIES
    lines = [f"Homography accuracy: share of pairs with mean corner error <= {t:g} px, {est} at {results['meta']['homography_thresh_px']:g} px threshold.",
             "", "| config | overall [95% CI] | " + " | ".join(cats) + " | precision | matches |", "|---|---|" + "---|" * len(cats) + "---|---|"]
    rows = []
    for cfg, recs in results["configs"].items():
        errs = [r[f"err_{est}"] for r in recs]
        lo, hi = _acc_ci(errs, t)
        by_cat = defaultdict(list)
        for r in recs:
            by_cat[r["category"]].append(r[f"err_{est}"])
        have = [r for r in recs if r["n_matches"] > 0]
        prec = np.mean([r["n_correct"] / r["n_matches"] for r in have]) if have else 0.0
        rows.append((_acc(errs, t), cfg, lo, hi, [_acc(by_cat[c], t) for c in cats], prec, np.mean([r["n_matches"] for r in recs])))
    for acc, cfg, lo, hi, cat_accs, prec, nm in sorted(rows, reverse=True):
        lines.append(f"| {cfg} | {100 * acc:.0f} [{100 * lo:.0f}-{100 * hi:.0f}] | " + " | ".join(f"{100 * a:.0f}" for a in cat_accs)
                     + f" | {100 * prec:.0f}% | {nm:.0f} |")
    lines += ["", "Detector repeatability at 3 px (mutual nearest neighbours among co-visible keypoints), mean over pairs, and extraction time per image:", "",
              "| extractor | " + " | ".join(cats) + " | s/img |", "|---|" + "---|" * len(cats) + "---|"]
    for ext, recs in results["repeatability"].items():
        by_cat = defaultdict(list)
        for r in recs:
            by_cat[r["category"]].append(r["rep"])
        lines.append(f"| {ext} | " + " | ".join(f"{100 * np.mean(by_cat[c]):.0f}%" for c in cats) + f" | {results['extract_time_s'][ext]:.2f} |")
    return "\n".join(lines)


def restrict(res, per_source):
    """Keep the first `per_source` pairs of every (source, category) cell. Pairs are stored in (source, category, k) order
    and pair k of a cell does not depend on the per-source count, so this selects exactly the pairs a smaller run would use."""
    big = res["meta"]["per_source"]
    if per_source >= big:
        return res
    keep = lambda recs: [r for i, r in enumerate(recs) if i % big < per_source]
    out = dict(res)
    out["meta"] = dict(res["meta"], per_source=per_source)
    out["configs"] = {k: keep(v) for k, v in res["configs"].items()}
    out["repeatability"] = {k: keep(v) for k, v in res["repeatability"].items()}
    return out


def merge(parts):
    """Combine result files. Runs with different per-source counts are cut down to the smallest, so every row uses the same pairs."""
    if len({p["meta"]["seed"] for p in parts}) != 1:
        raise ValueError("cannot merge runs with different seeds")
    n = min(p["meta"]["per_source"] for p in parts)
    parts = [restrict(p, n) for p in parts]
    base = parts[0]
    for p in parts[1:]:
        base["configs"].update(p["configs"])
        base["extract_time_s"].update(p["extract_time_s"])
        base["repeatability"].update(p["repeatability"])
    return base


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extractors", nargs="+", default=["sift", "rootsift", "disk", "aliked"])
    ap.add_argument("--per-source", type=int, default=6)
    ap.add_argument("--max-kpts", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--upscale", type=float, default=1.0, help="enlarge both images before extraction (learned models are trained on larger images)")
    ap.add_argument("--out", default="results_synth.json")
    ap.add_argument("--report", nargs="+", default=None, help="print tables from existing results files (merged) and exit")
    args = ap.parse_args()
    if args.report:
        res = merge([json.load(open(p)) for p in args.report])
        for est, t in (("magsac", 5.0), ("magsac", 2.0), ("ransac", 5.0)):
            print(summarize(res, est, t))
            print()
        return
    res = run(args.extractors, args.per_source, args.max_kpts, args.seed, args.out, args.upscale)
    print(summarize(res, "magsac"))


if __name__ == "__main__":
    main()
