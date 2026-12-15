"""Rotated-pair benchmarks: the second image is rotated in the image plane, full circle.

For every learned extractor three modes are measured:
  upright  the second image is not rotated (what the model was built for)
  plain    the second image is rotated by a random angle in [-180, 180], matched as is
  tta4     same rotated image, but described at 4 rotations (0, 90, 180, 270 degrees on top) and the variant with the most
           matches is kept (rotation_tta.py)
SIFT and RootSIFT are rotation invariant, so for them plain is the fair baseline and tta4 is not run.

MegaDepth-1500 (relative pose AUC):
  python -m ssbench.bench_rotated megadepth --n-pairs 60 --max-side 640 --extractors sift aliked aliked_rot alikedft_rot2
Synthetic homography pairs (accuracy at 5 px corner error):
  python -m ssbench.bench_rotated synth --per-source 6 --extractors sift aliked aliked_rot alikedft_rot2

Poses and homographies are always evaluated in the frame of the original, unrotated second image, so ground truth is unchanged.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import synth
from .bench_synth import _acc, _acc_ci, _eval_matches, build_pairs
from .data import find_pairs_file, load_pairs, scale_intrinsics, subsample
from .features import get_extractor, load_image
from .geometry import pair_pose_error
from .matching import LightGlueMatcher, lightglue_family, match_ratio_mnn
from .metrics import bootstrap_auc, pose_auc
from .rotation_tta import extract_variants, match_best_variant, search_pair

THRESHOLDS_PX = (0.5, 1.0, 2.0)
INVARIANT = ("sift", "rootsift")
SIM_SCALES = (1.0, 0.71, 0.5, 0.35, 0.25)  # shrink factors tried on either image; 2 to 4x zooms need 0.5 to 0.25


def wrap_angle(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def correct_variant(base_angle: float, n_rot: int = 4) -> int:
    """Index of the variant whose total rotation relative to the first image is smallest."""
    return int(np.argmin([abs(wrap_angle(base_angle + k * 360.0 / n_rot)) for k in range(n_rot)]))


def matcher_table(ext_name: str, lg_cache: dict) -> dict:
    """name -> function(f0, f1) returning match indices."""
    if ext_name in INVARIANT:
        return {"ratio0.8": lambda a, b: match_ratio_mnn(a.descriptors, b.descriptors, ratio=0.8)}
    out = {"ratio0.9": lambda a, b: match_ratio_mnn(a.descriptors, b.descriptors, ratio=0.9)}
    fam = lightglue_family(ext_name)
    if fam is not None:
        if fam not in lg_cache:
            lg_cache[fam] = LightGlueMatcher(fam)
        out["lightglue"] = lg_cache[fam].match
    return out


def modes_for(ext_name: str):
    return ("plain",) if ext_name in INVARIANT else ("upright", "plain", "tta4")


def select_modes(ext_name: str, requested=None):
    """The requested modes that the extractor supports, in the extractor's own order; all of them when nothing is requested.
    A rotation-invariant extractor (SIFT) only ever runs "plain", so asking for "tta4" alone leaves it with nothing and it is skipped."""
    allowed = modes_for(ext_name)
    return allowed if not requested else tuple(m for m in allowed if m in requested)


def evaluate_pair(ext, ext_name, f0, img1, theta, matchers, score_fn, modes=None, img0=None):
    """Yield (config, record) for every mode and matcher of one extractor on one pair. score_fn(f0, f1_orig, matches) -> dict.

    `modes` defaults to modes_for(ext_name). theta is the rotation applied to img1 (degrees); a pair that already carries its own
    relative rotation passes theta=None, which skips the check of whether the right rotation was picked."""
    cache = {}
    for mode in modes or modes_for(ext_name):
        if mode == "sim":  # joint rotation and scale search, selected with cheap ratio-test match counts
            a_vars = cache.setdefault("a_sim", extract_variants(ext, img0, 0.0, 1, SIM_SCALES))
            b_vars = cache.setdefault("b_sim", extract_variants(ext, img1, theta or 0.0, 4, SIM_SCALES))
            a, b, counts = cache.setdefault("sim_choice", search_pair(a_vars, b_vars, matchers["ratio0.9"]))
            for mname, fn in matchers.items():
                matches = fn(a.f_rot, b.f_rot)
                rec = score_fn(a.f_orig, b.f_orig, matches)
                rec["n_matches"] = int(len(matches))
                rec["chosen"] = [a.scale, b.scale, b.angle]
                yield f"{ext_name}+{mname}+sim", rec
            continue
        if mode == "upright":
            variants = cache.setdefault("up", extract_variants(ext, img1, 0.0, 1))
        elif mode == "plain":
            variants = cache.setdefault("plain", extract_variants(ext, img1, theta or 0.0, 1))
        else:
            variants = cache.setdefault("tta4", extract_variants(ext, img1, theta or 0.0, 4))
        for mname, fn in matchers.items():
            matches, chosen, counts = match_best_variant(f0, variants, fn)
            rec = score_fn(f0, chosen.f_orig, matches)
            rec["n_matches"] = int(len(matches))
            if mode == "tta4" and theta is not None:
                rec["picked_correct"] = bool(variants.index(chosen) == correct_variant(theta))
            yield f"{ext_name}+{mname}+{mode}", rec


# ----------------------------------------------------------------------------- MegaDepth


def run_megadepth(root, extractors, n_pairs, max_side, max_kpts, seed, out_path, modes=None):
    root = Path(root)
    pairs = subsample(load_pairs(find_pairs_file(root)), n_pairs, seed)
    exts = {e: get_extractor(e, max_kpts) for e in extractors}
    lg_cache = {}
    matchers = {e: matcher_table(e, lg_cache) for e in extractors}
    thetas = [float(np.random.default_rng([seed, 99, i]).uniform(-180, 180)) for i in range(len(pairs))]
    res = {"meta": {"n_pairs": len(pairs), "max_side": max_side, "max_kpts": max_kpts, "seed": seed, "thresholds_px": list(THRESHOLDS_PX),
                    "thetas": thetas, "names": [[p.name0, p.name1] for p in pairs]}, "configs": {}}
    feat_cache = {}
    t0 = time.perf_counter()
    for i, (p, theta) in enumerate(zip(pairs, thetas)):
        img0, s0 = load_image(root / "images" / p.name0, max_side)
        img1, s1 = load_image(root / "images" / p.name1, max_side)
        K0, K1 = scale_intrinsics(p.K0, s0), scale_intrinsics(p.K1, s1)
        for e in extractors:
            key = (e, p.name0)
            if key not in feat_cache:
                feat_cache[key] = exts[e].extract(img0)
            f0 = feat_cache[key]

            def score(f0_, f1o, m, p=p, K0=K0, K1=K1):
                k0, k1 = f0_.keypoints[m[:, 0]], f1o.keypoints[m[:, 1]]
                return {"err": {str(t): pair_pose_error(p.T_0to1, k0, k1, K0, K1, t, "magsac") for t in THRESHOLDS_PX}}

            e_modes = select_modes(e, modes)
            for cfg, rec in evaluate_pair(exts[e], e, f0, img1, theta, matchers[e], score, e_modes):
                res["configs"].setdefault(cfg, []).append(rec)
        if i % 5 == 0 or i == len(pairs) - 1:
            print(f"  pair {i + 1}/{len(pairs)}  {time.perf_counter() - t0:.0f}s", flush=True)
            json.dump(res, open(out_path, "w"))
    json.dump(res, open(out_path, "w"))
    return res


def summarize_megadepth(res) -> str:
    rows = []
    for cfg, recs in res["configs"].items():
        best = None
        for t in res["meta"]["thresholds_px"]:
            errs = [r["err"][str(t)] for r in recs]
            auc = pose_auc(errs)
            if best is None or np.mean(auc) > np.mean(best[1]):
                best = (t, auc, errs)
        ci = bootstrap_auc(best[2], n_boot=500)[5]
        pick = [r["picked_correct"] for r in recs if "picked_correct" in r]
        rows.append((cfg, best[0], best[1], ci, np.mean([r["n_matches"] for r in recs]), np.mean(pick) if pick else None))
    order = {"upright": 0, "plain": 1, "tta4": 2}
    rows.sort(key=lambda r: (r[0].split("+")[0], r[0].split("+")[1], order[r[0].split("+")[2]]))
    lines = [f"MegaDepth-1500 subset, {res['meta']['n_pairs']} pairs, long side {res['meta']['max_side']}, {res['meta']['max_kpts']} keypoints, MAGSAC++. "
             "Second image rotated by a random angle in [-180, 180] (plain, tta4) or not at all (upright). AUC in %; each row uses its best "
             "of the pixel thresholds (tuned on the test pairs, for every row alike).", "",
             "| config | thr px | AUC@5 [95% CI] | AUC@10 | AUC@20 | matches | rotation picked right |", "|---|---|---|---|---|---|---|"]
    for cfg, t, auc, (_, lo, hi), nm, pk in rows:
        lines.append(f"| {cfg} | {t:g} | {100 * auc[0]:.1f} [{100 * lo:.1f}-{100 * hi:.1f}] | {100 * auc[1]:.1f} | {100 * auc[2]:.1f} | {nm:.0f} | "
                     + (f"{100 * pk:.0f}%" if pk is not None else "") + " |")
    return "\n".join(lines)


# ----------------------------------------------------------------------------- synthetic


def run_synth(extractors, per_source, max_kpts, seed, out_path, categories=None, modes=None):
    pairs = build_pairs(per_source, seed)
    if categories:
        pairs = [p for p in pairs if p["category"] in categories]
    exts = {e: get_extractor(e, max_kpts) for e in extractors}
    lg_cache = {}
    matchers = {e: matcher_table(e, lg_cache) for e in extractors}
    res = {"meta": {"per_source": per_source, "max_kpts": max_kpts, "seed": seed, "n_pairs": len(pairs)}, "configs": {}}
    t0 = time.perf_counter()
    for i, p in enumerate(pairs):
        for e in extractors:
            f0 = exts[e].extract(p["img0"])

            def score(f0_, f1o, m, p=p):
                return _eval_matches(f0_, f1o, m, p)

            # synthetic pairs already carry their own relative rotation, so the second image is taken as it is
            e_modes = tuple(m for m in (modes or modes_for(e)) if m != "upright" and (m in modes_for(e) or m == "sim" and e not in INVARIANT))
            for cfg, rec in evaluate_pair(exts[e], e, f0, p["img1"], None, matchers[e], score, e_modes, img0=p["img0"]):
                rec.update(category=p["category"], source=p["source"])
                res["configs"].setdefault(cfg, []).append(rec)
        if i % 10 == 0 or i == len(pairs) - 1:
            print(f"  pair {i + 1}/{len(pairs)}  {time.perf_counter() - t0:.0f}s", flush=True)
            json.dump(res, open(out_path, "w"))
    json.dump(res, open(out_path, "w"))
    return res


def summarize_synth(res, t=5.0) -> str:
    cats = list(dict.fromkeys(r["category"] for recs in res["configs"].values() for r in recs))
    lines = [f"Synthetic pairs ({res['meta']['n_pairs']}): share of pairs with mean corner error <= {t:g} px (MAGSAC++, 3 px threshold).", "",
             "| config | overall [95% CI] | " + " | ".join(cats) + " | rotation picked right |", "|---|---|" + "---|" * len(cats) + "---|"]
    rows = []
    for cfg, recs in res["configs"].items():
        errs = [r["err_magsac"] for r in recs]
        lo, hi = _acc_ci(errs, t)
        by = defaultdict(list)
        for r in recs:
            by[r["category"]].append(r["err_magsac"])
        pick = [r["picked_correct"] for r in recs if "picked_correct" in r]
        rows.append((_acc(errs, t), cfg, lo, hi, [_acc(by[c], t) for c in cats], np.mean(pick) if pick else None))
    for acc, cfg, lo, hi, ca, pk in sorted(rows, reverse=True):
        lines.append(f"| {cfg} | {100 * acc:.0f} [{100 * lo:.0f}-{100 * hi:.0f}] | " + " | ".join(f"{100 * a:.0f}" for a in ca)
                     + " | " + (f"{100 * pk:.0f}%" if pk is not None else "") + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("megadepth")
    m.add_argument("--root", default="/home/claude/data/mdl1500/extract/megadepth1500")
    m.add_argument("--extractors", nargs="+", required=True)
    m.add_argument("--n-pairs", type=int, default=60)
    m.add_argument("--max-side", type=int, default=640)
    m.add_argument("--max-kpts", type=int, default=2048)
    m.add_argument("--seed", type=int, default=0)
    m.add_argument("--modes", nargs="+", default=None, choices=["upright", "plain", "tta4"], help="default: all")
    m.add_argument("--out", default="results_rotated_md.json")
    s = sub.add_parser("synth")
    s.add_argument("--extractors", nargs="+", required=True)
    s.add_argument("--per-source", type=int, default=6)
    s.add_argument("--max-kpts", type=int, default=2048)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--categories", nargs="+", default=None)
    s.add_argument("--modes", nargs="+", default=None, choices=["plain", "tta4", "sim"], help="default: plain and tta4 (sim adds the joint rotation and scale search)")
    s.add_argument("--out", default="results_rotated_synth.json")
    for q in (m, s):
        q.add_argument("--report", default=None, help="print the table of an existing results file and exit")
    a = ap.parse_args()
    if a.cmd == "megadepth":
        res = json.load(open(a.report)) if a.report else run_megadepth(a.root, a.extractors, a.n_pairs, a.max_side, a.max_kpts, a.seed, a.out, a.modes)
        print(summarize_megadepth(res))
    else:
        res = json.load(open(a.report)) if a.report else run_synth(a.extractors, a.per_source, a.max_kpts, a.seed, a.out, a.categories, a.modes)
        print(summarize_synth(res))


if __name__ == "__main__":
    main()
