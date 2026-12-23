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

import cv2
import numpy as np

from . import synth
from .bench_synth import _acc, _acc_ci, _eval_matches, build_pairs
from .data import find_pairs_file, load_pairs, scale_intrinsics, subsample
from .features import get_extractor, load_image
from .geometry import pair_pose_error
from .matching import LightGlueMatcher, lightglue_family, match_ratio_mnn
from .metrics import bootstrap_auc, pose_auc
from .rotation_tta import extract_variants, match_best_variant, rotate_image, search_pair

THRESHOLDS_PX = (0.125, 0.25, 0.5, 1.0, 2.0)  # MAGSAC++ inlier thresholds in pixels (of the resized image)
INVARIANT = ("sift", "rootsift", "dash")
INVARIANT_RATIO = {"dash": 0.9}  # chosen on DASH development pairs; the others keep Lowe's 0.8
SIM_SCALES = (1.0, 0.71, 0.5, 0.35, 0.25)  # shrink factors tried on either image; 2 to 4x zooms need 0.5 to 0.25


def wrap_angle(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def correct_variant(base_angle: float, n_rot: int = 4) -> int:
    """Index of the variant whose total rotation relative to the first image is smallest."""
    return int(np.argmin([abs(wrap_angle(base_angle + k * 360.0 / n_rot)) for k in range(n_rot)]))


def matcher_table(ext_name: str, lg_cache: dict) -> dict:
    """name -> function(f0, f1) returning match indices."""
    if ext_name in INVARIANT:
        r = INVARIANT_RATIO.get(ext_name, 0.8)
        return {f"ratio{r}": lambda a, b: match_ratio_mnn(a.descriptors, b.descriptors, ratio=r)}
    out = {"ratio0.9": lambda a, b: match_ratio_mnn(a.descriptors, b.descriptors, ratio=0.9)}
    fam = lightglue_family(ext_name)
    if fam is not None:
        if fam not in lg_cache:
            lg_cache[fam] = LightGlueMatcher(fam)
        out["lightglue"] = lg_cache[fam].match
    return out


def modes_for(ext_name: str):
    return ("plain",) if ext_name in INVARIANT else ("upright", "plain", "tta4")


OPTIONAL_MODES = ("steer", "steer2")  # run only when asked for: needs a fitted steerer file for the extractor


def select_modes(ext_name: str, requested=None):
    """The requested modes that the extractor supports, in the extractor's own order; the default modes when nothing is requested.
    A rotation-invariant extractor (SIFT) only ever runs "plain", so asking for "tta4" alone leaves it with nothing and it is skipped."""
    allowed = modes_for(ext_name)
    if not requested:
        return allowed
    extra = () if ext_name in INVARIANT else OPTIONAL_MODES
    return tuple(m for m in allowed + extra if m in requested)


def refined_records(f0, f1o, matches, img0, img1, theta, score_fn, refiners):
    """(name, record) per refiner: matched keypoints of the second image are refined in the image as the system sees it (img1
    rotated by theta), then mapped back to img1's frame for scoring. The matches themselves are unchanged."""
    from dataclasses import replace

    from .refine import SETTINGS, refine_matches

    if not refiners or img0 is None or len(matches) == 0:
        return []
    B, M = rotate_image(img1, theta) if theta is not None else (img1, np.array([[1.0, 0, 0], [0, 1.0, 0]]))
    Minv = cv2.invertAffineTransform(M)
    ka = f0.keypoints[matches[:, 0]]
    kb = f1o.keypoints[matches[:, 1]] @ M[:, :2].T + M[:, 2]
    out = []
    for name in refiners:
        kb_ref, moved = refine_matches(img0, B, ka, kb, **SETTINGS[name])
        kp = f1o.keypoints.copy()
        kp[matches[:, 1]] = kb_ref @ Minv[:, :2].T + Minv[:, 2]
        rec = score_fn(f0, replace(f1o, keypoints=kp), matches)
        rec["n_matches"], rec["moved"] = int(len(matches)), float(moved.mean())
        out.append((name, rec))
    return out


def evaluate_pair(ext, ext_name, f0, img1, theta, matchers, score_fn, modes=None, img0=None, refiners=()):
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
        if mode == "steer":  # one extraction, four rotation candidates made by steering the descriptors
            from .steerer import load_for, steered_variants

            plain = cache.setdefault("plain", extract_variants(ext, img1, theta or 0.0, 1))
            variants = cache.setdefault("steer", steered_variants(plain[0], load_for(ext_name)))
        elif mode == "steer2":  # steer only to choose the rotation, then describe the image once more at that rotation
            from .steerer import load_for, steered_variants

            plain = cache.setdefault("plain", extract_variants(ext, img1, theta or 0.0, 1))
            if "steer2" not in cache:
                cands = steered_variants(plain[0], load_for(ext_name))
                _, chosen, _ = match_best_variant(f0, cands, matchers.get("ratio0.9", next(iter(matchers.values()))))
                k = cands.index(chosen)
                cache["steer2"] = (plain if k == 0 else extract_variants(ext, img1, (theta or 0.0) + 90.0 * k, 1), k)
            variants, steer_k = cache["steer2"]
        elif mode == "upright":
            variants = cache.setdefault("up", extract_variants(ext, img1, 0.0, 1))
        elif mode == "plain":
            variants = cache.setdefault("plain", extract_variants(ext, img1, theta or 0.0, 1))
        else:
            variants = cache.setdefault("tta4", extract_variants(ext, img1, theta or 0.0, 4))
        for mname, fn in matchers.items():
            matches, chosen, counts = match_best_variant(f0, variants, fn)
            rec = score_fn(f0, chosen.f_orig, matches)
            rec["n_matches"] = int(len(matches))
            if mode in ("tta4", "steer") and theta is not None:
                rec["picked_correct"] = bool(variants.index(chosen) == correct_variant(theta))
            if mode == "steer2" and theta is not None:
                rec["picked_correct"] = bool(steer_k == correct_variant(theta))
            yield f"{ext_name}+{mname}+{mode}", rec
            for rname, rrec in refined_records(f0, chosen.f_orig, matches, img0, img1, theta, score_fn, refiners):
                yield f"{ext_name}+{mname}+{mode}+{rname}", rrec


# ----------------------------------------------------------------------------- MegaDepth


def used_pair_names(results_path):
    """The (name0, name1) pairs a results file was run on, so a later evaluation can leave them out."""
    return {tuple(n) for n in json.load(open(results_path))["meta"]["names"]}


def merge_results(results: list) -> dict:
    """Combine MegaDepth results files made on the same pairs and rotation angles (configs from later files are added). Refuses
    files from different pairs or angles, since a paired comparison across them would be meaningless."""
    if len(results) == 1:
        return results[0]
    out = {"meta": dict(results[0]["meta"]), "configs": {}}
    for r in results:
        if r["meta"]["names"] != out["meta"]["names"] or r["meta"]["thetas"] != out["meta"]["thetas"]:
            raise ValueError("results were made on different pairs or rotation angles; they cannot be merged")
        if r["meta"]["thresholds_px"] != out["meta"]["thresholds_px"]:
            raise ValueError("results use different threshold grids")
        out["configs"].update(r["configs"])
    return out


def sample_pairs(all_pairs, n_pairs, seed, exclude=None):
    """A reproducible sample that never contains a pair of `exclude` (the pairs used to choose settings)."""
    keep = [p for p in all_pairs if (p.name0, p.name1) not in (exclude or set())]
    return subsample(keep, n_pairs, seed)


def resume_state(out_path, names, extractors):
    """(partial results, number of pairs already done) from an interrupted run, or (None, 0). Refuses a file from a different run:
    the pair list and the extractors must match, otherwise appending would silently mix two experiments."""
    f = Path(out_path)
    if not f.exists():
        return None, 0
    res = json.load(open(f))
    if [list(n) for n in res["meta"]["names"]] != [list(n) for n in names]:
        raise ValueError(f"{out_path} was made on a different list of pairs; delete it or use another --out")
    seen = {c.split("+")[0] for c in res["configs"]}
    if not seen <= set(extractors):
        raise ValueError(f"{out_path} holds extractors {sorted(seen - set(extractors))} that this run does not")
    done = min((len(v) for v in res["configs"].values()), default=0)
    for c, v in res["configs"].items():  # a pair interrupted halfway leaves some configs one record longer: cut back to the common length
        del v[done:]
    return res, done


def run_megadepth(root, extractors, n_pairs, max_side, max_kpts, seed, out_path, modes=None, exclude=None, resume=False, refiners=()):
    root = Path(root)
    pairs = sample_pairs(load_pairs(find_pairs_file(root)), n_pairs, seed, exclude)
    exts = {e: get_extractor(e, max_kpts) for e in extractors}
    lg_cache = {}
    matchers = {e: matcher_table(e, lg_cache) for e in extractors}
    thetas = [float(np.random.default_rng([seed, 99, i]).uniform(-180, 180)) for i in range(len(pairs))]
    res = {"meta": {"n_pairs": len(pairs), "max_side": max_side, "max_kpts": max_kpts, "seed": seed, "thresholds_px": list(THRESHOLDS_PX),
                    "thetas": thetas, "names": [[p.name0, p.name1] for p in pairs]}, "configs": {}}
    n_done = 0
    if resume:
        old, n_done = resume_state(out_path, res["meta"]["names"], extractors)
        if old is not None:
            if old["meta"]["thetas"] != thetas or old["meta"]["max_side"] != max_side or old["meta"]["max_kpts"] != max_kpts:
                raise ValueError("the interrupted run used other settings (rotation angles, size or keypoint count); cannot resume")
            res = old
            print(f"resuming after {n_done} of {len(pairs)} pairs", flush=True)
    feat_cache = {}
    t0 = time.perf_counter()
    for i, (p, theta) in enumerate(zip(pairs, thetas)):
        if i < n_done:
            continue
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
            for cfg, rec in evaluate_pair(exts[e], e, f0, img1, theta, matchers[e], score, e_modes, img0=img0, refiners=refiners):
                res["configs"].setdefault(cfg, []).append(rec)
        if i % 5 == 0 or i == len(pairs) - 1:
            print(f"  pair {i + 1}/{len(pairs)}  {time.perf_counter() - t0:.0f}s", flush=True)
            json.dump(res, open(out_path, "w"))
    json.dump(res, open(out_path, "w"))
    return res


def _errs(recs, t):
    return [r["err"][str(t)] for r in recs]


def pick_common_threshold(res) -> float:
    """The one threshold that maximises the mean AUC@5 over all rows. Choose it on the development pairs, then apply it to others."""
    ts = res["meta"]["thresholds_px"]
    means = [np.mean([pose_auc(_errs(recs, t))[0] for recs in res["configs"].values()]) for t in ts]
    return float(ts[int(np.argmax(means))])


def summarize_megadepth(res, threshold=None) -> str:
    """One row per config at a single threshold shared by every row (`threshold`, default: the common best on these pairs)."""
    t = pick_common_threshold(res) if threshold is None else float(threshold)
    rows = []
    for cfg, recs in res["configs"].items():
        errs = _errs(recs, t)
        auc = pose_auc(errs)
        ci = bootstrap_auc(errs, n_boot=500)[5]
        pick = [r["picked_correct"] for r in recs if "picked_correct" in r]
        rows.append((cfg, auc, ci, np.mean([r["n_matches"] for r in recs]), np.mean(pick) if pick else None))
    order = {"upright": 0, "plain": 1, "tta4": 2, "steer": 3, "steer2": 4, "sim": 5}
    rorder = lambda c: (c.split("+")[0], c.split("+")[1], order[c.split("+")[2]], "+".join(c.split("+")[3:]))
    rows.sort(key=lambda r: rorder(r[0]))
    lines = [f"MegaDepth-1500 subset, {res['meta']['n_pairs']} pairs, long side {res['meta']['max_side']}, {res['meta']['max_kpts']} keypoints, "
             f"MAGSAC++ inlier threshold {t:g} px for every row. Second image rotated by a random angle in [-180, 180] (plain, tta4) or not at all "
             "(upright). AUC in %.", "",
             "| config | AUC@5 [95% CI] | AUC@10 | AUC@20 | matches | rotation picked right |", "|---|---|---|---|---|---|"]
    for cfg, auc, (_, lo, hi), nm, pk in rows:
        lines.append(f"| {cfg} | {100 * auc[0]:.1f} [{100 * lo:.1f}-{100 * hi:.1f}] | {100 * auc[1]:.1f} | {100 * auc[2]:.1f} | {nm:.0f} | "
                     + (f"{100 * pk:.0f}%" if pk is not None else "") + " |")
    return "\n".join(lines)


def compare_megadepth(res, comparisons, threshold=None, n_boot=2000) -> str:
    """Paired bootstrap of the AUC@5 difference A - B (same pairs, resampled jointly) for each (A, B) config pair, at one shared threshold."""
    from .analysis import paired_bootstrap_diff
    t = pick_common_threshold(res) if threshold is None else float(threshold)
    lines = [f"Paired bootstrap of AUC@5 differences (points), MAGSAC++ threshold {t:g} px, {res['meta']['n_pairs']} pairs, {n_boot} resamples.", "",
             "| comparison | difference [95% interval] |", "|---|---|"]
    for a, b in comparisons:
        d, lo, hi = paired_bootstrap_diff(_errs(res["configs"][a], t), _errs(res["configs"][b], t), n_boot=n_boot)
        lines.append(f"| {a} vs {b} | {100 * d:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}] |")
    return "\n".join(lines)


def sweep_megadepth(res) -> str:
    """AUC@5 of every row at every threshold of the grid: shows how much the choice of threshold matters, and whether the ranking moves."""
    ts = res["meta"]["thresholds_px"]
    lines = ["AUC@5 (%) by MAGSAC++ inlier threshold in px", "", "| config | " + " | ".join(f"{t:g}" for t in ts) + " |", "|---|" + "---|" * len(ts)]
    for cfg in sorted(res["configs"]):
        lines.append(f"| {cfg} | " + " | ".join(f"{100 * pose_auc(_errs(res['configs'][cfg], t))[0]:.1f}" for t in ts) + " |")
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


def merge_synth(results: list) -> dict:
    """Combine synthetic results made on the same pairs (same seed and size); refuses anything else."""
    if len(results) == 1:
        return results[0]
    out = {"meta": dict(results[0]["meta"]), "configs": {}}
    ref = None
    for r in results:
        for k in ("seed", "per_source", "n_pairs"):
            if r["meta"][k] != out["meta"][k]:
                raise ValueError(f"synthetic results differ in {k}; they cannot be merged")
        for recs in r["configs"].values():
            sig = [(x["category"], x["source"]) for x in recs]
            ref = ref or sig
            if sig != ref:
                raise ValueError("synthetic results are not on the same pairs in the same order")
        out["configs"].update(r["configs"])
    return out


def compare_synth(res, comparisons, t=5.0, n_boot=4000, seed=0) -> str:
    """Paired bootstrap of the success-rate difference A - B (points), overall and per category."""
    cats = list(dict.fromkeys(r["category"] for recs in res["configs"].values() for r in recs))
    rng = np.random.default_rng(seed)
    lines = [f"Paired bootstrap of success-rate differences (points, corner error <= {t:g} px), {n_boot} resamples.", "",
             "| comparison | overall | " + " | ".join(cats) + " |", "|---|---|" + "---|" * len(cats)]

    def diff(x, y):
        d = x - y
        bs = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(1)
        return f"{100 * d.mean():+.1f} [{100 * np.percentile(bs, 2.5):+.1f}, {100 * np.percentile(bs, 97.5):+.1f}]"

    for a, b in comparisons:
        ra, rb = res["configs"][a], res["configs"][b]
        x = np.array([r["err_magsac"] <= t for r in ra], float)
        y = np.array([r["err_magsac"] <= t for r in rb], float)
        cat = np.array([r["category"] for r in ra])
        lines.append(f"| {a} vs {b} | {diff(x, y)} | " + " | ".join(diff(x[cat == c], y[cat == c]) for c in cats) + " |")
    return "\n".join(lines)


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
    m.add_argument("--root", default=None, help="directory of the extracted MegaDepth-1500 test set (not needed with --report)")
    m.add_argument("--extractors", nargs="+", default=None, help="not needed with --report")
    m.add_argument("--n-pairs", type=int, default=60)
    m.add_argument("--max-side", type=int, default=640)
    m.add_argument("--max-kpts", type=int, default=2048)
    m.add_argument("--seed", type=int, default=0)
    m.add_argument("--modes", nargs="+", default=None, choices=["upright", "plain", "tta4", "steer", "steer2"], help="default: upright, plain, tta4")
    m.add_argument("--exclude-from", default=None, help="results file whose pairs must not be sampled again (the development pairs)")
    m.add_argument("--threshold", type=float, default=None, help="report at this threshold for every row (default: the best common one)")
    m.add_argument("--refine", nargs="+", default=[], choices=["refL", "refG"], help="also score each config with post-match refinement")
    m.add_argument("--resume", action="store_true", help="continue an interrupted run from its --out file (same pairs, angles and settings only)")
    m.add_argument("--sweep", action="store_true", help="also print AUC@5 at every threshold")
    m.add_argument("--compare", nargs=2, action="append", metavar=("A", "B"), default=[], help="paired bootstrap of A minus B (config names); repeatable")
    m.add_argument("--out", default="results_rotated_md.json")
    s = sub.add_parser("synth")
    s.add_argument("--extractors", nargs="+", default=None, help="not needed with --report")
    s.add_argument("--per-source", type=int, default=6)
    s.add_argument("--max-kpts", type=int, default=2048)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--categories", nargs="+", default=None)
    s.add_argument("--modes", nargs="+", default=None, choices=["plain", "tta4", "sim"], help="default: plain and tta4 (sim adds the joint rotation and scale search)")
    s.add_argument("--compare", nargs=2, action="append", metavar=("A", "B"), default=[], help="paired bootstrap of A minus B; repeatable")
    s.add_argument("--out", default="results_rotated_synth.json")
    for q in (m, s):
        q.add_argument("--report", nargs="+", default=None, help="print the tables of existing results files (merged; same pairs only) and exit")
    a = ap.parse_args()
    if not a.report and not a.extractors:
        ap.error("--extractors is required unless --report is given")
    if a.cmd == "megadepth" and not a.report and not a.root:
        ap.error("--root is required unless --report is given")
    if a.cmd == "megadepth":
        exclude = used_pair_names(a.exclude_from) if a.exclude_from else None
        res = merge_results([json.load(open(f)) for f in a.report]) if a.report else run_megadepth(a.root, a.extractors, a.n_pairs, a.max_side, a.max_kpts, a.seed, a.out, a.modes, exclude, a.resume, a.refine)
        print(summarize_megadepth(res, a.threshold))
        if a.sweep:
            print("\n" + sweep_megadepth(res))
        if a.compare:
            print("\n" + compare_megadepth(res, a.compare, a.threshold))
    else:
        res = merge_synth([json.load(open(f)) for f in a.report]) if a.report else run_synth(a.extractors, a.per_source, a.max_kpts, a.seed, a.out, a.categories, a.modes)
        print(summarize_synth(res))
        if a.compare:
            print("\n" + compare_synth(res, a.compare))


if __name__ == "__main__":
    main()
