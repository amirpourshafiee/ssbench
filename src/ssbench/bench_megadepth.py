"""MegaDepth-1500 relative pose benchmark (pose error AUC at 5, 10 and 20 degrees).

Run:  python -m ssbench.bench_megadepth --root /path/to/megadepth1500 --n-pairs 150 --out results_md1500.json
Expects the glue-factory layout: <root>/pairs_calibrated.txt and <root>/images/<names used in the pair file>.

Long runs are resumable: features are cached per image on disk (--cache-dir), finished configs are skipped and a
partly finished config continues from its last checkpoint (--resume).
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import os
import time
from pathlib import Path

import numpy as np

from .data import find_pairs_file, load_pairs, scale_intrinsics, subsample
from .features import Features, get_extractor, load_image
from .geometry import pair_pose_error
from .matching import LightGlueMatcher, lightglue_family, match_ratio_mnn
from .metrics import bootstrap_auc, pose_auc

RATIOS = (0.8, 0.9)
MAGSAC_THRESHOLDS_PX = (0.5, 1.0, 2.0, 3.0)
RANSAC_THRESHOLDS_PX = (0.5, 1.0, 2.0, 3.0)


# ----------------------------------------------------------------------------- feature cache


def _cache_path(cache_dir: Path, name: str) -> Path:
    return cache_dir / (name.replace("/", "__") + ".npz")


def save_features(path: Path, f: Features, scale_xy) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez(tmp, keypoints=f.keypoints, descriptors=f.descriptors, scores=f.scores, image_size=np.array(f.image_size),
             scale_xy=np.array(scale_xy), scales=f.scales if f.scales is not None else np.zeros(0, np.float32),
             oris=f.oris if f.oris is not None else np.zeros(0, np.float32), has_sift=np.array(f.scales is not None))
    tmp.replace(path)  # atomic, so a killed run never leaves a half-written cache file


def load_features(path: Path):
    z = np.load(path, allow_pickle=False)
    has = bool(z["has_sift"])
    f = Features(z["keypoints"], z["descriptors"], z["scores"], tuple(int(v) for v in z["image_size"]),
                 z["scales"] if has else None, z["oris"] if has else None)
    return f, tuple(float(v) for v in z["scale_xy"])


def _trim_memory() -> None:
    """Return freed heap pages to the OS. The extractors have transient peaks of 5 to 6 GB at 1600 x 1600."""
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:
        pass


def extract_missing(ext_name, names, img_dir, max_side, max_kpts, cache_dir, results=None, log_every=50) -> int:
    """Write the features of every uncached image to the cache and keep nothing in memory. Returns how many were new."""
    todo = [n for n in names if not _cache_path(cache_dir, n).exists()]
    if not todo:
        return 0
    ext = get_extractor(ext_name, max_kpts)
    times = []
    for i, n in enumerate(todo):
        rgb, scale = load_image(Path(img_dir) / n, max_side)
        t = time.perf_counter()
        f = ext.extract(rgb)
        times.append(time.perf_counter() - t)
        save_features(_cache_path(cache_dir, n), f, scale)
        del f, rgb
        _trim_memory()
        if i % log_every == 0:
            print(f"  [{ext_name}] extracted {i + 1}/{len(todo)} new images", flush=True)
    if results is not None:
        results["extract_time_s"][ext_name] = float(np.mean(times))
    return len(todo)


def extract_all(ext_name, names, img_dir, max_side, max_kpts, cache_dir, results):
    """Features and resize scales for every image. With a cache directory the model is freed before features are loaded."""
    if cache_dir is not None:
        extract_missing(ext_name, names, img_dir, max_side, max_kpts, cache_dir, results)
        _trim_memory()
        loaded = {n: load_features(_cache_path(cache_dir, n)) for n in names}
        return {n: v[0] for n, v in loaded.items()}, {n: v[1] for n, v in loaded.items()}
    ext = get_extractor(ext_name, max_kpts)
    feats, scales, times = {}, {}, []
    for i, n in enumerate(names):
        rgb, scale = load_image(Path(img_dir) / n, max_side)
        t = time.perf_counter()
        feats[n], scales[n] = ext.extract(rgb), scale
        times.append(time.perf_counter() - t)
        if i % 50 == 0:
            print(f"  [{ext_name}] features {i + 1}/{len(names)}", flush=True)
    results["extract_time_s"][ext_name] = float(np.mean(times))
    return feats, scales


# ----------------------------------------------------------------------------- configs


def default_configs(extractors):
    cfgs = []
    for e in extractors:
        cfgs += [f"{e}+ratio{r}" for r in RATIOS]
        if lightglue_family(e) is not None:
            cfgs.append(f"{e}+lightglue")
    return cfgs


def make_matcher(cfg: str, lg_cache: dict):
    ext, m = cfg.split("+")
    if m.startswith("ratio"):
        r = float(m[len("ratio"):])
        return lambda a, b: match_ratio_mnn(a.descriptors, b.descriptors, ratio=r)
    if m == "lightglue":
        key = lightglue_family(ext)
        if key is None:
            raise ValueError(f"no LightGlue weights for {ext!r}")
        if key not in lg_cache:
            lg_cache[key] = LightGlueMatcher(key)
        return lg_cache[key].match
    raise ValueError(cfg)


def _plan(cfg, magsac_thresholds, ransac_thresholds, ransac_for):
    items = [("magsac", t) for t in magsac_thresholds]
    if ransac_for is None or cfg in ransac_for:
        items += [("ransac", t) for t in ransac_thresholds]
    return items


def evaluate_config(cfg, fn, pairs, feats, scales, plan, results, out_path, checkpoint_every, resume):
    keys = [f"{est}@{thr}" for est, thr in plan]
    part = results.setdefault("partial", {}).get(cfg) if resume else None
    if part is None or list(part["errors"]) != keys:
        part = {"done": 0, "errors": {k: [] for k in keys}, "n_matches": []}
    t0 = time.perf_counter()
    for i in range(part["done"], len(pairs)):
        p = pairs[i]
        f0, f1 = feats[p.name0], feats[p.name1]
        m = fn(f0, f1)
        part["n_matches"].append(len(m))
        K0, K1 = scale_intrinsics(p.K0, scales[p.name0]), scale_intrinsics(p.K1, scales[p.name1])
        k0, k1 = f0.keypoints[m[:, 0]], f1.keypoints[m[:, 1]]
        for (est, thr), key in zip(plan, keys):
            part["errors"][key].append(pair_pose_error(p.T_0to1, k0, k1, K0, K1, thr, est))
        part["done"] = i + 1
        if checkpoint_every and part["done"] % checkpoint_every == 0 and part["done"] < len(pairs):
            results["partial"][cfg] = part
            _dump(results, out_path)
            print(f"  [{cfg}] {part['done']}/{len(pairs)} pairs, {time.perf_counter() - t0:.0f}s this session", flush=True)
    results["configs"][cfg] = {"errors": part["errors"], "mean_matches": float(np.mean(part["n_matches"]))}
    results.get("partial", {}).pop(cfg, None)
    _dump(results, out_path)
    print(f"  [{cfg}] done in {time.perf_counter() - t0:.0f}s", flush=True)


def _dump(results, out_path):
    tmp = Path(str(out_path) + ".tmp")
    with open(tmp, "w") as f:
        json.dump(results, f)
    tmp.replace(out_path)


def run(root, extractors, n_pairs, max_side, max_kpts, seed, out_path, configs=None, cache_dir=None,
        magsac_thresholds=MAGSAC_THRESHOLDS_PX, ransac_thresholds=RANSAC_THRESHOLDS_PX, ransac_for=None,
        checkpoint_every=100, resume=False):
    root = Path(root)
    pairs = subsample(load_pairs(find_pairs_file(root)), n_pairs, seed)
    names = sorted({p.name0 for p in pairs} | {p.name1 for p in pairs})
    configs = list(configs) if configs else default_configs(extractors)
    meta = {"n_pairs": len(pairs), "max_side": max_side, "max_kpts": max_kpts, "seed": seed, "n_images": len(names),
            "magsac_thresholds": list(magsac_thresholds), "ransac_thresholds": list(ransac_thresholds)}
    results = {"meta": meta, "configs": {}, "extract_time_s": {}, "partial": {}}
    if resume and Path(out_path).exists():
        prev = json.load(open(out_path))
        if {k: prev["meta"].get(k) for k in meta} != meta:
            raise ValueError("cannot resume: the existing results were made with different settings")
        results = prev
        results.setdefault("partial", {})
    print(f"{len(pairs)} pairs, {len(names)} images, long side {max_side}, up to {max_kpts} keypoints, {len(configs)} configs", flush=True)
    lg_cache = {}
    for ext_name in dict.fromkeys(c.split("+")[0] for c in configs):
        todo = [c for c in configs if c.startswith(ext_name + "+") and c not in results["configs"]]
        if not todo:
            continue
        feats, scales = extract_all(ext_name, names, root / "images", max_side, max_kpts,
                                    Path(cache_dir) / f"{ext_name}_{max_side}_{max_kpts}" if cache_dir else None, results)
        for cfg in todo:
            plan = _plan(cfg, magsac_thresholds, ransac_thresholds, ransac_for)
            evaluate_config(cfg, make_matcher(cfg, lg_cache), pairs, feats, scales, plan, results, out_path, checkpoint_every, resume)
        del feats
    return results


def extract_only(root, extractors, n_pairs, max_side, max_kpts, seed, cache_dir) -> int:
    """Fill the feature cache and exit, so extraction runs in its own short-lived process."""
    root = Path(root)
    pairs = subsample(load_pairs(find_pairs_file(root)), n_pairs, seed)
    names = sorted({p.name0 for p in pairs} | {p.name1 for p in pairs})
    new = 0
    for e in extractors:
        new += extract_missing(e, names, root / "images", max_side, max_kpts, Path(cache_dir) / f"{e}_{max_side}_{max_kpts}")
    return new


def summarize(results, estimator="magsac") -> str:
    """AUC table. Each row uses the pixel threshold with the best mean AUC (tuned on the test pairs, for every row alike)."""
    rows = []
    for cfg, r in results["configs"].items():
        best = None
        for key, errs in r["errors"].items():
            if not key.startswith(estimator + "@"):
                continue
            auc = pose_auc(errs)
            if best is None or np.mean(auc) > np.mean(best[1]):
                best = (key, auc, errs)
        if best is None:
            continue
        ci = bootstrap_auc(best[2], n_boot=500)
        rows.append((np.mean(best[1]), cfg, best[0], best[1], ci, r["mean_matches"]))
    lines = [f"MegaDepth-1500 subset: {results['meta']['n_pairs']} pairs, long side {results['meta']['max_side']}, "
             f"{results['meta']['max_kpts']} keypoints, {estimator}. AUC in %, 95% bootstrap interval for AUC@5.", "",
             "| config | threshold | AUC@5 [95% CI] | AUC@10 | AUC@20 | matches |", "|---|---|---|---|---|---|"]
    for _, cfg, key, auc, ci, nm in sorted(rows, reverse=True):
        _, lo, hi = ci[5]
        lines.append(f"| {cfg} | {key.split('@')[1]} px | {100 * auc[0]:.1f} [{100 * lo:.1f}-{100 * hi:.1f}] | {100 * auc[1]:.1f} | {100 * auc[2]:.1f} | {nm:.0f} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("MEGADEPTH_ROOT"), help="extracted MegaDepth-1500 test set (or set MEGADEPTH_ROOT)")
    ap.add_argument("--extractors", nargs="+", default=["sift", "rootsift", "disk", "aliked"])
    ap.add_argument("--configs", nargs="+", default=None, help="e.g. sift+ratio0.8 rootsift+lightglue (overrides --extractors)")
    ap.add_argument("--n-pairs", type=int, default=150, help="0 means all pairs")
    ap.add_argument("--max-side", type=int, default=1024)
    ap.add_argument("--max-kpts", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--magsac-thresholds", type=float, nargs="+", default=list(MAGSAC_THRESHOLDS_PX))
    ap.add_argument("--ransac-thresholds", type=float, nargs="+", default=list(RANSAC_THRESHOLDS_PX))
    ap.add_argument("--ransac-for", nargs="+", default=None, help="configs that also get plain RANSAC (default: all)")
    ap.add_argument("--checkpoint-every", type=int, default=100)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", default="results_md1500.json")
    ap.add_argument("--report", default=None)
    ap.add_argument("--extract-only", action="store_true", help="only fill the feature cache for --extractors, then exit")
    args = ap.parse_args()
    if not args.report and not args.root:
        ap.error("--root (or the MEGADEPTH_ROOT environment variable) is required unless --report is given")
    if args.extract_only:
        n = extract_only(args.root, args.extractors, args.n_pairs or None, args.max_side, args.max_kpts, args.seed, args.cache_dir)
        print(f"extracted {n} new images")
        return
    if args.report:
        res = json.load(open(args.report))
        print(summarize(res, "magsac"))
        print()
        print(summarize(res, "ransac"))
        return
    res = run(args.root, args.extractors, args.n_pairs or None, args.max_side, args.max_kpts, args.seed, args.out, args.configs,
              args.cache_dir, args.magsac_thresholds, args.ransac_thresholds, args.ransac_for, args.checkpoint_every, args.resume)
    print(summarize(res, "magsac"))


if __name__ == "__main__":
    main()
