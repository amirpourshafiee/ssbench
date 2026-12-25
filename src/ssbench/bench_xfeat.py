"""DASH against XFeat on relative pose. Every method is tried at several RANSAC thresholds, so that none is held to another's setting.

  python -m ssbench.bench_xfeat extract --root <dir> --cache <cache> --configs xfeat_1200_4096 ...
  python -m ssbench.bench_xfeat run --root <dir> --cache <cache> --out r.json --methods "xfeat_1200_4096|mnn" ... [--scene 0015] [--step 3]
A method is <extractor>_<image size>_<keypoints>|<matcher>. Resumable.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch

from dashcv import adalam
from . import xfeat
from .bench_megadepth import _cache_path, extract_missing, load_features
from .data import find_pairs_file, load_pairs, scale_intrinsics
from .geometry import pair_pose_error
from .matching import match_ratio_mnn


def _idx(fn):
    def points(f, g):
        m = fn(f, g)
        return f.keypoints[m[:, 0]], g.keypoints[m[:, 1]]
    return points


@lru_cache(1)
def _aliked_lightglue():
    from .matching import LightGlueMatcher

    return LightGlueMatcher("aliked")


MATCH = {
    "lightglue": _idx(lambda f, g: _aliked_lightglue().match(f, g)),
    "mnn": xfeat.match_mnn, "cos0.82": lambda f, g: xfeat.match_mnn(f, g, .82), "star": xfeat.match_star, "lighterglue": xfeat.match_lighterglue,
    "ratio0.8": _idx(lambda f, g: match_ratio_mnn(f.descriptors, g.descriptors, .8)), "ratio0.9": _idx(lambda f, g: match_ratio_mnn(f.descriptors, g.descriptors, .9)),
    "ratio0.95": _idx(lambda f, g: match_ratio_mnn(f.descriptors, g.descriptors, .95)),
    "adalam": _idx(lambda f, g: adalam.match_adalam(f, g, use_angle=False, n_threads=1)),
}


def poselib_error(T, a0, a1, K0, K1, th, iterations=(20, 1000)):
    """Pose error with the estimator and settings of XFeat's evaluation scripts: PoseLib's LO-RANSAC with 20 to 1000 iterations (their MegaDepth
    script), or 1000 to 10000 ("poselib10k", their ScanNet script)."""
    import poselib

    from .geometry import relative_pose_error

    if len(a0) < 5:
        return 180.0
    cam = lambda K: dict(model="PINHOLE", width=int(2 * K[0, 2]), height=int(2 * K[1, 2]), params=[K[0, 0], K[1, 1], K[0, 2], K[1, 2]])
    M, _ = poselib.estimate_relative_pose(a0, a1, cam(K0), cam(K1), dict(max_epipolar_error=th, success_prob=.99999, min_iterations=iterations[0], max_iterations=iterations[1]), {})
    e = max(relative_pose_error(T, M.R, M.t))
    return e if np.isfinite(e) else 180.0


def run(a):
    root, cache, method, thresholds, orders, items, estimator = a
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    cfg, how = method.split("|")
    tag = "" if estimator == "magsac" else estimator + " "
    out = []
    for i, p in items:
        (f, s), (g, u) = (load_features(_cache_path(Path(cache) / cfg, n)) for n in (p.name0, p.name1))
        K0, K1 = scale_intrinsics(p.K0, s), scale_intrinsics(p.K1, u)
        a0, a1 = MATCH[how](f, g)
        for th in thresholds:
            e = []
            for o in range(orders):
                q = np.random.default_rng([o, i]).permutation(len(a0))
                if estimator != "magsac":
                    e.append(float(poselib_error(p.T_0to1, a0[q], a1[q], K0, K1, th, (20, 1000) if estimator == "poselib" else (1000, 10000))))
                else:
                    e.append(float(pair_pose_error(p.T_0to1, a0[q], a1[q], K0, K1, th, "magsac")))
            out.append((f"{method}|{tag}{th:g}", i, len(a0), e))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["extract", "run"])
    for k in ("root", "cache", "out", "scene"):
        ap.add_argument("--" + k, default="")
    ap.add_argument("--configs", nargs="+", default=[])
    ap.add_argument("--methods", nargs="+", default=[])
    ap.add_argument("--thresholds", nargs="+", type=float, default=[.25, .5, 1, 2])
    ap.add_argument("--estimator", choices=["magsac", "poselib", "poselib10k"], default="magsac")
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--orders", type=int, default=3)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    items = [(i, p) for i, p in enumerate(load_pairs(find_pairs_file(a.root))) if a.scene in p.name0][::a.step]
    if a.what == "extract":
        names = sorted({n for _, p in items for n in (p.name0, p.name1)})
        for c in a.configs:
            name, size, k = c.rsplit("_", 2)
            print(c, extract_missing(name, names, Path(a.root) / "images", int(size), int(k), Path(a.cache) / c, log_every=200), "new", flush=True)
        return
    out, tag = Path(a.out), "" if a.estimator == "magsac" else a.estimator + " "
    res = json.loads(out.read_text()) if out.exists() else {}
    ids = {str(i) for i, _ in items}
    with ProcessPoolExecutor(a.workers) as ex:
        jobs = []
        for m in a.methods:
            todo = [t for t in a.thresholds if not ids <= set(res.get(f"{m}|{tag}{t:g}", {}))]
            jobs += [ex.submit(run, (a.root, a.cache, m, todo, a.orders, items[j::20], a.estimator)) for j in range(20) if todo and items[j::20]]
        for n, j in enumerate(as_completed(jobs), 1):
            for k, i, m, e in j.result():
                res.setdefault(k, {})[str(i)] = [m, *e]
            if n % 10 == 0 or n == len(jobs):
                out.write_text(json.dumps(res))
                print(n, len(jobs), flush=True)


if __name__ == "__main__":
    main()
