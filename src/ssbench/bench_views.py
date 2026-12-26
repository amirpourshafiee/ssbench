"""Viewpoint correction (DashPairMatcher(views=True)) against plain DASH + AdaLAM, and against simply using more keypoints.

  python -m ssbench.bench_views --root <megadepth1500 or scannet1500> --side 1600 --kpts 8192 --estimators "poselib 2.5" "magsac 0.25" --out results/views_md1500.json
  python -m ssbench.bench_views --report results/views_md1500.json [...]

Photos are taken as upright. Every pose is estimated from ORDERS shuffles of the matches. The estimator settings are the best ones that
round thirteen found for plain DASH + AdaLAM, so they favour the baseline if anything. Resumable.
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import cv2
import numpy as np

from .bench_pair_rotation import difference, mean_auc
from .data import find_pairs_file, load_pairs, scale_intrinsics

ORDERS, CHUNK = 3, 10
# name: what differs from plain DASH + AdaLAM. budget: multiple of the keypoint budget; estimators: its own pose estimators; the rest are options of DashPairMatcher
CONFIGS = {"DASH + AdaLAM": dict(), "twice the keypoints": dict(budget=2), "viewpoint correction": dict(views=True), "both": dict(budget=2, views=True)}

THREE = ("DASH + AdaLAM", "twice the keypoints", "viewpoint correction")  # what rounds fourteen and fifteen ran; "both" came later


def pose_errors(est, i, p, x, y, K0, K1):
    from .bench_xfeat import poselib_error
    from .geometry import pair_pose_error

    kind, th = est.split()
    out = []
    for o in range(ORDERS):
        q = np.random.default_rng([o, i]).permutation(len(x))
        a, b = x[q].astype(float), y[q].astype(float)
        out.append(float(pair_pose_error(p.T_0to1, a, b, K0, K1, float(th), "magsac") if kind == "magsac" else
                         poselib_error(p.T_0to1, a, b, K0, K1, float(th), (1000, 10000) if kind == "poselib10k" else (20, 1000))))
    return out


def run_chunk(a):
    root, side, kpts, configs, estimators, items = a
    import torch

    from dashcv import DashPairMatcher
    from .features import load_image

    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    option = lambda o: {k: v for k, v in o.items() if k in ("views", "saddles", "grow", "fast")}
    M, out = {c: DashPairMatcher(int(kpts * o.get("budget", 1)), threads=1, consistent=True, **option(o)) for c, o in configs.items()}, []
    for i, p in items:
        (i0, s0), (i1, s1) = (load_image(Path(root) / "images" / n, side) for n in (p.name0, p.name1))
        g0, g1 = (cv2.cvtColor(x, cv2.COLOR_RGB2GRAY) for x in (i0, i1))
        K0, K1 = scale_intrinsics(p.K0, s0), scale_intrinsics(p.K1, s1)
        for c, o in configs.items():
            t = time.perf_counter()
            x, y, info = M[c].match(g0, g1, angle=0.0)
            rec = dict(n=len(x), ms=round(1000 * (time.perf_counter() - t)), passes=info["view_passes"], kpts=int(np.mean(info["n_keypoints"])))
            rec["err"] = {e: pose_errors(e, i, p, x, y, K0, K1) for e in o.get("estimators", estimators)}
            out.append((c, i, rec))
    return out


def run(root, out, side, kpts, estimators, workers=2, names=THREE, configs=CONFIGS):
    configs = {c: configs[c] for c in names}
    pairs = load_pairs(find_pairs_file(root))
    meta = dict(data=Path(root).name, n_pairs=len(pairs), side=side, kpts=kpts, orders=ORDERS, estimators=estimators, scene=[Path(p.name0).parts[0] for p in pairs])
    res = json.loads(Path(out).read_text()) if Path(out).exists() else dict(meta=meta, configs={c: {} for c in configs})
    if res["meta"] != meta or list(res["configs"]) != list(configs):
        raise ValueError(f"{out} was made with other settings")
    todo = [(i, p) for i, p in enumerate(pairs) if any(str(i) not in res["configs"][c] for c in configs)]
    with ProcessPoolExecutor(workers, get_context("spawn")) as ex:  # a forked worker can hang when this process already runs threads (PyTorch, OpenCV)
        jobs = [ex.submit(run_chunk, (str(root), side, kpts, configs, estimators, todo[s:s + CHUNK])) for s in range(0, len(todo), CHUNK)]
        for n, f in enumerate(as_completed(jobs), 1):
            for c, i, r in f.result():
                res["configs"][c][str(i)] = r
            if n % 5 == 0 or n == len(jobs):
                Path(out + ".tmp").write_text(json.dumps(res))
                Path(out + ".tmp").replace(out)
                print(f"{n}/{len(jobs)} chunks", flush=True)


def report(res):
    meta, base = res["meta"], "DASH + AdaLAM"
    n, L = meta["n_pairs"], []
    R = {c: [v[str(i)] for i in range(n)] for c, v in res["configs"].items()}
    ci = lambda a, b, t=5: "{:+.1f} [{:+.1f}, {:+.1f}]".format(*(100 * np.array(difference(a, b))))
    for e in meta["estimators"]:
        E = {c: np.array([r["err"][e] for r in v]) for c, v in R.items()}
        L += [f"## {meta['data']}, {n} pairs, long side {meta['side']}, {meta['kpts']} keypoints, {e} px, mean over {meta['orders']} match orders", "",
              "| | AUC@5 / 10 / 20 | difference at 5 [95%] | matches | median time per pair, 1 thread |", "|---|---|---|---|---|"]
        for c, v in R.items():
            L.append(f"| {c} | " + " / ".join(f"{100 * mean_auc(E[c], t):.1f}" for t in (5, 10, 20)) + f" | {'' if c == base else ci(E[c], E[base])} | {np.mean([r['n'] for r in v]):.0f} | {np.median([r['ms'] for r in v]):.0f} ms |")
        L += ["", f"Viewpoint correction minus twice the keypoints: {ci(E['viewpoint correction'], E['twice the keypoints'])}", ""]
        S = np.array(meta["scene"])
        if len(set(S)) < 5:
            L += [f"Scene {s} ({(S == s).sum()} pairs), viewpoint correction minus plain: {ci(E['viewpoint correction'][S == s], E[base][S == s])}" for s in sorted(set(S))] + [""]
    p = np.array([r["passes"] for r in R["viewpoint correction"]])
    return "\n".join(L + [f"Extra passes per pair: mean {p.mean():.1f}; none for {100 * np.mean(p == 0):.0f}% of pairs.", ""])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root")
    ap.add_argument("--out")
    ap.add_argument("--side", type=int, default=1600)
    ap.add_argument("--kpts", type=int, default=8192)
    ap.add_argument("--estimators", nargs="+", default=["poselib 2.5"])
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--configs", nargs="+", choices=list(CONFIGS), default=list(THREE))
    ap.add_argument("--report", nargs="+")
    a = ap.parse_args()
    if a.report:
        return print("\n".join(report(json.loads(Path(f).read_text())) for f in a.report))
    run(a.root, a.out, a.side, a.kpts, a.estimators, a.workers, a.configs)


if __name__ == "__main__":
    main()
