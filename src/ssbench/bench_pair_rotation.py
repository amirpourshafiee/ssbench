"""One rotation per photo pair (DashPairMatcher) against one orientation per keypoint, on turned and on upright photos.

  python -m ssbench.bench_pair_rotation --root <megadepth1500 dir> --out results/pair_rotation.json          (resumable)
  python -m ssbench.bench_pair_rotation --root <megadepth1500 dir> --report results/pair_rotation.json

The second photo is turned by a random angle in [-180, 180] degrees; poses are scored in its original frame. Every pose
is estimated from ORDERS shuffles of the matches and the AUC is averaged, because MAGSAC++ depends on match order.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

from .data import find_pairs_file, load_pairs, scale_intrinsics, subsample
from .geometry import pair_pose_error
from .metrics import pose_auc, resampled_auc

ORDERS, THRESHOLD_PX, CHUNK = 3, 0.25, 25
# name: (keypoints, scorer pool, turned photo?, angle: "vote", "true" or "zero", or "keypoint" for per-keypoint orientations)
CONFIGS = {
    "per-keypoint, turned, 8192": (8192, 0, True, "keypoint"),
    "per-pair, turned, 8192": (8192, 0, True, "vote"),
    "per-pair, AdaLAM, turned, 8192": (8192, 0, True, "vote"),
    "true angle, turned, 8192": (8192, 0, True, "true"),
    "per-pair, upright, 8192": (8192, 0, False, "vote"),
    "assumed upright, upright, 8192": (8192, 0, False, "zero"),
    "per-keypoint, turned, 2048": (2048, 0, True, "keypoint"),
    "per-pair 3D-trained, turned, 2048": (2048, 2, True, "vote"),
    "per-pair 3D-trained, AdaLAM, turned, 2048": (2048, 2, True, "vote"),
    "assumed upright 3D-trained, upright, 2048": (2048, 2, False, "zero"),
}


def turn_of(i, seed=0):
    return float(np.random.default_rng([seed, 99, i]).uniform(-180, 180))


def run_chunk(a):
    root, side, seed, names, items = a
    import torch

    from dashcv import DEFAULT_MODEL, MODEL_3D, DashPairMatcher
    from .features import load_image
    from .matching import match_kinds
    from .rotation_tta import rotate_image, to_original_frame

    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    # each matcher keeps two image pyramids (hundreds of MB at this size), so configs share one per model
    M, out = {q: DashPairMatcher(model=MODEL_3D if q else DEFAULT_MODEL, pool=q, threshold=.002 if q else .004, threads=1) for q in {CONFIGS[c][1] for c in names}}, []
    for i, p in items:
        (i0, s0), (i1, s1) = (load_image(Path(root) / "images" / n, side) for n in (p.name0, p.name1))
        g0, g1 = (cv2.cvtColor(x, cv2.COLOR_RGB2GRAY) for x in (i0, i1))
        K0, K1, th = scale_intrinsics(p.K0, s0), scale_intrinsics(p.K1, s1), turn_of(i, seed)
        gr, A = rotate_image(g1, th)
        for c in names:
            n, pool, turned, mode = CONFIGS[c]
            m = M[pool]
            m.consistent = "AdaLAM" in c
            m.a.e.params.max_keypoints = m.b.e.params.max_keypoints = n
            b, info = gr if turned else g1, {}
            if mode == "keypoint":
                (k0, t0, d0), (k1, t1, d1) = m.a.detect_and_compute(g0), m.b.detect_and_compute(b)
                x, y, _ = match_kinds(d0, d1, .8, t0, t1, 512.0**2, 1)
                x, y = k0[x, :2], k1[y, :2]
            else:
                x, y, info = m.match(g0, b, angle={"vote": None, "zero": 0.0, "true": np.radians(-th)}[mode])
            if turned:
                y = to_original_frame(y, A)
            e = []
            for o in range(ORDERS):
                q = np.random.default_rng([o, i]).permutation(len(x))
                e.append(pair_pose_error(p.T_0to1, x[q], y[q], K0, K1, THRESHOLD_PX, "magsac"))
            rec = dict(err=e, n=len(x))
            if mode == "vote":  # relative to the turn alone; the photos' own tilt is included in the difference
                rec.update(off=float((info["rotation_deg"] + (th if turned else 0) + 180) % 360 - 180), share=info["vote_share"])
            out.append((c, i, rec))
    return out


def run(root, out, side=1600, n_pairs=None, seed=0, configs=None):
    pairs = subsample(load_pairs(find_pairs_file(root)), n_pairs, seed)
    configs = list(configs or CONFIGS)
    meta = dict(n_pairs=len(pairs), side=side, seed=seed, orders=ORDERS, threshold_px=THRESHOLD_PX)
    res = json.load(open(out)) if Path(out).exists() else dict(meta=meta, configs={})
    if res["meta"] != meta:
        raise ValueError(f"{out} was made with other settings")
    work = []
    for s in range(0, len(pairs), CHUNK):
        ids = range(s, min(len(pairs), s + CHUNK))
        todo = [c for c in configs if any(str(i) not in res["configs"].get(c, {}) for i in ids)]
        if todo:
            work.append((str(root), side, seed, todo, [(i, pairs[i]) for i in ids]))
    with ProcessPoolExecutor(2) as pool:  # raises if a worker is killed; run again to resume
        for n, f in enumerate(as_completed([pool.submit(run_chunk, w) for w in work])):
            for c, i, r in f.result():
                res["configs"].setdefault(c, {})[str(i)] = r
            Path(out + ".tmp").write_text(json.dumps(res))
            Path(out + ".tmp").replace(out)
            print(f"{n + 1}/{len(work)} chunks", flush=True)
    return res


def mean_auc(E, t=5):
    return float(np.mean([pose_auc(E[:, o], (t,))[0] for o in range(E.shape[1])]))


def difference(A, B, n_boot=2000, seed=0):
    """Order-averaged AUC@5 of A minus B with a 95% interval, resampling pairs jointly."""
    idx = np.random.default_rng(seed).integers(0, len(A), (n_boot, len(A)))
    d = np.mean([resampled_auc(A[:, o], idx, (5,))[:, 0] - resampled_auc(B[:, o], idx, (5,))[:, 0] for o in range(A.shape[1])], 0)
    return mean_auc(A) - mean_auc(B), *np.percentile(d, (2.5, 97.5))


COMPARE = [("per-pair, AdaLAM, turned, 8192", "per-pair, turned, 8192"), ("per-pair 3D-trained, AdaLAM, turned, 2048", "per-pair 3D-trained, turned, 2048"),
           ("per-pair, turned, 8192", "per-keypoint, turned, 8192"), ("per-pair, turned, 8192", "true angle, turned, 8192"),
           ("per-pair, upright, 8192", "assumed upright, upright, 8192"), ("per-pair, turned, 8192", "assumed upright, upright, 8192"),
           ("per-pair 3D-trained, turned, 2048", "per-keypoint, turned, 2048"), ("per-pair 3D-trained, turned, 2048", "assumed upright 3D-trained, upright, 2048")]


def report(res):
    n = res["meta"]["n_pairs"]
    C = {c: [v[str(i)] for i in range(n)] for c, v in res["configs"].items() if len(v) == n}
    E = {c: np.array([r["err"] for r in v]) for c, v in C.items()}
    L = [f"{n} MegaDepth-1500 pairs, long side {res['meta']['side']}, ratio 0.8, MAGSAC++ at {THRESHOLD_PX} px, mean over {ORDERS} match orders. AUC in %.", "",
         "| DASH variant, second photo, keypoints | AUC@5 | AUC@10 | AUC@20 | matches | voted angle within 15 degrees of the turn |", "|---|---|---|---|---|---|"]
    for c in CONFIGS:
        if c in E:
            off = [abs(r["off"]) for r in C[c] if "off" in r]
            L.append(f"| {c} | " + " | ".join(f"{100 * mean_auc(E[c], t):.1f}" for t in (5, 10, 20)) + f" | {np.mean([r['n'] for r in C[c]]):.0f} | " + (f"{100 * np.mean(np.array(off) < 15):.1f}%" if off else "") + " |")
    L += ["", "| difference in AUC@5 | points [95% CI] |", "|---|---|"]
    for a, b in COMPARE:
        if a in E and b in E:
            d = difference(E[a], E[b])
            L.append(f"| {a}, minus {b} | {100 * d[0]:+.1f} [{100 * d[1]:+.1f}, {100 * d[2]:+.1f}] |")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root")
    ap.add_argument("--out", default="results/pair_rotation.json")
    ap.add_argument("--n-pairs", type=int, default=0)
    ap.add_argument("--max-side", type=int, default=1600)
    ap.add_argument("--report")
    a = ap.parse_args()
    if not a.report and not a.root:
        ap.error("--root is required unless --report is given")
    print(report(json.load(open(a.report)) if a.report else run(a.root, a.out, a.max_side, a.n_pairs or None)))


if __name__ == "__main__":
    main()
