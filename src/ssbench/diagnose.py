"""Detector and descriptor diagnostics under known rotations and scalings (exact ground truth from a similarity warp).

For each source image A (square crop) and each transform H (rotation about the centre, or scaling about the centre), B = H(A):
  repeatability     detector only. Each model's own keypoints in A and B, restricted to points visible in both images; share of
                    mutual nearest neighbours closer than `eps` px after mapping A's points by H, over min(nA, nB).
  descriptor_acc    descriptor only. One fixed set of points (stock ALIKED detections in A) and their exact images H p in B;
                    every model describes the same points; share of points whose nearest descriptor in B is the right one.
  matching_score    both stages. Each model's own keypoints and descriptors; correct mutual-nearest-neighbour descriptor matches
                    (within eps after mapping) over min(nA, nB).
Plus, when steerers are given, steer vs rotation search at 90 k + residual degrees: descriptor accuracy of (a) describing B
once and steering A's descriptors by M_k, (b) rotating B back by k * 90 degrees exactly (what the search does), (c) neither.

    python -m ssbench.diagnose --coco <coco_dir> --megadepth <megadepth1500 dir> --names-from results/rot_md_dev.json \
        --extractors sift aliked aliked_rot alikedft_rot3 alikedft_rot4 --out results/diagnose.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from .geometry import nearest_points
from .steerer import load_rgb, nn_accuracy, normalize, rot90_points, square_crop, steer

ROTATIONS = (0, 15, 30, 45, 60, 90, 135, 180)
SCALES = (0.35, 0.5, 0.71, 1.41, 2.0, 2.83)
STEER_ANGLES = (90, 105, 120, 180, 195, 210, 270, 285, 300)  # 90 k + residual 0, 15, 30
MARGIN = 8


def similarity(size: int, angle: float, scale: float) -> np.ndarray:
    c = (size - 1) / 2.0
    return cv2.getRotationMatrix2D((c, c), angle, scale)


def apply(M: np.ndarray, pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, np.float64).reshape(-1, 2)
    return (pts @ M[:, :2].T + M[:, 2]).astype(np.float32)


def inverse(M: np.ndarray) -> np.ndarray:
    return cv2.invertAffineTransform(M)


def inside(pts: np.ndarray, size: int, margin: int = MARGIN) -> np.ndarray:
    return np.all((pts >= margin) & (pts <= size - 1 - margin), axis=1)


def visible_in_both(kA, kB, M, size):
    """Masks of A keypoints visible in B and B keypoints visible in A."""
    return inside(kA, size) & inside(apply(M, kA), size), inside(kB, size) & inside(apply(inverse(M), kB), size)


def mutual_nn(D: np.ndarray):
    """Index pairs (i, j) that are each other's nearest neighbour under the cost matrix D (smaller is better)."""
    if D.size == 0:
        return np.zeros((0, 2), int)
    j = D.argmin(1)
    i = D.argmin(0)
    keep = i[j] == np.arange(len(j))
    return np.stack([np.nonzero(keep)[0], j[keep]], 1)


def unique_points(pts: np.ndarray) -> np.ndarray:
    """Distinct positions (to 0.1 px). SIFT emits one keypoint per dominant orientation, often several at one position; counting
    those as separate detections would cap its repeatability below 100% even on identical images."""
    return np.unique(np.round(np.asarray(pts, np.float64).reshape(-1, 2), 1), axis=0).astype(np.float32)


def repeatability(kA, kB, M, size, eps=3.0) -> float:
    a, b = visible_in_both(kA, kB, M, size)
    pa, pb = apply(M, unique_points(kA[a])), unique_points(kB[b])
    n = min(len(pa), len(pb))
    if n == 0:
        return float("nan")
    ab, ba, dist = nearest_points(pa, pb)
    return float(np.sum((ba[ab] == np.arange(len(pa))) & (dist < eps)) / n)


def matching_score(fA, fB, M, size, eps=3.0) -> float:
    a, b = visible_in_both(fA.keypoints, fB.keypoints, M, size)
    n = min(len(unique_points(fA.keypoints[a])), len(unique_points(fB.keypoints[b])))
    if n == 0:
        return float("nan")
    dA, dB = normalize(fA.descriptors[a]), normalize(fB.descriptors[b])
    m = mutual_nn(-(dA @ dB.T))
    kA = fA.keypoints[a][m[:, 0]]
    err = np.linalg.norm(apply(M, kA) - fB.keypoints[b][m[:, 1]], axis=1)
    return float(min(len(unique_points(kA[err < eps])), n) / n)  # a position counts once, however many orientations it carries


def localisation_errors(ext, images, M, size, eps=3.0) -> np.ndarray:
    """Distances (px) between mutually nearest repeated keypoints after mapping by M, for errors under eps. A pose metric at sub-pixel
    thresholds depends on these; repeatability at eps = 3 px does not see them (round five of the README)."""
    out = []
    for A in images:
        B = cv2.warpAffine(A, M, (size, size), flags=cv2.INTER_LINEAR)
        kA, kB = ext.extract(A).keypoints, ext.extract(B).keypoints
        a, b = visible_in_both(kA, kB, M, size)
        D = np.linalg.norm(apply(M, kA[a])[:, None] - kB[b][None], axis=2)
        m = mutual_nn(D)
        d = D[m[:, 0], m[:, 1]] if len(m) else np.zeros(0)
        out.append(d[d < eps])
    return np.concatenate(out) if out else np.zeros(0)


def transforms():
    return [("rot", a, 1.0) for a in ROTATIONS] + [("scale", 0, s) for s in SCALES]


def diagnose_image(A, exts, ref, size, steerers=None, desc_test=True):
    """All metrics for one source image. exts: {name: extractor}; ref: the extractor whose detections are the fixed points."""
    out = {}
    fA = {n: e.extract(A) for n, e in exts.items()}
    P = ref.extract(A).keypoints[:512]
    dA_fixed = {n: e.describe_at(A, P) for n, e in exts.items() if desc_test and hasattr(e, "describe_at")}
    for kind, ang, sc in transforms():
        M = similarity(size, ang, sc)
        B = cv2.warpAffine(A, M, (size, size), flags=cv2.INTER_AREA if sc < 1 else cv2.INTER_LINEAR, borderValue=0)
        keep = inside(P, size) & inside(apply(M, P), size)
        PB = apply(M, P[keep])
        key = f"{kind}:{ang if kind == 'rot' else sc}"
        for n, e in exts.items():
            fB = e.extract(B)
            r = {"repeatability": repeatability(fA[n].keypoints, fB.keypoints, M, size),
                 "matching_score": matching_score(fA[n], fB, M, size)}
            if n in dA_fixed and keep.sum() >= 10:
                r["descriptor_acc"] = nn_accuracy(normalize(dA_fixed[n][keep]), normalize(e.describe_at(B, PB)))
            out.setdefault(n, {})[key] = r
    for n, Ms in (steerers or {}).items():
        e = exts[n]
        for ang in STEER_ANGLES:
            k, resid = int(round(ang / 90.0)) % 4, ang - 90 * int(round(ang / 90.0))
            M = similarity(size, ang, 1.0)
            B = cv2.warpAffine(A, M, (size, size), flags=cv2.INTER_LINEAR, borderValue=0)
            keep = inside(P, size) & inside(apply(M, P), size)
            if keep.sum() < 10:
                continue
            PB = apply(M, P[keep])
            dA, dB = normalize(dA_fixed[n][keep]), normalize(e.describe_at(B, PB))
            back = np.ascontiguousarray(np.rot90(B, -k))
            dBack = normalize(e.describe_at(back, rot90_points(PB, size, size, (-k) % 4)))
            out[n][f"steer:{ang}"] = {"k": k, "residual": resid, "steer": nn_accuracy(steer(dA, Ms[k]), dB),
                                      "search": nn_accuracy(dA, dBack), "none": nn_accuracy(dA, dB)}
    return out


def merge(per_image):
    """{model: {key: {metric: [values over images]}}}"""
    agg = {}
    for img in per_image:
        for n, d in img.items():
            for key, r in d.items():
                for m, v in r.items():
                    agg.setdefault(n, {}).setdefault(key, {}).setdefault(m, []).append(v)
    return agg


def _mean(v):
    v = [x for x in v if x is not None and not np.isnan(x)]
    return 100 * float(np.mean(v)) if v else float("nan")


def report(res) -> str:
    lines = []
    for src, agg in res["sources"].items():
        n_img = res["meta"]["n_images"][src]
        for metric, title in (("repeatability", "Detector repeatability (%)"), ("descriptor_acc", "Descriptor accuracy at ground-truth points (%)"),
                              ("matching_score", "Matching score, detector + descriptor (%)")):
            for kind, vals in (("rot", ROTATIONS), ("scale", SCALES)):
                head = "rotation (deg)" if kind == "rot" else "scale of B"
                lines += [f"### {src}: {title}, by {head} ({n_img} images)", "", f"| model | " + " | ".join(f"{v:g}" for v in vals) + " |",
                          "|---|" + "---|" * len(vals)]
                for n, d in agg.items():
                    row = [d.get(f"{kind}:{v}", {}).get(metric) for v in vals]
                    if all(r is None for r in row):
                        continue
                    lines.append(f"| {n} | " + " | ".join("-" if r is None else f"{_mean(r):.1f}" for r in row) + " |")
                lines.append("")
        steer_models = [n for n, d in agg.items() if any(k.startswith("steer:") for k in d)]
        if steer_models:
            lines += [f"### {src}: steer vs rotation search, descriptor accuracy (%) by residual rotation after the 90-degree step "
                      f"(averaged over k = 1, 2, 3)", "", "| model | method | residual 0 | residual 15 | residual 30 |", "|---|---|---|---|---|"]
            for n in steer_models:
                d = agg[n]
                for meth in ("search", "steer", "none"):
                    cells = []
                    for r in (0, 15, 30):
                        v = [x for key, m in d.items() if key.startswith("steer:") and m["residual"][0] == r for x in m[meth]]
                        cells.append(f"{_mean(v):.1f}")
                    lines.append(f"| {n} | {meth} | " + " | ".join(cells) + " |")
            lines.append("")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco", default=None, help="COCO image directory; the last --held-out images by name are used (never trained on)")
    ap.add_argument("--held-out", type=int, default=100)
    ap.add_argument("--megadepth", default=None, help="MegaDepth-1500 directory (diagnostic only, nothing is tuned on it)")
    ap.add_argument("--names-from", default=None, help="results file whose first images are used for MegaDepth")
    ap.add_argument("--n-images", type=int, default=30)
    ap.add_argument("--size", type=int, default=384)
    ap.add_argument("--extractors", nargs="+", required=False, default=["sift", "aliked", "aliked_rot", "alikedft_rot3", "alikedft_rot4"])
    ap.add_argument("--steer", nargs="*", default=[], help="extractors to run the steer-vs-search test for (needs fitted steerers)")
    ap.add_argument("--out", default="results/diagnose.json")
    ap.add_argument("--no-desc", action="store_true", help="skip the descriptor-at-ground-truth-points test (detector ablations)")
    ap.add_argument("--report", default=None)
    a = ap.parse_args()
    if a.report:
        print(report(json.load(open(a.report))))
        return
    from .features import configure_threads, get_extractor
    from .steerer import load_for

    configure_threads()
    sources = {}
    if a.coco:
        sources["COCO held-out crops"] = sorted(Path(a.coco).glob("*.jpg"))[-a.held_out:][:a.n_images]
    if a.megadepth:
        names = []
        for n0, _ in json.load(open(a.names_from))["meta"]["names"]:
            if n0 not in names:
                names.append(n0)
        sources["MegaDepth photos"] = [Path(a.megadepth) / "images" / n for n in names[:a.n_images]]
    exts = {n: get_extractor(n, 512) for n in a.extractors}
    ref = exts["aliked"] if "aliked" in exts else get_extractor("aliked", 512)
    steerers = {n: load_for(n) for n in a.steer}
    res = {"meta": {"size": a.size, "extractors": a.extractors, "n_images": {}, "eps_px": 3.0}, "sources": {}}
    t0 = time.perf_counter()
    for src, paths in sources.items():
        per = []
        for i, p in enumerate(paths):
            per.append(diagnose_image(square_crop(load_rgb(p), a.size), exts, ref, a.size, steerers, not a.no_desc))
            print(f"  {src} {i + 1}/{len(paths)}  {time.perf_counter() - t0:.0f}s", flush=True)
        res["sources"][src] = merge(per)
        res["meta"]["n_images"][src] = len(paths)
        json.dump(res, open(a.out, "w"))
    print(report(res))


if __name__ == "__main__":
    main()
