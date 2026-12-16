"""Linear steerers for a fixed descriptor (Bokman et al., "Steerers", setting A: the descriptor is frozen, only the map is fitted).

A steerer M_k predicts the descriptor of a point in the image rotated by k * 90 degrees (counter-clockwise, np.rot90) from the
descriptor of the same point in the original image: d(rot90^k(I), R_k p) ~ M_k d(I, p). With it the second image of a pair is
described once, and the four rotation candidates of the rotation search are made by multiplying descriptors (and rotating the
keypoint coordinates, which is exact), instead of running the network four times.

Three ways to get M_1..M_3 are fitted on training images and compared on validation images (never the test images):
  lstsq_pow       M_1 by least squares, M_k = M_1^k (a proper steerer: one map, applied k times)
  procrustes_pow  M_1 restricted to an orthogonal matrix (preserves descriptor norms), M_k = M_1^k
  lstsq_sep       M_1, M_2, M_3 each fitted by least squares on their own (not a group representation)

    python -m ssbench.steerer fit --images <coco_dir> --extractor aliked_rot --out checkpoints/steerers
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import time
from pathlib import Path

import cv2
import numpy as np

METHODS = ("lstsq_pow", "procrustes_pow", "lstsq_sep")


def rot90_points(pts: np.ndarray, w: int, h: int, k: int) -> np.ndarray:
    """Pixel coordinates in an image of size (w, h) -> coordinates in np.rot90(image, k) (counter-clockwise)."""
    p = np.asarray(pts, np.float64).reshape(-1, 2).copy()
    for _ in range(k % 4):
        p = np.stack([p[:, 1], (w - 1) - p[:, 0]], 1)
        w, h = h, w
    return p.astype(np.float32)


def normalize(d: np.ndarray) -> np.ndarray:
    return (d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)).astype(np.float32)


def steer(desc: np.ndarray, M: np.ndarray) -> np.ndarray:
    """Apply a steerer to row descriptors and renormalise (the descriptors the matchers expect are unit length)."""
    return normalize(np.asarray(desc, np.float64) @ M.T)


def fit_lstsq(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """M minimising ||X M^T - Y|| (rows are descriptors)."""
    return np.linalg.lstsq(X.astype(np.float64), Y.astype(np.float64), rcond=None)[0].T


def fit_procrustes(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Orthogonal M minimising ||X M^T - Y||."""
    U, _, Vt = np.linalg.svd(Y.astype(np.float64).T @ X.astype(np.float64))
    return U @ Vt


def build(method: str, pairs: dict) -> dict:
    """pairs: {k: (X, Y)} for k = 1, 2, 3. Returns {k: M_k}."""
    if method == "lstsq_sep":
        return {k: fit_lstsq(*pairs[k]) for k in (1, 2, 3)}
    M1 = (fit_lstsq if method == "lstsq_pow" else fit_procrustes)(*pairs[1])
    return {k: np.linalg.matrix_power(M1, k) for k in (1, 2, 3)}


def nn_accuracy(dA: np.ndarray, dB: np.ndarray) -> float:
    """Share of rows of dA whose nearest neighbour (cosine) among the rows of dB is the row with the same index."""
    if len(dA) == 0:
        return float("nan")
    return float(np.mean(np.argmax(dA @ dB.T, axis=1) == np.arange(len(dA))))


def square_crop(img: np.ndarray, size: int) -> np.ndarray:
    h, w = img.shape[:2]
    s = size / min(h, w)
    img = cv2.resize(img, (max(size, round(w * s)), max(size, round(h * s))), interpolation=cv2.INTER_AREA)
    h, w = img.shape[:2]
    y, x = (h - size) // 2, (w - size) // 2
    return np.ascontiguousarray(img[y:y + size, x:x + size])


def load_rgb(path) -> np.ndarray:
    return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)


def collect(ext, images, max_pts: int = 512):
    """Per image and per k: descriptors at the model's own keypoints in the image and at the same points in rot90^k(image).
    Returns {k: [(X_i, Y_i), ...]} with one entry per image (kept apart so accuracy is computed within an image)."""
    out = {1: [], 2: [], 3: []}
    for img in images:
        h, w = img.shape[:2]
        pts = ext.extract(img).keypoints[:max_pts]
        X = ext.describe_at(img, pts)
        for k in (1, 2, 3):
            rot = np.ascontiguousarray(np.rot90(img, k))
            out[k].append((X, ext.describe_at(rot, rot90_points(pts, w, h, k))))
    return out


def evaluate(Ms: dict, per_image: dict) -> dict:
    """Mean within-image nearest-neighbour accuracy of steered descriptors, per k, and the unsteered baseline."""
    res = {}
    for k in (1, 2, 3):
        res[f"k{k}"] = float(np.nanmean([nn_accuracy(steer(X, Ms[k]), Y) for X, Y in per_image[k]]))
        res[f"k{k}_unsteered"] = float(np.nanmean([nn_accuracy(normalize(X), Y) for X, Y in per_image[k]]))
    res["mean"] = float(np.mean([res[f"k{k}"] for k in (1, 2, 3)]))
    return res


def save(path, Ms: dict, meta: dict):
    np.savez(path, M1=Ms[1], M2=Ms[2], M3=Ms[3], meta=json.dumps(meta))


def load(path) -> dict:
    z = np.load(path)
    return {0: np.eye(z["M1"].shape[0]), 1: z["M1"], 2: z["M2"], 3: z["M3"]}


def load_for(ext_name: str, steer_dir=None) -> dict:
    import os

    d = Path(steer_dir or os.environ.get("SSBENCH_STEER_DIR", "checkpoints/steerers"))
    return load(d / f"{ext_name}.npz")


def steered_variants(plain, Ms: dict):
    """Four rotation candidates from one set of features (the plain variant of the second image): candidate k has its keypoints
    rotated by k * 90 degrees inside the canvas (exact) and its descriptors steered by M_k. Keypoints in the original frame are
    unchanged, so geometry downstream is the same as for the rotation search."""
    from .rotation_tta import Variant

    f = plain.f_rot
    w, h = f.image_size
    out = []
    for k in range(4):
        size = (w, h) if k % 2 == 0 else (h, w)
        fk = dataclasses.replace(f, keypoints=rot90_points(f.keypoints, w, h, k) if k else f.keypoints,
                                 descriptors=steer(f.descriptors, Ms[k]) if k else f.descriptors, image_size=size)
        out.append(Variant(plain.angle + 90.0 * k, fk, plain.f_orig, plain.scale))
    return out


def time_search_vs_steer(ext, Ms, images, repeats: int = 1) -> dict:
    """Seconds per image to produce the four rotation candidates: the search (rotate and extract four times) against the steerer
    (extract once, steer three times). Matching is not included: it costs the same in both."""
    from .rotation_tta import extract_variants

    t_search = t_steer = 0.0
    for img in images:
        for _ in range(repeats):
            t0 = time.perf_counter()
            extract_variants(ext, img, 0.0, 4)
            t1 = time.perf_counter()
            steered_variants(extract_variants(ext, img, 0.0, 1)[0], Ms)
            t2 = time.perf_counter()
            t_search, t_steer = t_search + t1 - t0, t_steer + t2 - t1
    n = len(images) * repeats
    return {"search_s": t_search / n, "steer_s": t_steer / n, "speedup": t_search / t_steer}


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    tm = sub.add_parser("time")
    tm.add_argument("--extractor", required=True)
    tm.add_argument("--images", nargs="+", required=True)
    tm.add_argument("--max-side", type=int, default=640)
    f = sub.add_parser("fit")
    f.add_argument("--images", required=True, help="training images (JPEGs); the last --held-out by name are never touched")
    f.add_argument("--held-out", type=int, default=100)
    f.add_argument("--n-fit", type=int, default=300)
    f.add_argument("--n-val", type=int, default=60)
    f.add_argument("--size", type=int, default=384)
    f.add_argument("--extractor", required=True)
    f.add_argument("--out", default="checkpoints/steerers")
    a = ap.parse_args()
    from .features import configure_threads, get_extractor, load_image

    configure_threads()
    if a.cmd == "time":
        ext = get_extractor(a.extractor, 1024)
        imgs = [load_image(p, a.max_side)[0] for p in a.images]
        ext.extract(imgs[0])  # warm-up
        print(json.dumps(time_search_vs_steer(ext, load_for(a.extractor), imgs)))
        return
    paths = sorted(Path(a.images).glob("*.jpg"))
    usable = paths[:-a.held_out] if a.held_out else paths
    fit_p, val_p = usable[:a.n_fit], usable[a.n_fit:a.n_fit + a.n_val]
    ext = get_extractor(a.extractor, 512)
    t0 = time.perf_counter()
    fit = collect(ext, [square_crop(load_rgb(p), a.size) for p in fit_p])
    val = collect(ext, [square_crop(load_rgb(p), a.size) for p in val_p])
    pairs = {k: (np.concatenate([x for x, _ in fit[k]]), np.concatenate([y for _, y in fit[k]])) for k in (1, 2, 3)}
    results = {m: evaluate(build(m, pairs), val) for m in METHODS}
    best = max(results, key=lambda m: results[m]["mean"])
    Path(a.out).mkdir(parents=True, exist_ok=True)
    meta = {"extractor": a.extractor, "method": best, "validation": results, "n_fit_images": len(fit_p), "n_val_images": len(val_p),
            "n_fit_points": int(len(pairs[1][0])), "size": a.size, "seconds": round(time.perf_counter() - t0)}
    save(Path(a.out) / f"{a.extractor}.npz", build(best, pairs), meta)
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
