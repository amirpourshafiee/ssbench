"""Training data for DASH from posed photos with depth (MegaDepth scenes that are not in MegaDepth-1500).

  python -m ssbench.dash_train extract --scenes <dir> --out <dir>    per-pair raw descriptors, labels, true correspondences
  python -m ssbench.dash_train fit --data <dir> --out <model.npz>    projection (LDA) and keypoint scorer

Scenes are folders <scene>/<n>/ with name.jpg, name.exr (depth) and name.safetensor (cam2world, intrinsics).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import struct
from pathlib import Path

import cv2
import numpy as np

from .native import core, threads

VAL_SCENES = 8  # the last scenes of the list never train anything; they choose settings
CTX_RADII = (1.5, 4.5)  # in units of the mean keypoint spacing, so crowding does not depend on resolution or budget


def read_camera(path):
    b = open(path, "rb").read()
    n = struct.unpack("<Q", b[:8])[0]
    head, body = json.loads(b[8:8 + n]), b[8 + n:]
    g = lambda k: np.frombuffer(body[slice(*head[k]["data_offsets"])], np.float64).reshape(head[k]["shape"])
    return g("intrinsics"), np.linalg.inv(g("cam2world"))  # K, world-to-camera


def read_depth(path):
    import OpenEXR

    ch = OpenEXR.File(str(path)).channels()
    return np.asarray(next(iter(ch.values())).pixels, np.float32).squeeze()


def project(p, depth, K0, W0, K1, W1):
    """Pixels p (N, 2) with their depth in view 0 to pixels and depth in view 1."""
    X = np.c_[p, np.ones(len(p))] @ np.linalg.inv(K0).T * depth[:, None]
    T = W1 @ np.linalg.inv(W0)
    Y = X @ T[:3, :3].T + T[:3, 3]
    q = Y @ K1.T
    return q[:, :2] / np.maximum(q[:, 2:], 1e-9), Y[:, 2]


def lookup(depth, p):
    """Nearest depth sample; 0 where unknown or outside."""
    h, w = depth.shape
    x, y = np.round(p[:, 0]), np.round(p[:, 1])
    ok = (x >= 0) & (y >= 0) & (x < w) & (y < h)
    out = np.zeros(len(p), np.float32)
    out[ok] = depth[y[ok].astype(int), x[ok].astype(int)]
    return out


def transfer(p, d0, d1, K0, W0, K1, W1, tol=0.05):
    """True positions of p in view 1 and a mask of points visible in both (depths agree within tol)."""
    z = lookup(d0, p)
    q, zq = project(p, z, K0, W0, K1, W1)
    q = np.where(np.isfinite(q), np.clip(q, -1e5, 1e5), -1e5)
    s = lookup(d1, q)
    return q, (z > 0) & (zq > 0) & (s > 0) & (np.abs(s - zq) < tol * np.maximum(zq, 1e-9))


def context(k, shape):
    """Per-keypoint numbers that need no descriptor: size, contrast, blob sign and how crowded the neighbourhood is."""
    if core is None:
        return context_py(k, shape)
    r = np.array(CTX_RADII) * np.sqrt(shape[0] * shape[1] / max(1, len(k)))
    return _context(k, np.log1p(core.radius_counts(k[:, :2], r, threads())))


def context_py(k, shape):
    from scipy.spatial import cKDTree

    t = cKDTree(k[:, :2])
    spacing = np.sqrt(shape[0] * shape[1] / max(1, len(k)))
    n = [np.log1p(t.query_ball_point(k[:, :2], r * spacing, return_length=True)) for r in CTX_RADII]
    return _context(k, n)


def _context(k, n):
    rank = np.argsort(np.argsort(-k[:, 4], kind="stable"), kind="stable") / max(1, len(k) - 1)
    return np.stack([np.log(k[:, 2]), np.log(k[:, 4] + 1e-6), *n, rank], 1).astype(np.float32)


def overlap(a, b, rng_pts):
    q, ok = transfer(rng_pts[a["name"]], a["d"], b["d"], a["K"], a["W"], b["K"], b["W"])
    return ok.sum() / max(1, (lookup(a["d"], rng_pts[a["name"]]) > 0).sum())


def scene_pairs(folder, n_pairs, rng, max_images=70):
    names = sorted(glob.glob(f"{folder}/*.jpg"))
    names = [n for n in names if os.path.exists(n[:-4] + ".safetensor") and os.path.exists(n[:-4] + ".exr")]
    if len(names) > max_images:
        names = [names[i] for i in rng.choice(len(names), max_images, replace=False)]
    V, pts = [], {}
    for n in names:
        K, W = read_camera(n[:-4] + ".safetensor")
        d = read_depth(n[:-4] + ".exr")
        V.append(dict(name=n, K=K, W=W, d=d))
        pts[n] = np.stack([rng.uniform(0, d.shape[1] - 1, 150), rng.uniform(0, d.shape[0] - 1, 150)], 1)
    out = []
    for _ in range(4000):
        if len(out) == n_pairs or len(V) < 2:
            break
        i, j = rng.choice(len(V), 2, replace=False)
        a, b = V[i], V[j]
        if .15 < overlap(a, b, pts) < .8 and .15 < overlap(b, a, pts) < .8:
            out.append((a, b))
    return out


def label_pair(ext, a, b, pool):
    """Everything training needs from one pair, for view a's keypoints: raw descriptor, context, matched-correctly label."""
    from .matching import match_ratio_mnn

    F = []
    for v in (a, b):
        g = cv2.imread(v["name"], 0)
        k, t = ext["det"].detect(g)
        ext["raw"].e.set_image(np.ascontiguousarray(g))
        raw = ext["raw"].describe(k, t)
        m = ext["det_model"]
        d = (raw - m["mean"]) @ m["proj"].T
        F.append((k, t, raw, d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)))
    (ka, ta, ra, da), (kb, tb, rb, db) = F
    if len(ka) < 50 or len(kb) < 50:
        return None
    q, vis = transfer(ka[:, :2].astype(float), a["d"], b["d"], a["K"], a["W"], b["K"], b["W"])
    m = match_ratio_mnn(da.astype(np.float32), db.astype(np.float32), .85)
    good = np.zeros(len(ka), bool)
    e = np.linalg.norm(q[m[:, 0]] - kb[m[:, 1], :2], axis=1)
    good[m[:, 0]] = e < 2.0
    from scipy.spatial import cKDTree

    dist, j = cKDTree(kb[:, :2]).query(q)
    zoom = np.abs(np.log2(ka[:, 2] / kb[j, 2]))
    pos = vis & (dist < np.minimum(2.0, kb[j, 2])) & (zoom < 1.5) & (ta == tb[j])
    return dict(raw=ra[vis], ctx=context(ka, a["d"].shape)[vis], kind=ta[vis], y=good[vis], xa=ra[pos], xb=rb[j[pos]])


def _extract_scene(a):
    folder, out, n_pairs, pool, seed = a
    from .dash import DASH, DEFAULT_MODEL

    f = Path(out) / f"{Path(folder).name}.npz"
    if f.exists():
        return f.name, "cached"
    cv2.setNumThreads(1)
    rng = np.random.default_rng(seed)
    m = dict(np.load(DEFAULT_MODEL))
    ext = dict(det=DASH(pool, threshold=.003, upright=True), det_model=m,
               raw=DASH(pool, model={k: v for k, v in m.items() if k not in ("mean", "proj")}, upright=True))
    sub = max(glob.glob(f"{folder}/*/"), key=lambda s: len(os.listdir(s)))
    R = [r for p in scene_pairs(sub, n_pairs, rng) if (r := label_pair(ext, *p, pool)) is not None]
    if not R:
        return f.name, 0
    d = {"pid": np.concatenate([np.full(len(r["y"]), i, np.int32) for i, r in enumerate(R)])}
    for k in ("raw", "ctx", "kind", "y"):
        d[k] = np.concatenate([r[k] for r in R])
    keep = rng.permutation(len(d["y"]))[:60000]
    d = {k: v[keep] for k, v in d.items()}
    xa, xb = np.concatenate([r["xa"] for r in R]), np.concatenate([r["xb"] for r in R])
    keep = rng.permutation(len(xa))[:30000]
    np.savez(f, pid=d["pid"], raw=d["raw"].astype(np.float16), ctx=d["ctx"], kind=d["kind"].astype(np.int8), y=d["y"], xa=xa[keep].astype(np.float16), xb=xb[keep].astype(np.float16))
    return f.name, len(R), len(d["y"]), round(float(d["y"].mean()), 3), len(keep)


def extract(scenes, out, n_pairs=50, pool=4096, workers=2):
    from multiprocessing import Pool

    Path(out).mkdir(parents=True, exist_ok=True)
    S = [s for s in sorted(glob.glob(f"{scenes}/[0-9]*/")) if Path(s).name not in ("0015", "0022")]
    with Pool(workers) as p:
        for r in p.imap_unordered(_extract_scene, [(s, out, n_pairs, pool, i) for i, s in enumerate(S)]):
            print(*r, flush=True)


# ----------------------------------------------------------------------------- fitting


def pair_moments(pairs):
    """(mean, within-class covariance, total covariance) of matching raw descriptors, one (A, B) block at a time."""
    n, mu, Cw, Ct = 0, 0, 0, 0
    for A, B in pairs:
        A, B = A.astype(np.float32), B.astype(np.float32)
        D = A - B
        n += 2 * len(A)
        mu = mu + A.sum(0, dtype=np.float64) + B.sum(0, dtype=np.float64)
        Cw = Cw + (D.T @ D).astype(np.float64)
        Ct = Ct + (A.T @ A + B.T @ B).astype(np.float64)
    mu = mu / n
    return mu, Cw / n, Ct / n - np.outer(mu, mu)


def lda(moments, dim=128, shrink=0.01, power=0.5):
    """Projection: shrunk within-class whitening, then PCA of the whitened total covariance."""
    mu, Cw, Ct = moments
    Cw = (1 - shrink) * Cw + shrink * np.trace(Cw) / len(Cw) * np.eye(len(Cw))
    w, V = np.linalg.eigh(Cw)
    W = V / np.sqrt(w) @ V.T
    lam, U = np.linalg.eigh(W @ Ct @ W)
    o = np.argsort(-lam)[:dim]
    return mu.astype(np.float32), ((U[:, o] / np.sqrt(lam[o]) ** power).T @ W).astype(np.float32)


def scorer_input(raw, ctx, kind):
    return np.concatenate([raw, ctx, (kind[:, None] == 1)], 1).astype(np.float32)


def fit_scorer(X, y, groups, Xv, yv, gv, hidden=32, epochs=20, lr=1e-3, wd=1e-2, seed=0):
    """Two-layer network trained to rank, inside each image, keypoints that matched correctly above those that did not."""
    import torch

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    mu, sd = X.mean(0), X.std(0) + 1e-3
    f = lambda q: torch.from_numpy((q - mu) / sd)
    Xt, Xq = f(X), f(Xv)
    o = np.argsort(groups, kind="stable")
    G = [i for i in np.split(o, np.flatnonzero(np.diff(groups[o])) + 1) if 8 <= y[i].sum() < len(i) - 8]
    G = [(i[y[i]], i[~y[i]]) for i in G]
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, 1))
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=wd)
    best = (-1, None)
    for ep in range(epochs):
        for c in np.array_split(rng.permutation(len(G)), max(1, len(G) // 16)):
            p = np.concatenate([rng.choice(G[k][0], 64) for k in c])
            n = np.concatenate([rng.choice(G[k][1], 64) for k in c])
            loss = torch.nn.functional.softplus(net(Xt[n]) - net(Xt[p])).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            a = mean_ap(net(Xq)[:, 0].numpy(), yv, gv)
        if a > best[0]:
            best = (a, [q.detach().numpy().copy() for q in net.parameters()])
    w1, b1, w2, b2 = best[1]
    return dict(s_w1=(w1 / sd).astype(np.float32), s_b1=(b1 - w1 @ (mu / sd)).astype(np.float32), s_w2=w2[0].astype(np.float32), s_b2=np.float32(b2[0])), best[0]


def average_precision(s, y):
    o = np.argsort(-s)
    y = y[o].astype(float)
    return float((np.cumsum(y) / np.arange(1, len(y) + 1) * y).sum() / max(1, y.sum()))


def mean_ap(s, y, g):
    return float(np.mean([average_precision(s[g == k], y[g == k]) for k in np.unique(g) if y[g == k].sum() >= 8]))


def score(model, X):
    return np.maximum(X @ model["s_w1"].T + model["s_b1"], 0) @ model["s_w2"] + model["s_b2"]


def unit(d):
    return d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)


def recall_at_1(a, b, n=6000, seed=0):
    r = np.random.default_rng(seed).permutation(len(a))[:n]
    S = a[r] @ b[r].T
    return float((S.argmax(1) == np.arange(len(r))).mean())


def fit(data, out, base):
    F = sorted(glob.glob(f"{data}/*.npz"))
    perm = np.random.default_rng(0).permutation(len(F))
    va, tr = [F[i] for i in perm[:VAL_SCENES]], [F[i] for i in perm[VAL_SCENES:]]
    print("validation scenes", [Path(f).stem for f in va])
    load = lambda fs, k: np.concatenate([np.load(f)[k] for f in fs])
    m = dict(np.load(base))
    M = pair_moments((z["xa"], z["xb"]) for z in map(np.load, tr))
    a, b = load(va, "xa").astype(np.float32), load(va, "xb").astype(np.float32)
    ev = lambda mu, W: recall_at_1(unit((a - mu) @ W.T), unit((b - mu) @ W.T))
    print(f"Descriptor recall@1, held-out scenes: COCO projection {ev(m['mean'], m['proj']):.3f}")
    best = (-1, None)
    for sh in (.003, .01, .03, .1):
        P = lda(M, shrink=sh)
        r = ev(*P)
        print(f"  3D projection, shrink {sh}: {r:.3f}")
        if r > best[0]:
            best = (r, P)
    if best[0] > ev(m["mean"], m["proj"]):
        m["mean"], m["proj"] = best[1]

    def feats(fs, per_scene=30000):
        X, y, g = [], [], []
        for i, f in enumerate(fs):
            z = {k: v[:per_scene] for k, v in np.load(f).items()}  # rows are already shuffled
            X.append(scorer_input(z["raw"], z["ctx"], z["kind"]))
            y.append(z["y"])
            g.append(z["pid"] + 1000 * i)
        return np.concatenate(X), np.concatenate(y), np.concatenate(g)

    X, y, g = feats(tr)
    Xv, yv, gv = feats(va)
    print(f"{len(y)} training keypoints, {y.mean():.3f} matched. Average precision inside held-out images: chance "
          f"{np.mean([yv[gv == k].mean() for k in np.unique(gv) if yv[gv == k].sum() >= 8]):.3f}, contrast ranking {mean_ap(-Xv[:, 388], yv, gv):.3f}")
    best = (-1, None)
    for hidden in (16, 64):
        for wd in (1e-2, 1.0):
            q = fit_scorer(X, y, g, Xv, yv, gv, hidden=hidden, wd=wd)
            print(f"  scorer hidden {hidden}, weight decay {wd}: {q[1]:.3f}", flush=True)
            if q[1] > best[0]:
                best = (q[1], q[0])
    s = best[1]
    np.savez(out, **m, **s)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--scenes", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--n-pairs", type=int, default=60)
    f = sub.add_parser("fit")
    f.add_argument("--data", required=True)
    f.add_argument("--out", required=True)
    f.add_argument("--base", default=str(Path(__file__).parent / "dash" / "model.npz"))
    a = ap.parse_args()
    if a.cmd == "extract":
        extract(a.scenes, a.out, a.n_pairs)
    else:
        fit(a.data, a.out, a.base)


if __name__ == "__main__":
    main()
