"""Train LightGlue (Lindenberger et al., ICCV 2023) on DASH descriptors, on a CPU or one GPU.

  python -m ssbench.lg_train extract --scenes <posed scenes> --out <data>       features and true matches, one file per scene (CPU)
  python -m ssbench.lg_train warm    --scenes <posed scenes> --out warm.npz      start from the SIFT weights (see warm_start)
  python -m ssbench.lg_train train   --data <data> --warm warm.npz --out ckpt.pt --steps 20000 --batch 32      (resumes from ckpt.pt)

<posed scenes> has the layout that dash_train reads. The last VAL_SCENES scenes never train anything.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from .dash_train import VAL_SCENES, scene_pairs, transfer

POS_PX, NEG_PX = 3.0, 5.0  # a true match reprojects within 3 px both ways; a keypoint with nothing within 5 px has no match


def true_matches(k0, k1, v0, v1):
    """For each keypoint of view 0 its true match in view 1: index, -1 for none, -2 for unknown (left out of the loss). And the reverse."""
    from scipy.spatial import cKDTree

    q0, ok0 = transfer(k0.astype(float), v0["d"], v1["d"], v0["K"], v0["W"], v1["K"], v1["W"])
    q1, ok1 = transfer(k1.astype(float), v1["d"], v0["d"], v1["K"], v1["W"], v0["K"], v0["W"])
    d0, j0 = cKDTree(k1).query(q0)
    d1, j1 = cKDTree(k0).query(q1)
    gt = []
    for d, j, ok, back, dback, okb in ((d0, j0, ok0, j1, d1, ok1), (d1, j1, ok1, j0, d0, ok0)):
        g = np.full(len(d), -2, np.int16)
        g[ok & (d > NEG_PX)] = -1
        m = ok & okb[j] & (back[j] == np.arange(len(d))) & (d < POS_PX) & (dback[j] < POS_PX)
        g[m] = j[m]
        gt.append(g)
    return gt


def _images(folder):
    return max(glob.glob(f"{folder}/*/"), key=lambda s: len(os.listdir(s)))


def _extract_scene(a):
    folder, out, n_pairs, n_kpts, seed = a
    from .features import get_extractor

    f = Path(out) / f"{Path(folder).name}.npz"
    if f.exists():
        return f.name, "cached"
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    ext, views, recs = get_extractor("dash3d", n_kpts), {}, []

    def view(v):
        if v["name"] not in views:
            x = ext.extract(cv2.cvtColor(cv2.imread(v["name"]), cv2.COLOR_BGR2RGB))
            views[v["name"]] = (len(views), x)
        return views[v["name"]]

    for a, b in scene_pairs(_images(folder), n_pairs, np.random.default_rng(seed)):
        (i, x), (j, y) = view(a), view(b)
        if min(len(x), len(y)) < n_kpts // 2:
            continue
        g0, g1 = true_matches(x.keypoints, y.keypoints, a, b)
        if (g0 >= 0).sum() < 20:
            continue
        pad = lambda g: np.pad(g, (0, n_kpts - len(g)), constant_values=-2)
        recs.append((i, j, pad(g0), pad(g1)))
    if not recs:
        return f.name, 0
    V = [v for _, v in sorted(views.values(), key=lambda t: t[0])]
    n = np.array([len(v) for v in V])
    P = lambda k, t: np.stack([np.pad(getattr(v, k), [(0, n_kpts - len(v))] + [(0, 0)] * (getattr(v, k).ndim - 1)) for v in V]).astype(t)
    np.savez(f, n=n, size=np.array([v.image_size for v in V], np.float32), keypoints=P("keypoints", np.float32), scales=P("scales", np.float32),
             descriptors=P("descriptors", np.float16), i=np.array([r[0] for r in recs]), j=np.array([r[1] for r in recs]),
             gt0=np.stack([r[2] for r in recs]), gt1=np.stack([r[3] for r in recs]))
    return f.name, len(recs), f"{np.mean([(r[2] >= 0).sum() for r in recs]):.0f} true matches per pair"


def extract(scenes, out, n_pairs, n_kpts, workers):
    from multiprocessing import Pool

    Path(out).mkdir(parents=True, exist_ok=True)
    names = [s.strip() for s in open(Path(scenes) / "scenes.txt") if s.strip()]
    json.dump(names, open(Path(out) / "scenes.json", "w"))
    with Pool(workers, maxtasksperchild=1) as p:
        for r in p.imap_unordered(_extract_scene, [(f"{scenes}/{s}", out, n_pairs, n_kpts, i) for i, s in enumerate(names)]):
            print(*r, flush=True)


def new_model(weights="sift"):
    """LightGlue with the pretrained weights and without early exits. It takes 128 numbers per keypoint, plus its size and angle."""
    from kornia.feature import LightGlue

    return LightGlue(weights, depth_confidence=-1, width_confidence=-1)


def warm_start(scenes, n_images=150, ridge=1e-3, seed=0):
    """Linear map from DASH descriptors to upright RootSIFT descriptors of the same keypoints, by least squares on training scenes.

    Put in front of LightGlue-SIFT's input layer, it lets the pretrained network read DASH descriptors before any training.
    Returns (128 x 128 matrix, offset, share of variance explained on images left out)."""
    from .features import get_extractor, sift_keypoints, to_rootsift

    names = [s.strip() for s in open(Path(scenes) / "scenes.txt") if s.strip()][:-VAL_SCENES]
    files = [f for s in names for f in sorted(glob.glob(_images(f"{scenes}/{s}") + "*.jpg"))]
    ext, X, Y = get_extractor("dash3d", 2048), [], []
    for i in np.random.default_rng(seed).permutation(len(files))[:n_images]:
        rgb = cv2.cvtColor(cv2.imread(files[i]), cv2.COLOR_BGR2RGB)
        f = ext.extract(rgb)
        k = np.c_[f.keypoints, f.scales / 2, np.zeros(len(f)), f.scores]
        kept, d = cv2.SIFT_create().compute(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), sift_keypoints(k))
        if len(kept) == len(f):
            X.append(f.descriptors.astype(float))
            Y.append(to_rootsift(d.astype(np.float32)).astype(float))
    cut = max(1, len(X) // 10)
    x, y = np.concatenate(X[cut:]), np.concatenate(Y[cut:])
    mx, my = x.mean(0), y.mean(0)
    A = np.linalg.solve((x - mx).T @ (x - mx) + ridge * len(x) * np.eye(x.shape[1]) / x.shape[1], (x - mx).T @ (y - my)).T
    b = my - A @ mx
    x, y = np.concatenate(X[:cut]), np.concatenate(Y[:cut])
    return A.astype(np.float32), b.astype(np.float32), 1 - ((x @ A.T + b - y) ** 2).sum() / ((y - my) ** 2).sum()


def apply_warm_start(model, A, b):
    with torch.no_grad():
        W, c = model.input_proj.weight.clone(), model.input_proj.bias.clone()
        model.input_proj.weight.copy_(W @ torch.from_numpy(A))
        model.input_proj.bias.copy_(c + W @ torch.from_numpy(b))
    return model


class Pairs(torch.utils.data.Dataset):
    """Training pairs with n_kpts keypoints per view: the strongest ones, or in training half of them drawn at random."""

    def __init__(self, data, n_kpts, train):
        names = json.load(open(Path(data) / "scenes.json"))
        names = names[:-VAL_SCENES] if train else names[-VAL_SCENES:]
        self.S = [dict(np.load(f)) for s in names if (f := Path(data) / f"{s}.npz").exists()]
        self.idx = [(s, p) for s, z in enumerate(self.S) for p in range(len(z["i"])) if min(z["n"][z["i"][p]], z["n"][z["j"][p]]) >= n_kpts]
        self.n, self.train = n_kpts, train

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, q):
        s, p = self.idx[q]
        # drawn from PyTorch's generator, which train() seeds (also in loader workers), so that a seed repeats a run
        z, rng = self.S[s], np.random.default_rng(int(torch.randint(2 ** 62, ()))) if self.train else None
        v, g = [z["i"][p], z["j"][p]], [z["gt0"][p], z["gt1"][p]]
        if self.train and rng.random() < .5:
            v, g = v[::-1], g[::-1]
        zoom = 2 ** rng.uniform(0, 1.2) if self.train else 1.0  # these images are about 800 px wide, test images up to 1600
        keep, out = [], []
        for a in v:
            k = np.arange(self.n)
            if self.train and rng.random() < .5:
                k = np.sort(rng.permutation(z["n"][a])[:self.n])
            keep.append(k)
            out.append(dict(keypoints=z["keypoints"][a][k], descriptors=z["descriptors"][a][k].astype(np.float32), scales=z["scales"][a][k] * np.float32(zoom),
                            oris=np.zeros(self.n, np.float32), image_size=z["size"][a]))
        gt = []
        for t in (0, 1):  # indices change with the choice of keypoints; a true match that was left out becomes "unknown"
            back = np.full(len(g[1 - t]) + 2, -2)  # the last two entries keep -2 and -1 as they are
            back[-1] = -1
            back[keep[1 - t]] = np.arange(self.n)
            gt.append(back[g[t][keep[t]]].astype(np.int64))
        return dict(image0=out[0], image1=out[1], gt0=gt[0], gt1=gt[1])


def forward(model, batch, all_layers=True):
    """Log assignment matrices of every layer, or of the last one. Same computation as kornia's LightGlue without early exits."""
    from kornia.feature.lightglue import normalize_keypoints

    d, e = [], []
    for s in ("image0", "image1"):
        x = batch[s]
        k = normalize_keypoints(x["keypoints"], x["image_size"])
        k = torch.cat([k, x["scales"][..., None] * model.conf.scale_coef, x["oris"][..., None]], -1)
        d.append(model.input_proj(x["descriptors"].contiguous()))
        e.append(model.posenc(k))
    out, L = [], model.conf.n_layers
    for i in range(L):
        d = model.transformers[i](*d, *e)
        if all_layers or i == L - 1:
            out.append(model.log_assignment[i](*d)[0])
    return out


def loss_fn(logp, gt0, gt1):
    """Negative log likelihood of the true matches and of the keypoints that have none, half the weight each. Unknown ones don't count."""
    logp = logp.float()
    pos, n0, n1 = gt0 >= 0, gt0 == -1, gt1 == -1
    j = gt0.clamp(min=0)
    mean = lambda v, m: (v * m).sum(1) / m.sum(1).clamp(min=1)
    p = mean(logp[:, :-1, :-1].gather(2, j[..., None])[..., 0], pos)
    neg = .5 * (mean(logp[:, :-1, -1], n0) + mean(logp[:, -1, :-1], n1))
    return -(.5 * p + .5 * neg).mean()


def total_loss(outs, gt0, gt1, gamma=.8):
    w = [gamma ** (len(outs) - 1 - i) for i in range(len(outs))]
    return sum(a * loss_fn(o, gt0, gt1) for a, o in zip(w, outs)) / sum(w)


def to(x, dev):
    return {k: to(v, dev) for k, v in x.items()} if isinstance(x, dict) else x.to(dev, non_blocking=True)


@torch.no_grad()
def validate(model, loader, dev, threshold=.1):
    """Loss, and precision and recall of the matches a pair would get, over keypoints whose truth is known."""
    from kornia.feature.lightglue import filter_matches

    model.eval()
    L, tp, fp, npos = [], 0, 0, 0
    for b in loader:
        b = to(b, dev)
        logp = forward(model, b, False)[-1]
        L.append(float(loss_fn(logp, b["gt0"], b["gt1"])))
        m, g = filter_matches(logp.float(), threshold)[0], b["gt0"]
        tp += int(((m >= 0) & (m == g)).sum())
        fp += int(((m >= 0) & (m != g) & (g != -2)).sum())
        npos += int((g >= 0).sum())
    model.train()
    return dict(loss=float(np.mean(L)), precision=tp / max(1, tp + fp), recall=tp / max(1, npos))


def train(a):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed)
    T, V = Pairs(a.data, a.kpts, True), Pairs(a.data, a.kpts, False)
    if a.val_pairs < len(V):
        V = torch.utils.data.Subset(V, np.random.default_rng(0).permutation(len(V))[:a.val_pairs].tolist())
    kw = dict(num_workers=a.workers, pin_memory=dev == "cuda")
    val = torch.utils.data.DataLoader(V, a.batch, **kw)
    model = new_model().to(dev)
    model.requires_grad_(True)
    if a.warm:
        z = np.load(a.warm)
        apply_warm_start(model.cpu(), z["A"], z["b"]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), a.lr, weight_decay=.01)
    lr = lambda s: min(1, (s + 1) / a.warmup) * (.5 * (1 + math.cos(math.pi * min(1, s / a.steps))) * .95 + .05)
    log, step, best = [], 0, None
    if Path(a.out).exists():
        c = torch.load(a.out, map_location=dev, weights_only=False)
        model.load_state_dict(c["model"])
        opt.load_state_dict(c["opt"])
        log, step, best = c["log"], c["step"], c["best"]
        print("resumed at step", step, flush=True)

    def save():
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), log=log, step=step, best=best), a.out + ".tmp")
        os.replace(a.out + ".tmp", a.out)

    def check():
        nonlocal best
        r = dict(step=step, **validate(model, val, dev))
        log.append(r)
        if best is None or r["loss"] < best:
            best = r["loss"]
            np.savez(str(Path(a.out).with_suffix(".npz")), **{k: v.half().cpu().numpy() for k, v in model.state_dict().items()})
        save()
        print({k: round(v, 4) for k, v in r.items()}, flush=True)

    print(f"{len(T)} training pairs, {len(V)} validation pairs, {dev}", flush=True)
    if not log:
        check()
    t0, run = time.time(), []
    while step < a.steps:
        for b in torch.utils.data.DataLoader(T, a.batch, shuffle=True, drop_last=True, persistent_workers=False, **kw):
            b = to(b, dev)
            for g in opt.param_groups:
                g["lr"] = a.lr * lr(step)
            with torch.autocast("cuda", torch.bfloat16, enabled=dev == "cuda"):
                outs = forward(model, b, not a.last_layer_only)
            loss = total_loss(outs, b["gt0"], b["gt1"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            n = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if torch.isfinite(n):
                opt.step()
            step += 1
            run.append(float(loss.detach()))
            if step % a.log_every == 0:
                print(f"step {step} loss {np.mean(run[-a.log_every:]):.4f} {(time.time() - t0) / len(run):.2f} s/step", flush=True)
            if step % a.val_every == 0 or step >= a.steps:
                check()
            if step >= a.steps:
                break


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["extract", "warm", "train"])
    for k in ("scenes", "out", "data", "warm"):
        ap.add_argument("--" + k)
    for k, v in dict(pairs=100, kpts=2048, workers=2, steps=20000, batch=32, warmup=200, seed=0, val_every=1000, val_pairs=200, log_every=50).items():
        ap.add_argument("--" + k.replace("_", "-"), type=int, default=v)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--last-layer-only", action="store_true", help="skip the loss on the inner layers: cheaper, but early exits stop working")
    a = ap.parse_args()
    if a.what == "extract":
        extract(a.scenes, a.out, a.pairs, a.kpts, a.workers)
    elif a.what == "warm":
        A, b, r2 = warm_start(a.scenes)
        np.savez(a.out, A=A, b=b)
        print(f"explains {100 * r2:.1f}% of the variance of RootSIFT on images left out")
    else:
        train(a)


if __name__ == "__main__":
    main()
