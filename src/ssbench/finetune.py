"""Self-distillation fine-tuning of ALIKED for in-plane rotation and scale robustness.

Idea: the upright pretrained model (teacher) is good on upright images, so make a copy (student) reproduce the teacher's
output on a rotated and rescaled view of the same image.

  * Pairs: image A is a crop, image B is A under a random similarity (full 360 degree rotation, scale in [1/3, 3] in either
    direction) plus a small perspective jitter and independent photometric changes. The map A -> B is known exactly.
  * Descriptors: teacher keypoints and descriptors on A. The student's descriptor at the corresponding point of B must match
    the teacher descriptor of A (InfoNCE against all other keypoints in the batch, plus a cosine term). Because the target
    is the teacher's own upright descriptor, the student stays in the teacher's descriptor space (so LightGlue weights
    trained for ALIKED still apply) and upright accuracy is anchored.
  * Detector: the student's score map on B must put peaks at the warped teacher keypoints.

Only the student is trained. BatchNorm statistics are frozen (batches are small).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

# ----------------------------------------------------------------------------- geometry


def norm_to_px(kp_norm: torch.Tensor, size: int) -> torch.Tensor:
    """ALIKED's normalised [-1, 1] coordinates to pixels, with its convention px = (kp + 1) / 2 * (size - 1)."""
    return (kp_norm + 1.0) / 2.0 * (size - 1)


def px_to_norm(kp_px: torch.Tensor, size: int) -> torch.Tensor:
    return 2.0 * kp_px / (size - 1) - 1.0


def warp_points_np(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    p = np.c_[pts, np.ones(len(pts))] @ H.T
    return p[:, :2] / p[:, 2:3]


def sample_homography(rng: np.random.Generator, size: int, rot_prob: float = 0.85, scale_range=(1 / 3, 3.0),
                      persp: float = 0.06, max_shift: float = 0.08, max_angle: float = 180.0, angle=None,
                      wide_scale_range=None, wide_prob: float = 0.0):
    """Random map from image A to image B, both size x size. Returns (3x3 float64 matrix, angle in degrees, scale).

    With probability `rot_prob` the angle is uniform in [-max_angle, max_angle], otherwise in [-15, 15]; `angle` fixes it.
    The scale is log-uniform in `scale_range`, or with probability `wide_prob` in `wide_scale_range`."""
    if angle is None:
        angle = rng.uniform(-max_angle, max_angle) if rng.random() < rot_prob else rng.uniform(-15, 15)
    rng_scale = wide_scale_range if (wide_scale_range is not None and rng.random() < wide_prob) else scale_range
    scale = float(np.exp(rng.uniform(np.log(rng_scale[0]), np.log(rng_scale[1]))))
    shift = rng.uniform(-max_shift, max_shift, 2) * size
    c = (size - 1) / 2.0
    corners = np.array([[0, 0], [size - 1, 0], [size - 1, size - 1], [0, size - 1]], dtype=np.float64)
    a = np.deg2rad(angle)
    R = scale * np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    dst = (corners - c) @ R.T + c + shift + rng.uniform(-persp, persp, (4, 2)) * size
    return cv2.getPerspectiveTransform(corners.astype(np.float32), dst.astype(np.float32)).astype(np.float64), float(angle), scale


def photometric(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Moderate, independent appearance change on a float32 RGB image in [0, 1]."""
    x = np.clip(img, 0, 1) ** float(np.exp(rng.uniform(-0.4, 0.4)))
    x = (x - 0.5) * rng.uniform(0.7, 1.3) + 0.5 + rng.uniform(-0.1, 0.1)
    x = x * rng.uniform(0.92, 1.08, 3).astype(np.float32)
    if rng.random() < 0.1:
        x = np.repeat(x.mean(axis=2, keepdims=True), 3, axis=2)
    if rng.random() < 0.3:
        x = cv2.GaussianBlur(x, (0, 0), float(rng.uniform(0.3, 1.0)))
    x = x + rng.normal(0, rng.uniform(0.0, 0.03), x.shape).astype(np.float32)
    return np.clip(x, 0, 1).astype(np.float32)


def make_training_pair(img_rgb: np.ndarray, rng: np.random.Generator, size: int = 256, **hkw):
    """Two views of one photo with exact ground truth. img_rgb is uint8. Returns a dict (A, B float32 HxWx3, H, valid, angle, scale)."""
    h, w = img_rgb.shape[:2]
    f = size * rng.uniform(1.15, 1.8) / min(h, w)
    src = cv2.resize(img_rgb, None, fx=f, fy=f, interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_LINEAR)
    sh, sw = src.shape[:2]
    x0, y0 = int(rng.integers(0, sw - size + 1)), int(rng.integers(0, sh - size + 1))
    A = src[y0:y0 + size, x0:x0 + size]
    H, angle, scale = sample_homography(rng, size, **hkw)
    # B(b) = src(i) with b = H (i - (x0, y0)); shrink the source first when B is a zoom-out, to avoid aliasing
    T = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], dtype=np.float64)
    M, base = H @ T, src
    if scale < 1:
        base = cv2.resize(src, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        M = M @ np.diag([1 / scale, 1 / scale, 1.0])
    B = cv2.warpPerspective(base, M, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    ones = np.full(base.shape[:2], 255, np.uint8)
    valid = cv2.warpPerspective(ones, M, (size, size), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT) > 0
    valid = cv2.erode(valid.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    return {"A": photometric(A.astype(np.float32) / 255.0, rng), "B": photometric(B.astype(np.float32) / 255.0, rng),
            "H": H, "valid": valid, "angle": angle, "scale": scale}


class PairSampler:
    """Draws training pairs deterministically from (seed, step), so a resumed run continues the same stream."""

    def __init__(self, paths, size: int = 256, seed: int = 0, **hkw):
        self.paths, self.size, self.seed, self.hkw = list(paths), size, seed, hkw

    def batch(self, step: int, n: int):
        rng = np.random.default_rng([self.seed, step])
        items = []
        while len(items) < n:
            img = cv2.imread(str(self.paths[int(rng.integers(0, len(self.paths)))]), cv2.IMREAD_COLOR)
            if img is None or min(img.shape[:2]) < self.size:
                continue
            items.append(make_training_pair(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), rng, self.size, **self.hkw))
        return items


# ----------------------------------------------------------------------------- losses


def info_nce(q: torch.Tensor, k: torch.Tensor, temperature: float = 0.1) -> torch.Tensor:
    """Symmetric InfoNCE. Row i of q and row i of k are the positive pair, every other row is a negative."""
    logits = q @ k.t() / temperature
    target = torch.arange(len(q))
    return 0.5 * (F.cross_entropy(logits, target) + F.cross_entropy(logits.t(), target))


def peak_target(pts_px: np.ndarray, scores: np.ndarray, size: int, sigma: float = 1.0) -> np.ndarray:
    """Dense map with a Gaussian of height `score` at each point (maximum where they overlap)."""
    t = np.zeros((size, size), np.float32)
    r = int(math.ceil(3 * sigma))
    for (x, y), s in zip(pts_px, scores):
        xi, yi = int(round(x)), int(round(y))
        x_lo, x_hi, y_lo, y_hi = max(xi - r, 0), min(xi + r + 1, size), max(yi - r, 0), min(yi + r + 1, size)
        if x_lo >= x_hi or y_lo >= y_hi:
            continue
        gx = np.arange(x_lo, x_hi)[None, :] - x
        gy = np.arange(y_lo, y_hi)[:, None] - y
        g = s * np.exp(-(gx ** 2 + gy ** 2) / (2 * sigma ** 2))
        t[y_lo:y_hi, x_lo:x_hi] = np.maximum(t[y_lo:y_hi, x_lo:x_hi], g)
    return t


def score_loss(pred: torch.Tensor, target: torch.Tensor, valid: torch.Tensor, pos_weight: float = 20.0, pos_thresh: float = 0.1) -> torch.Tensor:
    """Peak-weighted squared error between score maps over valid pixels, divided by the number of peak pixels.

    Squared error, not L1: with a target that is zero almost everywhere, an L1 loss is minimised by shrinking the whole map,
    which pushes peaks below the detector threshold (observed: keypoint counts collapsed 30 fold in a first attempt)."""
    pos = (target > pos_thresh).float()
    w = (1.0 + (pos_weight - 1.0) * pos) * valid
    return (w * (pred - target) ** 2).sum() / (pos * valid).sum().clamp(min=1.0)


# ----------------------------------------------------------------------------- training


def freeze_batchnorm(model: torch.nn.Module) -> None:
    for m in model.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.eval()


def teacher_targets(teacher, A: torch.Tensor, max_kpts: int, point_model=None):
    """Teacher outputs on A: keypoints (normalised) and scores sorted by score, the score map, and the descriptors of the
    top `max_kpts` keypoints. With `point_model`, the keypoints come from that model's detector instead of the teacher's (the
    detector the descriptor will be deployed with), and the teacher describes them."""
    with torch.no_grad():
        fm, sm = teacher.extract_dense_map(A)
        if point_model is not None:
            kps, scs, _ = point_model.dkd(point_model.extract_dense_map(A)[1])
        else:
            kps, scs, _ = teacher.dkd(sm)
        order = [s.argsort(descending=True) for s in scs]
        kps, scs = [k[o] for k, o in zip(kps, order)], [s[o] for s, o in zip(scs, order)]
        descs, _ = teacher.desc_head(fm, [k[:max_kpts] for k in kps])
    return kps, scs, descs, sm


def usable(pts: np.ndarray, valid: np.ndarray, size: int, margin: int = 3) -> np.ndarray:
    """Which warped points lie inside the image, away from the border, on valid (non-black) pixels of B."""
    inside = (pts[:, 0] >= margin) & (pts[:, 0] <= size - 1 - margin) & (pts[:, 1] >= margin) & (pts[:, 1] <= size - 1 - margin)
    xi, yi = np.clip(np.round(pts[:, 0]).astype(int), 0, size - 1), np.clip(np.round(pts[:, 1]).astype(int), 0, size - 1)
    return inside & valid[yi, xi]


def training_step(student, teacher, items, size: int, max_kpts: int = 256, w_score: float = 5.0, w_cos: float = 1.0,
                  w_anchor: float = 1.0, anchor_n: int = 2, temperature: float = 0.1, min_kpts: int = 4, point_model=None,
                  desc_only: bool = False):
    """One optimisation step on a list of pairs from make_training_pair. Returns (loss tensor, dict of floats).

    Terms: InfoNCE and cosine between the student's descriptors on B and the teacher's descriptors on A at corresponding
    points; score-map L1 on B against the teacher's score map warped to B (with full-height peaks at the warped keypoints);
    and an anchor that keeps the student equal to the teacher on the upright images A (first `anchor_n` items).
    desc_only: train the descriptor only (no score-map terms). Meant for use with `point_model` = the frozen detector the
    descriptor will be paired with at test time (features.HybridAlikedExtractor), so the detector is never changed."""
    A = torch.from_numpy(np.stack([it["A"] for it in items])).permute(0, 3, 1, 2).contiguous()
    B = torch.from_numpy(np.stack([it["B"] for it in items])).permute(0, 3, 1, 2).contiguous()
    kps_n, scs, descs_T, sm_T = teacher_targets(teacher, A, max_kpts, point_model)
    fm_B, sm_B = student.extract_dense_map(B)

    kps_B, keep, targets = [], [], []
    for i, it in enumerate(items):
        pts = warp_points_np(it["H"], norm_to_px(kps_n[i], size).numpy().astype(np.float64))
        ok = usable(pts, it["valid"], size)
        warped = cv2.warpPerspective(sm_T[i, 0].numpy(), it["H"], (size, size), flags=cv2.INTER_LINEAR)
        peaks = peak_target(pts[ok], scs[i].numpy()[ok], size)  # every teacher keypoint defines a full-height score peak
        targets.append(np.maximum(warped, peaks))
        k = ok[:max_kpts]  # the descriptor targets are the first max_kpts keypoints
        keep.append(torch.from_numpy(k))
        kps_B.append(px_to_norm(torch.from_numpy(pts[:max_kpts][k]).float(), size))
    valid = torch.from_numpy(np.stack([it["valid"] for it in items])).float()[:, None]
    loss_score = sm_B.sum() * 0.0 if desc_only else score_loss(sm_B, torch.from_numpy(np.stack(targets))[:, None], valid)

    # descriptors at the warped points; pairs with too few points get a dummy point whose output is dropped
    has = [len(k) >= min_kpts for k in kps_B]
    descs_S, _ = student.desc_head(fm_B, [k if h else torch.zeros(1, 2) for k, h in zip(kps_B, has)])
    q = [d for d, h in zip(descs_S, has) if h]
    key = [dt[kp] for dt, kp, h in zip(descs_T, keep, has) if h]
    info = {"score": float(loss_score.detach()), "n_kpts": 0}
    loss = w_score * loss_score
    if q:
        q, key = torch.cat(q), torch.cat(key)
        loss_nce = info_nce(q, key, temperature)
        loss_cos = (1.0 - (q * key).sum(dim=1)).mean()
        loss = loss + loss_nce + w_cos * loss_cos
        info.update(nce=float(loss_nce.detach()), cos=float(loss_cos.detach()), n_kpts=len(q),
                    top1=float(((q @ key.t()).argmax(dim=1) == torch.arange(len(q))).float().mean()))
    if anchor_n > 0:
        n = min(anchor_n, len(items))
        fm_A, sm_A = student.extract_dense_map(A[:n])
        dA, _ = student.desc_head(fm_A, [k[:max_kpts] for k in kps_n[:n]])
        a_cos = torch.cat([1.0 - (d * t).sum(dim=1) for d, t in zip(dA, descs_T[:n])]).mean()
        a_score = sm_A.sum() * 0.0 if desc_only else score_loss(sm_A, sm_T[:n], torch.ones_like(sm_T[:n]))
        loss = loss + w_anchor * (a_cos + a_score)
        info.update(anchor_cos=float(a_cos.detach()), anchor_score=float(a_score.detach()))
    info["loss"] = float(loss.detach())
    return loss, info


@torch.no_grad()
def validate(model, items, size: int, ratio: float = 0.9, px: float = 3.0, point_model=None):
    """End-to-end check on fixed pairs: detect and describe both views with `model`, match (mutual NN + ratio test)
    and count matches within `px` pixels of the ground-truth map. Returns overall and per-angle-bucket numbers.
    With `point_model`, keypoints come from that model's detector and `model` only describes them (the deployed hybrid)."""
    from .matching import match_ratio_mnn

    model.eval()
    rows = []
    for it in items:
        views = []
        for key in ("A", "B"):
            x = torch.from_numpy(it[key]).permute(2, 0, 1)[None]
            if point_model is None:
                o = model(x, image_size=torch.tensor([[size, size]]))[0]
                views.append((o.keypoints.numpy(), o.descriptors.numpy()))
            else:
                with torch.no_grad():
                    kp = point_model(x, image_size=torch.tensor([[size, size]]))[0].keypoints
                    d, _ = model.desc_head(model.extract_dense_map(x)[0], [px_to_norm(kp, size)])
                views.append((kp.numpy(), d[0].numpy()))
        (k0, d0), (k1, d1) = views
        if len(k0) < 2 or len(k1) < 2:
            rows.append((abs(it["angle"]), it["scale"], 0, 0, min(len(k0), len(k1))))
            continue
        m = match_ratio_mnn(d0, d1, ratio=ratio)
        if len(m):
            err = np.linalg.norm(warp_points_np(it["H"], k0[m[:, 0]].astype(np.float64)) - k1[m[:, 1]], axis=1)
            rows.append((abs(it["angle"]), it["scale"], int((err < px).sum()), len(m), min(len(k0), len(k1))))
        else:
            rows.append((abs(it["angle"]), it["scale"], 0, 0, min(len(k0), len(k1))))
    a = np.array(rows, dtype=float)
    out = {}
    for name, sel in (("all", np.ones(len(a), bool)), ("rot<15", a[:, 0] < 15), ("rot15-30", (a[:, 0] >= 15) & (a[:, 0] < 30)),
                      ("rot30-45", (a[:, 0] >= 30) & (a[:, 0] < 45)), ("rot>=45", a[:, 0] >= 45)):
        if sel.any():
            out[name] = {"correct": round(float(a[sel, 2].mean()), 1), "precision": round(float(a[sel, 2].sum() / max(a[sel, 3].sum(), 1)), 3),
                         "kpts": round(float(a[sel, 4].mean()))}
    return out


def build_models(init: str = "aliked-n16", teacher_name: str = "aliked-n16"):
    from kornia.feature import ALIKED

    teacher = ALIKED.from_pretrained(teacher_name).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    student = ALIKED.from_pretrained(init)
    return student, teacher


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True, help="directory of training photos (must not contain test images)")
    ap.add_argument("--out", required=True, help="checkpoint directory")
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--init", default="aliked-n16rot", help="student initialisation (kornia ALIKED weights)")
    ap.add_argument("--teacher", default="aliked-n16", help="frozen upright teacher")
    ap.add_argument("--max-angle", type=float, default=55.0, help="training rotations are uniform in +-this many degrees")
    ap.add_argument("--scale-min", type=float, default=0.75)
    ap.add_argument("--scale-max", type=float, default=1.33)
    ap.add_argument("--persp", type=float, default=0.03)
    ap.add_argument("--wide-scale-min", type=float, default=None, help="with --wide-prob, a second, wider log-uniform scale range")
    ap.add_argument("--wide-scale-max", type=float, default=None)
    ap.add_argument("--wide-prob", type=float, default=0.0)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--val-images", type=int, default=100, help="the last N images (sorted by name) are held out for validation")
    ap.add_argument("--val-pairs", type=int, default=48)
    ap.add_argument("--val-every", type=int, default=300)
    ap.add_argument("--ckpt-every", type=int, default=200)
    ap.add_argument("--w-score", type=float, default=5.0)
    ap.add_argument("--anchor-n", type=int, default=2)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--points-from", default=None, help="kornia ALIKED weights whose detector picks the training points (e.g. aliked-n16rot)")
    ap.add_argument("--desc-only", action="store_true", help="train the descriptor only; deploy with the --points-from detector")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    paths = sorted(Path(args.images).glob("*.jpg"))
    train_paths, val_paths = paths[:-args.val_images], paths[-args.val_images:]
    print(f"{len(train_paths)} training images, {len(val_paths)} held-out validation images", flush=True)
    hkw = dict(max_angle=args.max_angle, scale_range=(args.scale_min, args.scale_max), persp=args.persp, max_shift=0.05)
    if args.wide_prob > 0:
        hkw.update(wide_scale_range=(args.wide_scale_min, args.wide_scale_max), wide_prob=args.wide_prob)
    sampler = PairSampler(train_paths, args.size, args.seed, **hkw)
    val_items = PairSampler(val_paths, args.size, seed=12345, **hkw).batch(0, args.val_pairs)

    student, teacher = build_models(args.init, args.teacher)
    point_model = None
    if args.points_from:
        from kornia.feature import ALIKED

        point_model = ALIKED.from_pretrained(args.points_from).eval()
        for p_ in point_model.parameters():
            p_.requires_grad_(False)
    freeze_batchnorm(student.train())
    opt = torch.optim.AdamW([p for p in student.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
    state_path, step, log = out / f"{args.tag}_state.pt", 0, []
    if args.resume and state_path.exists():
        st = torch.load(state_path, map_location="cpu", weights_only=False)
        student.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); step, log = st["step"], st["log"]
        print(f"resumed at step {step}", flush=True)
    if step == 0:
        base = validate(teacher, val_items, args.size, point_model=point_model)
        print("teacher on validation pairs:", json.dumps(base), flush=True)
        init_val = validate(student, val_items, args.size, point_model=point_model)
        print("initial student on validation pairs:", json.dumps(init_val), flush=True)
        log.append({"step": 0, "val_teacher": base, "val": init_val})

    t0, acc = time.perf_counter(), {}
    while step < args.steps:
        lr = args.lr * min(1.0, (step + 1) / args.warmup) * 0.5 * (1 + math.cos(math.pi * step / args.steps))
        for g in opt.param_groups:
            g["lr"] = lr
        student.train(); freeze_batchnorm(student)
        loss, info = training_step(student, teacher, sampler.batch(step, args.batch), args.size, w_score=args.w_score,
                                 anchor_n=args.anchor_n, point_model=point_model, desc_only=args.desc_only)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()
        step += 1
        for k, v in info.items():
            acc.setdefault(k, []).append(v)
        if step % 25 == 0:
            msg = " ".join(f"{k}={np.nanmean(v):.3f}" for k, v in acc.items())
            print(f"step {step}/{args.steps} lr={lr:.2e} {msg} | {(time.perf_counter() - t0) / 60:.1f} min", flush=True)
            log.append({"step": step, "train": {k: float(np.nanmean(v)) for k, v in acc.items()}})
            acc = {}
        if step % args.val_every == 0 or step == args.steps:
            v = validate(student, val_items, args.size, point_model=point_model)
            print("validation:", json.dumps(v), flush=True)
            log.append({"step": step, "val": v})
        if step % args.ckpt_every == 0 or step == args.steps:
            torch.save({"model": student.state_dict(), "step": step}, out / f"{args.tag}.pt")
            torch.save({"model": student.state_dict(), "opt": opt.state_dict(), "step": step, "log": log}, state_path)
            (out / f"{args.tag}_log.json").write_text(json.dumps(log))
    print("done", flush=True)


if __name__ == "__main__":
    main()
