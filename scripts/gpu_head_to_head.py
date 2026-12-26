"""DASH against neural matchers on one graphics processor: time per pair, and pose accuracy on the ETH3D test pairs.

SSBENCH_XFEAT_DIR=<clone> PYTHONPATH=src python scripts/gpu_head_to_head.py --root <eth3d test> [--time-pairs 21] [--accuracy] --out result.json

Every method gets the two photos in the computer's memory and must return matched points there, so moving data to and from the GPU counts.
Each time is the best of 3 runs, after a warm-up run per pair; the figure is the median over the pairs. Pose estimation is not timed.
The neural methods get the setup that favours them: both photos in one batch where they have one size, no detour through the processor between
their steps, and a "fast" row with 16-bit floats and LightGlue's early stopping and point pruning.
"""
import argparse
import functools
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import cv2
import numpy as np
import torch

ORDERS = 3


class Aliked:
    """ALIKED-n16 and LightGlue from kornia, all on the GPU."""

    def __init__(self, dev, kpts, fast=False):
        from kornia.feature import ALIKED, LightGlue

        self.dev, self.kpts = dev, kpts
        self.net = ALIKED.from_pretrained("aliked-n16", detection_threshold=0.2 if kpts <= 2048 else 0.01).eval().to(dev)  # as "aliked" and "aliked_low" in features.py
        self.lg = LightGlue("aliked", **(dict(mp=True) if fast else dict(depth_confidence=-1, width_confidence=-1))).eval().to(dev)

    def tensor(self, rgb):
        h, w = rgb.shape[:2]
        x = torch.from_numpy(rgb).to(self.dev).permute(2, 0, 1)[None].float() / 255
        return torch.nn.functional.pad(x, (0, -w % 32, 0, -h % 32))

    def features(self, photos):
        size = [torch.tensor([[p.shape[1], p.shape[0]]], device=self.dev) for p in photos]
        x = [self.tensor(p) for p in photos]
        out = self.net(torch.cat(x), image_size=torch.cat(size)) if x[0].shape == x[1].shape else [self.net(a, image_size=s)[0] for a, s in zip(x, size)]
        f = []
        for o, s in zip(out, size):
            k, d, c = o.keypoints, o.descriptors, o.keypoint_scores
            inside = ((k >= 0) & (k < s)).all(1)
            k, d, c = k[inside], d[inside], c[inside]
            i = c.argsort(descending=True)[: self.kpts]
            f.append(dict(keypoints=k[i][None], descriptors=d[i][None], image_size=s.float()))
        return f

    @torch.inference_mode()
    def __call__(self, gray, rgb):
        a, b = self.features(rgb)
        m = self.lg({"image0": a, "image1": b})["matches0"][0]
        i = torch.nonzero(m > -1)[:, 0]
        return a["keypoints"][0, i].cpu().numpy(), b["keypoints"][0, m[i]].cpu().numpy()


class AuthorsAliked:
    """ALIKED-n16 and LightGlue from the LightGlue authors' own package, to check that kornia's version is not needlessly slow. Timed only."""

    def __init__(self, dev, kpts, fast=False):
        from lightglue import ALIKED, LightGlue

        self.dev = dev
        self.net = ALIKED(max_num_keypoints=kpts, detection_threshold=0.2 if kpts <= 2048 else 0.01).eval().to(dev)
        self.lg = LightGlue("aliked", **(dict(mp=True) if fast else dict(depth_confidence=-1, width_confidence=-1))).eval().to(dev)

    @torch.inference_mode()
    def __call__(self, gray, rgb):
        a, b = (self.net.extract(torch.from_numpy(p).to(self.dev).permute(2, 0, 1).float() / 255, resize=None) for p in rgb)
        m = self.lg({"image0": a, "image1": b})["matches"][0]
        return a["keypoints"][0, m[:, 0]].cpu().numpy(), b["keypoints"][0, m[:, 1]].cpu().numpy()


class XFeat:
    """The authors' code: XFeat with their small LightGlue (LighterGlue), or with their mutual nearest neighbours."""

    def __init__(self, dev, kpts, learned):
        from ssbench import xfeat

        self.m, self.kpts, self.learned = xfeat.model(), kpts, learned
        self.m.dev, self.m.net = dev, self.m.net.to(dev)
        if learned:
            self.g = xfeat.lighterglue()
            self.g.dev, self.g.net = dev, self.g.net.to(dev)

    @torch.inference_mode()
    def __call__(self, gray, rgb):
        f = [self.m.detectAndCompute(self.m.parse_input(p), top_k=self.kpts)[0] for p in rgb]
        a, b = f
        if self.learned:
            size = lambda p: torch.tensor([[p.shape[1], p.shape[0]]], device=self.m.dev)
            m = self.g(dict(keypoints0=a["keypoints"][None], keypoints1=b["keypoints"][None], descriptors0=a["descriptors"][None], descriptors1=b["descriptors"][None],
                            image_size0=size(rgb[0]), image_size1=size(rgb[1])))["matches"][0]
            i, j = m[:, 0], m[:, 1]
        else:
            i, j = self.m.match(a["descriptors"], b["descriptors"], min_cossim=-1)
        return a["keypoints"][i].cpu().numpy(), b["keypoints"][j].cpu().numpy()


class Dash:
    def __init__(self, dev, kpts, backend="gpu", **kw):
        from dashcv import DashPairMatcher

        self.m = DashPairMatcher(kpts, backend=backend, consistent=True, **(dict(device=dev) if backend == "gpu" else dict(threads=8)), **kw)

    def __call__(self, gray, rgb):
        return self.m.match(*gray, angle=0.0)[:2]


# name: (constructor, PoseLib threshold in pixels as chosen on the ETH3D tuning scenes for that method; 1 px where none was chosen; None: timed only)
METHODS = {
    "DASH": (lambda d: Dash(d, 8192), 0.5),
    "DASH, viewpoint correction, 16384": (lambda d: Dash(d, 16384, views=True), 1),
    "DASH, everything on, 16384": (lambda d: Dash(d, 16384, views=True, saddles=True, grow=True), 1),
    "ALIKED 2048 + LightGlue": (lambda d: Aliked(d, 2048), 1),
    "ALIKED 2048 + LightGlue, fast": (lambda d: Aliked(d, 2048, True), 1),
    "ALIKED 4096 + LightGlue": (lambda d: Aliked(d, 4096), 1),
    "ALIKED 4096 + LightGlue, fast": (lambda d: Aliked(d, 4096, True), 1),
    "ALIKED 8192 + LightGlue": (lambda d: Aliked(d, 8192), 1),
    "ALIKED 8192 + LightGlue, fast": (lambda d: Aliked(d, 8192, True), 1),
    "ALIKED 2048 + LightGlue, authors' code": (lambda d: AuthorsAliked(d, 2048), None),
    "ALIKED 2048 + LightGlue, authors' code, fast": (lambda d: AuthorsAliked(d, 2048, True), None),
    "ALIKED 4096 + LightGlue, authors' code, fast": (lambda d: AuthorsAliked(d, 4096, True), None),
    "XFeat 4096 + LighterGlue": (lambda d: XFeat(d, 4096, True), 1),
    "XFeat 4096, nearest neighbours": (lambda d: XFeat(d, 4096, False), 1),
}
ON_THE_PROCESSOR = {"DASH": dict(kpts=8192), "DASH, viewpoint correction, 16384": dict(kpts=16384, views=True)}


@functools.lru_cache(maxsize=None)
def photo(path):
    from ssbench.features import load_image

    rgb = np.ascontiguousarray(load_image(path, 1600)[0])
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), rgb


def photos(root, p):
    """Gray and colour versions of both photos; all are kept in memory (4 GB for ETH3D)."""
    return tuple(zip(*(photo(f"{root}/images/{n}") for n in (p.name0, p.name1))))


def ms(f, g, sync):
    sync()
    t = time.perf_counter()
    f(*g)
    sync()
    return 1e3 * (time.perf_counter() - t)


def errors(job):
    """Pose error of one pair for each match order, estimated as in bench_xfeat.py ("poselib10k")."""
    from ssbench.bench_xfeat import poselib_error

    i, x, y, T, K0, K1, th = job
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    e = []
    for o in range(ORDERS):
        q = np.random.default_rng([o, i]).permutation(len(x)) if o else np.arange(len(x))
        e.append(float(poselib_error(T, x[q], y[q], K0, K1, th, (1000, 10000))))
    return e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--time-pairs", type=int, default=21)
    ap.add_argument("--accuracy", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="score only the first so many pairs, to try it out")
    ap.add_argument("--methods", nargs="+", choices=list(METHODS), default=list(METHODS))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from ssbench.data import find_pairs_file, load_pairs

    dev = torch.device(a.device)
    sync = torch.cuda.synchronize if dev.type == "cuda" else lambda: None
    P = load_pairs(find_pairs_file(a.root))
    G = [photos(a.root, p) for p in P[:: max(1, len(P) // a.time_pairs)][: a.time_pairs]]
    res = dict(gpu=torch.cuda.get_device_name() if dev.type == "cuda" else "none", torch=torch.__version__, time_pairs=len(G), times={}, aliked_ms={}, errors={}, matches={})

    def timed(name, f):
        t, n = [], []
        for g in G:
            n.append(len(f(*g)[0]))
            t.append(min(ms(f, g, sync) for _ in range(3)))
        if isinstance(f, Aliked):  # how much of it is ALIKED, the rest being LightGlue
            with torch.inference_mode():
                res["aliked_ms"][name] = round(float(np.median([min(ms(lambda gray, rgb: f.features(rgb), g, sync) for _ in range(3)) for g in G])), 1)
        res["times"][name] = dict(median_ms=round(float(np.median(t)), 1), slowest_ms=round(float(max(t)), 1), median_matches=int(np.median(n)))
        print(name, res["times"][name], flush=True)

    for name, kw in ON_THE_PROCESSOR.items():
        if name in a.methods:
            timed(f"{name} (C++, 8 cores)", Dash(None, backend="native", **kw))
    for name in a.methods:
        make, th = METHODS[name]
        f = make(dev)
        timed(name, f)
        json.dump(res, open(a.out, "w"))
        if a.accuracy and th:
            with ProcessPoolExecutor(min(7, os.cpu_count()), get_context("spawn")) as ex:
                jobs = []
                for i, p in enumerate(P[: a.limit or None]):
                    x, y = f(*photos(a.root, p))
                    jobs.append(ex.submit(errors, (i, x, y, p.T_0to1, p.K0, p.K1, th)))
                    res["matches"].setdefault(name, []).append(len(x))
                res["errors"][name] = [j.result() for j in jobs]
            json.dump(res, open(a.out, "w"))
            print("  scored", len(jobs), "pairs", flush=True)
        del f
        if dev.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    sys.exit(main())
