"""C++ against Python, on the same inputs: PYTHONPATH=src python scripts/time_native.py [--root <megadepth1500 dir>]"""
import argparse
import json
import time

import cv2
import numpy as np
import skimage.data as sd
import torch

from dashcv import native
from ssbench import analysis, dash_train, detector, geometry, matching, metrics, refine
from dashcv import DashPairMatcher

ap = argparse.ArgumentParser()
ap.add_argument("--root")
a = ap.parse_args()
r, out = np.random.default_rng(0), {}


def ms(f, n=5):
    t = []
    for _ in range(n):
        s = time.perf_counter()
        f()
        t.append(time.perf_counter() - s)
    return 1e3 * min(t)


def row(name, py, cc):
    out[name] = dict(python_ms=ms(py, 3), native_ms=ms(cc))
    print(f"{name:42s} {out[name]['python_ms']:9.1f} {out[name]['native_ms']:9.2f} {out[name]['python_ms'] / out[name]['native_ms']:7.1f}x", flush=True)


u = lambda n: (lambda x: x / np.linalg.norm(x, axis=1, keepdims=True))(r.normal(size=(n, 128)).astype(np.float32))
for n in (2048, 8192):
    x, y = u(n), u(n)
    row(f"ratio matching, {n} x {n}", lambda: matching.match_ratio_mnn_py(x, y), lambda: matching.match_ratio_mnn(x, y))
im = np.ascontiguousarray(sd.astronaut())
ka = r.uniform(40, 470, (700, 2))
kb = ka + r.normal(0, .7, (700, 2))
row("match refinement, 700 matches", lambda: refine.refine_matches(im, im, ka, kb, force_python=True), lambda: refine.refine_matches(im, im, ka, kb))
e, idx = r.exponential(8, 1500), r.integers(0, 1500, (2000, 1500))
row("bootstrap, 2000 x 1500 errors", lambda: metrics.resampled_auc_py(e, idx, (5, 10, 20)), lambda: metrics.resampled_auc(e, idx, (5, 10, 20)))
p, q = r.uniform(0, 500, (2048, 2)), r.uniform(0, 500, (2048, 2))
row("nearest points, 2048 x 2048", lambda: geometry.nearest_points_py(p, q), lambda: geometry.nearest_points(p, q))
P, s = r.uniform(0, 1000, (8000, 2)).astype(np.float32), np.sort(r.random(8000).astype(np.float32))[::-1].copy()
row("point spreading (ANMS), 8000", lambda: detector.anms_radius_py(P, s), lambda: native.core.anms_radius(P, s, 1.0, native.threads()))
k = np.c_[P, np.ones((8000, 1)), r.random((8000, 1)), s].astype(np.float32)
row("crowding counts, 8000", lambda: dash_train.context_py(k, (1000, 1000)), lambda: dash_train.context(k, (1000, 1000)))
from dashcv import adalam

k0 = r.uniform(0, 1600, (8192, 2)).astype(np.float32)
k1, rt = (k0 * 1.1 + r.normal(0, 1, k0.shape)).astype(np.float32), r.uniform(.5, 1, 8192).astype(np.float32)
k1[::2] = r.uniform(0, 1600, (4096, 2))
g = (k0, k1, np.arange(8192, dtype=np.int32), rt, r.random(8192) < .6, (1600, 1600), (1600, 1600))
row("AdaLAM filter, 8192 matches", lambda: adalam.confidence_py(*g), lambda: adalam.confidence(*g))
if a.root:
    from ssbench.data import find_pairs_file, load_pairs, subsample
    from ssbench.features import get_extractor, load_image

    I = [[load_image(f"{a.root}/images/{n}", 1600)[0] for n in (p.name0, p.name1)] for p in subsample(load_pairs(find_pairs_file(a.root)), 6, 7)]
    G = [[cv2.cvtColor(x, cv2.COLOR_RGB2GRAY) for x in p] for p in I]
    for n in (2048, 8192):
        ext = get_extractor("dash_upright", n)
        m, c = DashPairMatcher(n), DashPairMatcher(n, consistent=True)

        def old(p):
            f, g = ext.extract(p[0]), ext.extract(p[1])
            return matching.match_ratio_mnn_py(f.descriptors, g.descriptors, .8)

        res = dict(before_ms=float(np.median([ms(lambda: old(p), 3) for p in I])), native_upright_ms=float(np.median([ms(lambda: m.match(*g, angle=0)) for g in G])),
                   native_adalam_ms=float(np.median([ms(lambda: c.match(*g, angle=0)) for g in G])),
                   native_find_rotation_ms=float(np.median([ms(lambda: m.match(*g)) for g in G])))
        out[f"whole pair, {n} keypoints, 1600 px"] = res
        print(f"whole pair, {n} keypoints:", {k: round(v) for k, v in res.items()}, flush=True)
json.dump(dict(threads=native.threads(), torch=torch.__version__, times=out), open("results/native_timing.json", "w"), indent=1)
