"""DASH on a graphics processor against the C++ version, on the same photo pairs.

PYTHONPATH=src python scripts/time_gpu.py --photos <folder with a0.png b0.png a1.png b1.png ...> [--device mps] [--threads 8] --out results/gpu_timing.json
PYTHONPATH=src python scripts/time_gpu.py --root <megadepth1500 dir>   the first photo pairs of the benchmark instead

For each setting: milliseconds per pair (median over the pairs of the best of `--repeat` runs, after one warm-up run per pair), and how many of
the C++ version's matches the GPU version also finds (both ends within 0.5 pixels).
"""
import argparse
import json
import platform
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from ssbench.dash import MODEL_3D, DashPairMatcher
from ssbench.dash.gpu import pick_device

ap = argparse.ArgumentParser()
ap.add_argument("--photos")
ap.add_argument("--root")
ap.add_argument("--device")
ap.add_argument("--threads", type=int, default=0, help="for the C++ version; 0: PyTorch's default")
ap.add_argument("--pairs", type=int, default=20)
ap.add_argument("--repeat", type=int, default=3)
ap.add_argument("--out")
a = ap.parse_args()
dev = pick_device(a.device)
if a.root:
    from ssbench.data import find_pairs_file, load_pairs, subsample
    from ssbench.features import load_image

    names = [(p.name0, p.name1) for p in subsample(load_pairs(find_pairs_file(a.root)), max(20, a.pairs), 7)[:a.pairs]]
    G = [[cv2.cvtColor(load_image(f"{a.root}/images/{n}", 1600)[0], cv2.COLOR_RGB2GRAY) for n in p] for p in names]
else:
    G = [[cv2.imread(str(Path(a.photos) / f"{s}{i}.png"), 0) for s in "ab"] for i in range(a.pairs) if (Path(a.photos) / f"a{i}.png").exists()]


def ms(m, g, angle):
    t = time.perf_counter()
    m.match(*g, angle=angle)
    return 1e3 * (time.perf_counter() - t)


def shared(x, y):
    """Share of the matches x that y also has."""
    if not len(x[0]) or not len(y[0]):
        return float(len(x[0]) == len(y[0]))
    d = np.maximum(np.linalg.norm(x[0][:, None] - y[0][None], axis=2), np.linalg.norm(x[1][:, None] - y[1][None], axis=2))
    return float((d.min(1) < 0.5).mean())


settings = {
    "2048 keypoints, upright": (2048, dict(consistent=True), 0.0),
    "8192 keypoints, upright": (8192, dict(consistent=True), 0.0),
    "8192 keypoints, any rotation": (8192, dict(consistent=True), None),
    "2048 keypoints, learned scorer, upright": (2048, dict(consistent=True, model=MODEL_3D, pool=4), 0.0),
    "8192 keypoints, viewpoint correction, upright": (8192, dict(views=True), 0.0),
}
name = torch.cuda.get_device_name(dev) if dev.type == "cuda" else platform.processor() or platform.machine()
print(f"{len(G)} pairs, device {dev} ({name}), torch {torch.__version__}, C++ threads {a.threads or torch.get_num_threads()}", flush=True)
out = {}
for title, (n, kw, angle) in settings.items():
    c, g = DashPairMatcher(n, threads=a.threads or None, backend="native", **kw), DashPairMatcher(n, backend="gpu", device=dev, **kw)
    t, stage, same, count = [], [], [], []
    for p in G:
        x, y = c.match(*p, angle=angle), g.match(*p, angle=angle)
        same.append((shared(x[:2], y[:2]) + shared(y[:2], x[:2])) / 2)
        count.append((len(x[0]), len(y[0])))
        t.append([min(ms(m, p, angle) for _ in range(a.repeat)) for m in (c, g)])
        for e in (g.a.e, g.b.e):
            e.profile = True
        g.match(*p, angle=angle)
        stage.append({k: g.a.timing().get(k, 0) + g.b.timing().get(k, 0) for k in {**g.a.timing(), **g.b.timing()}})
        for e in (g.a.e, g.b.e):
            e.profile = False
    cpu, gpu = np.median(t, 0)
    out[title] = dict(cpu_ms=round(float(cpu), 1), gpu_ms=round(float(gpu), 1), speedup=round(float(cpu / gpu), 2), shared_matches=round(float(np.mean(same)), 4), mean_matches=[round(float(v), 1) for v in np.mean(count, 0)])
    if angle == 0 and "view" not in title:
        out[title]["gpu_stages_ms"] = {k: round(float(np.median([s.get(k, 0) for s in stage])), 2) for k in stage[0]}
    print(title, json.dumps(out[title]), flush=True)
if a.out:
    Path(a.out).write_text(json.dumps(dict(device=str(dev), name=name, torch=torch.__version__, threads=a.threads or torch.get_num_threads(), pairs=len(G), results=out), indent=1))
