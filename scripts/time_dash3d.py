"""Median extraction and matching time at two budgets: PYTHONPATH=src python scripts/time_dash3d.py --root <megadepth1500 dir>"""
import argparse
import json
import time

import numpy as np
import torch

from ssbench.data import find_pairs_file, load_pairs, subsample
from ssbench.features import get_extractor, load_image
from ssbench.matching import match_ratio_mnn

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
root = ap.parse_args().root
P = subsample(load_pairs(find_pairs_file(root)), 8, 7)
I = [[load_image(f"{root}/images/{n}", 1600)[0] for n in (p.name0, p.name1)] for p in P]
out = {}
for name, n in (("dash_upright", 2048), ("dash3d", 2048), ("dash_upright", 8192), ("dash3d", 8192), ("rootsift", 2048), ("aliked", 2048)):
    e = get_extractor(name, n)
    e.extract(I[0][0])
    T, M = [], []
    for a, b in I:
        t = time.perf_counter()
        f, g = e.extract(a), e.extract(b)
        T.append((time.perf_counter() - t) / 2)
        t = time.perf_counter()
        match_ratio_mnn(f.descriptors, g.descriptors, .8)
        M.append(time.perf_counter() - t)
    out[f"{name}@{n}"] = dict(extract_ms=1e3 * float(np.median(T)), match_ms=1e3 * float(np.median(M)))
    print(name, n, {k: round(v) for k, v in out[f"{name}@{n}"].items()}, flush=True)
json.dump({"threads": torch.get_num_threads(), "images": 16, "max_side": 1600, "times": out}, open("results/dash3d_timing.json", "w"), indent=1)
