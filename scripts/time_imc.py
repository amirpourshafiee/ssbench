"""CPU time per pair at the settings of the Image Matching Challenge test: python scripts/time_imc.py <root> <choices.json> <out.json>

Two photos plus matching, without pose estimation. Median over 10 pairs, best of 2 repeats each."""
import json
import sys
import time

import numpy as np
import torch

from ssbench.bench_xfeat import MATCH
from ssbench.data import find_pairs_file, load_pairs, subsample
from ssbench.features import get_extractor, load_image

root, choices, out = sys.argv[1:]
P, res = subsample(load_pairs(find_pairs_file(root)), 10, 3), {}


def best(fn):
    T = []
    for _ in range(2):
        t = time.perf_counter()
        r = fn()
        T.append(1e3 * (time.perf_counter() - t))
    return min(T), r


for fam, (m, _) in json.load(open(choices)).items():
    cfg, how = m.split("|")
    name, size, k = cfg.rsplit("_", 2)
    e, R = get_extractor(name, int(k)), []
    for p in P:
        x, y = (load_image(f"{root}/images/{n}", int(size))[0] for n in (p.name0, p.name1))
        (a, f), (b, g) = best(lambda: e.extract(x)), best(lambda: e.extract(y))
        c, _ = best(lambda: MATCH[how](f, g))
        R.append((a + b, c, a + b + c))
    r = np.median(R, 0)
    res[m] = dict(extract_two=r[0], match=r[1], total=r[2])
    print(f"{m:36s} two photos {r[0]:6.0f}  match {r[1]:6.0f}  total {r[2]:6.0f} ms", flush=True)
json.dump(dict(threads=torch.get_num_threads(), times_ms=res), open(out, "w"), indent=1)
