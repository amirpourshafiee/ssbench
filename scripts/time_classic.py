"""python scripts/time_classic.py <eth3d test root> <out.json> <method> ...     methods: extractor_size_keypoints|matcher, or dash, dash_twice, dash_views, dash_both, dash_everything
Seconds per pair on 2 CPU cores: two photos plus matching, no pose estimation. Median over 11 pairs, best of 3. The OpenCV methods run both with one photo per
core and with one photo after the other on both cores; the faster way counts. SURF needs an OpenCV build that has it, so run it separately; the output is added to."""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from dashcv import DashPairMatcher
from ssbench.bench_xfeat import MATCH
from ssbench.data import find_pairs_file, load_pairs, subsample
from ssbench.features import get_extractor, load_image

DASH = {"dash": {}, "dash_twice": dict(max_keypoints=16384), "dash_views": dict(views=True), "dash_both": dict(max_keypoints=16384, views=True),
        "dash_everything": dict(max_keypoints=16384, views=True, saddles=True, grow=True)}


def best(fn):
    r = []
    for _ in range(3):
        t = time.perf_counter()
        x = fn()
        r.append(time.perf_counter() - t)
    return min(r), x


root, out, *methods = sys.argv[1:]
torch.set_num_threads(2)
P = subsample(load_pairs(find_pairs_file(root)), 11, 3)
photos = [[load_image(f"{root}/images/{n}", 1600)[0] for n in (p.name0, p.name1)] for p in P]
res = json.loads(Path(out).read_text()) if Path(out).exists() else {}
for m in methods:
    T = []
    if m in DASH:
        cv2.setNumThreads(2)
        d = DashPairMatcher(**{"max_keypoints": 8192, "threads": 2, "consistent": True, **DASH[m]})
        for p in photos:
            g = [cv2.cvtColor(x, cv2.COLOR_RGB2GRAY) for x in p]
            T.append([best(lambda: d.match(*g, angle=0.0))[0], 0])
    else:
        (name, _, k), how = m.split("|")[0].rsplit("_", 2), m.split("|")[1]
        e = [get_extractor(name, int(k)) for _ in range(2)]
        with ThreadPoolExecutor(2) as ex:
            for p in photos:
                cv2.setNumThreads(1)
                a, f = best(lambda: list(ex.map(lambda q: q[0].extract(q[1]), zip(e, p))))
                cv2.setNumThreads(2)
                b, _ = best(lambda: [e[0].extract(x) for x in p])
                T.append([min(a, b), best(lambda: MATCH[how](*f))[0]])
    x = np.median(T, 0)
    res[m] = dict(features=round(float(x[0]), 3), match=round(float(x[1]), 3), total=round(float(np.median(np.sum(T, 1))), 3))
    print(m, res[m], flush=True)
    Path(out).write_text(json.dumps(res, indent=1))
