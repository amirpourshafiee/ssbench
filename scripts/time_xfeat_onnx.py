"""How much of XFeat's CPU time is PyTorch? Times its network alone in PyTorch and in ONNX Runtime, next to whole extractions.

SSBENCH_XFEAT_DIR=<clone> PYTHONPATH=src python scripts/time_xfeat_onnx.py      (needs onnx, onnxruntime)
"""
import json
import time

import cv2
import numpy as np
import onnxruntime as ort
import torch

from ssbench import xfeat
from ssbench.features import get_extractor

net, out = xfeat.model().net, {}
r = np.random.default_rng(0)


def ms(fn, n=15):
    fn(), fn()
    T = []
    for _ in range(n):
        t = time.perf_counter()
        fn()
        T.append(1e3 * (time.perf_counter() - t))
    return float(np.median(T))


for h, w in ((480, 640), (800, 1184), (1056, 1600)):
    im = cv2.GaussianBlur(cv2.resize(r.integers(0, 255, (h // 4, w // 4, 3), np.uint8), (w, h), interpolation=cv2.INTER_CUBIC), (0, 0), 1)
    x = torch.from_numpy(im).permute(2, 0, 1)[None].float() / 255
    torch.onnx.export(net, (x,), "/tmp/xf.onnx", input_names=["x"], opset_version=17, dynamo=False)
    o = ort.SessionOptions()
    o.intra_op_num_threads = torch.get_num_threads()
    s = ort.InferenceSession("/tmp/xf.onnx", o, providers=["CPUExecutionProvider"])
    with torch.inference_mode():
        same = max(float(np.abs(a.numpy() - b).max()) for a, b in zip(net(x), s.run(None, {"x": x.numpy()})))
        row = dict(net_pytorch=ms(lambda: net(x)), net_onnx=ms(lambda: s.run(None, {"x": x.numpy()})), max_difference=same)
    e, d = get_extractor("xfeat", 4096), get_extractor("dash_upright", 4096)
    row.update(xfeat_extract=ms(lambda: e.extract(im)), dash_extract=ms(lambda: d.extract(im)))
    row["xfeat_extract_with_onnx_estimate"] = row["xfeat_extract"] - row["net_pytorch"] + row["net_onnx"]
    out[f"{w}x{h}"] = row
    print(w, h, {k: round(v, 4 if v < 1 else 1) for k, v in row.items()}, flush=True)
json.dump(dict(threads=torch.get_num_threads(), ms_per_photo=out), open("results/xfeat_onnx_timing.json", "w"), indent=1)
