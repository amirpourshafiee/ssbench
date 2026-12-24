"""XFeat (Potje et al., CVPR 2024) through the authors' own code and weights: https://github.com/verlab/accelerated_features

Clone that repository and point SSBENCH_XFEAT_DIR to it. Three ways to match, all theirs:
  xfeat       sparse keypoints, mutual nearest neighbours
  xfeat_star  semi-dense "XFeat*": coarse points at two scales, matched and then refined by a small network
  LighterGlue their small LightGlue, on the sparse keypoints
"""
from __future__ import annotations

import os
import sys
from functools import lru_cache

import numpy as np
import torch

from .features import Features


@lru_cache(1)
def model():
    path = os.environ.get("SSBENCH_XFEAT_DIR", "")
    if not os.path.isfile(f"{path}/modules/xfeat.py"):
        raise RuntimeError("set SSBENCH_XFEAT_DIR to a clone of github.com/verlab/accelerated_features")
    sys.path.insert(0, path)
    try:
        from modules.xfeat import XFeat
    finally:
        sys.path.remove(path)
    return XFeat()


@lru_cache(1)
def lighterglue():
    from kornia.feature.lightglue import LightGlue

    model()
    saved = LightGlue.default_conf  # their class overwrites the default settings of every LightGlue
    sys.path.insert(0, os.environ["SSBENCH_XFEAT_DIR"])
    try:
        from modules.lighterglue import LighterGlue

        return LighterGlue().eval()
    finally:
        sys.path.remove(os.environ["SSBENCH_XFEAT_DIR"])
        LightGlue.default_conf = saved


class XFeatExtractor:
    def __init__(self, max_kpts=4096, dense=False):
        self.max_kpts, self.dense, self.name = max_kpts, dense, "xfeat_star" if dense else "xfeat"
        self.model = model()

    def extract(self, rgb: np.ndarray) -> Features:
        h, w = rgb.shape[:2]
        x = self.model.parse_input(rgb)
        n = lambda t: t.numpy().astype(np.float32)
        if self.dense:
            d = self.model.detectAndComputeDense(x, top_k=self.max_kpts)
            return Features(n(d["keypoints"][0]), n(d["descriptors"][0]), np.ones(d["keypoints"].shape[1], np.float32), (w, h), n(d["scales"][0]),
                            np.zeros(d["keypoints"].shape[1], np.float32))
        d = self.model.detectAndCompute(x, top_k=self.max_kpts)[0]
        return Features(n(d["keypoints"]), n(d["descriptors"]), n(d["scores"]), (w, h))


def _t(f):
    return torch.from_numpy(f.keypoints), torch.from_numpy(f.descriptors)


def match_mnn(f, g, min_cossim=-1.0):
    """Their matcher: mutual nearest neighbours, by default without a similarity threshold as in their MegaDepth script. Point pairs."""
    if min(len(f), len(g)) == 0:
        return np.zeros((0, 2), np.float32), np.zeros((0, 2), np.float32)
    i, j = model().match(_t(f)[1], _t(g)[1], min_cossim=min_cossim)
    return f.keypoints[i.numpy()], g.keypoints[j.numpy()]


def match_star(f, g):
    """XFeat*: coarse matches, then the refinement network moves the points of the first photo."""
    d = [dict(keypoints=k[None].clone(), descriptors=x[None], scales=torch.from_numpy(s.scales)[None]) for s in (f, g) for k, x in [_t(s)]]
    with torch.inference_mode():
        m = model()
        r = m.refine_matches(*d, matches=m.batch_match(d[0]["descriptors"], d[1]["descriptors"]), batch_idx=0).numpy()
    return r[:, :2], r[:, 2:]


def match_lighterglue(f, g):
    if min(len(f), len(g)) == 0:
        return np.zeros((0, 2), np.float32), np.zeros((0, 2), np.float32)
    (a, x), (b, y) = _t(f), _t(g)
    size = lambda s: torch.tensor(s.image_size)[None]
    out = lighterglue()(dict(keypoints0=a[None], keypoints1=b[None], descriptors0=x[None], descriptors1=y[None], image_size0=size(f), image_size1=size(g)))
    m = out["matches"][0].numpy()
    return f.keypoints[m[:, 0]], g.keypoints[m[:, 1]]
