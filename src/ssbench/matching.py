"""Descriptor matchers: mutual nearest neighbour with Lowe's ratio test, and LightGlue (learned, attention based)."""

from __future__ import annotations

import numpy as np
import torch

from .features import Features
from .native import core, threads


def match_ratio_mnn(desc0: np.ndarray, desc1: np.ndarray, ratio: float = 0.8, mutual: bool = True) -> np.ndarray:
    """Nearest neighbour matching with a ratio test and an optional mutual check. Returns (M, 2) index pairs."""
    if core is None:
        return match_ratio_mnn_py(desc0, desc1, ratio, mutual)
    if len(desc0) == 0 or len(desc1) < 2:
        return np.zeros((0, 2), dtype=np.int64)
    i, j, _ = core.match_ratio(desc0, desc1, ratio, mutual, threads=threads())
    return np.stack([i, j], axis=1).astype(np.int64)


def match_ratio_mnn_py(desc0, desc1, ratio=0.8, mutual=True):
    """PyTorch version of match_ratio_mnn."""
    if len(desc0) == 0 or len(desc1) < 2:
        return np.zeros((0, 2), dtype=np.int64)
    d0, d1 = torch.from_numpy(desc0), torch.from_numpy(desc1)
    dist = torch.cdist(d0, d1)
    two = dist.topk(2, dim=1, largest=False)
    nn01 = two.indices[:, 0]
    keep = two.values[:, 0] < ratio * two.values[:, 1]
    if mutual:
        nn10 = dist.argmin(dim=0)
        keep &= nn10[nn01] == torch.arange(len(d0))
    idx0 = torch.nonzero(keep).squeeze(1)
    return torch.stack([idx0, nn01[idx0]], dim=1).numpy().astype(np.int64)


def match_kinds(a, b, ratio, kind_a=None, kind_b=None, norm2=0.0, n_threads=None):
    """Mutual matches restricted to keypoints of equal kind. norm2 > 0 says every descriptor has that squared norm.
    Returns (indices in a, indices in b, distance ratios)."""
    if core is None:
        return match_kinds_py(a, b, ratio, kind_a, kind_b, norm2)
    return core.match_ratio(a, b, ratio, True, kind_a, kind_b, norm2, n_threads or threads())


def match_kinds_py(a, b, ratio, kind_a=None, kind_b=None, norm2=0.0):
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    ka, kb = (np.zeros(len(a), int), np.zeros(len(b), int)) if kind_a is None or kind_b is None else (np.asarray(kind_a), np.asarray(kind_b))
    I, J, R = [], [], []
    for g in np.unique(ka):
        p, q = np.nonzero(ka == g)[0], np.nonzero(kb == g)[0]
        if len(p) == 0 or len(q) < 2:
            continue
        x, y = a[p], b[q]
        na, nb = (norm2, norm2) if norm2 > 0 else ((x * x).sum(1)[:, None], (y * y).sum(1)[None])
        d = np.maximum(na + nb - 2 * (x @ y.T), 0)
        j = d.argmin(1)
        two = np.sqrt(np.partition(d, 1, axis=1)[:, :2])
        ok = (d.argmin(0)[j] == np.arange(len(p))) & (two[:, 0] < ratio * two[:, 1])
        I.append(p[ok])
        J.append(q[j[ok]])
        R.append(two[ok, 0] / two[ok, 1])
    if not I:
        return np.zeros(0, int), np.zeros(0, int), np.zeros(0, np.float32)
    I, J, R = map(np.concatenate, (I, J, R))
    o = np.argsort(I)
    return I[o], J[o], R[o].astype(np.float32)


def lightglue_family(extractor_name: str):
    """LightGlue weight family for an extractor name, or None if LightGlue has no weights for it.

    Weights exist for SIFT-type, DISK and ALIKED descriptors. ALIKED variants (rotation-augmented, fine-tuned) reuse the
    ALIKED family, which is only an approximation for a descriptor that has moved away from the one it was trained on.
    """
    if extractor_name == "dash_rootsift":  # RootSIFT descriptors on DASH keypoints; plain "dash" has no LightGlue weights
        return "sift"
    if extractor_name in ("sift", "rootsift"):
        return "sift" if extractor_name == "rootsift" else None  # LightGlue-SIFT expects RootSIFT descriptors
    if extractor_name == "disk":
        return "disk"
    if extractor_name.startswith("aliked"):
        return "aliked"
    return None


class LightGlueMatcher:
    """LightGlue from kornia. `features` selects the pretrained weights: sift, disk or aliked.

    pruning=False disables adaptive depth and width, which is the accuracy-first setting.
    """

    def __init__(self, features: str, pruning: bool = False):
        from kornia.feature import LightGlue

        conf = {} if pruning else {"depth_confidence": -1, "width_confidence": -1}
        self.features = features
        self.model = LightGlue(features, **conf).eval()

    def _pack(self, f: Features) -> dict:
        d = {
            "keypoints": torch.from_numpy(f.keypoints)[None],
            "descriptors": torch.from_numpy(f.descriptors)[None],
            "image_size": torch.tensor([f.image_size], dtype=torch.float32),
        }
        if self.features == "sift":
            if f.scales is None or f.oris is None:
                raise ValueError("LightGlue-SIFT needs SIFT scales and orientations")
            d["scales"] = torch.from_numpy(f.scales)[None]
            d["oris"] = torch.from_numpy(f.oris)[None]
        return d

    @torch.inference_mode()
    def match(self, f0: Features, f1: Features) -> np.ndarray:
        if len(f0) < 2 or len(f1) < 2:
            return np.zeros((0, 2), dtype=np.int64)
        out = self.model({"image0": self._pack(f0), "image1": self._pack(f1)})
        m0 = out["matches0"][0].numpy()
        idx0 = np.nonzero(m0 > -1)[0]
        return np.stack([idx0, m0[idx0]], axis=1).astype(np.int64)
