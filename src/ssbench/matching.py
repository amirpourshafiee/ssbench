"""Descriptor matchers: mutual nearest neighbour with Lowe's ratio test, and LightGlue (learned, attention based)."""

from __future__ import annotations

import numpy as np
import torch

from .features import Features
from dashcv.kinds import match_kinds, match_kinds_py  # noqa: F401  (kept here for existing callers)
from dashcv.native import core, threads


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
