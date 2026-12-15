"""Descriptor matchers: mutual nearest neighbour with Lowe's ratio test, and LightGlue (learned, attention based)."""

from __future__ import annotations

import numpy as np
import torch

from .features import Features


def match_ratio_mnn(desc0: np.ndarray, desc1: np.ndarray, ratio: float = 0.8, mutual: bool = True) -> np.ndarray:
    """Nearest neighbour matching with a ratio test and an optional mutual check. Returns (M, 2) index pairs."""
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
