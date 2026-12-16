"""The best system found in this repository, as one object: rotation-robust image matching.

    detector    the ALIKED authors' rotation-trained detector (aliked-n16rot), unchanged
    descriptor  v3, fine-tuned here on that frozen detector (checkpoints/aliked_rot5.pt)
    rotation    steer2: describe the second image once, choose its 90-degree turn with a linear steerer, describe once more
                at that turn (2 network passes instead of the 4 of a full rotation search)
    matcher     LightGlue (kornia, ALIKED weights)

    from ssbench.pipeline import RotationRobustMatcher
    m = RotationRobustMatcher()
    k0, k1, info = m.match(img0, img1)       # RGB uint8 arrays; matched keypoints in each image's own pixel frame

Set `steer=False` for the full 4-way rotation search (twice the extraction cost, same accuracy within noise on the fresh pairs).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
EXTRACTOR = "alikedhyb_aliked_rot__alikedft_aliked_rot5"


class RotationRobustMatcher:
    def __init__(self, max_kpts: int = 1024, steer: bool = True, checkpoints: str | Path | None = None):
        ckpt = Path(checkpoints) if checkpoints else REPO / "checkpoints"
        from .features import AlikedExtractor, HybridAlikedExtractor, get_extractor
        from .matching import LightGlueMatcher

        # built explicitly from `ckpt`, so a SSBENCH_CKPT_DIR set for the benchmarks cannot point it at other weights
        desc = AlikedExtractor(max_kpts, checkpoint=ckpt / "aliked_rot5.pt", name="alikedft_aliked_rot5")
        self.ext = HybridAlikedExtractor(get_extractor("aliked_rot", max_kpts), desc, EXTRACTOR)
        self.lightglue = LightGlueMatcher("aliked")
        self.steer = steer
        self.steerer = None
        if steer:
            from .steerer import load_for

            self.steerer = load_for(EXTRACTOR, ckpt / "steerers")

    def _candidates(self, f0, img1):
        from .matching import match_ratio_mnn
        from .rotation_tta import extract_variants, match_best_variant
        from .steerer import steered_variants

        if not self.steer:
            return extract_variants(self.ext, img1, 0.0, 4), None
        plain = extract_variants(self.ext, img1, 0.0, 1)
        cands = steered_variants(plain[0], self.steerer)
        _, chosen, _ = match_best_variant(f0, cands, lambda a, b: match_ratio_mnn(a.descriptors, b.descriptors, ratio=0.9))
        k = cands.index(chosen)
        return (plain if k == 0 else extract_variants(self.ext, img1, 90.0 * k, 1)), k

    def match(self, img0: np.ndarray, img1: np.ndarray):
        """Matched keypoints (k0, k1), each (N, 2) in its own image's pixels, and a dict with the chosen rotation and counts."""
        from .rotation_tta import match_best_variant

        f0 = self.ext.extract(img0)
        variants, k = self._candidates(f0, img1)
        m, chosen, _ = match_best_variant(f0, variants, self.lightglue.match)
        info = {"rotation_deg": float(chosen.angle % 360), "n_matches": int(len(m)), "n_kpts": (len(f0), len(chosen.f_orig))}
        if k is not None:
            info["steer_choice"] = k
        return f0.keypoints[m[:, 0]], chosen.f_orig.keypoints[m[:, 1]], info
