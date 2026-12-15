"""Plumbing test for the MegaDepth-1500 runner on a tiny fake dataset.

The fake pair has an arbitrary pose, so the pose errors themselves mean nothing here. This checks file layout,
intrinsics scaling, the sweep over estimators and thresholds, and the summary table, not accuracy.
"""

import json

import cv2
import numpy as np
import skimage.data as sd

from ssbench import bench_megadepth as bm
from ssbench import synth


def _make_dataset(tmp_path):
    root = tmp_path / "megadepth1500"
    (root / "images" / "scene").mkdir(parents=True)
    img0 = np.ascontiguousarray(sd.astronaut())
    img1 = cv2.warpPerspective(img0, synth.similarity(512, 512, 1.1, 8), (512, 512))
    for name, im in (("a.jpg", img0), ("b.jpg", img1)):
        cv2.imwrite(str(root / "images" / "scene" / name), cv2.cvtColor(im, cv2.COLOR_RGB2BGR))
    K = "500 0 256 0 500 256 0 0 1"
    pose = "1 0 0 0 1 0 0 0 1 0.2 0.1 1"
    lines = [f"scene/a.jpg scene/b.jpg {K} {K} {pose}", f"scene/b.jpg scene/a.jpg {K} {K} {pose}"]
    (root / "pairs_calibrated.txt").write_text("\n".join(lines) + "\n")
    return root


def test_runner_produces_all_configs_thresholds_and_summary(tmp_path):
    root = _make_dataset(tmp_path)
    out = tmp_path / "res.json"
    res = bm.run(root, ["sift"], n_pairs=None, max_side=384, max_kpts=500, seed=0, out_path=out)
    assert set(res["configs"]) == {"sift+ratio0.8", "sift+ratio0.9"}
    for cfg in res["configs"].values():
        assert len(cfg["errors"]) == 2 * len(bm.THRESHOLDS_PX)  # ransac and magsac at each threshold
        assert all(len(v) == 2 for v in cfg["errors"].values())  # one error per pair
    assert json.loads(out.read_text())["meta"]["n_pairs"] == 2
    text = bm.summarize(res, "magsac")
    assert "sift+ratio0.8" in text and "AUC@5" in text
