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
        assert len(cfg["errors"]) == len(bm.MAGSAC_THRESHOLDS_PX) + len(bm.RANSAC_THRESHOLDS_PX)
        assert all(len(v) == 2 for v in cfg["errors"].values())  # one error per pair
    assert json.loads(out.read_text())["meta"]["n_pairs"] == 2
    text = bm.summarize(res, "magsac")
    assert "sift+ratio0.8" in text and "AUC@5" in text


def test_feature_cache_roundtrip_is_exact_for_sift_and_non_sift(tmp_path):
    from ssbench.features import Features

    rng = np.random.default_rng(0)
    with_sift = Features(rng.uniform(0, 99, (7, 2)).astype(np.float32), rng.normal(size=(7, 128)).astype(np.float32),
                         rng.uniform(size=7).astype(np.float32), (100, 80), rng.uniform(1, 5, 7).astype(np.float32),
                         rng.uniform(0, 6, 7).astype(np.float32))
    plain = Features(with_sift.keypoints, with_sift.descriptors, with_sift.scores, (100, 80))
    for i, f in enumerate((with_sift, plain)):
        path = tmp_path / f"f{i}.npz"
        bm.save_features(path, f, (0.64, 0.625))
        g, scale = bm.load_features(path)
        np.testing.assert_array_equal(g.keypoints, f.keypoints)
        np.testing.assert_array_equal(g.descriptors, f.descriptors)
        assert g.image_size == (100, 80) and scale == (0.64, 0.625)
        assert (g.scales is None) == (f.scales is None)
        if f.scales is not None:
            np.testing.assert_array_equal(g.oris, f.oris)
    assert not list(tmp_path.glob("*.tmp.npz"))  # atomic write leaves no temp files


def test_interrupted_run_resumes_to_the_same_results_and_reuses_cached_features(tmp_path, monkeypatch):
    root = _make_dataset(tmp_path)
    kw = dict(extractors=["sift"], n_pairs=None, max_side=384, max_kpts=500, seed=0, configs=["sift+ratio0.8"],
              cache_dir=tmp_path / "cache", magsac_thresholds=(1.0,), ransac_thresholds=(1.0,), checkpoint_every=1)
    clean = bm.run(root, out_path=tmp_path / "clean.json", resume=False, **{**kw, "cache_dir": tmp_path / "cache_clean"})

    calls = {"n": 0}
    real = bm.pair_pose_error

    def flaky(*a, **k):
        calls["n"] += 1
        if calls["n"] == 3:  # dies on the second pair (two estimators per pair)
            raise RuntimeError("simulated crash")
        return real(*a, **k)

    monkeypatch.setattr(bm, "pair_pose_error", flaky)
    out = tmp_path / "res.json"
    try:
        bm.run(root, out_path=out, resume=True, **kw)
        raise AssertionError("expected the simulated crash")
    except RuntimeError:
        pass
    saved = json.loads(out.read_text())
    assert saved["partial"]["sift+ratio0.8"]["done"] == 1 and "sift+ratio0.8" not in saved["configs"]

    monkeypatch.setattr(bm, "pair_pose_error", real)
    monkeypatch.setattr(bm, "get_extractor", lambda *a, **k: (_ for _ in ()).throw(AssertionError("features should come from the cache")))
    resumed = bm.run(root, out_path=out, resume=True, **kw)
    assert resumed["configs"]["sift+ratio0.8"]["errors"] == clean["configs"]["sift+ratio0.8"]["errors"]
    assert "sift+ratio0.8" not in resumed["partial"]


def test_resume_refuses_results_made_with_other_settings(tmp_path):
    root = _make_dataset(tmp_path)
    out = tmp_path / "res.json"
    kw = dict(extractors=["sift"], n_pairs=None, max_kpts=500, seed=0, configs=["sift+ratio0.8"], magsac_thresholds=(1.0,),
              ransac_thresholds=(1.0,), out_path=out)
    bm.run(root, max_side=384, resume=False, **kw)
    try:
        bm.run(root, max_side=256, resume=True, **kw)
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_extract_only_fills_the_cache_without_running_the_matching_stage(tmp_path):
    root = _make_dataset(tmp_path)
    cache = tmp_path / "cache"
    n = bm.extract_only(root, ["sift"], None, 384, 500, 0, cache)
    sub = cache / "sift_384_500"
    assert n == len(list(sub.glob("*.npz"))) and n > 0
    assert bm.extract_only(root, ["sift"], None, 384, 500, 0, cache) == 0  # second call has nothing to do


def test_cached_extraction_matches_in_memory_extraction(tmp_path):
    root = _make_dataset(tmp_path)
    names = sorted({p.name0 for p in bm.load_pairs(bm.find_pairs_file(root))} | {p.name1 for p in bm.load_pairs(bm.find_pairs_file(root))})
    res = {"extract_time_s": {}}
    f_mem, s_mem = bm.extract_all("sift", names, root / "images", 384, 500, None, res)
    f_disk, s_disk = bm.extract_all("sift", names, root / "images", 384, 500, tmp_path / "c", res)
    for n in names:
        np.testing.assert_array_equal(f_mem[n].keypoints, f_disk[n].keypoints)
        np.testing.assert_array_equal(f_mem[n].descriptors, f_disk[n].descriptors)
        assert s_mem[n] == s_disk[n]
