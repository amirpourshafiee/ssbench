import json

import pytest

from ssbench import figures as fg


def _md():
    def recs(good):  # pose error in degrees per pair
        return [{"err": {"0.25": 1.0 if g else 90.0, "0.5": 1.0 if g else 90.0}} for g in good]
    cfgs = {c: recs([True] * 8 + [False] * 2) for c, _ in fg.ROTATED_BARS + fg.THRESHOLD_LINES}
    cfgs["sift+ratio0.8+plain"] = recs([True] * 2 + [False] * 8)
    return {"meta": {"thresholds_px": [0.25, 0.5]}, "configs": cfgs}


def _synth():
    def recs(rate):  # a fraction of the pairs in each category succeed
        out = []
        for c in fg.CATEGORIES:
            out += [{"category": c, "err_magsac": 1.0 if i < rate[c] * 10 else 99.0} for i in range(10)]
        return out
    return [{"configs": {"sift+ratio0.8+plain": recs(dict.fromkeys(fg.CATEGORIES, 1.0) | {"scale": 0.9}),
                         "aliked_rot+lightglue+sim": recs(dict.fromkeys(fg.CATEGORIES, 1.0) | {"scale": 0.5}),
                         "alikedft_rot4+lightglue+sim": recs(dict.fromkeys(fg.CATEGORIES, 1.0) | {"scale": 0.6})}}]


def test_rotated_bars_report_auc_with_an_interval_around_it():
    bars = fg.rotated_bars(_md(), 0.25, n_boot=200)
    assert [b[0] for b in bars] == [label for _, label in fg.ROTATED_BARS]
    sift = bars[0]
    assert sift[2] <= sift[1] <= sift[3] and sift[1] < bars[3][1]  # SIFT's fake pairs are worse than the learned ones
    assert 0 <= sift[1] <= 100


def test_threshold_curves_have_one_value_per_threshold():
    curves, ts = fg.threshold_curves(_md())
    assert ts == [0.25, 0.5] and all(len(v) == 2 for v in curves.values())


def test_synthetic_by_category_merges_files_and_computes_percentages():
    data = fg.synthetic_by_category(_synth())
    assert data["SIFT + ratio test"]["scale"] == pytest.approx(90.0)
    assert data["authors' weights + LightGlue + joint search"]["scale"] == pytest.approx(50.0)
    assert data["v2 + LightGlue + joint search"]["rotation"] == pytest.approx(100.0)


def test_draw_writes_three_images(tmp_path):
    pytest.importorskip("matplotlib")
    paths = fg.draw(_md(), _synth(), 0.25, tmp_path)
    assert len(paths) == 3 and all(p.exists() and p.stat().st_size > 5000 for p in paths)


def _final_md():
    def recs(n_good, n=10):
        return [{"err": {"0.25": 1.0 if i < n_good else 90.0}} for i in range(n)]
    cfgs = {c: recs(7) for c, _, _ in fg.FINAL_BARS}
    for _, a, b, _ in fg.FINAL_DIFFS:
        cfgs.setdefault(a, recs(7)); cfgs.setdefault(b, recs(7))
    cfgs["sift+ratio0.8+plain"] = recs(2)
    cfgs["aliked+lightglue+upright"] = recs(9)
    return {"meta": {"thresholds_px": [0.25]}, "configs": cfgs}


def _final_synth():
    def recs(k):
        return [{"category": "scale", "err_magsac": 1.0 if i < k else 99.0} for i in range(10)]
    return {"configs": {c: recs(6) for c, _, _ in fg.SCALE_BARS} | {"sift+ratio0.8+plain": recs(9)}}


def test_final_rows_compute_auc_intervals_differences_and_rates():
    rows = fg.final_bar_rows(_final_md(), n_boot=200)
    assert [r[0] for r in rows] == [b[1] for b in fg.FINAL_BARS]
    assert all(lo <= v <= hi for _, _, v, lo, hi in rows)
    d = {r[1]: r for r in fg.final_diff_rows(_final_md(), n_boot=200)}
    assert d["v3 + search vs SIFT"][2] > 30 and d["steer2 vs 4x search (v3)"][2] == 0.0
    s = {r[0]: r for r in fg.scale_rows(_final_synth(), n_boot=200)}
    assert s["SIFT + ratio test"][2] == pytest.approx(90.0) and s["v3 + LightGlue"][2] == pytest.approx(60.0)


def test_draw_final_writes_three_images(tmp_path):
    pytest.importorskip("matplotlib")
    paths = fg.draw_final(_final_md(), _final_synth(), tmp_path)
    assert [p.name for p in paths] == ["final_rotated_auc5.png", "final_paired_differences.png", "final_scale.png"]
    assert all(p.stat().st_size > 5000 for p in paths)
