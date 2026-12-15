import json

import numpy as np
import pytest

from ssbench import bench_rotated as br
from ssbench.features import Features
from test_rotation_tta import _FakeExtractor, _dots


@pytest.mark.parametrize("a,expected", [(0, 0), (190, -170), (-190, 170), (180, -180), (540, -180), (-45, -45)])
def test_wrap_angle(a, expected):
    assert br.wrap_angle(a) == pytest.approx(expected)


def test_select_modes_filters_by_what_the_extractor_supports():
    assert br.select_modes("alikedft_x") == ("upright", "plain", "tta4")
    assert br.select_modes("alikedft_x", ["tta4", "plain"]) == ("plain", "tta4")  # extractor order, not request order
    assert br.select_modes("alikedft_x", ["tta4"]) == ("tta4",)
    assert br.select_modes("sift", ["plain", "tta4"]) == ("plain",)  # rotation-invariant: tta4 does not apply
    assert br.select_modes("sift", ["tta4"]) == ()


def test_correct_variant_is_the_one_with_the_smallest_residual_rotation():
    assert br.correct_variant(10.0) == 0
    assert br.correct_variant(80.0) == 3  # 80 + 270 = 350 = -10
    assert br.correct_variant(-100.0) == 1  # -100 + 90 = -10
    assert br.correct_variant(179.0) == 2  # 179 + 180 = 359 = -1
    assert br.correct_variant(45.0) in (0, 3)  # tie at 45 degrees; either is within the tolerance
    for t in np.linspace(-180, 180, 73):
        k = br.correct_variant(float(t))
        assert abs(br.wrap_angle(t + 90 * k)) <= 45.0 + 1e-9


def test_modes_and_matchers():
    assert br.modes_for("sift") == ("plain",) and br.modes_for("alikedft_x") == ("upright", "plain", "tta4")
    tbl = br.matcher_table("sift", {})
    assert list(tbl) == ["ratio0.8"]
    assert list(br.matcher_table("aliked", {})) == ["ratio0.9", "lightglue"]
    assert list(br.matcher_table("disk", {})) == ["ratio0.9", "lightglue"]


def test_evaluate_pair_yields_every_mode_and_tracks_the_pick(monkeypatch):
    img, pts = _dots()
    ext = _FakeExtractor()
    f0 = ext.extract(img)
    calls = []

    def score(f0_, f1o, m):
        calls.append(len(m))
        return {"err": 0.0}

    ratio = {"r": lambda a, b: np.stack([np.arange(len(a)), np.arange(len(a))], axis=1)[: len(b)]}
    out = dict(br.evaluate_pair(ext, "aliked", f0, img, 30.0, ratio, score))
    assert set(out) == {"aliked+r+upright", "aliked+r+plain", "aliked+r+tta4"}
    assert out["aliked+r+tta4"]["picked_correct"] in (True, False)
    assert "picked_correct" not in out["aliked+r+plain"]
    out2 = dict(br.evaluate_pair(ext, "aliked", f0, img, None, ratio, score, ("plain", "tta4")))
    assert set(out2) == {"aliked+r+plain", "aliked+r+tta4"} and "picked_correct" not in out2["aliked+r+tta4"]


def test_sim_mode_searches_scale_and_reports_the_choice():
    img, pts = _dots(240, 400)
    ext = _FakeExtractor()
    f0 = ext.extract(img)
    ratio = {"ratio0.9": lambda a, b: np.stack([np.arange(min(len(a), len(b)))] * 2, axis=1)}
    out = dict(br.evaluate_pair(ext, "aliked", f0, img, None, ratio, lambda a, b, m: {"err": 0.0}, ("sim",), img0=img))
    assert set(out) == {"aliked+ratio0.9+sim"}
    rec = out["aliked+ratio0.9+sim"]
    assert len(rec["chosen"]) == 3 and rec["n_matches"] >= 1


@pytest.mark.slow
def test_synth_run_end_to_end_with_sift(tmp_path):
    out = tmp_path / "r.json"
    res = br.run_synth(["sift"], per_source=1, max_kpts=500, seed=0, out_path=str(out), categories=["rotation"])
    assert list(res["configs"]) == ["sift+ratio0.8+plain"]
    recs = res["configs"]["sift+ratio0.8+plain"]
    assert len(recs) == 5 and all(r["category"] == "rotation" for r in recs)
    assert np.mean([r["err_magsac"] <= 5 for r in recs]) >= 0.6  # SIFT is rotation invariant
    assert "sift+ratio0.8+plain" in br.summarize_synth(json.loads(out.read_text()))
