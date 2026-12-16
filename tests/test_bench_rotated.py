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


# ----------------------------------------------------------------------------- threshold handling and pair sampling


def _fake_md_results():
    """Three rows over the grid (0.25, 0.5, 1.0): the common best threshold is 0.5; row C only improves at 1.0."""
    def recs(err_by_t):
        n = len(next(iter(err_by_t.values())))
        return [{"err": {str(t): float(e[i]) for t, e in err_by_t.items()}, "n_matches": 10} for i in range(n)]
    good, bad = [0.5] * 10, [1e3] * 10  # pose errors in degrees: all within 5 degrees vs none
    return {"meta": {"n_pairs": 10, "max_side": 640, "max_kpts": 1024, "seed": 0, "thresholds_px": [0.25, 0.5, 1.0]},
            "configs": {"a+ratio0.9+plain": recs({0.25: bad, 0.5: good, 1.0: good}),
                        "b+ratio0.9+plain": recs({0.25: bad, 0.5: good, 1.0: bad}),
                        "c+ratio0.9+plain": recs({0.25: bad, 0.5: bad, 1.0: good})}}


def test_pick_common_threshold_maximises_the_mean_over_all_rows_not_per_row():
    res = _fake_md_results()
    # means of AUC@5: t=0.25 -> 0; t=0.5 -> two good rows; t=1.0 -> two good rows; ties go to the smaller threshold (argmax takes the first)
    assert br.pick_common_threshold(res) == 0.5


def test_summary_uses_one_threshold_for_every_row():
    res = _fake_md_results()
    txt = br.summarize_megadepth(res, threshold=1.0)
    assert "inlier threshold 1 px for every row" in txt
    rows = {line.split("|")[1].strip(): line for line in txt.splitlines() if line.startswith("| ") and "plain" in line}
    # at 1.0 px row b has no pose within 5 degrees, row c has all of them; a per-row best-threshold report would have shown b as good
    assert float(rows["b+ratio0.9+plain"].split("|")[2].split()[0]) < 1.0
    assert float(rows["c+ratio0.9+plain"].split("|")[2].split()[0]) > 90.0


def test_sweep_lists_every_threshold_for_every_row():
    res = _fake_md_results()
    lines = br.sweep_megadepth(res).splitlines()
    assert "| 0.25 | 0.5 | 1 |" in lines[2]
    body = [l for l in lines if l.startswith("| ") and "ratio0.9" in l]
    assert len(body) == 3 and all(len(l.strip("|").split("|")) == 4 for l in body)


def test_sample_pairs_never_returns_an_excluded_pair_and_is_reproducible():
    from types import SimpleNamespace
    pairs = [SimpleNamespace(name0=f"a{i}", name1=f"b{i}") for i in range(50)]
    dev = br.sample_pairs(pairs, 10, seed=0)
    exclude = {(p.name0, p.name1) for p in dev}
    fresh = br.sample_pairs(pairs, 10, seed=1, exclude=exclude)
    assert len(fresh) == 10 and not exclude & {(p.name0, p.name1) for p in fresh}
    assert [p.name0 for p in fresh] == [p.name0 for p in br.sample_pairs(pairs, 10, seed=1, exclude=exclude)]


def test_used_pair_names_reads_the_names_of_a_results_file(tmp_path):
    f = tmp_path / "r.json"
    f.write_text(json.dumps({"meta": {"names": [["x0", "x1"], ["y0", "y1"]]}, "configs": {}}))
    assert br.used_pair_names(str(f)) == {("x0", "x1"), ("y0", "y1")}


def test_cli_needs_extractors_and_root_unless_reporting(tmp_path, monkeypatch, capsys):
    f = tmp_path / "r.json"
    f.write_text(json.dumps(_fake_md_results() | {"meta": _fake_md_results()["meta"] | {"names": []}}))
    monkeypatch.setattr("sys.argv", ["bench_rotated", "megadepth", "--report", str(f), "--sweep"])
    br.main()
    out = capsys.readouterr().out
    assert "AUC@5 (%) by MAGSAC++ inlier threshold" in out and "inlier threshold 0.5 px" in out
    monkeypatch.setattr("sys.argv", ["bench_rotated", "megadepth", "--extractors", "sift"])
    with pytest.raises(SystemExit):
        br.main()  # no --root and no --report


def test_compare_is_paired_and_signed():
    res = _fake_md_results()
    txt = br.compare_megadepth(res, [("a+ratio0.9+plain", "b+ratio0.9+plain"), ("b+ratio0.9+plain", "a+ratio0.9+plain")], threshold=1.0, n_boot=200)
    rows = [l for l in txt.splitlines() if " vs " in l and l.startswith("| a") or l.startswith("| b")]
    assert "threshold 1 px" in txt
    d_ab = float(rows[0].split("|")[2].split()[0]); d_ba = float(rows[1].split("|")[2].split()[0])
    assert d_ab > 50 and d_ba == pytest.approx(-d_ab)  # at 1.0 px a is good and b is bad; swapping the arguments flips the sign exactly


def _partial(tmp_path, names, lens):
    res = {"meta": {"names": names, "thetas": [], "max_side": 1, "max_kpts": 1}, "configs": {c: [{"i": i} for i in range(n)] for c, n in lens.items()}}
    f = tmp_path / "partial.json"
    f.write_text(json.dumps(res))
    return str(f)


def test_resume_state_cuts_back_to_the_pairs_every_config_finished(tmp_path):
    names = [["a", "b"], ["c", "d"], ["e", "f"]]
    f = _partial(tmp_path, names, {"sift+ratio0.8+plain": 2, "aliked+lightglue+tta4": 1})  # interrupted inside pair 2
    res, done = br.resume_state(f, names, ["sift", "aliked"])
    assert done == 1 and all(len(v) == 1 for v in res["configs"].values())


def test_resume_state_without_a_file_starts_from_zero(tmp_path):
    assert br.resume_state(str(tmp_path / "none.json"), [["a", "b"]], ["sift"]) == (None, 0)


def test_resume_state_refuses_another_experiment(tmp_path):
    f = _partial(tmp_path, [["a", "b"]], {"sift+ratio0.8+plain": 1})
    with pytest.raises(ValueError, match="different list of pairs"):
        br.resume_state(f, [["x", "y"]], ["sift"])
    with pytest.raises(ValueError, match="extractors"):
        br.resume_state(f, [["a", "b"]], ["aliked"])


def test_steer_mode_extracts_once_and_offers_four_steered_candidates(monkeypatch):
    img, _ = _dots()
    calls = {"n": 0}

    class Counting(_FakeExtractor):
        def extract(self, rgb):
            calls["n"] += 1
            return super().extract(rgb)

    ext = Counting()
    f0 = ext.extract(img)
    calls["n"] = 0
    import ssbench.steerer as st

    monkeypatch.setattr(st, "load_for", lambda name: {k: np.eye(2) for k in range(4)})
    seen = []

    def r(a, b):
        seen.append(b.image_size)
        return np.stack([np.arange(min(len(a), len(b)))] * 2, axis=1)

    out = dict(br.evaluate_pair(ext, "aliked", f0, img, 100.0, {"r": r}, lambda a, b, m: {"err": 0.0}, ("steer",)))
    assert set(out) == {"aliked+r+steer"} and "picked_correct" in out["aliked+r+steer"]
    assert calls["n"] == 1  # one extraction of the second image instead of four
    assert len(seen) == 4 and seen[0] == seen[2] and seen[1] == seen[3] and seen[0] == seen[1][::-1]
    assert br.select_modes("aliked", ["steer"]) == ("steer",) and br.select_modes("sift", ["steer"]) == ()
    assert br.select_modes("aliked") == ("upright", "plain", "tta4")  # steer is never run unless asked for


def test_merge_results_adds_configs_only_for_the_same_pairs():
    a = _fake_md_results()
    a["meta"] |= {"names": [["x", "y"]], "thetas": [10.0]}
    b = {"meta": dict(a["meta"]), "configs": {"z+ratio0.9+steer": a["configs"]["a+ratio0.9+plain"]}}
    m = br.merge_results([a, b])
    assert set(m["configs"]) == set(a["configs"]) | {"z+ratio0.9+steer"}
    c = {"meta": dict(a["meta"]) | {"thetas": [11.0]}, "configs": {}}
    with pytest.raises(ValueError, match="different pairs"):
        br.merge_results([a, c])


def test_steer2_chooses_with_the_steerer_then_extracts_once_more_at_that_rotation(monkeypatch):
    img, _ = _dots()
    calls = []

    class Counting(_FakeExtractor):
        def extract(self, rgb):
            calls.append(rgb.shape[:2])
            return super().extract(rgb)

    ext = Counting()
    f0 = ext.extract(img)
    calls.clear()
    import ssbench.steerer as st

    monkeypatch.setattr(st, "load_for", lambda name: {k: np.eye(2) for k in range(4)})

    def prefer_k2(a, b):  # pretend the third candidate (k = 2) gets the most matches
        n = {0: 1, 1: 2, 2: 5, 3: 3}[getattr(b, "_k", 0)]
        return np.zeros((n, 2), int)

    orig = st.steered_variants

    def tagged(plain, Ms):
        vs = orig(plain, Ms)
        for k, v in enumerate(vs):
            object.__setattr__(v.f_rot, "_k", k)
        return vs

    monkeypatch.setattr(st, "steered_variants", tagged)
    out = dict(br.evaluate_pair(ext, "aliked", f0, img, 0.0, {"ratio0.9": prefer_k2}, lambda a, b, m: {"err": 0.0}, ("steer2",)))
    rec = out["aliked+ratio0.9+steer2"]
    assert len(calls) == 2  # the plain extraction, then one more at the chosen rotation
    assert rec["picked_correct"] is False  # theta = 0, so k = 0 was right and k = 2 was picked


def test_merge_and_compare_synth():
    def recs(ok):
        return [{"err_magsac": 1.0 if o else 99.0, "category": c, "source": "s"} for o, c in zip(ok, ["scale", "rotation"] * 5)]
    meta = {"seed": 1, "per_source": 1, "n_pairs": 10}
    a = {"meta": meta, "configs": {"a": recs([1] * 10)}}
    b = {"meta": meta, "configs": {"b": recs([1, 1] + [0, 1] * 4)}}
    m = br.merge_synth([a, b])
    txt = br.compare_synth(m, [("a", "b")], n_boot=200)
    row = [l for l in txt.splitlines() if l.startswith("| a vs b")][0]
    assert row.split("|")[2].strip().startswith("+40.0") and row.split("|")[3].strip().startswith("+80.0")
    c = {"meta": dict(meta, seed=2), "configs": {}}
    with pytest.raises(ValueError):
        br.merge_synth([a, c])
