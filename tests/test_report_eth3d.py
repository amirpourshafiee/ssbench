import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


def script(name):
    s = importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / f"scripts/{name}.py")
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


rep, runner = script("report_eth3d"), script("run_eth3d")


def views(n, side, err):
    est = ["poselib10k 1", "poselib10k 4"]
    return dict(meta=dict(side=side, estimators=est), configs={c: {str(i): dict(err={e: [x] * 3 for e in est}, ms=7) for i in range(n)} for c, x in err.items()})


def test_report_signs_and_scene_table():
    n = 24
    P = [SimpleNamespace(name0=f"{'aaaabbbc'[i % 8]}/{i}.jpg") for i in range(n)]  # scenes of 12, 9 and 3 pairs
    C = {r: [runner.variants(r)[0], "1", 0] for r in runner.ROWS}
    R = {f"{m}|poselib10k 1": {str(i): [50, 90.0, 90.0, 90.0] for i in range(n)} for m, _, _ in C.values()}
    err = {"DASH + AdaLAM": 90.0, "twice the keypoints": 90.0, "viewpoint correction": 90.0, "both": 0.0}
    t = rep.report(P, R, C, {c: [1600, "4", 0] for c in err}, [views(n, 1600, err)])
    assert "| +100.0 [+100.0, +100.0], [+100.0, +100.0] |" in next(x for x in t.splitlines() if x.startswith("| ALIKED + LightGlue |"))
    assert "a gain; against ALIKED + LightGlue: better." in t
    assert "| a | 12 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 |" in t


def test_views_choices_takes_the_best_size(tmp_path):
    f = []
    for side, e in ((1024, 9.0), (1600, 1.0)):
        f.append(tmp_path / f"{side}.json")
        f[-1].write_text(json.dumps(views(5, side, {"both": e})))
    assert rep.views_choices(5, f)["both"][0] == 1600


@pytest.mark.parametrize("interval, word", [((-2, 2), "level"), ((1, 2), "level and better"), ((-9, -4), "worse"), ((-5, 1), "undecided")])
def test_verdict_follows_the_rules(interval, word):
    assert rep.verdict(interval) == word


def test_whole_scenes_are_resampled_together():
    s = np.array(list("aabbbc"))
    for ix in rep.resamples(s, 50)[1]:
        n = np.bincount(ix, minlength=6)
        assert n[0] == n[1] and n[2] == n[3] == n[4]


def test_scene_interval_is_exact_on_a_known_case():
    s = np.array(list("aaab"))
    E = {"x": np.zeros((4, 3)), "y": np.array([[0.0] * 3] * 3 + [[90.0] * 3])}  # y fails on scene b only
    d, _, (lo, hi) = rep.compare(E, "x", "y", *rep.resamples(s, 400))
    assert d == pytest.approx(25) and lo == pytest.approx(0) and hi == pytest.approx(100)
