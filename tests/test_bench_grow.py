"""Scoring of saddles and growing (ssbench/bench_grow.py) and the shared runner in bench_views.py."""
import json

import cv2
import numpy as np
import pytest
from test_views import texture

from ssbench import bench_grow as B
from ssbench import bench_views as V


def results(err, est="poselib 1", n=24, scenes=6, **meta):
    m = dict(data="x", n_pairs=n, side=640, kpts=100, orders=2, estimators=[est], scene=[f"s{i % scenes}" for i in range(n)], **meta)
    return dict(meta=m, configs={c: {str(i): dict(n=9, ms=5, passes=0, kpts=100, err={est: [e, e]}) for i in range(n)} for c, e in err.items()})


def row(text, name):
    return next(x for x in text.splitlines() if x.startswith(f"| {name} |")).split("|")


def test_report_compares_with_plain_and_with_twice_the_keypoints():
    old = results({"DASH + AdaLAM": 90.0, "twice the keypoints": 2.5, "viewpoint correction": 90.0}, "poselib 2.5")
    t = B.report(results({"growing": 90.0, "twice, saddles": 90.0, "twice, saddles, growing": 0.0}), old)
    r = row(t, "twice, saddles, growing")
    assert "100.0 / 100.0 / 100.0" in r[2] and "+100.0 [+100.0, +100.0]" in r[3] and "+49.0 [+49.0, +49.0]" in r[4]  # the curve rises from 0 to the first of 24 pairs
    assert "poselib 1" in r[5] and "poselib 2.5" in row(t, "DASH + AdaLAM")[5]
    assert "Growing on top of twice the keypoints and saddles: +100.0" in t and t.count("whole scenes resampled: minus plain +100.0") == 1
    assert "| s0 (4) | 0.0 | 56.2 | 0.0 | 0.0 | 0.0 | 100.0 |" in t


def test_report_adds_stored_errors_of_other_methods():
    old = results({"DASH + AdaLAM": 90.0, "twice the keypoints": 90.0, "viewpoint correction": 90.0})
    t = B.report(results({B.MAIN: 0.0}), old, {"other": {str(i): [77, 90.0, 90.0, 90.0] for i in range(24)}})
    assert "0.0 / 0.0 / 0.0" in row(t, "other")[2] and " 77 " in row(t, "other")[6]  # the match count is not an error
    assert "- Twice, saddles, growing minus other: +100.0 [+100.0, +100.0]." in t and "minus other +100.0" in t


def test_report_isolates_what_the_options_add_to_viewpoint_correction():
    old = results({"DASH + AdaLAM": 90.0, "twice the keypoints": 90.0, "viewpoint correction": 90.0})
    t = B.report(results({B.MAIN: 0.0, B.ALL: 0.0, "both": 90.0}), old, {"other": {str(i): [1, 0.0, 0.0] for i in range(24)}})
    assert "minus the same without saddles and growing (both): +100.0 [+100.0, +100.0]." in t
    assert "- Both minus other: -100.0 [-100.0, -100.0]." in t and "minus other +0.0 [+0.0, +0.0], minus both +100.0" in t


def test_report_can_use_another_estimator():
    old, new = results({"DASH + AdaLAM": 90.0, "twice the keypoints": 90.0}), results({B.MAIN: 90.0})
    for res, e in ((old, 0.0), (new, 90.0)):
        for v in res["configs"].values():
            for r in v.values():
                r["err"]["magsac 0.25"] = [e, e]
    assert "+0.0 [+0.0, +0.0]" in row(B.report(new, old), B.MAIN)[3]
    r = row(B.report(new, old, estimator="magsac 0.25"), B.MAIN)
    assert "-100.0 [-100.0, -100.0]" in r[3] and "magsac 0.25" in r[5]


def test_report_refuses_other_pairs_and_missing_ones():
    old = results({"DASH + AdaLAM": 1.0, "twice the keypoints": 1.0})
    with pytest.raises(ValueError, match="same pairs"):
        B.report(results({B.MAIN: 1.0}, n=23), old)
    new = results({B.MAIN: 1.0})
    del new["configs"][B.MAIN]["7"]
    with pytest.raises(KeyError):
        B.report(new, old)


def test_resampling_whole_scenes_of_unequal_size():
    e = {"a": np.zeros((9, 2)), "b": np.r_[np.zeros((6, 2)), np.full((3, 2), 90.0)]}
    A = B.aucs(e, ["p"] * 6 + ["q"] * 3, boots=40)
    assert A["a"].shape == (41, 3) and (A["a"] == 100).all()
    assert A["b"][0, 0] == pytest.approx(100 * 6 / 9, abs=1e-6) and set(np.round(A["b"][1:, 0])) == {0, 67, 100}  # scene q twice, one each, p twice


@pytest.fixture
def dataset(tmp_path):
    """Two photos of a plane from two known places, 20 cm apart."""
    pytest.importorskip("poselib")
    (tmp_path / "images/s").mkdir(parents=True)
    a, K = texture(480, 640), np.array([[500.0, 0, 320], [0, 500, 240], [0, 0, 1]])
    c, s = np.cos(0.12), np.sin(0.12)
    R, t, n = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]), np.array([-0.2, 0.02, 0.03]), np.array([0.3, 0.1, 1]) / np.linalg.norm([0.3, 0.1, 1])
    H = K @ (R + np.outer(t, n)) @ np.linalg.inv(K)
    cv2.imwrite(str(tmp_path / "images/s/0.png"), a)
    cv2.imwrite(str(tmp_path / "images/s/1.png"), cv2.warpPerspective(a, H, (640, 480), borderMode=cv2.BORDER_REFLECT))
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    line = "s/0.png s/1.png " + " ".join(f"{x:.10g}" for x in np.r_[K.ravel(), K.ravel(), T.ravel()])
    (tmp_path / "pairs_calibrated.txt").write_text(f"{line}\n{line}\n")
    return tmp_path


def test_run_sets_the_options_of_each_method_and_only_those(dataset, tmp_path):
    out = tmp_path / "r.json"
    configs = {B.MAIN: dict(B.TOP, grow=True), "plain": dict(estimators=["poselib 2"]), "growing": dict(grow=True)}
    V.run(dataset, str(out), 640, 900, ["poselib 1"], 1, list(configs), configs)
    r = json.loads(out.read_text())["configs"]
    both, plain, grown = (r[c]["0"] for c in configs)
    assert both["kpts"] == 1800 and plain["kpts"] == grown["kpts"] == 900
    assert both["n"] > grown["n"] > plain["n"]
    assert list(plain["err"]) == ["poselib 2"] and list(both["err"]) == ["poselib 1"]
    assert max(both["err"]["poselib 1"]) < 2
    alone = tmp_path / "alone.json"
    V.run(dataset, str(alone), 640, 900, ["poselib 2"], 1, ["plain"], {"plain": {}})
    assert json.loads(alone.read_text())["configs"]["plain"]["0"]["err"] == plain["err"]  # nothing is left over from the method before
    with pytest.raises(ValueError, match="other settings"):
        V.run(dataset, str(out), 640, 900, ["poselib 1"], 1, ["plain"], {"plain": {}})
