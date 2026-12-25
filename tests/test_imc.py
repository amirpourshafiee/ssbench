"""Challenge data: the pose convention, the choice of pairs, and the rule that picks settings."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from ssbench import imc
from ssbench.data import find_pairs_file, load_pairs

h5py = pytest.importorskip("h5py")
ROOT = Path(__file__).resolve().parents[1]


def archive(tmp, n=6):
    d, r, cams = tmp / "src/phototourism/tower/set_100", np.random.default_rng(0), {}
    for s in ("images", "calibration", "new-vis-pairs"):
        (d / s).mkdir(parents=True)
    for i in range(n):
        q, _ = np.linalg.qr(r.normal(size=(3, 3)))
        R, t = q * np.sign(np.linalg.det(q)), r.normal(size=3)
        cams[f"p{i}"] = R, t
        (d / "images" / f"p{i}.jpg").write_bytes(b"x")
        with h5py.File(d / "calibration" / f"calibration_p{i}.h5", "w") as h:
            h["K"], h["R"], h["T"] = np.diag([700.0 + i, 700, 1]), R, t
    np.save(d / "new-vis-pairs" / "keys-th-0.1.npy", np.array([f"p{i}-p{j}" for i in range(n) for j in range(i)]))
    return cams


def test_poses_map_camera_0_to_camera_1(tmp_path):
    cams = archive(tmp_path)
    assert imc.convert(tmp_path / "src", tmp_path / "out", 10) == {"tower": 10}
    P = load_pairs(find_pairs_file(tmp_path / "out"))
    X = np.array([.3, -1.2, 4.0])  # one point of the world, seen by both cameras
    for p in P:
        (R0, t0), (R1, t1) = (cams[Path(n).stem] for n in (p.name0, p.name1))
        np.testing.assert_allclose(p.T_0to1 @ np.r_[R0 @ X + t0, 1], np.r_[R1 @ X + t1, 1], atol=1e-7)
        assert p.K0[0, 0] == 700 + int(Path(p.name0).stem[1:]) and (tmp_path / "out/images" / p.name0).read_bytes() == b"x"


def test_the_same_pairs_every_time(tmp_path):
    archive(tmp_path)
    for o in "ab":
        imc.convert(tmp_path / "src", tmp_path / o, 7)
    assert (tmp_path / "a/pairs_calibrated.txt").read_text() == (tmp_path / "b/pairs_calibrated.txt").read_text()
    assert imc.convert(tmp_path / "src", tmp_path / "c", 7, ["other"]) == {}


def test_pairs_with_a_missing_photo_are_left_out(tmp_path):
    archive(tmp_path)
    (tmp_path / "src/phototourism/tower/set_100/images/p2.jpg").unlink()
    (tmp_path / "src/phototourism/tower/set_100/images/._p2.jpg").write_bytes(b"x")
    assert imc.convert(tmp_path / "src", tmp_path / "out") == {"tower": 10}
    assert "p2.jpg" not in (tmp_path / "out/pairs_calibrated.txt").read_text()


def test_choice_takes_the_best_setting_of_each_method(tmp_path):
    e = lambda v: {str(i): [100, v, v] for i in range(20)}
    R = {"dash_upright_1024_8192|adalam|poselib10k 1": e(4), "dash_upright_1600_8192|adalam|poselib10k 2.5": e(2), "aliked_1024_2048|lightglue|poselib10k 4": e(1),
         "aliked_1600_2048|lightglue|poselib10k 4": e(3)}
    (tmp_path / "v.json").write_text(json.dumps(R))
    subprocess.run([sys.executable, ROOT / "scripts/report_imc.py", "choose", tmp_path / "v.json", tmp_path / "c.json"], check=True)
    assert json.loads((tmp_path / "c.json").read_text()) == {"dash_upright_8192|adalam": ["dash_upright_1600_8192|adalam", "2.5"],
                                                              "aliked_2048|lightglue": ["aliked_1024_2048|lightglue", "4"]}


def test_report_runs_with_equal_and_unequal_scenes(tmp_path):
    archive(tmp_path)
    for n in (10, 9):
        out = tmp_path / f"r{n}"
        imc.convert(tmp_path / "src", out, n)
        lines = (out / "pairs_calibrated.txt").read_text()
        (out / "pairs_calibrated.txt").write_text(lines + lines.replace("tower/", "gate/").split("\n", 10 - n)[-1])
        N = len(load_pairs(find_pairs_file(out)))
        C = {"dash_upright_8192|adalam": ["dash_upright_1600_8192|adalam", "1"], "aliked_2048|lightglue": ["aliked_1024_2048|lightglue", "2"]}
        R = {f"{m}|poselib10k {t}": {str(i): [50, v, v] for i in range(N)} for v, (m, t) in zip((1.0, 2.0), C.values())}
        (tmp_path / "t.json").write_text(json.dumps(R))
        (tmp_path / "c.json").write_text(json.dumps(C))
        s = subprocess.run([sys.executable, ROOT / "scripts/report_imc.py", "test", out, tmp_path / "t.json", tmp_path / "c.json"], check=True, capture_output=True, text=True).stdout
        assert ("aliked_2048, lightglue: +19" in s or "aliked_2048, lightglue: +18" in s) and "| gate | tower |" in s
