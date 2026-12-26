import importlib.util
import subprocess
import sys

import cv2
import numpy as np
import pytest

from ssbench import eth3d
from ssbench.data import load_pairs
from ssbench.features import get_extractor
from ssbench.matching import match_ratio_mnn

HAS_COLMAP = importlib.util.find_spec("pycolmap") is not None  # not imported here: see colmap_sift.py


def quaternion(axis, deg):
    a = np.radians(deg) / 2
    return [np.cos(a), *(np.sin(a) * np.eye(3)["xyz".index(axis)])]


def scene(d, views, size=(800, 600), small=(400, 300)):
    """views: {name: (quaternion, translation, point ids)}"""
    (d / "images").mkdir(parents=True)
    (d / "cameras.txt").write_text(f"# comment\n0 PINHOLE {size[0]} {size[1]} 700 710 400.5 300.5\n")
    L = ["# comment"]
    for i, (n, (q, t, ids)) in enumerate(views.items()):
        L += [f"{i} {' '.join(map(str, q))} {' '.join(map(str, t))} 0 dslr_images_undistorted/{n}.JPG", " ".join(f"1.5 2.5 {k}" for k in [*ids, -1])]
        cv2.imwrite(str(d / "images" / f"{n}.jpg"), np.zeros((small[1], small[0], 3), np.uint8))
    (d / "images.txt").write_text("\n".join(L) + "\n")


def test_rotation_agrees_with_opencv():
    for ax in "xyz":
        np.testing.assert_allclose(eth3d.rotation(quaternion(ax, 40)), cv2.Rodrigues(np.radians(40) * np.eye(3)["xyz".index(ax)])[0], atol=1e-12)


def test_convert_keeps_the_right_pairs_with_true_geometry(tmp_path):
    up, ids = quaternion("y", 0), range(100)
    scene(tmp_path / "src" / "room", {
        "a": (up, (0, 0, 0), ids), "b": (quaternion("y", 10), (1, 0, 0), range(80, 180)),       # shares a fifth with a
        "same": (up, (0.1, 0, 0), ids),                                                          # too much overlap with a
        "far": (up, (9, 0, 0), range(500, 600)),                                                 # none
        "turned": (quaternion("z", 90), (0, 1, 0), range(80, 180))})                             # camera on its side
    n = eth3d.convert(tmp_path / "src", tmp_path / "out")
    P = load_pairs(tmp_path / "out" / "pairs_calibrated.txt")
    assert {(p.name0, p.name1) for p in P} == {("room/a.jpg", "room/b.jpg"), ("room/b.jpg", "room/same.jpg")}
    assert n["room"] == (2, 4, 2)  # a and same, each with b and with turned
    p = next(p for p in P if p.name0.endswith("/a.jpg"))
    # half-size photos: the principal point (400.5, 300.5) in COLMAP's convention is (200.25, 150.25) there, or (199.75, 149.75) counted from the first pixel's centre
    np.testing.assert_allclose(p.K0, [[350, 0, 199.75], [0, 355, 149.75], [0, 0, 1]])
    np.testing.assert_allclose(p.T_0to1[:3, 3], [1, 0, 0], atol=1e-9)
    np.testing.assert_allclose(p.T_0to1[:3, :3], eth3d.rotation(quaternion("y", 10)), atol=1e-9)
    assert (tmp_path / "out" / "images" / "room" / "a.jpg").exists()


def test_drawing_is_repeatable_and_capped(tmp_path):
    scene(tmp_path / "src" / "hall", {f"v{i:02d}": (quaternion("y", i), (i, 0, 0), range(40 * i, 40 * i + 100)) for i in range(12)})
    a = eth3d.convert(tmp_path / "src", tmp_path / "x", per_scene=7)
    eth3d.convert(tmp_path / "src", tmp_path / "y", per_scene=7)
    assert a["hall"][0] == 7
    assert (tmp_path / "x" / "pairs_calibrated.txt").read_text() == (tmp_path / "y" / "pairs_calibrated.txt").read_text()


def test_other_camera_models_are_refused(tmp_path):
    scene(tmp_path / "s", {"a": (quaternion("y", 0), (0, 0, 0), [1])})
    f = tmp_path / "s" / "cameras.txt"
    f.write_text(f.read_text().replace("PINHOLE", "THIN_PRISM_FISHEYE"))
    with pytest.raises(ValueError):
        eth3d.read_model(tmp_path / "s")


def textured(seed=0):
    r = np.random.default_rng(seed)
    x = cv2.GaussianBlur(r.integers(0, 256, (420, 560), np.uint8), (0, 0), 3)
    x = cv2.normalize(x, None, 0, 255, cv2.NORM_MINMAX)
    return np.repeat(x[..., None], 3, 2)


def has_surf():
    try:
        cv2.xfeatures2d.SURF_create()
        return True
    except (AttributeError, cv2.error):
        return False


needs_surf = pytest.mark.skipif(not has_surf(), reason="this OpenCV was built without SURF")
has_akaze = hasattr(cv2, "AKAZE_create") or hasattr(getattr(cv2, "xfeatures2d", None), "AKAZE_create")
needs_akaze = pytest.mark.skipif(not has_akaze, reason="this OpenCV has no contrib modules")
AKAZE = pytest.param("akaze", marks=needs_akaze)
SURF = [pytest.param(n, marks=needs_surf) for n in ("surf", "surf128")]


@pytest.mark.parametrize("name", ["orb", "dspsift", "rootsift_upright", "dash_rootsift_upright", AKAZE, *SURF])
def test_new_baselines_follow_a_known_shift(name):
    if name == "dspsift" and not HAS_COLMAP:
        pytest.skip("pycolmap is not installed")
    e, im = get_extractor(name, 800), textured()
    assert e.name == name
    f, g = e.extract(im), e.extract(im[13:, 24:])
    # COLMAP applies its limit to places, before a place gets a second orientation
    assert 200 < len(f.keypoints) <= (1600 if name == "dspsift" else 800) and f.descriptors.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(f.descriptors, axis=1), 1, atol=2e-2)
    m = match_ratio_mnn(f.descriptors, g.descriptors, 0.9)
    d = f.keypoints[m[:, 0]] - g.keypoints[m[:, 1]] - [24, 13]
    assert len(m) > 100 and np.mean(np.linalg.norm(d, axis=1) < (4 if name == "orb" else 1)) > 0.8  # ORB: whole pixels of a coarse pyramid
    assert np.abs(np.median(d, axis=0)).max() < 0.1  # no constant offset, such as half a pixel


def test_upright_sift_has_no_angles_and_no_repeats():
    f = get_extractor("rootsift_upright", 800).extract(textured())
    assert (f.oris == 0).all() and len(np.unique(np.c_[f.keypoints, f.scales], axis=0)) == len(f.keypoints)


def test_orb_distance_is_the_hamming_distance():
    im = textured()
    f = get_extractor("orb", 300).extract(im)
    bits = cv2.ORB_create(nfeatures=300, fastThreshold=5).detectAndCompute(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY), None)[1]
    assert 64 * ((f.descriptors[0] - f.descriptors[1]) ** 2).sum() == pytest.approx(cv2.norm(bits[0], bits[1], cv2.NORM_HAMMING))


@pytest.mark.parametrize("name", ["akaze", "surf"])
def test_a_missing_method_says_what_to_install(name, monkeypatch):
    monkeypatch.delattr(cv2, "AKAZE_create", raising=False)
    monkeypatch.delattr(cv2, "xfeatures2d", raising=False)
    with pytest.raises(RuntimeError, match="contrib"):
        get_extractor(name)


@needs_akaze
def test_akaze_distance_is_the_hamming_distance_and_the_strongest_are_kept():
    im = textured()
    f, few = get_extractor("akaze", 10000).extract(im), get_extractor("akaze", 50).extract(im)
    k, bits = get_extractor("akaze").akaze.detectAndCompute(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY), None)
    i = np.argsort([-x.response for x in k], kind="stable")[:2]
    assert 486 / 4 * ((f.descriptors[0] - f.descriptors[1]) ** 2).sum() == pytest.approx(cv2.norm(bits[i[0]], bits[i[1]], cv2.NORM_HAMMING), abs=1e-2)
    assert len(few.keypoints) == 50 and few.scores.min() >= np.sort(f.scores)[-50]


@pytest.mark.parametrize("name", ["orb", "dspsift", "rootsift_upright", AKAZE, *SURF])
def test_blank_photo(name):
    if name == "dspsift" and not HAS_COLMAP:
        pytest.skip("pycolmap is not installed")
    f = get_extractor(name, 100).extract(np.full((200, 300, 3), 128, np.uint8))
    assert len(f.keypoints) == 0 and f.descriptors.ndim == 2 and f.keypoints.shape == (0, 2)


def test_choices_take_the_best_and_refuse_gaps():
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("run_eth3d", Path(__file__).parents[1] / "scripts/run_eth3d.py")
    R = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(R)
    res = {f"{m}|poselib10k {t}": {str(i): [9, 5.0, 5.0, 5.0] for i in range(4)} for r in R.ROWS for m in R.variants(r) for t in R.THRESHOLDS}
    res["orb_1600_8192|ratio0.95|poselib10k 2.5"] = {str(i): [9, 1.0, 1.0, 1.0] for i in range(4)}
    c = R.choose(res, 4, lambda e: -float(np.mean(e)))
    assert c["ORB"] == ["orb_1600_8192|ratio0.95", "2.5", -1.0] and c["RootSIFT"][2] == -5.0
    del res["orb_1600_8192|ratio0.95|poselib10k 2.5"]["3"]
    with pytest.raises(ValueError):
        R.choose(res, 4, lambda e: 0.0)


def test_the_colmap_process_stays_free_of_torch():
    code = "import sys, ssbench.colmap_sift; assert 'torch' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)
