import numpy as np

from ssbench import synth
from ssbench.bench_synth import build_pairs, merge, restrict


def _fake(per_source, extra_cfg):
    n = 5 * 4 * per_source
    recs = [{"category": "x", "source": "s", "n_matches": 1, "n_correct": 1, "err_magsac": float(i), "err_ransac": float(i)} for i in range(n)]
    rep = [{"category": "x", "rep": 0.5, "n0": 1, "n1": 1} for _ in range(n)]
    return {"meta": {"per_source": per_source, "seed": 0, "homography_thresh_px": 3.0},
            "configs": {extra_cfg: recs}, "repeatability": {extra_cfg.split("+")[0]: rep}, "extract_time_s": {extra_cfg.split("+")[0]: 0.1}}


def test_pair_k_does_not_depend_on_per_source_count():
    small, big = build_pairs(1, seed=0), build_pairs(2, seed=0)
    # order is (source, category, k): pair k=0 of every cell is at index 2*i in the bigger set
    for i, p in enumerate(small):
        np.testing.assert_array_equal(p["img1"], big[2 * i]["img1"])
        np.testing.assert_allclose(p["H"], big[2 * i]["H"])


def test_restrict_keeps_first_k_of_every_cell():
    res = _fake(3, "a+r")
    out = restrict(res, 2)
    assert len(out["configs"]["a+r"]) == 5 * 4 * 2
    assert [r["err_magsac"] for r in out["configs"]["a+r"][:4]] == [0.0, 1.0, 3.0, 4.0]


def test_merge_cuts_to_smallest_pair_set_and_rejects_different_seeds():
    a, b = _fake(3, "a+r"), _fake(2, "b+r")
    m = merge([a, b])
    assert m["meta"]["per_source"] == 2
    assert len(m["configs"]["a+r"]) == len(m["configs"]["b+r"]) == 40
    b2 = _fake(2, "c+r")
    b2["meta"]["seed"] = 1
    try:
        merge([a, b2])
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_to_original_coords_roundtrips_cv2_resize_convention():
    import cv2
    from ssbench.bench_synth import to_original_coords
    from ssbench.features import Features

    # A bright pixel at integer position (x, y) in the original image lands at (2x + 0.5, 2y + 0.5) after a 2x cv2.resize
    # (the new pixel centres straddle the old one); mapping back must return exactly (x, y).
    img = np.zeros((20, 20), np.uint8)
    img[7, 11] = 255
    up = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR)
    ys, xs = np.nonzero(up)
    centre = np.array([[xs.mean(), ys.mean()]], np.float32)
    f = Features(centre, np.zeros((1, 4), np.float32), np.zeros(1, np.float32), (40, 40))
    back = to_original_coords(f, 2.0).keypoints[0]
    np.testing.assert_allclose(back, [11, 7], atol=1e-5)
    assert to_original_coords(f, 1.0) is f
