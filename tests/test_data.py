import numpy as np
import pytest

from ssbench.data import parse_pair_line, scale_intrinsics, subsample

K = " ".join(["500", "0", "320", "0", "500", "240", "0", "0", "1"])


def test_parse_16_number_pose():
    T = np.eye(4)
    T[:3, 3] = [1, 2, 3]
    line = f"a.jpg b.jpg {K} {K} " + " ".join(map(str, T.ravel()))
    p = parse_pair_line(line)
    assert p.name0 == "a.jpg" and p.name1 == "b.jpg"
    np.testing.assert_allclose(p.T_0to1, T)
    assert p.K0[0, 2] == 320


def test_parse_12_number_pose():
    line = f"a b {K} {K} " + " ".join(map(str, np.eye(3).ravel())) + " 0 0 1"
    p = parse_pair_line(line)
    np.testing.assert_allclose(p.T_0to1[:3, 3], [0, 0, 1])
    assert p.T_0to1[3, 3] == 1


def test_parse_rejects_bad_pose():
    with pytest.raises(ValueError):
        parse_pair_line(f"a b {K} {K} 1 2 3")


def test_scale_intrinsics_keeps_homogeneous_row():
    Ks = scale_intrinsics(np.array([[500.0, 0, 320], [0, 500, 240], [0, 0, 1]]), (0.5, 0.25))
    assert Ks[0, 0] == 250 and Ks[1, 1] == 125 and Ks[0, 2] == 160 and Ks[1, 2] == 60
    assert list(Ks[2]) == [0, 0, 1]


def test_subsample_is_deterministic_ordered_and_sized():
    items = list(range(100))
    a, b = subsample(items, 10, seed=3), subsample(items, 10, seed=3)
    assert a == b and a == sorted(a) and len(set(a)) == 10
    assert subsample(items, None) == items
