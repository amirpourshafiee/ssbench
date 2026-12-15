import numpy as np
import pytest

from ssbench.metrics import bootstrap_auc, pose_auc


def test_auc_all_perfect_is_one():
    assert pose_auc([0.0] * 10) == pytest.approx([1.0, 1.0, 1.0])


def test_auc_all_failed_is_zero():
    assert pose_auc([np.inf] * 10) == pytest.approx([0.0, 0.0, 0.0])


def test_auc_is_monotone_in_threshold_for_fixed_errors():
    errs = np.array([1, 2, 4, 8, 16, 32, np.inf])
    a5, a10, a20 = pose_auc(errs)
    assert 0 <= a5 <= a10 <= a20 <= 1


def test_auc_single_error_matches_the_trapezoid_protocol():
    # The standard SuperGlue/LoFTR protocol integrates the sorted-error recall curve with the trapezoid rule and a
    # prepended (0, 0) point, so a single pair at 2 deg ramps from 0 to 1 over [0, 2]: (1 * 2 / 2 + 1 * 3) / 5 = 0.8.
    assert pose_auc([2.0], (5,))[0] == pytest.approx(0.8)


def test_auc_converges_to_step_function_for_many_equal_errors():
    # With n equal errors the ramp contributes only 1/n, so AUC@5 -> (5 - 2) / 5 = 0.6.
    assert pose_auc([2.0] * 2000, (5,))[0] == pytest.approx(0.6, abs=2e-3)


def test_auc_empty():
    assert pose_auc([]) == [0.0, 0.0, 0.0]


def test_bootstrap_interval_contains_point_estimate_and_is_ordered():
    rng = np.random.default_rng(1)
    errs = rng.exponential(8, size=200)
    out = bootstrap_auc(errs, n_boot=200)
    point = pose_auc(errs)
    for j, t in enumerate((5, 10, 20)):
        mean, lo, hi = out[t]
        assert lo <= mean <= hi
        assert lo - 0.02 <= point[j] <= hi + 0.02
