import numpy as np

from ssbench import analysis as an
from ssbench.metrics import pose_auc


def test_step_auc_matches_hand_computed_values():
    # errors 1 and 3, n=2: recall 0 on [0,1), 0.5 on [1,3), 1.0 on [3,5]; area = 0 + 1.0 + 2.0 = 3.0
    assert abs(an.step_auc([1.0, 3.0], 5.0) - 3.0 / 5.0) < 1e-12
    # all errors zero: recall is 1 immediately
    assert abs(an.step_auc([0.0, 0.0], 5.0) - 1.0) < 1e-12
    # nothing below the threshold, including infinities (no pose): zero area
    assert an.step_auc([9.0, np.inf], 5.0) == 0.0


def test_step_auc_agrees_with_protocol_auc_for_many_pairs():
    rng = np.random.default_rng(0)
    e = rng.exponential(6.0, 3000)
    for t in (5, 10, 20):
        assert abs(an.step_auc(e, t) - pose_auc(e, (t,))[0]) < 2e-3


def test_halves_are_interleaved_and_partition_the_pairs():
    a, b = an.halves(7)
    assert list(a) == [0, 2, 4, 6] and list(b) == [1, 3, 5]


def test_split_half_threshold_is_chosen_out_of_sample():
    n = 40
    good, bad = np.full(n, 1.0), np.full(n, 30.0)
    # 'x@1' is perfect on even pairs and awful on odd pairs; 'x@2' is mediocre but consistent
    x1 = np.where(np.arange(n) % 2 == 0, good, bad)
    x2 = np.full(n, 8.0)
    eb = {"magsac@1": list(x1), "magsac@2": list(x2)}
    errs, chosen = an.split_half_errors(eb, "magsac")
    # tuned on even pairs it picks magsac@1, which is then scored on odd pairs (bad); tuned on odd it picks magsac@2
    assert chosen == ["magsac@1", "magsac@2"]
    assert np.all(errs[1::2] == 30.0) and np.all(errs[0::2] == 8.0)
    # the oracle threshold, tuned on everything, would look better than the out-of-sample score
    oracle = pose_auc(eb[an.best_key(eb, "magsac")], (5, 10, 20))
    assert np.mean(oracle) > np.mean(pose_auc(errs, (5, 10, 20)))


def test_paired_bootstrap_detects_a_real_difference_and_a_null_one():
    rng = np.random.default_rng(1)
    base = rng.exponential(5.0, 400)
    better = base * 0.5
    d, lo, hi = an.paired_bootstrap_diff(better, base, 5.0, n_boot=300)
    assert lo > 0 and d > 0
    d0, lo0, hi0 = an.paired_bootstrap_diff(base, base.copy(), 5.0, n_boot=300)
    assert d0 == 0 and lo0 == 0 and hi0 == 0


def test_failure_rate_counts_non_finite():
    assert an.failure_rate([1.0, np.inf, 3.0, np.inf]) == 0.5
