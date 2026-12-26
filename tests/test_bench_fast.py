"""The scoring of fast=True: pairs methods with the right baseline and refuses files about other pairs."""
import copy

import numpy as np
import pytest

from ssbench import bench_fast as B


def results(names, shift, n=40):
    e = np.random.default_rng(0).uniform(0, 8, (n, 3))
    meta = dict(data="x", n_pairs=n, side=1600, kpts=8192, orders=3, estimators=["poselib 2.5"], scene=[f"s{i % 4}" for i in range(n)])
    return dict(meta=meta, configs={c: {str(i): dict(n=100, ms=10, err={"poselib 2.5": (e[i] + shift).tolist()}) for i in range(n)} for c in names})


def test_report_compares_each_method_with_itself():
    old = results(B.BASE.values(), 0)
    assert B.report(results(B.CONFIGS, 0), old).count("+0.00 [+0.00, +0.00]") == 4
    worse = B.report(results(B.CONFIGS, 1), old)
    assert worse.count("| -") == 4 and "100 to 100" in worse


def test_report_refuses_other_pairs():
    old, new = results(B.BASE.values(), 0), results(B.CONFIGS, 0)
    new = copy.deepcopy(new)
    new["meta"]["side"] = 1024
    with pytest.raises(ValueError):
        B.report(new, old)
