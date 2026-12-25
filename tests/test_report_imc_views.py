import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

spec = importlib.util.spec_from_file_location("report_imc_views", Path(__file__).parents[1] / "scripts/report_imc_views.py")
rep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rep)


def data(n=20):
    P = [SimpleNamespace(name0=f"{'ab'[i % 2]}/{i}.jpg") for i in range(n)]
    c = lambda e: {str(i): dict(err={"poselib10k 4": [e] * 3}, ms=10 * i) for i in range(n)}
    V = dict(meta=dict(n_pairs=n, side=1024, estimators=["poselib10k 4"]), configs={"DASH + AdaLAM": c(90.0), "viewpoint correction": c(0.0)})
    R = {"other_1024_x|poselib10k 1": {str(i): [50, 0.0, 0.0, 0.0] for i in range(n)}}
    return P, V, R, {"other_x": ["other_1024_x", "1"]}


def test_sign_and_first_look_columns():
    t = rep.table(*data())
    row = lambda name: next(x for x in t.splitlines() if x.startswith(f"| {name} |"))
    assert "+100.0 [+100.0, +100.0]" in row("DASH + AdaLAM")  # all pairs fail against all exact
    assert "+0.0 [+0.0, +0.0]" in row("first look: other_x")  # the match count in column 0 is not an error
    assert row("a") == "| a | 0.0 | 100.0 |"


def test_incomplete_results_are_refused():
    P, V, R, C = data()
    with pytest.raises(AssertionError):
        rep.table(P[:-1], V, R, C)
    del V["configs"]["viewpoint correction"]["3"]
    with pytest.raises(KeyError):
        rep.table(P, V, R, C)
