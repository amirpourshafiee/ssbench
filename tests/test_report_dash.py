import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("report_dash", Path(__file__).parents[1] / "scripts" / "report_dash.py")
rd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rd)


def _run(**cfg):
    m = {"n_pairs": 4, "max_side": 1600, "max_kpts": 2048, "seed": 0, "n_images": 8, "magsac_thresholds": [0.5]}
    return {"meta": m, "configs": cfg}


def test_merge_keeps_the_stored_config_and_returns_the_rerun():
    cfgs, again = rd.merge(_run(a=1, b=2), _run(b=3, c=4))
    assert cfgs == {"a": 1, "b": 2, "c": 4} and again == {"b": 3}


def test_merge_refuses_runs_with_other_settings():
    other = _run(c=1)
    other["meta"]["max_side"] = 640
    with pytest.raises(ValueError):
        rd.merge(_run(a=1), other)
