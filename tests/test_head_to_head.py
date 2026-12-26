"""The GPU comparison, run on the processor: the neural setup must equal the one all other results use."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

from ssbench.features import get_extractor
from ssbench.matching import LightGlueMatcher

spec = importlib.util.spec_from_file_location("gpu_head_to_head", Path(__file__).parents[1] / "scripts/gpu_head_to_head.py")
H = importlib.util.module_from_spec(spec)
spec.loader.exec_module(H)


@pytest.fixture(scope="module")
def pair():
    import cv2

    r = np.random.default_rng(0)
    x = cv2.normalize(cv2.GaussianBlur(r.integers(0, 256, (300, 420, 3), np.uint8), (0, 0), 2), None, 0, 255, cv2.NORM_MINMAX)
    return [x[:256, :352].copy(), x[20:276, 30:382].copy()]


def test_batched_gpu_setup_equals_the_benchmark_setup(pair):
    try:
        f = H.Aliked(torch.device("cpu"), 512)
        e, m = get_extractor("aliked", 512), LightGlueMatcher("aliked")
    except Exception as err:  # noqa: BLE001
        pytest.skip(f"weights unavailable: {err}")
    x, y = f(None, pair)
    a, b = (e.extract(p) for p in pair)
    k = m.match(a, b)
    want = {tuple(v) for v in np.c_[a.keypoints[k[:, 0]], b.keypoints[k[:, 1]]].round(1)}
    got = {tuple(v) for v in np.c_[x, y].astype(np.float32).round(1)}
    assert len(want) > 30 and len(want & got) > 0.95 * len(want)
    assert np.median(np.linalg.norm(x - y - [30, 20], axis=1)) < 1


def test_errors_of_a_perfect_and_an_empty_match_set():
    pytest.importorskip("poselib")  # has no wheel for every machine
    r = np.random.default_rng(1)
    K, T = np.array([[500.0, 0, 320], [0, 500, 240], [0, 0, 1]]), np.eye(4)
    c, s = np.cos(0.2), np.sin(0.2)
    T[:3, :3], T[:3, 3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]], [1, 0.1, 0]
    X = np.c_[r.uniform(-2, 2, (200, 2)), r.uniform(4, 9, 200)]
    p = X @ K.T
    q = (X @ T[:3, :3].T + T[:3, 3]) @ K.T
    e = H.errors((0, p[:, :2] / p[:, 2:], q[:, :2] / q[:, 2:], T, K, K, 1))
    assert len(e) == H.ORDERS and max(e) < 0.1
    assert H.errors((0, np.zeros((0, 2)), np.zeros((0, 2)), T, K, K, 1)) == [180.0] * H.ORDERS
