"""LightGlue training on DASH descriptors: labels, loss, data handling and one short run. No pretrained weights are needed."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ssbench import lg_train as L

K = np.array([[500.0, 0, 320], [0, 500, 240], [0, 0, 1]])


def view(tx=0.0):
    W = np.eye(4)
    W[0, 3] = tx
    return dict(K=K, W=W, d=np.full((480, 640), 5.0, np.float32))


def test_true_matches_on_a_known_shift():
    """A flat wall 5 m away seen from 0.5 m to the side: every point moves by 500 * 0.5 / 5 = 50 px."""
    r = np.random.default_rng(0)
    k0 = np.stack(np.meshgrid(np.arange(60, 560, 40), np.arange(40, 440, 40)), -1).reshape(-1, 2).astype(np.float32)
    p = r.permutation(len(k0))
    k1 = k0[p] + [50, 0]
    k1[:5] += [0, 20]  # five have no partner within 5 px
    g0, g1 = L.true_matches(k0, k1, view(), view(.5))
    inside = k1[:, 0] < 639
    for j, i in enumerate(p):
        want = -2 if not inside[j] else -1 if j < 5 else j
        assert g0[i] == want
        if inside[j]:
            assert g1[j] == (-1 if j < 5 else i)


def test_loss_prefers_the_truth_and_ignores_unknown_points():
    g0, g1 = torch.tensor([[0, -1, -2]]), torch.tensor([[0, -1, -2]])
    good = torch.full((1, 4, 4), -9.0)
    good[0, 0, 0] = good[0, 1, 3] = good[0, 3, 1] = 0
    assert L.loss_fn(good, g0, g1) == 0
    bad = good.clone()
    bad[0, 0, 0] = -5
    assert L.loss_fn(bad, g0, g1) == pytest.approx(2.5)
    unknown = good.clone()
    unknown[0, 2] = -99
    assert L.loss_fn(unknown, g0, g1) == 0


def fake_data(tmp_path, n=64, scenes=L.VAL_SCENES + 2):
    r = np.random.default_rng(0)
    names = [f"s{i}" for i in range(scenes)]
    for s in names:
        k, d, p = r.uniform(0, 600, (n, 2)), r.normal(size=(n, 128)), r.permutation(n)
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        gt0 = np.argsort(p)
        gt0[:4] = -1
        gt1 = np.where(np.isin(np.arange(n), gt0), p, -1)
        np.savez(tmp_path / f"{s}.npz", n=np.array([n, n]), size=np.full((2, 2), 640, np.float32), keypoints=np.stack([k, k[p]]).astype(np.float32),
                 scales=np.full((2, n), 4, np.float32), descriptors=np.stack([d, d[p]]).astype(np.float16), i=np.array([0]), j=np.array([1]), gt0=gt0[None], gt1=gt1[None])
    json.dump(names, open(tmp_path / "scenes.json", "w"))


def test_choosing_keypoints_keeps_labels_right(tmp_path):
    fake_data(tmp_path)
    T = L.Pairs(tmp_path, 40, True)
    assert len(T) == 2 and len(L.Pairs(tmp_path, 40, False)) == L.VAL_SCENES
    seen = 0
    for _ in range(30):
        b = T[0]
        for g, a, c in ((b["gt0"], "image0", "image1"), (b["gt1"], "image1", "image0")):
            i = np.nonzero(g >= 0)[0]
            np.testing.assert_array_equal(b[a]["descriptors"][i], b[c]["descriptors"][g[i]])
            seen += len(i)
        i = np.nonzero(b["gt0"] >= 0)[0]
        np.testing.assert_array_equal(b["gt1"][b["gt0"][i]], i)
    assert seen > 500


def small_model(_=None):
    from kornia.feature import LightGlue

    with torch.random.fork_rng():  # same weights every time, without resetting the seed that train() has set
        torch.manual_seed(0)
        # an unknown descriptor name would load weights, so build the network untrained
        return LightGlue(None, input_dim=128, descriptor_dim=64, num_heads=2, n_layers=2, add_scale_ori=True, scale_coef=.03, depth_confidence=-1, width_confidence=-1)


def test_forward_equals_kornia(tmp_path):
    fake_data(tmp_path)
    m = small_model().eval()
    b = next(iter(torch.utils.data.DataLoader(L.Pairs(tmp_path, 40, False), 3)))
    with torch.no_grad():
        ours, ref = L.forward(m, b), m({k: b[k] for k in ("image0", "image1")})["log_assignment"]
    assert len(ours) == 2
    torch.testing.assert_close(ours[-1], ref)


def test_warm_start_equals_mapping_the_descriptors():
    m, r = small_model(), np.random.default_rng(0)
    A, c, x = r.normal(size=(128, 128)).astype(np.float32), r.normal(size=128).astype(np.float32), torch.randn(5, 128)
    want = m.input_proj(x @ torch.from_numpy(A).T + torch.from_numpy(c))
    torch.testing.assert_close(L.apply_warm_start(m, A, c).input_proj(x), want, atol=1e-4, rtol=1e-4)


def settings(folder, name="c.pt", **kw):
    return SimpleNamespace(**dict(dict(data=folder, out=str(folder / name), warm=None, steps=30, batch=2, kpts=40, warmup=2, lr=1e-3, seed=0, workers=0,
                                       val_every=15, val_pairs=4, log_every=10, last_layer_only=False), **kw))


@pytest.mark.parametrize("workers", [0, 2])
def test_a_seed_repeats_a_training_run(tmp_path, monkeypatch, workers):
    fake_data(tmp_path)
    monkeypatch.setattr(L, "new_model", small_model)
    losses = []
    for name, seed in (("a.pt", 1), ("b.pt", 1), ("c.pt", 2)):
        a = settings(tmp_path, name, steps=6, val_every=3, seed=seed, workers=workers)
        L.train(a)
        losses.append([r["loss"] for r in torch.load(a.out, weights_only=False)["log"]])
    assert losses[0] == pytest.approx(losses[1], abs=1e-4)
    assert abs(losses[0][-1] - losses[2][-1]) > 1e-3


def test_augmentation_differs_from_draw_to_draw(tmp_path):
    fake_data(tmp_path)
    T = L.Pairs(tmp_path, 40, True)
    assert len({float(T[0]["image0"]["scales"].sum()) for _ in range(5)}) == 5


def test_training_lowers_the_loss_and_resumes(tmp_path, monkeypatch):
    fake_data(tmp_path)
    monkeypatch.setattr(L, "new_model", small_model)
    a = settings(tmp_path)
    L.train(a)
    log = torch.load(a.out, weights_only=False)["log"]
    assert [r["step"] for r in log] == [0, 15, 30] and log[-1]["loss"] < log[0]["loss"]
    assert (tmp_path / "c.npz").exists()
    a.steps = 31
    L.train(a)
    assert torch.load(a.out, weights_only=False)["step"] == 31
