"""M6 leakage and correctness tests on a small synthetic graph (all edges intra-timestep, like Elliptic)."""

import types

import numpy as np
import pytest
import torch

from mode_a_elliptic.m6 import core

FLAGS = {"encoder": "basic", "fusion": "concat", "propagation": "gcn", "directed": False, "multiscale": "off", "head": "linear"}
HP = {"dropout": 0.0, "focal_alpha": 0.5, "focal_gamma": 0.0, "hidden_dim": 8, "lr": 0.01, "patience": 3, "weight_decay": 0.0}


def synth(seed=0, n_per_t=40, T=12):
    rng = np.random.default_rng(seed)
    ts = np.repeat(np.arange(1, T + 1), n_per_t).astype(np.int32)
    n = ts.size
    x = rng.standard_normal((n, 165)).astype(np.float32) * rng.lognormal(0, 1, 165).astype(np.float32)
    y = (rng.random(n) < 0.2).astype(np.int64)
    x[y == 1, :5] += 2.0
    y[rng.random(n) < 0.3] = -1
    src, dst = [], []
    for t in range(1, T + 1):
        idx = np.where(ts == t)[0]
        for _ in range(60):
            a, b = rng.choice(idx, 2, replace=False)
            src.append(a); dst.append(b)
    return types.SimpleNamespace(features=x, timesteps=ts, labels=y, edge_index=np.array([src, dst]), num_nodes=n)


@pytest.mark.parametrize("kind", core.TRANSFORMS)
def test_transform_fitted_on_training_rows_only(kind):
    ds = synth()
    fit = ds.timesteps <= 6
    a = core.fit_transform(ds.features, fit, kind)
    x2 = ds.features.copy()
    x2[~fit] = x2[~fit] * 50 + 7            # change every later row
    b = core.fit_transform(x2, fit, kind)
    assert np.array_equal(a[fit], b[fit])


def test_period_training_set_and_graphs_are_causal():
    ds = synth()
    P = core.make_period(ds, 6, [("val", 7, 8), ("test", 9, 12)], "quantile")
    assert P.ts[P.train_idx.numpy()].max() <= 6
    assert set(P.ts[P.eval_sets["val"].numpy()]) <= {7, 8}
    assert bool(np.all(P.y.numpy()[P.train_idx.numpy()] != -1))
    gi = P.graphs["train"].a_hat.coalesce().indices().numpy()
    off = gi[0] != gi[1]
    assert P.ts[gi[0][off]].max() <= 6 and P.ts[gi[1][off]].max() <= 6
    assert P.ts[P.und_pairs].max() <= 6


def test_training_ignores_labels_after_the_selection_period():
    ds = synth()
    P1 = core.make_period(ds, 6, [("val", 7, 8), ("test", 9, 12)], "standard")
    ds2 = types.SimpleNamespace(**vars(ds))
    lab = ds.labels.copy()
    late = ds.timesteps >= 9
    lab[late & (lab != -1)] = 1 - lab[late & (lab != -1)]
    ds2.labels = lab
    P2 = core.make_period(ds2, 6, [("val", 7, 8), ("test", 9, 12)], "standard")
    rec = {"max_epochs": 8, "dropedge": 0.2, "ema": 0.9, "recency": 1.0}
    r1 = core.train_model(P1, FLAGS, HP, rec, 1, predict=("val", "test"))
    r2 = core.train_model(P2, FLAGS, HP, rec, 1, predict=("val", "test"))
    assert np.array_equal(r1["probs"]["val"], r2["probs"]["val"])
    assert np.array_equal(r1["probs"]["test"], r2["probs"]["test"])


def test_stack_cross_fitting_ignores_own_timestep_labels(monkeypatch):
    """The out-of-fold embedding of an odd-timestep training node must not depend on any odd-timestep label."""
    ds = synth()
    P = core.make_period(ds, 6, [("val", 7, 8)], "standard")
    seen = []
    orig = core.train_model

    def spy(P_, flags, hp, recipe, seed, **kw):
        seen.append(set(P_.ts[kw["train_idx"].numpy()].tolist()))
        return orig(P_, flags, hp, recipe, seed, **kw)

    monkeypatch.setattr(core, "train_model", spy)
    out = core.stack_probs(P, FLAGS, HP, {"max_epochs": 3}, 1, tree_kw={"n_estimators": 10})
    assert seen == [{1, 3, 5}, {2, 4, 6}]
    assert out["val"].shape == (P.eval_sets["val"].numel(),)


def test_dropedge_operator_is_symmetric_normalised():
    und = torch.tensor([[0, 1, 2], [1, 2, 3]])
    a = core._a_hat_from_pairs(und, 4, torch.Generator().manual_seed(0), 0.0).to_dense()
    assert torch.allclose(a, a.T)
    deg = torch.tensor([2.0, 3.0, 3.0, 2.0])
    assert torch.isclose(a[0, 1], 1 / torch.sqrt(deg[0] * deg[1]))


def test_tree_score_column_is_cross_fitted():
    """Changing labels of odd training timesteps must not change the score column of odd-timestep nodes."""
    ds = synth()
    P1 = core.make_period(ds, 6, [("val", 7, 8)], "standard")
    ds2 = types.SimpleNamespace(**vars(ds))
    lab = ds.labels.copy()
    odd = (ds.timesteps % 2 == 1) & (ds.timesteps <= 6) & (lab != -1)
    lab[odd] = 1 - lab[odd]
    ds2.labels = lab
    P2 = core.make_period(ds2, 6, [("val", 7, 8)], "standard")
    a = core.with_tree_scores(P1, 1, "hgb", {"max_iter": 20}).x.numpy()[:, -1]
    b = core.with_tree_scores(P2, 1, "hgb", {"max_iter": 20}).x.numpy()[:, -1]
    m = (P1.ts % 2 == 1) & (P1.ts <= 6)
    # raw scores of odd nodes come from the even tree only; standardisation stats shift, so compare ranks
    assert np.array_equal(np.argsort(a[m], kind="stable"), np.argsort(b[m], kind="stable"))
    assert a.shape[0] == P1.x.shape[0] and core.with_tree_scores(P1, 1, "hgb", {"max_iter": 20}).x.shape[1] == 166


def test_residual_boost_convolve_runs_and_starts_from_tree_logit():
    ds = synth()
    P = core.with_tree_scores(core.make_period(ds, 6, [("val", 7, 8)], "standard"), 1, "hgb", {"max_iter": 20})
    r = core.train_model(P, FLAGS, HP, {"max_epochs": 3, "residual": True}, 1)
    assert r["probs"]["val"].shape == (P.eval_sets["val"].numel(),)
    class Zero(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.head = torch.nn.Identity()

        def forward(self, x, g):
            return torch.zeros(x.shape[0], 2)

    out = core.OffsetModel(Zero(), P.offset)(P.x, None)
    assert torch.allclose(out[:, 1] - out[:, 0], P.offset)
