"""M7 tests: leakage guarantees and correctness of the T2G controls, on a small synthetic graph whose edges are all
intra-timestep (like Elliptic)."""

import types

import numpy as np
import torch

from mode_a_elliptic.m6 import core as m6
from mode_a_elliptic.m7 import core

SPLIT = {"train_max": 6, "val": (7, 8), "test": (9, 12)}
FLAGS = {"encoder": "basic", "fusion": "concat", "propagation": "gcn", "directed": False, "multiscale": "global", "head": "linear"}
HP = {"dropout": 0.0, "focal_alpha": 0.5, "focal_gamma": 1.0, "hidden_dim": 8, "lr": 0.01, "patience": 3, "weight_decay": 0.0}
TKW = {"max_iter": 20}


def synth(seed=0, n_per_t=40, T=12):
    rng = np.random.default_rng(seed)
    ts = np.repeat(np.arange(1, T + 1), n_per_t).astype(np.int32)
    n = ts.size
    x = rng.standard_normal((n, 165)).astype(np.float32)
    y = (rng.random(n) < 0.2).astype(np.int64)
    x[y == 1, :5] += 2.0
    y[rng.random(n) < 0.3] = -1
    src, dst = [], []
    for t in range(1, T + 1):
        idx = np.where(ts == t)[0]
        for _ in range(60):
            a, b = rng.choice(idx, 2, replace=False)
            src.append(a); dst.append(b)
    return types.SimpleNamespace(features=x, timesteps=ts, labels=y, edge_index=np.array([src, dst]), num_nodes=n,
                                 node_ids=np.arange(n))


def period(ds):
    return core.build_period(ds, {"transform": "standard"}, 0, SPLIT)


def flip_odd_training_labels(ds):
    d = types.SimpleNamespace(**vars(ds))
    lab = ds.labels.copy()
    odd = (ds.timesteps % 2 == 1) & (ds.timesteps <= SPLIT["train_max"]) & (lab != -1)
    lab[odd] = 1 - lab[odd]
    d.labels = lab
    return d


def test_crossfit_offset_of_a_training_node_never_uses_its_own_timestep_labels():
    """Exact check on the raw tree logit: flipping every odd-timestep training label leaves the score of every
    odd-timestep training node bit-identical (it comes from the tree fitted on even timesteps only)."""
    ds = synth()
    a = m6.with_tree_scores(period(ds), 1, "hgb", TKW).offset.numpy()
    b = m6.with_tree_scores(period(flip_odd_training_labels(ds)), 1, "hgb", TKW).offset.numpy()
    P = period(ds)
    m = (P.ts % 2 == 1) & (P.ts <= SPLIT["train_max"])
    assert np.array_equal(a[m], b[m])
    assert not np.array_equal(a[~m & (P.ts <= SPLIT["train_max"])], b[~m & (P.ts <= SPLIT["train_max"])])


def test_naive_scores_do_use_own_labels():
    """The leaky control really is leaky: the same flip changes the odd training nodes' naive scores."""
    ds = synth()
    a = core.naive_tree_scores(period(ds), 1, "hgb", TKW).offset.numpy()
    b = core.naive_tree_scores(period(flip_odd_training_labels(ds)), 1, "hgb", TKW).offset.numpy()
    P = period(ds)
    m = (P.ts % 2 == 1) & (P.ts <= SPLIT["train_max"])
    assert not np.array_equal(a[m], b[m])
    assert core.naive_tree_scores(P, 1, "hgb", TKW).x.shape[1] == 166


def test_shuffle_edges_keeps_degrees_and_timesteps_but_changes_structure():
    ds = synth()
    s = core.shuffle_edges(ds, 3)
    e0, e1 = ds.edge_index, s.edge_index
    n = ds.num_nodes
    assert np.array_equal(np.bincount(e0[0], minlength=n), np.bincount(e1[0], minlength=n))
    assert np.array_equal(np.bincount(e0[1], minlength=n), np.bincount(e1[1], minlength=n))
    assert np.array_equal(ds.timesteps[e1[0]], ds.timesteps[e1[1]])
    assert np.mean(e0[1] != e1[1]) > 0.5
    assert np.array_equal(core.shuffle_edges(ds, 3).edge_index, e1)          # seeded
    assert not np.array_equal(core.shuffle_edges(ds, 4).edge_index, e1)
    assert np.array_equal(ds.edge_index, e0)                                   # input untouched


def test_shuffle_edges_rejects_cross_timestep_edges():
    ds = synth()
    ds.edge_index = np.hstack([ds.edge_index, [[0], [ds.num_nodes - 1]]])
    try:
        core.shuffle_edges(ds, 0)
    except ValueError:
        return
    raise AssertionError("cross-timestep edge accepted")


def test_permute_labels_only_touches_labeled_nodes_up_to_validation_end():
    ds = synth()
    p = core.permute_labels(ds, 5, SPLIT["val"][1])
    early = ds.timesteps <= SPLIT["val"][1]
    assert np.array_equal(p.labels[~early], ds.labels[~early])                  # test labels untouched
    assert np.array_equal(p.labels == -1, ds.labels == -1)                      # same labeled set
    assert np.array_equal(np.sort(p.labels[early]), np.sort(ds.labels[early]))  # same class counts
    assert not np.array_equal(p.labels[early], ds.labels[early])
    P0, P1 = period(ds), core.build_period(ds, {"transform": "standard", "labels": "permuted"}, 5, SPLIT)
    assert torch.equal(P0.eval_sets["test"], P1.eval_sets["test"]) and torch.equal(P0.train_idx, P1.train_idx)
    assert torch.equal(P0.y[P0.eval_sets["test"]], P1.y[P1.eval_sets["test"]])


def test_tree_calib_ranks_exactly_like_the_crossfitted_tree_score():
    ds = synth()
    P = period(ds)
    out = core.tree_calib_probs(P, 1, "hgb", TKW)
    z = m6.with_tree_scores(P, 1, "hgb", TKW).offset.numpy()
    for k in ("val", "test"):
        zk = z[P.eval_sets[k].numpy()]
        assert out[k].shape == zk.shape
        assert np.all(np.diff(out[k][np.argsort(zk, kind="stable")]) >= -1e-12)


def test_t2g_run_one_matches_the_m6_runner_for_the_same_seed():
    """M7's T2G is the M6 T2G: same seed -> identical probabilities (CPU)."""
    from mode_a_elliptic.m6 import run as m6run
    ds = synth()
    P = period(ds)
    L = {"kind": "tree2gnn", "tree": "hgb", "transform": "standard", "flags": FLAGS, "hp": HP,
         "recipe": {"max_epochs": 4, "recency": 1.0, "residual": True}, "tree_kw": TKW}
    a = core.run_one(L, P, 7)["probs"]
    b = m6run.run_one(L, P, 7, "cpu")
    for k in ("val", "test"):
        assert np.array_equal(a[k], b[k])


def test_all_control_kinds_run():
    ds = synth()
    base = {"kind": "tree2gnn", "tree": "hgb", "transform": "standard", "flags": FLAGS, "hp": HP,
            "recipe": {"max_epochs": 3, "residual": True}, "tree_kw": TKW}
    variants = [dict(base), dict(base, scores="naive"), dict(base, edges="shuffled"), dict(base, labels="permuted"),
                dict(base, flags=dict(FLAGS, propagation="none", multiscale="off")),
                {"kind": "treecalib", "tree": "hgb", "transform": "standard", "tree_kw": TKW},
                {"kind": "tree", "tree": "hgb", "transform": "standard", "tree_kw": TKW},
                {"kind": "rf", "transform": "standard", "rf": {"n_estimators": 10}}]
    for L in variants:
        P = core.build_period(ds, L, 2, SPLIT)
        pr = core.run_one(L, P, 2)["probs"]
        assert pr["test"].shape == (P.eval_sets["test"].numel(),) and np.all(np.isfinite(pr["test"]))
