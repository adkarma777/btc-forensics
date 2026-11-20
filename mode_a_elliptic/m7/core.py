r"""
mode_a_elliptic/m7/core.py
--------------------------
Milestone M7: defending the M6 tree -> GNN model (T2G). No new model and no re-tuning: the T2G configuration
is copied byte-for-byte from the M6 lock. M7 only adds controls and leakage checks around it:

  naive_tree_scores   NON-cross-fitted tree score (one tree on all training nodes, in-sample scores for the
                      training nodes). Leaky by construction: shows what the odd/even cross-fitting prevents.
  shuffle_edges       degree-preserving, within-timestep rewiring of the edge list (graph structure destroyed,
                      graph "capacity" kept): separates "uses the real graph" from "has extra parameters".
  permute_labels      shuffles the labels of all labeled nodes up to the validation end (test labels untouched):
                      the shuffled-label leakage test. A leak-free pipeline must fall to chance on test.
  tree_calib_probs    the cross-fitted tree score with a logistic calibration and NO GNN: "is the GNN doing
                      anything beyond re-calibrating the tree?"

The M6 core (mode_a_elliptic/m6/core.py) is reused unchanged, so every M6 leakage guarantee still holds.
"""

from __future__ import annotations

import dataclasses
import types
from typing import Any, Dict, Optional

import numpy as np
import torch

from mode_a_elliptic.m6 import core as m6

SPLIT = {"train_max": 30, "val": (31, 34), "test": (35, 49)}


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _with_score(P: m6.Period, z: np.ndarray) -> m6.Period:
    """Append the standardised score column (statistics from training-period nodes) and set the raw offset,
    exactly as m6.core.with_tree_scores does."""
    in_train = P.ts <= P.train_max
    mu, sd = z[in_train].mean(), z[in_train].std() + 1e-6
    col = ((z - mu) / sd).astype(np.float32)[:, None]
    return dataclasses.replace(P, x=torch.tensor(np.hstack([P.x.numpy(), col])), offset=torch.tensor(z, dtype=torch.float32))


def naive_tree_scores(P: m6.Period, seed: int, tree: str = "hgb", tree_kw=None) -> m6.Period:
    """LEAKY CONTROL: one tree fitted on every labeled training node; all nodes (training nodes included) get its
    score, so a training node's input column was produced with its own label."""
    tr = P.train_idx.numpy()
    m = m6._fit_tree(tree, seed, P.x.numpy()[tr], P.y.numpy()[tr], tree_kw)
    return _with_score(P, _logit(m.predict_proba(P.x.numpy())[:, 1]))


def shuffle_edges(ds, seed: int):
    """Copy of ds whose edges are rewired within each timestep: the target endpoints of the edges whose source is
    in timestep t are randomly permuted among themselves. Every node keeps its in- and out-degree, every edge stays
    intra-timestep (Elliptic has only intra-timestep edges; checked), but who-links-to-whom is destroyed."""
    rng = np.random.default_rng(seed)
    e = np.array(ds.edge_index, copy=True)
    ts = ds.timesteps
    if not np.array_equal(ts[e[0]], ts[e[1]]):
        raise ValueError("shuffle_edges assumes intra-timestep edges only")
    for t in np.unique(ts[e[0]]):
        i = np.where(ts[e[0]] == t)[0]
        e[1, i] = e[1, rng.permutation(i)]
    out = types.SimpleNamespace(**{k: getattr(ds, k) for k in ("features", "timesteps", "labels", "num_nodes")})
    out.edge_index = e
    if hasattr(ds, "node_ids"):
        out.node_ids = ds.node_ids
    return out


def permute_labels(ds, seed: int, last_ts: int = SPLIT["val"][1]):
    """Copy of ds in which the labels of all labeled nodes with timestep <= last_ts are randomly permuted among
    themselves (the set of labeled nodes, the class counts, unknown nodes and every later label are unchanged)."""
    rng = np.random.default_rng(seed)
    lab = np.array(ds.labels, copy=True)
    i = np.where((ds.timesteps <= last_ts) & (lab != -1))[0]
    lab[i] = lab[rng.permutation(i)]
    out = types.SimpleNamespace(**{k: getattr(ds, k) for k in ("features", "timesteps", "edge_index", "num_nodes")})
    out.labels = lab
    if hasattr(ds, "node_ids"):
        out.node_ids = ds.node_ids
    return out


def tree_calib_probs(P: m6.Period, seed: int, tree: str = "hgb", tree_kw=None, predict=("val", "test")) -> Dict[str, np.ndarray]:
    """Cross-fitted tree score (identical to the T2G input) + logistic calibration fitted on the training nodes'
    out-of-fold scores. No GNN, no graph."""
    from sklearn.linear_model import LogisticRegression
    Q = m6.with_tree_scores(P, seed, tree, tree_kw)
    z = Q.offset.numpy().astype(np.float64)[:, None]
    tr = P.train_idx.numpy()
    lr = LogisticRegression(class_weight="balanced").fit(z[tr], P.y.numpy()[tr])
    return {k: lr.predict_proba(z[P.eval_sets[k].numpy()])[:, 1].astype(np.float64) for k in predict}


def build_period(ds, L: Dict[str, Any], seed: int, split: Optional[Dict[str, Any]] = None) -> m6.Period:
    """The Period one evaluation seed of configuration L is trained on (edge/label variants are seeded)."""
    s = split or SPLIT
    d = ds
    if L.get("edges", "real") == "shuffled":
        d = shuffle_edges(d, seed)
    if L.get("labels", "real") == "permuted":
        d = permute_labels(d, seed, s["val"][1])
    return m6.make_period(d, s["train_max"], [("val", *s["val"]), ("test", *s["test"])], L.get("transform", "standard"))


def run_one(L: Dict[str, Any], P: m6.Period, seed: int, device: str = "cpu") -> Dict[str, Any]:
    """Validation and test probabilities of configuration L for one evaluation seed (P from build_period)."""
    kind = L.get("kind", "gnn")
    names = ("val", "test")
    if kind == "rf":
        return {"probs": {n: m6.rf_probs(P, seed, n, **L.get("rf", {})) for n in names}, "n_params": 0}
    if kind == "tree":
        return {"probs": {n: m6.tree_probs(P, seed, L.get("tree", "hgb"), n, L.get("tree_kw")) for n in names}, "n_params": 0}
    if kind == "treecalib":
        return {"probs": tree_calib_probs(P, seed, L.get("tree", "hgb"), L.get("tree_kw"), names), "n_params": 2}
    if kind == "tree2gnn":
        scores = L.get("scores", "crossfit")
        if scores == "crossfit":
            Q = m6.with_tree_scores(P, seed, L.get("tree", "hgb"), L.get("tree_kw"))
        elif scores == "naive":
            Q = naive_tree_scores(P, seed, L.get("tree", "hgb"), L.get("tree_kw"))
        else:
            raise ValueError(scores)
        res = m6.train_model(Q, L["flags"], L["hp"], L.get("recipe", {}), seed, predict=names, device=device)
        return {"probs": res["probs"], "n_params": res["n_params"], "best_epoch": res["best_epoch"]}
    raise ValueError(kind)
