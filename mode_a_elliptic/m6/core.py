r"""
mode_a_elliptic/m6/core.py
--------------------------
Milestone M6 core: data, rolling-origin folds, leakage-safe input transforms and the HybridGCN
training loop with the M6 recipe options.

Why rolling-origin folds: M5 showed that selecting on the single 4-timestep validation window
(ts 31-34) overfits it (Spearman rho = -0.40 between validation and test rankings). M6 therefore
selects on four chronological folds inside ts 1-34, each "train on ts <= k, validate on the next
four timesteps" (16 validation timesteps in total). The test period (ts 35-49) is never part of a
fold, and during development its labels are not even in memory (mask_test_period_labels).

Leakage rules kept from M1-M5 (CLAUDE.md section 4):
  * every input transform is fitted on the nodes of the fold's training period only;
  * each period uses only edges among nodes up to that period;
  * LayerNorm only (the model is the unmodified M5 AdvancedHybridGCN);
  * unknown nodes (label -1) never enter the loss or a metric.
"""

from __future__ import annotations

import copy
import dataclasses
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.preprocessing import QuantileTransformer, StandardScaler

from mode_a_elliptic.data_loader import EllipticDataset, load_elliptic_dataset
from mode_a_elliptic.m2.common import mask_test_period_labels
from mode_a_elliptic.m2.stats import average_precision
from mode_a_elliptic.models_advanced import AdvancedHybridGCN, build_graph_bundle
from shared.evaluate import find_optimal_threshold
from shared.seeding import set_seed

DEFAULT_DATA_DIR = "data/elliptic_bitcoin_dataset"
TEST_RANGE = (35, 49)
# (last training timestep, last validation timestep); validation = the 4 timesteps after training
FOLDS: Tuple[Tuple[int, int], ...] = ((18, 22), (22, 26), (26, 30), (30, 34))
TRANSFORMS = ("standard", "quantile", "slog", "clip")


# ── Data ─────────────────────────────────────────────────────────────────────

def load(data_dir: Optional[str] = None, mask_test_labels: bool = True) -> EllipticDataset:
    d = data_dir or DEFAULT_DATA_DIR
    ds = load_elliptic_dataset(*(os.path.join(d, f"elliptic_txs_{k}.csv") for k in ("features", "classes", "edgelist")))
    if mask_test_labels:
        ds = mask_test_period_labels(ds, TEST_RANGE)
        assert bool(np.all(ds.labels[ds.timesteps >= TEST_RANGE[0]] == -1))
    return ds


def fit_transform(x: np.ndarray, fit_rows: np.ndarray, kind: str) -> np.ndarray:
    """Fit a per-feature transform on x[fit_rows] only, apply it to all rows."""
    if kind == "standard":
        t = StandardScaler().fit(x[fit_rows])
        return t.transform(x).astype(np.float32)
    if kind == "clip":
        t = StandardScaler().fit(x[fit_rows])
        return np.clip(t.transform(x), -5.0, 5.0).astype(np.float32)
    if kind == "slog":
        z = np.sign(x) * np.log1p(np.abs(x))
        t = StandardScaler().fit(z[fit_rows])
        return t.transform(z).astype(np.float32)
    if kind == "quantile":
        t = QuantileTransformer(n_quantiles=1000, output_distribution="normal", subsample=10**9, random_state=0)
        t.fit(x[fit_rows])
        return t.transform(x).astype(np.float32)
    raise ValueError(kind)


@dataclasses.dataclass
class Period:
    """One train/evaluate problem: nodes with timestep <= eval_max, re-indexed 0..n-1."""
    x: torch.Tensor
    y: torch.Tensor
    ts: np.ndarray
    train_idx: torch.Tensor
    eval_sets: Dict[str, torch.Tensor]          # name -> labeled node indices (e.g. "val", "test")
    graphs: Dict[str, Any]                      # "train" and each eval-set name -> GraphBundle
    und_pairs: np.ndarray                       # [2, U] undirected edges u < v (for DropEdge)
    train_max: int
    node_index: np.ndarray                      # original node indices of the subset
    offset: Optional[torch.Tensor] = None       # raw cross-fitted tree logit per node (Boost -> Convolve)


def make_period(ds: EllipticDataset, train_max: int, evals: Sequence[Tuple[str, int, int]], transform: str,
                train_min: int = 1) -> Period:
    """evals: (name, first_ts, last_ts). The transform is fitted on all nodes with ts <= train_max."""
    hi = max([train_max] + [e[2] for e in evals])
    keep = np.where(ds.timesteps <= hi)[0]
    remap = -np.ones(ds.num_nodes, dtype=np.int64)
    remap[keep] = np.arange(keep.size)
    ts = ds.timesteps[keep]
    lab = ds.labels[keep]
    x = fit_transform(ds.features[keep], ts <= train_max, transform)
    e = ds.edge_index
    ein = (remap[e[0]] >= 0) & (remap[e[1]] >= 0)
    e = np.vstack([remap[e[0][ein]], remap[e[1][ein]]])

    def graph(max_t: int):
        m = (ts[e[0]] <= max_t) & (ts[e[1]] <= max_t)
        return build_graph_bundle(e[:, m], keep.size)

    tr = np.where((ts >= train_min) & (ts <= train_max) & (lab != -1))[0]
    eval_sets, graphs = {}, {"train": graph(train_max)}
    for name, lo, up in evals:
        eval_sets[name] = torch.tensor(np.where((ts >= lo) & (ts <= up) & (lab != -1))[0], dtype=torch.long)
        graphs[name] = graph(up)
    s = e[:, e[0] != e[1]]
    und = np.unique(np.vstack([np.minimum(s[0], s[1]), np.maximum(s[0], s[1])]), axis=1)
    und = und[:, ts[und[0]] <= train_max]
    return Period(torch.tensor(x), torch.tensor(lab, dtype=torch.long), ts, torch.tensor(tr, dtype=torch.long),
                  eval_sets, graphs, und, train_max, keep)


def fold_periods(ds: EllipticDataset, transform: str, folds: Sequence[Tuple[int, int]] = FOLDS) -> List[Period]:
    return [make_period(ds, k, [("val", k + 1, v)], transform) for k, v in folds]


# ── Training ─────────────────────────────────────────────────────────────────

def _to(g, dev):
    if dev.type == "cpu":
        return g
    return dataclasses.replace(g, **{f.name: getattr(g, f.name).to(dev) for f in dataclasses.fields(g)
                                     if isinstance(getattr(g, f.name), torch.Tensor)})


RECIPE_DEFAULTS: Dict[str, Any] = {
    "max_epochs": 200, "optimizer": "adam", "schedule": "none", "ema": 0.0, "dropedge": 0.0,
    "feat_noise": 0.0, "recency": 0.0, "grad_clip": 0.0, "warmup": 0, "residual": False,
}


class OffsetModel(torch.nn.Module):
    """Residual Boost -> Convolve: logit_illicit = tree logit + GNN correction (class-0 logit unchanged)."""

    def __init__(self, inner: torch.nn.Module, offset: torch.Tensor):
        super().__init__()
        self.inner = inner
        self.head = inner.head
        self.register_buffer("offset", offset)

    def forward(self, x, g):
        out = self.inner(x, g)
        return out + torch.stack([torch.zeros_like(self.offset), self.offset], dim=1)


def _a_hat_from_pairs(und: torch.Tensor, n: int, gen: torch.Generator, p: float) -> torch.Tensor:
    """Symmetric GCN operator D^-1/2 (A+I) D^-1/2 after dropping each undirected edge with prob. p."""
    u = und
    if p > 0 and u.shape[1]:
        u = u[:, (torch.rand(u.shape[1], generator=gen) >= p).to(u.device)]
    loops = torch.arange(n, device=u.device)
    r = torch.cat([u[0], u[1], loops])
    c = torch.cat([u[1], u[0], loops])
    deg = torch.bincount(r, minlength=n).float()
    w = deg[r].rsqrt() * deg[c].rsqrt()
    return torch.sparse_coo_tensor(torch.stack([r, c]), w, (n, n)).coalesce()


def _loss(logits, y, alpha, gamma, w=None):
    ce = F.cross_entropy(logits, y, reduction="none")
    pt = torch.exp(-ce).clamp(1e-7, 1 - 1e-7)
    a = (y == 1).float() * (2.0 * alpha - 1.0) + (1.0 - alpha)
    l = a * (1 - pt) ** gamma * ce
    if w is not None:
        return (l * w).sum() / w.sum()
    return l.mean()


def train_model(P: Period, flags: Dict[str, Any], hp: Dict[str, Any], recipe: Dict[str, Any], seed: int,
                select_on: str = "val", predict: Sequence[str] = ("val",), device: str = "cpu",
                train_idx: Optional[torch.Tensor] = None) -> Dict[str, Any]:
    """Train one model; early-stop on average precision of eval set `select_on` (best weights restored).
    Returns probabilities for every eval set in `predict` (float64), plus training info."""
    r = dict(RECIPE_DEFAULTS, **(recipe or {}))
    set_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    dev = torch.device(device)
    x, y = P.x.to(dev), P.y.to(dev)
    graphs = {k: _to(g, dev) for k, g in P.graphs.items()}
    und = torch.tensor(P.und_pairs, dtype=torch.int64, device=dev)
    model = AdvancedHybridGCN(in_dim=int(x.shape[1]), local_dim=93, hidden_dim=int(hp["hidden_dim"]), out_dim=2,
                              dropout=float(hp["dropout"]), **flags).to(dev)
    if r["residual"]:
        assert P.offset is not None, "residual=True needs a Period from with_tree_scores"
        model = OffsetModel(model, P.offset.float()).to(dev)
    params = model.parameters()
    if r["optimizer"] == "adamw":
        opt = torch.optim.AdamW(params, lr=float(hp["lr"]), weight_decay=float(hp["weight_decay"]))
    else:
        opt = torch.optim.Adam(params, lr=float(hp["lr"]), weight_decay=float(hp["weight_decay"]))
    E = int(r["max_epochs"])
    sched = None
    if r["schedule"] == "cosine":
        warm = int(r["warmup"])
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda e: (e + 1) / warm if e < warm else 0.5 * (1 + np.cos(np.pi * (e - warm) / max(1, E - warm))))
    ema = None
    if r["ema"] > 0:
        ema = copy.deepcopy(model)
        for p_ in ema.parameters():
            p_.requires_grad_(False)
    tr = (P.train_idx if train_idx is None else train_idx).to(dev)
    ytr = y[tr]
    w = None
    if r["recency"] > 0:   # weight of a training node grows with its timestep: exp(recency * (t - train_max) / train_max)
        t = torch.tensor(P.ts[tr.cpu().numpy()], dtype=torch.float32)
        w = torch.exp(float(r["recency"]) * (t - P.train_max) / P.train_max).to(dev)
    g_tr = graphs["train"]
    sel_idx = P.eval_sets[select_on].to(dev)
    y_sel = P.y[P.eval_sets[select_on]].numpy()
    g_sel = graphs[select_on]
    use_dropedge = r["dropedge"] > 0 and flags.get("propagation", "gcn") == "gcn"
    best, best_state, best_epoch, wait, epochs_run = -1.0, None, 0, 0, 0
    patience = int(hp["patience"])
    for epoch in range(E):
        epochs_run = epoch + 1
        model.train()
        opt.zero_grad()
        g = _a_hat_from_pairs(und, x.shape[0], gen, float(r["dropedge"])) if use_dropedge else g_tr
        xin = x + float(r["feat_noise"]) * torch.randn(x.shape, generator=gen).to(dev) if r["feat_noise"] > 0 else x
        out = model(xin, g)
        loss = _loss(out[tr], ytr, float(hp["focal_alpha"]), float(hp["focal_gamma"]), w)
        loss.backward()
        if r["grad_clip"] > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(r["grad_clip"]))
        opt.step()
        if sched is not None:
            sched.step()
        if ema is not None:
            d = float(r["ema"])
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(d).add_(pm.detach(), alpha=1 - d)
                for be, bm in zip(ema.buffers(), model.buffers()):
                    be.copy_(bm)
        ev = ema if ema is not None else model
        ev.eval()
        with torch.no_grad():
            vp = F.softmax(ev(x, g_sel)[sel_idx], dim=-1)[:, 1].cpu().numpy()
        ap = average_precision(y_sel, vp)
        if ap > best:
            best, best_state, best_epoch, wait = ap, copy.deepcopy(ev.state_dict()), epoch + 1, 0
        else:
            wait += 1
            if wait >= patience:
                break
    final = ema if ema is not None else model
    final.load_state_dict(best_state)
    final.eval()
    probs = {}
    with torch.no_grad():
        for name in predict:
            idx = P.eval_sets[name].to(dev)
            probs[name] = F.softmax(final(x, graphs[name]), dim=-1)[idx, 1].cpu().numpy().astype(np.float64)
    return {"probs": probs, "best_epoch": best_epoch, "epochs_run": epochs_run, "model": final.cpu(),
            "n_params": int(sum(p.numel() for p in final.parameters())), "best_select_ap": float(best)}


def score(y: np.ndarray, p: np.ndarray) -> Dict[str, float]:
    thr, f1 = find_optimal_threshold(y, p)
    return {"ap": float(average_precision(y, p)), "f1_oracle": float(f1), "thr": float(thr)}


def rf_probs(P: Period, seed: int, eval_name: str = "val", **kw) -> np.ndarray:
    """RF-165 with the M2-locked hyperparameters (reference model under the same folds)."""
    from sklearn.ensemble import RandomForestClassifier
    hp = dict(n_estimators=300, max_depth=30, max_features="sqrt", min_samples_leaf=1)
    hp.update(kw)
    rf = RandomForestClassifier(class_weight="balanced", n_jobs=-1, random_state=seed, **hp)
    tr = P.train_idx.numpy()
    rf.fit(P.x.numpy()[tr], P.y.numpy()[tr])
    rf.set_params(n_jobs=1)
    return rf.predict_proba(P.x.numpy()[P.eval_sets[eval_name].numpy()])[:, 1].astype(np.float64)


# ── Cross-fitted HybridGCN -> tree stack ("HybridGCN-Stack") ──────────────────

def embed(model, x: torch.Tensor, g) -> np.ndarray:
    """[head input (h*) || P(illicit)] for every node, under graph g (model on CPU, eval mode)."""
    cap = {}
    h = model.head.register_forward_hook(lambda m, i, o: cap.__setitem__("h", i[0].detach()))
    try:
        model.eval()
        with torch.no_grad():
            p = F.softmax(model(x, g), dim=-1)[:, 1:2]
    finally:
        h.remove()
    return torch.cat([cap["h"], p], dim=1).numpy().astype(np.float32)


def stack_probs(P: Period, flags: Dict[str, Any], hp: Dict[str, Any], recipe: Dict[str, Any], seed: int,
                predict: Sequence[str] = ("val",), select_on: str = "val", tree: str = "rf",
                device: str = "cpu", tree_kw: Optional[Dict[str, Any]] = None) -> Dict[str, np.ndarray]:
    """Cross-fitting: GNN_A is trained on the labeled nodes of the odd training timesteps, GNN_B on the even
    ones. Training nodes get the embedding of the GNN that did NOT see their timestep (all Elliptic edges are
    intra-timestep, so no label of that timestep reaches it through the graph either); evaluation nodes get
    the mean of both. A tree model is then fitted on [165 features || embedding || GNN probability] of the
    training nodes only. Unknown nodes are never in a loss."""
    tr = P.train_idx.numpy()
    odd = P.ts[tr] % 2 == 1
    parts = [tr[odd], tr[~odd]]
    xs = P.x
    feats_tr = np.zeros((tr.size, 0), dtype=np.float32)
    ev_feats: Dict[str, List[np.ndarray]] = {k: [] for k in predict}
    oof = None
    for j, part in enumerate(parts):
        res = train_model(P, flags, hp, recipe, seed + 7919 * j, select_on=select_on, predict=(), device=device,
                          train_idx=torch.tensor(part, dtype=torch.long))
        m = res["model"]
        e_tr = embed(m, xs, P.graphs["train"])
        if oof is None:
            oof = np.zeros((tr.size, e_tr.shape[1]), dtype=np.float32)
        other = parts[1 - j]
        pos = np.searchsorted(tr, other) if np.all(np.diff(tr) > 0) else np.array([np.where(tr == o)[0][0] for o in other])
        oof[pos] = e_tr[other]
        for k in predict:
            ev_feats[k].append(embed(m, xs, P.graphs[k])[P.eval_sets[k].numpy()])
    xnp = xs.numpy()
    Xtr = np.hstack([xnp[tr], oof])
    ytr = P.y.numpy()[tr]
    kw = dict(tree_kw or {})
    if tree == "rf":
        from sklearn.ensemble import RandomForestClassifier
        hp_rf = dict(n_estimators=300, max_depth=30, max_features="sqrt", min_samples_leaf=1)
        hp_rf.update(kw)
        clf = RandomForestClassifier(class_weight="balanced", n_jobs=-1, random_state=seed, **hp_rf)
    else:
        from sklearn.ensemble import HistGradientBoostingClassifier
        hp_gb = dict(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0)
        hp_gb.update(kw)
        clf = HistGradientBoostingClassifier(class_weight="balanced", random_state=seed, early_stopping=False, **hp_gb)
    clf.fit(Xtr, ytr)
    if hasattr(clf, "n_jobs"):
        clf.set_params(n_jobs=1)
    out = {}
    for k in predict:
        Xe = np.hstack([xnp[P.eval_sets[k].numpy()], np.mean(ev_feats[k], axis=0)])
        out[k] = clf.predict_proba(Xe)[:, 1].astype(np.float64)
    return out


def tree_probs(P: Period, seed: int, tree: str = "hgb", eval_name: str = "val", tree_kw=None) -> np.ndarray:
    """Tree model on the 165 features alone (reference for the stack)."""
    if tree == "rf":
        return rf_probs(P, seed, eval_name, **(tree_kw or {}))
    from sklearn.ensemble import HistGradientBoostingClassifier
    hp_gb = dict(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0)
    hp_gb.update(tree_kw or {})
    clf = HistGradientBoostingClassifier(class_weight="balanced", random_state=seed, early_stopping=False, **hp_gb)
    tr = P.train_idx.numpy()
    clf.fit(P.x.numpy()[tr], P.y.numpy()[tr])
    return clf.predict_proba(P.x.numpy()[P.eval_sets[eval_name].numpy()])[:, 1].astype(np.float64)


# ── Boost -> Convolve: cross-fitted tree scores as an extra HybridGCN input stream ──

def _fit_tree(tree: str, seed: int, X: np.ndarray, y: np.ndarray, tree_kw=None):
    kw = dict(tree_kw or {})
    if tree == "rf":
        from sklearn.ensemble import RandomForestClassifier
        hp = dict(n_estimators=300, max_depth=30, max_features="sqrt", min_samples_leaf=1)
        hp.update(kw)
        m = RandomForestClassifier(class_weight="balanced", n_jobs=-1, random_state=seed, **hp).fit(X, y)
        m.set_params(n_jobs=1)
        return m
    from sklearn.ensemble import HistGradientBoostingClassifier
    hp = dict(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0)
    hp.update(kw)
    return HistGradientBoostingClassifier(class_weight="balanced", random_state=seed, early_stopping=False, **hp).fit(X, y)


def with_tree_scores(P: Period, seed: int, tree: str = "hgb", tree_kw=None) -> Period:
    """Return a copy of P whose features carry one extra column: the logit of a cross-fitted tree score.
    Tree_odd is fitted on labeled training nodes of odd timesteps, tree_even on even ones. Every node of the
    training period gets the score of the tree that did not see its timestep; later nodes get the mean of
    both. All Elliptic edges are intra-timestep, so after GCN propagation a training node still never sees a
    score produced from its own timestep's labels. The column is standardised on training-period nodes."""
    x = P.x.numpy()
    y = P.y.numpy()
    tr = P.train_idx.numpy()
    odd_tr = P.ts[tr] % 2 == 1
    m_odd = _fit_tree(tree, seed, x[tr[odd_tr]], y[tr[odd_tr]], tree_kw)
    m_even = _fit_tree(tree, seed + 1, x[tr[~odd_tr]], y[tr[~odd_tr]], tree_kw)
    p_odd = m_odd.predict_proba(x)[:, 1]
    p_even = m_even.predict_proba(x)[:, 1]
    in_train = P.ts <= P.train_max
    odd_t = P.ts % 2 == 1
    s = np.where(in_train, np.where(odd_t, p_even, p_odd), 0.5 * (p_odd + p_even))
    z = np.log(np.clip(s, 1e-4, 1 - 1e-4) / (1 - np.clip(s, 1e-4, 1 - 1e-4)))
    mu, sd = z[in_train].mean(), z[in_train].std() + 1e-6
    col = ((z - mu) / sd).astype(np.float32)[:, None]
    return dataclasses.replace(P, x=torch.tensor(np.hstack([x, col])), offset=torch.tensor(z, dtype=torch.float32))
