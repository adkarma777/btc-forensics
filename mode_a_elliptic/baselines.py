"""
src/baselines.py
----------------
Comparative Baselines Runner for Bitcoin Transaction Forensics:
  1. Logistic Regression
  2. Random Forest
  3. Tabular MLP (with LayerNorm)
  4. Pure GCN (93 local features + graph message passing)
  5. Proposed Hybrid GCN (Dual-Encoder: 93 local + 72 aggregated + fusion + residual GCN)
  6. Directed Hybrid GCN (Dual-Encoder: 93 local + 72 aggregated + fusion + directed GCN)

All evaluations adhere strictly to the zero-lookahead chronological evaluation protocol:
  - Training on past history (Timesteps 1-30).
  - Validation for threshold & model checkpointing (Timesteps 31-34).
  - Testing on unseen future intervals (Timesteps 35-49).
"""

from __future__ import annotations

import copy
import json
import logging
import os
import random
import sys
from typing import Any, Dict, List, Optional, Tuple

# Ensure project root is in sys.path
root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from mode_a_elliptic.config import AppConfig
from mode_a_elliptic.data_loader import EllipticDataset, load_elliptic_dataset
from shared.evaluate import calculate_forensic_metrics, find_optimal_threshold
from shared.seeding import set_seed
from mode_a_elliptic.graph_builder import filter_temporal_edges
from shared.graph_builder import build_directed_sparse_laplacians, build_sparse_normalized_laplacian
from mode_a_elliptic.models import (
    DirectedHybridGCN,
    HybridGCN,
)
from shared.models import (
    DirectedSparseGCN,
    FocalLoss,
    SparseGCN,
    TabularMLP,
    create_loss_function,
)
from mode_a_elliptic.temporal_split import TemporalSplits, create_temporal_splits

logger = logging.getLogger(__name__)


# NOTE (migration Phase 2): set_seed moved verbatim to shared/seeding.py (imported above).


# ── Baseline 1: Logistic Regression ──────────────────────────────────────────

def train_eval_logistic_regression(
    splits: TemporalSplits,
    labels: np.ndarray,
    seed: int = 42,
) -> Dict[str, Any]:
    """Evaluates Logistic Regression baseline."""
    set_seed(seed)
    x_train = splits.x_scaled[splits.train_mask]
    y_train = labels[splits.train_mask]

    x_val = splits.x_scaled[splits.val_mask]
    y_val = labels[splits.val_mask]

    x_test = splits.x_scaled[splits.test_mask]
    y_test = labels[splits.test_mask]

    clf = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=seed)
    clf.fit(x_train, y_train)

    val_probs = clf.predict_proba(x_val)[:, 1]
    best_thresh, _ = find_optimal_threshold(y_val, val_probs)

    test_probs = clf.predict_proba(x_test)[:, 1]
    metrics = calculate_forensic_metrics(y_test, test_probs, threshold=best_thresh)
    metrics["model"] = "Logistic Regression"
    metrics["seed"] = seed
    return metrics


# ── Baseline 2: Random Forest ────────────────────────────────────────────────

def train_eval_random_forest(
    splits: TemporalSplits,
    labels: np.ndarray,
    seed: int = 42,
    n_estimators: int = 150,
) -> Dict[str, Any]:
    """Evaluates Random Forest baseline with balanced class weights."""
    set_seed(seed)
    x_train = splits.x_scaled[splits.train_mask]
    y_train = labels[splits.train_mask]

    x_val = splits.x_scaled[splits.val_mask]
    y_val = labels[splits.val_mask]

    x_test = splits.x_scaled[splits.test_mask]
    y_test = labels[splits.test_mask]

    rf = RandomForestClassifier(
        n_estimators=n_estimators,
        class_weight="balanced",
        max_depth=15,
        n_jobs=-1,
        random_state=seed,
    )
    rf.fit(x_train, y_train)

    val_probs = rf.predict_proba(x_val)[:, 1]
    best_thresh, _ = find_optimal_threshold(y_val, val_probs)

    test_probs = rf.predict_proba(x_test)[:, 1]
    metrics = calculate_forensic_metrics(y_test, test_probs, threshold=best_thresh)
    metrics["model"] = "Random Forest"
    metrics["seed"] = seed
    return metrics


# ── Baseline 3: Tabular MLP ──────────────────────────────────────────────────

def train_eval_tabular_mlp(
    splits: TemporalSplits,
    labels: np.ndarray,
    seed: int = 42,
    epochs: int = 100,
    lr: float = 0.005,
    patience: int = 15,
) -> Dict[str, Any]:
    """Evaluates Tabular MLP without graph propagation (LayerNorm anti-leakage)."""
    set_seed(seed)
    x_tensor = torch.tensor(splits.x_scaled, dtype=torch.float32)
    y_tensor = torch.tensor(labels, dtype=torch.long)

    train_idx = torch.tensor(np.where(splits.train_mask)[0], dtype=torch.long)
    val_idx = torch.tensor(np.where(splits.val_mask)[0], dtype=torch.long)
    test_idx = torch.tensor(np.where(splits.test_mask)[0], dtype=torch.long)

    model = TabularMLP(in_dim=x_tensor.shape[1], hidden_dim=64, out_dim=2, dropout=0.2)
    criterion = FocalLoss(alpha=0.75, gamma=2.0)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    best_val_f1 = -1.0
    best_weights = None
    patience_counter = 0

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        logits = model(x_tensor)
        loss = criterion(logits[train_idx], y_tensor[train_idx])
        loss.backward()
        optimizer.step()

        # Validation
        model.eval()
        with torch.no_grad():
            val_logits = model(x_tensor)[val_idx]
            val_probs = F.softmax(val_logits, dim=-1)[:, 1].numpy()
            y_val_np = labels[splits.val_mask]
            thresh, val_f1 = find_optimal_threshold(y_val_np, val_probs)

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_weights = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break

    if best_weights is not None:
        model.load_state_dict(best_weights)

    model.eval()
    with torch.no_grad():
        all_logits = model(x_tensor)
        val_probs = F.softmax(all_logits[val_idx], dim=-1)[:, 1].numpy()
        opt_thresh, _ = find_optimal_threshold(labels[splits.val_mask], val_probs)
        test_probs = F.softmax(all_logits[test_idx], dim=-1)[:, 1].numpy()

    metrics = calculate_forensic_metrics(labels[splits.test_mask], test_probs, threshold=opt_thresh)
    metrics["model"] = "Tabular MLP"
    metrics["seed"] = seed
    return metrics


# ── Baseline 4: Pure GCN (Local Features Alone) ──────────────────────────────

def train_eval_sparse_gcn(
    dataset: EllipticDataset,
    splits: TemporalSplits,
    features_to_use: Optional[np.ndarray] = None,
    evaluation_mode: str = "temporal",
    model_name: str = "Pure GCN",
    seed: int = 42,
    epochs: int = 100,
    lr: float = 0.005,
    hidden_dim: int = 64,
    patience: int = 15,
) -> Dict[str, Any]:
    """
    Trains and evaluates Sparse GCN.
    Under 'temporal' mode, train graph Laplacian excludes future edges to prevent leakage.
    """
    set_seed(seed)

    feats = features_to_use if features_to_use is not None else splits.x_scaled
    x_tensor = torch.tensor(feats, dtype=torch.float32)
    y_tensor = torch.tensor(dataset.labels, dtype=torch.long)

    train_idx = torch.tensor(np.where(splits.train_mask)[0], dtype=torch.long)
    val_idx = torch.tensor(np.where(splits.val_mask)[0], dtype=torch.long)
    test_idx = torch.tensor(np.where(splits.test_mask)[0], dtype=torch.long)

    # Build sparse Laplacians
    if evaluation_mode == "temporal":
        train_edges = filter_temporal_edges(dataset.edge_index, dataset.timesteps, max_timestep=30)
        train_adj = build_sparse_normalized_laplacian(train_edges, dataset.num_nodes)

        val_edges = filter_temporal_edges(dataset.edge_index, dataset.timesteps, max_timestep=34)
        val_adj = build_sparse_normalized_laplacian(val_edges, dataset.num_nodes)

        test_edges = filter_temporal_edges(dataset.edge_index, dataset.timesteps, max_timestep=49)
        test_adj = build_sparse_normalized_laplacian(test_edges, dataset.num_nodes)
    else:
        full_adj = build_sparse_normalized_laplacian(dataset.edge_index, dataset.num_nodes)
        train_adj = val_adj = test_adj = full_adj

    model = SparseGCN(in_dim=x_tensor.shape[1], hidden_dim=hidden_dim, out_dim=2, dropout=0.2)
    criterion = FocalLoss(alpha=0.75, gamma=2.0)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    best_val_f1 = -1.0
    best_weights = None
    patience_counter = 0

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        logits = model(x_tensor, train_adj)
        loss = criterion(logits[train_idx], y_tensor[train_idx])
        loss.backward()
        optimizer.step()

        # Validation
        model.eval()
        with torch.no_grad():
            val_logits = model(x_tensor, val_adj)[val_idx]
            val_probs = F.softmax(val_logits, dim=-1)[:, 1].numpy()
            y_val_np = dataset.labels[splits.val_mask]
            thresh, val_f1 = find_optimal_threshold(y_val_np, val_probs)

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_weights = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break

    if best_weights is not None:
        model.load_state_dict(best_weights)

    model.eval()
    with torch.no_grad():
        val_logits = model(x_tensor, val_adj)[val_idx]
        val_probs = F.softmax(val_logits, dim=-1)[:, 1].numpy()
        opt_thresh, _ = find_optimal_threshold(dataset.labels[splits.val_mask], val_probs)

        test_logits = model(x_tensor, test_adj)[test_idx]
        test_probs = F.softmax(test_logits, dim=-1)[:, 1].numpy()

    metrics = calculate_forensic_metrics(dataset.labels[splits.test_mask], test_probs, threshold=opt_thresh)
    metrics["model"] = model_name
    metrics["seed"] = seed
    metrics["evaluation_mode"] = evaluation_mode
    return metrics


# ── Baseline 5: Proposed Hybrid GCN (Dual-Encoder Fusion + GCN) ──────────────

def train_eval_hybrid_gcn(
    dataset: EllipticDataset,
    splits: TemporalSplits,
    local_dim: int = 93,
    evaluation_mode: str = "temporal",
    model_name: str = "Proposed Hybrid GCN",
    seed: int = 42,
    epochs: int = 100,
    lr: float = 0.005,
    hidden_dim: int = 64,
    patience: int = 15,
) -> Tuple[Dict[str, Any], Optional[np.ndarray], float]:
    """
    Trains and evaluates the Proposed Dual-Encoder Hybrid GCN.
    Returns (metrics, all_probs, opt_threshold).
    """
    set_seed(seed)

    x_tensor = torch.tensor(splits.x_scaled, dtype=torch.float32)
    y_tensor = torch.tensor(dataset.labels, dtype=torch.long)

    train_idx = torch.tensor(np.where(splits.train_mask)[0], dtype=torch.long)
    val_idx = torch.tensor(np.where(splits.val_mask)[0], dtype=torch.long)
    test_idx = torch.tensor(np.where(splits.test_mask)[0], dtype=torch.long)

    if evaluation_mode == "temporal":
        train_edges = filter_temporal_edges(dataset.edge_index, dataset.timesteps, max_timestep=30)
        train_adj = build_sparse_normalized_laplacian(train_edges, dataset.num_nodes)

        val_edges = filter_temporal_edges(dataset.edge_index, dataset.timesteps, max_timestep=34)
        val_adj = build_sparse_normalized_laplacian(val_edges, dataset.num_nodes)

        test_edges = filter_temporal_edges(dataset.edge_index, dataset.timesteps, max_timestep=49)
        test_adj = build_sparse_normalized_laplacian(test_edges, dataset.num_nodes)
    else:
        full_adj = build_sparse_normalized_laplacian(dataset.edge_index, dataset.num_nodes)
        train_adj = val_adj = test_adj = full_adj

    model = HybridGCN(
        in_dim=x_tensor.shape[1],
        local_dim=local_dim,
        hidden_dim=hidden_dim,
        out_dim=2,
        dropout=0.2,
    )
    criterion = FocalLoss(alpha=0.75, gamma=2.0)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    best_val_f1 = -1.0
    best_weights = None
    patience_counter = 0

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        logits = model(x_tensor, train_adj)
        loss = criterion(logits[train_idx], y_tensor[train_idx])
        loss.backward()
        optimizer.step()

        # Validation
        model.eval()
        with torch.no_grad():
            val_logits = model(x_tensor, val_adj)[val_idx]
            val_probs = F.softmax(val_logits, dim=-1)[:, 1].numpy()
            y_val_np = dataset.labels[splits.val_mask]
            thresh, val_f1 = find_optimal_threshold(y_val_np, val_probs)

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_weights = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break

    if best_weights is not None:
        model.load_state_dict(best_weights)

    model.eval()
    with torch.no_grad():
        # RB-18 fix (Milestone M1): causal inference. The threshold is calibrated on validation
        # predictions computed with the graph available up to the end of validation (val_adj),
        # as train_eval_sparse_gcn already does. Each exported probability uses the graph of its
        # node's own period. (Previously everything used test_adj, so train/val predictions and the
        # threshold could see test-period neighbours. On Elliptic, whose edges are all intra-timestep,
        # this is numerically identical; it mattered only for graphs with cross-period edges.)
        train_probs_all = F.softmax(model(x_tensor, train_adj), dim=-1)[:, 1].numpy()
        val_probs_all = F.softmax(model(x_tensor, val_adj), dim=-1)[:, 1].numpy()
        test_probs_all = F.softmax(model(x_tensor, test_adj), dim=-1)[:, 1].numpy()

        val_probs = val_probs_all[val_idx.numpy()]
        opt_thresh, _ = find_optimal_threshold(dataset.labels[splits.val_mask], val_probs)

        test_probs = test_probs_all[test_idx.numpy()]
        all_probs = np.where(splits.train_node_mask, train_probs_all,
                             np.where(splits.val_node_mask, val_probs_all, test_probs_all))

    metrics = calculate_forensic_metrics(dataset.labels[splits.test_mask], test_probs, threshold=opt_thresh)
    metrics["model"] = model_name
    metrics["seed"] = seed
    metrics["evaluation_mode"] = evaluation_mode
    return metrics, all_probs, opt_thresh


# ── Baseline 6: Directed Hybrid GCN ──────────────────────────────────────────

def train_eval_directed_hybrid_gcn(
    dataset: EllipticDataset,
    splits: TemporalSplits,
    local_dim: int = 93,
    evaluation_mode: str = "temporal",
    model_name: str = "Directed Hybrid GCN",
    seed: int = 42,
    epochs: int = 100,
    lr: float = 0.005,
    hidden_dim: int = 64,
    patience: int = 15,
) -> Tuple[Dict[str, Any], Optional[np.ndarray], float]:
    """
    Trains and evaluates Directed Hybrid GCN with dual-encoder fusion and asymmetric message passing.
    Returns (metrics, all_probs, opt_threshold).
    """
    set_seed(seed)

    x_tensor = torch.tensor(splits.x_scaled, dtype=torch.float32)
    y_tensor = torch.tensor(dataset.labels, dtype=torch.long)

    train_idx = torch.tensor(np.where(splits.train_mask)[0], dtype=torch.long)
    val_idx = torch.tensor(np.where(splits.val_mask)[0], dtype=torch.long)
    test_idx = torch.tensor(np.where(splits.test_mask)[0], dtype=torch.long)

    # Build directed Laplacians
    if evaluation_mode == "temporal":
        train_edges = filter_temporal_edges(dataset.edge_index, dataset.timesteps, max_timestep=30)
        train_in, train_out = build_directed_sparse_laplacians(train_edges, dataset.num_nodes)

        val_edges = filter_temporal_edges(dataset.edge_index, dataset.timesteps, max_timestep=34)
        val_in, val_out = build_directed_sparse_laplacians(val_edges, dataset.num_nodes)

        test_edges = filter_temporal_edges(dataset.edge_index, dataset.timesteps, max_timestep=49)
        test_in, test_out = build_directed_sparse_laplacians(test_edges, dataset.num_nodes)
    else:
        full_in, full_out = build_directed_sparse_laplacians(dataset.edge_index, dataset.num_nodes)
        train_in = val_in = test_in = full_in
        train_out = val_out = test_out = full_out

    model = DirectedHybridGCN(
        in_dim=x_tensor.shape[1],
        local_dim=local_dim,
        hidden_dim=hidden_dim,
        out_dim=2,
        dropout=0.2,
    )
    criterion = FocalLoss(alpha=0.75, gamma=2.0)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    best_val_f1 = -1.0
    best_weights = None
    patience_counter = 0

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        logits = model(x_tensor, train_in, train_out)
        loss = criterion(logits[train_idx], y_tensor[train_idx])
        loss.backward()
        optimizer.step()

        # Validation
        model.eval()
        with torch.no_grad():
            val_logits = model(x_tensor, val_in, val_out)[val_idx]
            val_probs = F.softmax(val_logits, dim=-1)[:, 1].numpy()
            y_val_np = dataset.labels[splits.val_mask]
            thresh, val_f1 = find_optimal_threshold(y_val_np, val_probs)

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_weights = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break

    if best_weights is not None:
        model.load_state_dict(best_weights)

    model.eval()
    with torch.no_grad():
        # RB-18 fix (Milestone M1): causal inference, as in train_eval_hybrid_gcn above.
        train_probs_all = F.softmax(model(x_tensor, train_in, train_out), dim=-1)[:, 1].numpy()
        val_probs_all = F.softmax(model(x_tensor, val_in, val_out), dim=-1)[:, 1].numpy()
        test_probs_all = F.softmax(model(x_tensor, test_in, test_out), dim=-1)[:, 1].numpy()

        val_probs = val_probs_all[val_idx.numpy()]
        opt_thresh, _ = find_optimal_threshold(dataset.labels[splits.val_mask], val_probs)

        test_probs = test_probs_all[test_idx.numpy()]
        all_probs = np.where(splits.train_node_mask, train_probs_all,
                             np.where(splits.val_node_mask, val_probs_all, test_probs_all))

    metrics = calculate_forensic_metrics(dataset.labels[splits.test_mask], test_probs, threshold=opt_thresh)
    metrics["model"] = model_name
    metrics["seed"] = seed
    metrics["evaluation_mode"] = evaluation_mode
    return metrics, all_probs, opt_thresh


# ── Master Baseline Runner ───────────────────────────────────────────────────

def run_all_baselines(
    config: Optional[AppConfig] = None,
    seeds: Optional[List[int]] = None,
    epochs: Optional[int] = None,
    lr: Optional[float] = None,
    out_preds: Optional[str] = "outputs/mode_a/elliptic_gnn_predictions.json",
) -> Dict[str, Dict[str, Any]]:
    """
    Executes all comparative baselines across multiple random seeds,
    aggregates mean and standard deviation, and exports transaction predictions.
    """
    if config is None:
        config = AppConfig()

    effective_epochs = epochs if epochs is not None else config.model.epochs
    effective_lr = lr if lr is not None else config.model.learning_rate

    dataset = load_elliptic_dataset(
        features_path=config.dataset.features_csv,
        classes_path=config.dataset.classes_csv,
        edgelist_path=config.dataset.edgelist_csv,
    )

    splits = create_temporal_splits(
        timesteps=dataset.timesteps,
        labels=dataset.labels,
        features=dataset.features,
        train_range=(config.temporal_split.train_min_ts, config.temporal_split.train_max_ts),
        val_range=(config.temporal_split.val_min_ts, config.temporal_split.val_max_ts),
        test_range=(config.temporal_split.test_min_ts, config.temporal_split.test_max_ts),
    )

    eval_seeds = seeds if seeds is not None else config.evaluation.seeds
    models_to_run = [
        "1. Logistic Regression",
        "2. Random Forest",
        "3. Tabular MLP",
        "4. Pure GCN",
        "5. Proposed Hybrid GCN",
        "6. Directed Hybrid GCN",
    ]

    all_results: Dict[str, List[Dict[str, Any]]] = {m: [] for m in models_to_run}
    latest_dir_probs: Optional[np.ndarray] = None
    latest_opt_thresh: float = 0.5

    logger.info(f"Starting Multi-Seed Benchmark Evaluation across seeds: {eval_seeds} (epochs={effective_epochs}, lr={effective_lr})...")

    for seed in eval_seeds:
        logger.info(f"--- Running Seed: {seed} ---")
        # 1. LR
        lr_res = train_eval_logistic_regression(splits, dataset.labels, seed=seed)
        all_results["1. Logistic Regression"].append(lr_res)

        # 2. RF
        rf_res = train_eval_random_forest(splits, dataset.labels, seed=seed)
        all_results["2. Random Forest"].append(rf_res)

        # 3. Tabular MLP
        mlp_res = train_eval_tabular_mlp(splits, dataset.labels, seed=seed, epochs=effective_epochs, lr=effective_lr)
        all_results["3. Tabular MLP"].append(mlp_res)

        # 4. Pure GCN (93 local features only)
        pure_feats = splits.x_scaled[:, :93] if splits.x_scaled.shape[1] >= 93 else splits.x_scaled
        gcn_res = train_eval_sparse_gcn(
            dataset, splits, features_to_use=pure_feats,
            model_name="Pure GCN", seed=seed,
            epochs=effective_epochs, lr=effective_lr,
            evaluation_mode=config.temporal_split.evaluation_mode
        )
        all_results["4. Pure GCN"].append(gcn_res)

        # 5. Proposed Hybrid GCN (Dual-Encoder Fusion + Residual GCN)
        hybrid_res, hyb_probs, hyb_thresh = train_eval_hybrid_gcn(
            dataset, splits, local_dim=93,
            model_name="Proposed Hybrid GCN", seed=seed,
            epochs=effective_epochs, lr=effective_lr,
            evaluation_mode=config.temporal_split.evaluation_mode
        )
        all_results["5. Proposed Hybrid GCN"].append(hybrid_res)

        # 6. Directed Hybrid GCN (Dual-Encoder Fusion + Directed Dual Operators)
        dir_res, dir_probs, dir_thresh = train_eval_directed_hybrid_gcn(
            dataset, splits, local_dim=93,
            model_name="Directed Hybrid GCN", seed=seed,
            epochs=effective_epochs, lr=effective_lr,
            evaluation_mode=config.temporal_split.evaluation_mode
        )
        all_results["6. Directed Hybrid GCN"].append(dir_res)
        latest_dir_probs = dir_probs
        latest_opt_thresh = dir_thresh

    # Aggregate metrics
    summary: Dict[str, Dict[str, Any]] = {}
    for model_name, runs in all_results.items():
        f1_vals = [r["f1"] for r in runs]
        macro_f1_vals = [r.get("macro_f1", r["f1"]) for r in runs]
        prec_vals = [r["precision"] for r in runs]
        rec_vals = [r["recall"] for r in runs]
        roc_vals = [r["roc_auc"] for r in runs]
        pr_vals = [r["pr_auc"] for r in runs]

        summary[model_name] = {
            "f1_mean": float(np.mean(f1_vals)),
            "f1_std": float(np.std(f1_vals)),
            "macro_f1_mean": float(np.mean(macro_f1_vals)),
            "macro_f1_std": float(np.std(macro_f1_vals)),
            "precision_mean": float(np.mean(prec_vals)),
            "precision_std": float(np.std(prec_vals)),
            "recall_mean": float(np.mean(rec_vals)),
            "recall_std": float(np.std(rec_vals)),
            "roc_auc_mean": float(np.mean(roc_vals)),
            "roc_auc_std": float(np.std(roc_vals)),
            "pr_auc_mean": float(np.mean(pr_vals)),
            "pr_auc_std": float(np.std(pr_vals)),
            "runs": runs,
        }

    # Save metrics JSON
    os.makedirs(config.paths.metrics_dir, exist_ok=True)
    metrics_path = os.path.join(config.paths.metrics_dir, "comparative_baselines.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    logger.info(f"Saved comparative baseline metrics to: {metrics_path}")

    # Export Mode A transaction-level predictions if probabilities are available
    if latest_dir_probs is not None and out_preds:
        os.makedirs(os.path.dirname(out_preds) or ".", exist_ok=True)
        preds_list = []
        for idx in range(dataset.num_nodes):
            tx_id = int(dataset.node_ids[idx])
            ts = int(dataset.timesteps[idx])
            raw_label = int(dataset.labels[idx])
            prob = float(latest_dir_probs[idx])
            pred_cls = 1 if prob >= latest_opt_thresh else 0

            if splits.train_node_mask[idx]:
                split_name = "train"
            elif splits.val_node_mask[idx]:
                split_name = "val"
            else:
                split_name = "test"

            preds_list.append({
                "txId": tx_id,
                "node_idx": idx,
                "timestep": ts,
                "split": split_name,
                "ground_truth": "illicit" if raw_label == 1 else ("licit" if raw_label == 0 else "unknown"),
                "predicted_class": "illicit" if pred_cls == 1 else "licit",
                "illicit_probability": round(prob, 4),
                "decision_threshold": round(latest_opt_thresh, 4),
                "model_name": "Directed Hybrid GCN",
                "seed": eval_seeds[-1],
                "evaluation_protocol": "strict_temporal_zero_lookahead",
            })

        with open(out_preds, "w", encoding="utf-8") as f:
            json.dump(preds_list, f, indent=2)
        logger.info(f"Exported {len(preds_list):,} transaction-level predictions to: {out_preds}")

        # Also write to output/gnn_predictions.json to keep standard artifacts in sync
        alt_preds = "outputs/mode_a/gnn_predictions.json"
        if out_preds != alt_preds:
            os.makedirs(os.path.dirname(alt_preds), exist_ok=True)  # Phase 3: may differ from out_preds dir
            with open(alt_preds, "w", encoding="utf-8") as f:
                json.dump(preds_list, f, indent=2)

    return summary
