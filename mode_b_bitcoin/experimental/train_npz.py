"""
mode_b_bitcoin/experimental/train_npz.py
----------------------------------------
EXPERIMENTAL. NOT VALIDATED. Mode B GNN training on the 29-D heuristic graph tensor.

Moved from train_hybrid_gnn.py (train_from_npz) in migration Phase 2.

What it measures (RB-05, fixed 2026-12-13): Mode B has NO ground-truth labels, so nothing here
measures illicit-activity detection. The target is the heuristic label `risk_score > 0.15`, and the
task is HEURISTIC IMITATION: can a SparseGCN reproduce that label from the 16 raw transaction
features (degrees, values, fees, DAG parents) and the graph?

Before the fix the inputs were all 29 columns, including `heuristic_risk_score` itself and the 12
flag/cluster columns it is computed from, so the label was a deterministic function of the input
(circular), and the result was labelled "Mode B Hybrid GCN" although the model is SparseGCN. Now
the 13 forensic columns are never inputs, the result and prediction fields are named for what they
are, and the split is documented: rows are split in file order, which is the only time proxy in
the Bitcoin CSV (the loader numbers rows in order); on a shuffled synthetic CSV it is a random split.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict

import numpy as np
import torch
import torch.nn.functional as F

from shared.evaluate import calculate_forensic_metrics, find_optimal_threshold
from shared.graph_builder import build_sparse_normalized_laplacian
from shared.models import FocalLoss, SparseGCN
from shared.reporting import generate_latex_table
from shared.seeding import set_seed

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

N_RAW = 16  # RAW_FEATURE_NAMES in mode_b_bitcoin/hybrid_feature_extractor.py
RESULT_KEY = "Mode B SparseGCN heuristic imitation (X_raw -> heuristic label)"


def train_from_npz(
    npz_path: str,
    epochs: int = 100,
    lr: float = 0.005,
    out_latex: str = "outputs/mode_b/mode_b_thesis_results_table.tex",
    out_json: str = "outputs/mode_b/mode_b_ablation_results.json",
    out_preds: str = "outputs/mode_b/mode_b_predictions.json",
) -> Dict[str, Any]:
    """Heuristic-imitation SparseGCN on a Mode B NPZ (inputs: the 16 raw columns only; target: the
    heuristic label risk_score > 0.15). Not a detection result (RB-05)."""
    if not os.path.exists(npz_path):
        raise FileNotFoundError(f"NPZ file not found: {npz_path}")

    logger.info(f"--- Running Mode B GNN Training on: {npz_path} ---")
    data = np.load(npz_path)
    x_hybrid = data["x_hybrid"].astype(np.float32)
    x_raw = data["x_raw"].astype(np.float32) if "x_raw" in data else x_hybrid[:, :N_RAW]
    x_forensic = data["x_forensic"].astype(np.float32) if "x_forensic" in data else x_hybrid[:, N_RAW:]
    edge_index = data["edge_index"].astype(np.int64)
    num_nodes = len(x_hybrid)
    if x_raw.shape[1] != N_RAW:
        raise ValueError(f"expected {N_RAW} raw columns, got {x_raw.shape[1]}")

    # Target: the heuristic label. Its source columns (the 13 forensic columns) are never inputs.
    risk_scores = data["risk_scores"] if "risk_scores" in data else x_forensic[:, -1]
    labels = (risk_scores > 0.15).astype(np.int64)
    x_input = x_raw

    set_seed(42)
    indices = np.arange(num_nodes)
    train_end = int(num_nodes * 0.70)
    val_end = int(num_nodes * 0.85)

    train_mask = np.zeros(num_nodes, dtype=bool)
    val_mask = np.zeros(num_nodes, dtype=bool)
    test_mask = np.zeros(num_nodes, dtype=bool)

    train_mask[:train_end] = True
    val_mask[train_end:val_end] = True
    test_mask[val_end:] = True

    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler().fit(x_input[train_mask])
    x_scaled = scaler.transform(x_input).astype(np.float32)

    norm_adj = build_sparse_normalized_laplacian(edge_index, num_nodes)
    x_tensor = torch.tensor(x_scaled, dtype=torch.float32)
    y_tensor = torch.tensor(labels, dtype=torch.long)

    model = SparseGCN(in_dim=x_scaled.shape[1], hidden_dim=32, out_dim=2, dropout=0.2)
    criterion = FocalLoss(alpha=0.75, gamma=2.0)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    train_idx = torch.tensor(np.where(train_mask)[0], dtype=torch.long)
    val_idx = torch.tensor(np.where(val_mask)[0], dtype=torch.long)
    test_idx = torch.tensor(np.where(test_mask)[0], dtype=torch.long)

    for _ in range(epochs):
        model.train()
        optimizer.zero_grad()
        logits = model(x_tensor, norm_adj)
        loss = criterion(logits[train_idx], y_tensor[train_idx])
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        all_logits = model(x_tensor, norm_adj)
        val_probs = F.softmax(all_logits[val_idx], dim=-1)[:, 1].numpy()
        opt_thresh, _ = find_optimal_threshold(labels[val_mask], val_probs)
        test_probs = F.softmax(all_logits[test_idx], dim=-1)[:, 1].numpy()
        all_probs = F.softmax(all_logits, dim=-1)[:, 1].numpy()

    metrics = calculate_forensic_metrics(labels[test_mask], test_probs, threshold=opt_thresh)

    summary = {
        RESULT_KEY: {
            "task": "heuristic imitation (target: risk_score > 0.15); NOT illicit-activity detection",
            "inputs": "16 raw columns (forensic/flag/risk columns excluded)",
            "split": "file row order 70/15/15 (time proxy for the Bitcoin CSV; random if the CSV is shuffled)",
            "f1_mean": metrics["f1"],
            "f1_std": 0.0,
            "macro_f1_mean": metrics["macro_f1"],
            "macro_f1_std": 0.0,
            "precision_mean": metrics["precision"],
            "precision_std": 0.0,
            "recall_mean": metrics["recall"],
            "recall_std": 0.0,
            "pr_auc_mean": metrics["pr_auc"],
            "pr_auc_std": 0.0,
            "roc_auc_mean": metrics["roc_auc"],
            "roc_auc_std": 0.0,
            "runs": [metrics],
        }
    }

    os.makedirs(os.path.dirname(out_json) or ".", exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    generate_latex_table(summary, out_latex)

    preds_data = [
        {
            "node_idx": i,
            "predicted_class": int(all_probs[i] >= opt_thresh),
            "heuristic_label_probability": float(all_probs[i]),
            "mode": "Mode B heuristic imitation (not detection; RB-05)",
        }
        for i in range(num_nodes)
    ]
    with open(out_preds, "w", encoding="utf-8") as f:
        json.dump(preds_data, f, indent=2)

    logger.info(f"Saved Mode B evaluation outputs to:\n  {out_json}\n  {out_latex}\n  {out_preds}")
    return summary


def main(argv=None) -> Dict[str, Any]:
    """EXPERIMENTAL Mode B CLI (migration Phase 4): the single-mode equivalent of
    `python train_hybrid_gnn.py --npz <file>`. Defaults are the outputs/mode_b/ paths the legacy
    CLI substitutes when no explicit --latex/--json/--preds is given. Heuristic imitation, not detection (RB-05)."""
    import argparse

    from shared.reporting import print_results_summary

    parser = argparse.ArgumentParser(description="EXPERIMENTAL Mode B: SparseGCN imitating the heuristic label from the 16 raw columns (not a detection result; RB-05).")
    parser.add_argument("--npz", required=True, help="NPZ produced by the Mode B pipeline (e.g. outputs/mode_b/hybrid_graph.npz)")
    parser.add_argument("--epochs", type=int, default=100, help="Training epochs")
    parser.add_argument("--lr", type=float, default=0.005, help="Learning rate")
    parser.add_argument("--latex", default="outputs/mode_b/mode_b_thesis_results_table.tex", help="Output LaTeX table")
    parser.add_argument("--json", default="outputs/mode_b/mode_b_ablation_results.json", help="Output JSON results")
    parser.add_argument("--preds", default="outputs/mode_b/mode_b_predictions.json", help="Output predictions JSON")
    args = parser.parse_args(argv)
    summary = train_from_npz(args.npz, epochs=args.epochs, lr=args.lr,
                             out_latex=args.latex, out_json=args.json, out_preds=args.preds)
    print_results_summary(summary)
    return summary


if __name__ == "__main__":
    main()
