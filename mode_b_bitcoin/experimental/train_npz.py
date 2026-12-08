"""
mode_b_bitcoin/experimental/train_npz.py
----------------------------------------
EXPERIMENTAL. NOT VALIDATED. Mode B GNN training on the 29-D heuristic graph tensor.

Moved verbatim from train_hybrid_gnn.py (train_from_npz) in migration Phase 2.
Known, unfixed issue (RB-05): the supervision label is `risk_scores > 0.15`, and
`risk_scores` is also an input feature (circular); the split is by row index; the model
is SparseGCN although its results are labelled "Mode B Hybrid GCN". Its metrics
do not measure illicit-activity detection.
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


def train_from_npz(
    npz_path: str,
    epochs: int = 100,
    lr: float = 0.005,
    out_latex: str = "outputs/mode_b/mode_b_thesis_results_table.tex",
    out_json: str = "outputs/mode_b/mode_b_ablation_results.json",
    out_preds: str = "outputs/mode_b/mode_b_predictions.json",
) -> Dict[str, Any]:
    """Trains GNN on raw Bitcoin NPZ artifact (Mode B, completely isolated from Mode A)."""
    if not os.path.exists(npz_path):
        raise FileNotFoundError(f"NPZ file not found: {npz_path}")

    logger.info(f"--- Running Mode B GNN Training on: {npz_path} ---")
    data = np.load(npz_path)
    x_hybrid = data["x_hybrid"].astype(np.float32)
    x_raw = data["x_raw"].astype(np.float32) if "x_raw" in data else x_hybrid[:, :16]
    x_forensic = data["x_forensic"].astype(np.float32) if "x_forensic" in data else x_hybrid[:, 16:]
    edge_index = data["edge_index"].astype(np.int64)
    num_nodes = len(x_hybrid)

    # In raw BTC mode, heuristic risk scores provide the initial supervisory signal
    risk_scores = data["risk_scores"] if "risk_scores" in data else x_forensic[:, -1]
    labels = (risk_scores > 0.15).astype(np.int64)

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
    scaler = StandardScaler().fit(x_hybrid[train_mask])
    x_scaled = scaler.transform(x_hybrid).astype(np.float32)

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
        "Mode B Hybrid GCN (X_hybrid)": {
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
            "illicit_probability": float(all_probs[i]),
            "mode": "Mode B (Heuristic Supervisory)",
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
    CLI substitutes when no explicit --latex/--json/--preds is given. Not validated (RB-05)."""
    import argparse

    from shared.reporting import print_results_summary

    parser = argparse.ArgumentParser(description="EXPERIMENTAL Mode B: GNN on the 29-D heuristic graph tensor (not validated; RB-05).")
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
