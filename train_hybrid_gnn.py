r"""
train_hybrid_gnn.py
--------------------
Graph Neural Network (GCN) Training & Ablation Study Engine for Bitcoin Forensics & AML.

Supports:
  Mode A: Official Elliptic AML Benchmark (203k nodes, 234k edges, 49 timesteps)
          Multi-seed benchmark of LR, RF, Tabular MLP, Pure GCN, Proposed Hybrid GCN, Directed Hybrid GCN.
  Mode B: Raw Bitcoin UTXO Forensics (from btc_transactions.csv -> hybrid_graph.npz)
          Isolated evaluation with dedicated Mode B output artifacts.

Usage:
  # Mode A (Elliptic Benchmark):
  python train_hybrid_gnn.py --elliptic --epochs 100 --lr 0.005

  # Mode B (Raw Bitcoin Graph NPZ):
  python train_hybrid_gnn.py --npz output/hybrid_graph.npz --epochs 50
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import sys
from typing import Any, Dict, List, Optional, Tuple

# Ensure project root is in sys.path
root_dir = os.path.abspath(os.path.dirname(__file__))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

import numpy as np
import torch
import torch.nn.functional as F

from src.baselines import run_all_baselines, set_seed
from src.config import AppConfig
from src.evaluate import calculate_forensic_metrics, find_optimal_threshold
from src.graph_builder import build_sparse_normalized_laplacian
from src.models import FocalLoss, SparseGCN

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def generate_latex_table(metrics_summary: Dict[str, Dict[str, Any]], out_latex: str) -> None:
    """Generates an academic-grade LaTeX table from evaluation metrics."""
    os.makedirs(os.path.dirname(out_latex) or ".", exist_ok=True)
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Comparative Evaluation & Ablation Results under Strict Chronological Split}",
        r"\label{tab:btxc_forensix_results}",
        r"\begin{tabular}{lcccc}",
        r"\hline",
        r"\textbf{Model / Architecture} & \textbf{Precision} & \textbf{Recall} & \textbf{Minority F1} & \textbf{PR-AUC} \\",
        r"\hline",
    ]

    for model_name, s in metrics_summary.items():
        f1_str = f"{s['f1_mean']:.4f} $\\pm$ {s['f1_std']:.3f}"
        prec_str = f"{s['precision_mean']:.4f} $\\pm$ {s['precision_std']:.3f}"
        rec_str = f"{s['recall_mean']:.4f} $\\pm$ {s['recall_std']:.3f}"
        pr_str = f"{s['pr_auc_mean']:.4f}"
        clean_name = model_name.replace("_", "\\_").replace("&", "\\&")
        lines.append(f"{clean_name} & {prec_str} & {rec_str} & {f1_str} & {pr_str} \\\\")

    lines.extend([
        r"\hline",
        r"\end{tabular}",
        r"\end{table}",
    ])

    with open(out_latex, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    logger.info(f"Generated LaTeX thesis table: {out_latex}")


def train_from_npz(
    npz_path: str,
    epochs: int = 100,
    lr: float = 0.005,
    out_latex: str = "output/mode_b_thesis_results_table.tex",
    out_json: str = "output/mode_b_ablation_results.json",
    out_preds: str = "output/mode_b_predictions.json",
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


def main():
    parser = argparse.ArgumentParser(description="Train Sparse Hybrid GNN for Bitcoin AML Forensics.")
    parser.add_argument("--config", default="configs/default.yaml", help="YAML config path")
    parser.add_argument("--npz", default=None, help="Optional NPZ input path for Mode B")
    parser.add_argument("--elliptic", action="store_true", help="Run official Mode A Elliptic Benchmark")
    parser.add_argument("--epochs", type=int, default=100, help="Training epochs")
    parser.add_argument("--lr", type=float, default=0.005, help="Learning rate")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123], help="Random seeds")
    parser.add_argument("--latex", default="output/thesis_results_table.tex", help="Output LaTeX table")
    parser.add_argument("--json", default="output/ablation_results.json", help="Output JSON results")
    parser.add_argument("--preds", default="output/gnn_predictions.json", help="Output predictions JSON")
    args = parser.parse_args()

    cfg = AppConfig.from_yaml(args.config) if os.path.exists(args.config) else AppConfig()
    cfg.model.epochs = args.epochs
    cfg.model.learning_rate = args.lr

    if args.npz and not args.elliptic:
        summary = train_from_npz(
            args.npz,
            epochs=args.epochs,
            lr=args.lr,
            out_latex=args.latex if args.latex != "output/thesis_results_table.tex" else "output/mode_b_thesis_results_table.tex",
            out_json=args.json if args.json != "output/ablation_results.json" else "output/mode_b_ablation_results.json",
            out_preds=args.preds if args.preds != "output/gnn_predictions.json" else "output/mode_b_predictions.json",
        )
    else:
        summary = run_all_baselines(
            cfg,
            seeds=args.seeds,
            epochs=args.epochs,
            lr=args.lr,
            out_preds=args.preds,
        )
        generate_latex_table(summary, args.latex)
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    print("\n" + "="*85)
    print(f"{'Model / Architecture':<30} | {'F1 (Minority)':<15} | {'Precision':<15} | {'Recall':<15} | {'PR-AUC':<10}")
    print("="*85)
    for model, s in summary.items():
        print(f"{model:<30} | {s['f1_mean']:.4f} ± {s['f1_std']:.3f} | {s['precision_mean']:.4f} ± {s['precision_std']:.3f} | {s['recall_mean']:.4f} ± {s['recall_std']:.3f} | {s['pr_auc_mean']:.4f}")
    print("="*85)

    print("\n" + "="*80)
    print(" GNN TRAINING & COMPARATIVE BASELINES COMPLETED SUCCESSFULLY")
    print("="*80)


if __name__ == "__main__":
    main()
