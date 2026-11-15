"""
elliptic_integration.py
------------------------
Official Elliptic Bitcoin AML Dataset Integration & Graph Neural Network Benchmark.

Integrates the Elliptic Data benchmark (Weber et al., 2019 / MIT & Elliptic):
  • 49 Timesteps (two-week intervals)
  • 166-dimensional node feature vectors (local transaction attributes + neighborhood aggregations)
  • Directed UTXO transaction fund-flow graph edges
  • Ground-truth labels: 1 = Illicit (darknet, ransomware, scams), 2 = Licit (exchanges, miners), unknown

Evaluates the Hybrid GNN framework using strict temporal evaluation:
  • Train Split: Timesteps 1 to 30 (Chronological past)
  • Val Split:   Timesteps 31 to 34 (Chronological validation & threshold tuning)
  • Test Split:  Timesteps 35 to 49 (Chronological future - zero lookahead leakage)

Supports:
  1. Full official Elliptic CSV dataset loading (features, edgelist, classes) with sparse graph representations
  2. Automatic validation of 203k node dataset or local benchmark fixtures
  3. Multi-seed comparative baselines (LR, Random Forest, Tabular MLP, Pure GCN, Hybrid GCN)
  4. Exports LaTeX thesis tables, JSON evaluation artifacts, and per-transaction GNN risk predictions.

Usage:
  python elliptic_integration.py --data-dir data/elliptic/ --epochs 100 --latex output/elliptic_thesis_table.tex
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

from mode_a_elliptic.baselines import run_all_baselines, set_seed, train_eval_random_forest, train_eval_sparse_gcn
from mode_a_elliptic.config import AppConfig
from mode_a_elliptic.data_loader import EllipticDataset, load_elliptic_dataset
from shared.evaluate import calculate_forensic_metrics, find_optimal_threshold
from mode_a_elliptic.explain import explain_transaction_features, explain_transaction_subgraph
from mode_a_elliptic.graph_builder import filter_temporal_edges
from shared.graph_builder import build_sparse_normalized_laplacian
from shared.models import FocalLoss, SparseGCN
from mode_a_elliptic.temporal_split import TemporalSplits, create_temporal_splits

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def generate_elliptic_latex_table(
    summary: Dict[str, Dict[str, Any]],
    out_path: str = "outputs/mode_a/elliptic_thesis_table.tex",
) -> None:
    """Generates LaTeX table for the thesis benchmark."""
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Elliptic Bitcoin AML Benchmark: Comparative Results under Strict Temporal Evaluation (Timesteps 35--49)}",
        r"\label{tab:elliptic_benchmark_results}",
        r"\begin{tabular}{lcccc}",
        r"\hline",
        r"\textbf{Model / Pipeline} & \textbf{Precision} & \textbf{Recall} & \textbf{Minority F1} & \textbf{PR-AUC} \\",
        r"\hline",
    ]

    for model_name, s in summary.items():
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

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    logger.info(f"Saved Elliptic LaTeX table to: {out_path}")


def run_elliptic_benchmark(
    data_dir: str = "data/elliptic_bitcoin_dataset",
    epochs: int = 100,
    lr: float = 0.005,
    out_latex: str = "outputs/mode_a/elliptic_thesis_table.tex",
    out_json: str = "outputs/mode_a/elliptic_ablation_results.json",
    out_preds: str = "outputs/mode_a/elliptic_gnn_predictions.json",
    seeds: List[int] = [42, 123, 456],
) -> Dict[str, Any]:
    """Runs end-to-end Elliptic AML benchmark."""
    feat_path = os.path.join(data_dir, "elliptic_txs_features.csv")
    class_path = os.path.join(data_dir, "elliptic_txs_classes.csv")
    edge_path = os.path.join(data_dir, "elliptic_txs_edgelist.csv")

    dataset = load_elliptic_dataset(feat_path, class_path, edge_path)

    cfg = AppConfig()
    cfg.dataset.features_csv = feat_path
    cfg.dataset.classes_csv = class_path
    cfg.dataset.edgelist_csv = edge_path
    cfg.model.epochs = epochs
    cfg.model.learning_rate = lr

    # 1. Run baselines
    summary = run_all_baselines(cfg, seeds=seeds)

    # 2. Export LaTeX table and JSON
    generate_elliptic_latex_table(summary, out_latex)

    os.makedirs(os.path.dirname(out_json) or ".", exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    logger.info(f"Saved Elliptic ablation JSON to: {out_json}")

    # 3. Train final model checkpoint and export per-transaction predictions
    splits = create_temporal_splits(
        timesteps=dataset.timesteps,
        labels=dataset.labels,
        features=dataset.features,
        train_range=(1, 30),
        val_range=(31, 34),
        test_range=(35, 49),
    )

    set_seed(42)
    x_tensor = torch.tensor(splits.x_scaled, dtype=torch.float32)
    y_tensor = torch.tensor(dataset.labels, dtype=torch.long)
    full_adj = build_sparse_normalized_laplacian(dataset.edge_index, dataset.num_nodes)

    model = SparseGCN(in_dim=x_tensor.shape[1], hidden_dim=64, out_dim=2, dropout=0.2)
    criterion = FocalLoss(alpha=0.75, gamma=2.0)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    train_idx = torch.tensor(np.where(splits.train_mask)[0], dtype=torch.long)
    val_idx = torch.tensor(np.where(splits.val_mask)[0], dtype=torch.long)

    for _ in range(epochs):
        model.train()
        optimizer.zero_grad()
        logits = model(x_tensor, full_adj)
        loss = criterion(logits[train_idx], y_tensor[train_idx])
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        all_logits = model(x_tensor, full_adj)
        val_probs = F.softmax(all_logits[val_idx], dim=-1)[:, 1].numpy()
        opt_thresh, _ = find_optimal_threshold(dataset.labels[splits.val_mask], val_probs)
        all_probs = F.softmax(all_logits, dim=-1)[:, 1].numpy()

    # Create predictions artifact with transaction IDs and timestep metadata
    predictions_payload = []
    for i in range(dataset.num_nodes):
        tx_id = int(dataset.node_ids[i])
        ts = int(dataset.timesteps[i])
        true_label = int(dataset.labels[i])
        prob = float(all_probs[i])
        pred_cls = 1 if prob >= opt_thresh else 0
        split_name = "train" if splits.train_node_mask[i] else ("val" if splits.val_node_mask[i] else "test")

        predictions_payload.append({
            "txId": tx_id,
            "node_idx": i,
            "timestep": ts,
            "split": split_name,
            "ground_truth": "illicit" if true_label == 1 else ("licit" if true_label == 0 else "unknown"),
            "predicted_class": "illicit" if pred_cls == 1 else "licit",
            "illicit_probability": round(prob, 4),
            "decision_threshold": round(opt_thresh, 4),
        })

    os.makedirs(os.path.dirname(out_preds) or ".", exist_ok=True)
    with open(out_preds, "w", encoding="utf-8") as f:
        json.dump(predictions_payload, f, indent=2)
    logger.info(f"Saved {len(predictions_payload):,} GNN transaction predictions to: {out_preds}")

    return summary


def main():
    parser = argparse.ArgumentParser(description="Official Elliptic Bitcoin AML Dataset Integration & Benchmark.")
    parser.add_argument("--data-dir", default="data/elliptic_bitcoin_dataset", help="Directory containing Elliptic CSV files")
    parser.add_argument("--epochs", type=int, default=100, help="Training epochs")
    parser.add_argument("--lr", type=float, default=0.005, help="Learning rate")
    parser.add_argument("--latex", default="outputs/mode_a/elliptic_thesis_table.tex", help="LaTeX table path")
    parser.add_argument("--json", default="outputs/mode_a/elliptic_ablation_results.json", help="JSON results path")
    parser.add_argument("--preds", default="outputs/mode_a/elliptic_gnn_predictions.json", help="Predictions JSON path")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456], help="Random seeds")
    args = parser.parse_args()

    summary = run_elliptic_benchmark(
        data_dir=args.data_dir,
        epochs=args.epochs,
        lr=args.lr,
        out_latex=args.latex,
        out_json=args.json,
        out_preds=args.preds,
        seeds=args.seeds,
    )

    print("\n" + "="*85)
    print("           ELLIPTIC BENCHMARK SUMMARY (STRICT TEMPORAL EVALUATION)")
    print("="*85)
    for model, s in summary.items():
        print(f"{model:<30} | F1: {s['f1_mean']:.4f} ± {s['f1_std']:.3f} | Prec: {s['precision_mean']:.4f} | Rec: {s['recall_mean']:.4f} | PR-AUC: {s['pr_auc_mean']:.4f}")
    print("="*85)


if __name__ == "__main__":
    main()
