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

from mode_a_elliptic.baselines import run_all_baselines
from mode_a_elliptic.config import AppConfig
# Moved in migration Phase 2; imported here so this legacy dual-mode CLI and its
# public names keep working unchanged:
from mode_b_bitcoin.experimental.train_npz import train_from_npz  # noqa: F401  (Mode B, experimental)
from shared.evaluate import calculate_forensic_metrics, find_optimal_threshold  # noqa: F401
from shared.graph_builder import build_sparse_normalized_laplacian  # noqa: F401
from shared.models import FocalLoss, SparseGCN  # noqa: F401
from shared.reporting import generate_latex_table
from shared.seeding import set_seed  # noqa: F401

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# NOTE (migration Phase 2): generate_latex_table -> shared/reporting.py and
# train_from_npz -> mode_b_bitcoin/experimental/train_npz.py (moved verbatim).


def main():
    parser = argparse.ArgumentParser(description="Train Sparse Hybrid GNN for Bitcoin AML Forensics.")
    parser.add_argument("--config", default="mode_a_elliptic/configs/default.yaml", help="YAML config path")
    parser.add_argument("--npz", default=None, help="Optional NPZ input path for Mode B")
    parser.add_argument("--elliptic", action="store_true", help="Run official Mode A Elliptic Benchmark")
    parser.add_argument("--epochs", type=int, default=100, help="Training epochs")
    parser.add_argument("--lr", type=float, default=0.005, help="Learning rate")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123], help="Random seeds")
    parser.add_argument("--latex", default="outputs/mode_a/thesis_results_table.tex", help="Output LaTeX table")
    parser.add_argument("--json", default="outputs/mode_a/ablation_results.json", help="Output JSON results")
    parser.add_argument("--preds", default="outputs/mode_a/gnn_predictions.json", help="Output predictions JSON")
    args = parser.parse_args()

    cfg = AppConfig.from_yaml(args.config) if os.path.exists(args.config) else AppConfig()
    cfg.model.epochs = args.epochs
    cfg.model.learning_rate = args.lr

    if args.npz and not args.elliptic:
        summary = train_from_npz(
            args.npz,
            epochs=args.epochs,
            lr=args.lr,
            out_latex=args.latex if args.latex != "outputs/mode_a/thesis_results_table.tex" else "outputs/mode_b/mode_b_thesis_results_table.tex",
            out_json=args.json if args.json != "outputs/mode_a/ablation_results.json" else "outputs/mode_b/mode_b_ablation_results.json",
            out_preds=args.preds if args.preds != "outputs/mode_a/gnn_predictions.json" else "outputs/mode_b/mode_b_predictions.json",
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
