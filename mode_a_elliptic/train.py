"""
mode_a_elliptic/train.py
------------------------
Mode A command-line entry point: the multi-seed Elliptic benchmark (LR, RF, Tabular MLP,
Pure GCN, HybridGCN, DirectedHybridGCN) under the strict temporal split.

Added in migration Phase 4 as the single-mode equivalent of `python train_hybrid_gnn.py --elliptic`.
The argument names, defaults and calls are those of the legacy CLI's Mode A branch (the `--npz`
Mode B branch now lives in `mode_b_bitcoin.experimental.train_npz`). `--elliptic` is accepted and
ignored, so old command lines keep working. This module imports nothing from Mode B.

Usage:
  python -m app.main mode-a train --epochs 100 --seeds 42 123
  python -m mode_a_elliptic.train --epochs 100 --seeds 42 123
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, List, Optional

from mode_a_elliptic.baselines import run_all_baselines
from mode_a_elliptic.config import AppConfig
from shared.reporting import generate_latex_table, print_results_summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Mode A: Elliptic AML benchmark (multi-seed, strict temporal split).")
    parser.add_argument("--config", default="mode_a_elliptic/configs/default.yaml", help="YAML config path")
    parser.add_argument("--elliptic", action="store_true", help="Accepted for backward compatibility (Mode A is implied)")
    parser.add_argument("--epochs", type=int, default=100, help="Training epochs")
    parser.add_argument("--lr", type=float, default=0.005, help="Learning rate")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123], help="Random seeds")
    parser.add_argument("--latex", default="outputs/mode_a/thesis_results_table.tex", help="Output LaTeX table")
    parser.add_argument("--json", default="outputs/mode_a/ablation_results.json", help="Output JSON results")
    parser.add_argument("--preds", default="outputs/mode_a/gnn_predictions.json", help="Output predictions JSON")
    return parser


def main(argv: Optional[List[str]] = None) -> Dict[str, Dict[str, Any]]:
    args = build_parser().parse_args(argv)

    cfg = AppConfig.from_yaml(args.config) if os.path.exists(args.config) else AppConfig()
    cfg.model.epochs = args.epochs
    cfg.model.learning_rate = args.lr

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

    print_results_summary(summary)
    return summary


if __name__ == "__main__":
    main()
