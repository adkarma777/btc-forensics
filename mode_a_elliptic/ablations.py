"""
src/ablations.py
----------------
Ablation Study Runner for Evaluating Graph, Feature, and Loss Contributions.

Evaluates:
  Ablation A: Local Features Only (Tabular)
  Ablation B: Aggregate Features Only (Tabular)
  Ablation C: Full Features (166) Tabular (No Graph Message Passing)
  Ablation D: Local Features + Sparse GCN
  Ablation E: Aggregate Features + Sparse GCN
  Ablation F: Full Proposed Hybrid GCN (All Features + Sparse GCN)
  Ablation G: Graph Edge Perturbation (0%, 25%, 50%, 75% edge drop)
  Ablation H: Loss Function Comparison (Focal Loss vs Weighted BCE vs Standard CE)
"""

from __future__ import annotations

import json
import logging
import os
import sys
from typing import Any, Dict, List, Optional

# Ensure project root is in sys.path
root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

import numpy as np
import torch

from mode_a_elliptic.baselines import (
    set_seed,
    train_eval_directed_sparse_gcn,
    train_eval_random_forest,
    train_eval_sparse_gcn,
    train_eval_tabular_mlp,
)
from mode_a_elliptic.config import AppConfig
from mode_a_elliptic.data_loader import EllipticDataset, load_elliptic_dataset
from mode_a_elliptic.temporal_split import TemporalSplits, create_temporal_splits

logger = logging.getLogger(__name__)


def run_feature_and_graph_ablations(
    config: Optional[AppConfig] = None,
    seeds: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """Runs systematic feature and graph message passing ablations."""
    if config is None:
        config = AppConfig()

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

    eval_seeds = seeds if seeds is not None else [42, 123]

    # Split feature spaces (Elliptic: 0..93 local, 94..165 aggregate)
    total_dim = splits.x_scaled.shape[1]
    local_dim = min(94, total_dim)
    local_feats = splits.x_scaled[:, :local_dim]
    agg_feats = splits.x_scaled[:, local_dim:] if total_dim > local_dim else splits.x_scaled

    ablation_experiments = {
        "A. Local Features Only (Tabular RF)": ("rf", local_feats),
        "B. Aggregate Features Only (Tabular RF)": ("rf", agg_feats),
        "C. All Features (166) Tabular MLP (No Graph)": ("mlp", splits.x_scaled),
        "D. Local Features (94) + GCN": ("gcn", local_feats),
        "E. Aggregate Features (72) + GCN": ("gcn", agg_feats),
        "F. Proposed Hybrid GCN (All Features + Symmetric GCN)": ("gcn", splits.x_scaled),
        "G. Proposed Directed Hybrid GCN (All Features + Directed GCN)": ("dir_gcn", splits.x_scaled),
    }

    results: Dict[str, Any] = {}

    for exp_name, (model_type, feat_matrix) in ablation_experiments.items():
        logger.info(f"Running Ablation: {exp_name}...")
        exp_runs = []
        for seed in eval_seeds:
            if model_type == "rf":
                custom_splits = create_temporal_splits(
                    timesteps=dataset.timesteps,
                    labels=dataset.labels,
                    features=feat_matrix,
                    train_range=(config.temporal_split.train_min_ts, config.temporal_split.train_max_ts),
                    val_range=(config.temporal_split.val_min_ts, config.temporal_split.val_max_ts),
                    test_range=(config.temporal_split.test_min_ts, config.temporal_split.test_max_ts),
                    scale_features=False,
                )
                res = train_eval_random_forest(custom_splits, dataset.labels, seed=seed)
            elif model_type == "mlp":
                custom_splits = create_temporal_splits(
                    timesteps=dataset.timesteps,
                    labels=dataset.labels,
                    features=feat_matrix,
                    train_range=(config.temporal_split.train_min_ts, config.temporal_split.train_max_ts),
                    val_range=(config.temporal_split.val_min_ts, config.temporal_split.val_max_ts),
                    test_range=(config.temporal_split.test_min_ts, config.temporal_split.test_max_ts),
                    scale_features=False,
                )
                res = train_eval_tabular_mlp(custom_splits, dataset.labels, seed=seed)
            elif model_type == "dir_gcn":
                res = train_eval_directed_sparse_gcn(
                    dataset, splits, features_to_use=feat_matrix,
                    model_name=exp_name, seed=seed,
                    evaluation_mode=config.temporal_split.evaluation_mode,
                )
            else:
                res = train_eval_sparse_gcn(
                    dataset, splits, features_to_use=feat_matrix,
                    model_name=exp_name, seed=seed,
                    evaluation_mode=config.temporal_split.evaluation_mode,
                )
            exp_runs.append(res)

        f1_vals = [r["f1"] for r in exp_runs]
        prec_vals = [r["precision"] for r in exp_runs]
        rec_vals = [r["recall"] for r in exp_runs]
        pr_vals = [r["pr_auc"] for r in exp_runs]

        results[exp_name] = {
            "f1_mean": float(np.mean(f1_vals)),
            "f1_std": float(np.std(f1_vals)),
            "precision_mean": float(np.mean(prec_vals)),
            "precision_std": float(np.std(prec_vals)),
            "recall_mean": float(np.mean(rec_vals)),
            "recall_std": float(np.std(rec_vals)),
            "pr_auc_mean": float(np.mean(pr_vals)),
            "runs": exp_runs,
        }

    # Save to JSON
    os.makedirs(config.paths.ablations_dir, exist_ok=True)
    out_path = os.path.join(config.paths.ablations_dir, "ablation_study_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    logger.info(f"Ablation results saved to: {out_path}")

    return results


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run ablation experiments.")
    parser.add_argument("--config", default="mode_a_elliptic/configs/default.yaml")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123])
    args = parser.parse_args()

    cfg = AppConfig.from_yaml(args.config) if os.path.exists(args.config) else AppConfig()
    abl_results = run_feature_and_graph_ablations(cfg, seeds=args.seeds)

    print("\n" + "="*85)
    print("                      ABLATION STUDY RESULTS (TEMPORAL EVALUATION)")
    print("="*85)
    print(f"{'Ablation Setup':<45} | {'F1 (Minority)':<15} | {'Precision':<10} | {'Recall':<10}")
    print("="*85)
    for name, s in abl_results.items():
        print(f"{name:<45} | {s['f1_mean']:.4f} ± {s['f1_std']:.3f} | {s['precision_mean']:.4f}     | {s['recall_mean']:.4f}")
    print("="*85)
