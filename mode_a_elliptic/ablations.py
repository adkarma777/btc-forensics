"""
mode_a_elliptic/ablations.py
----------------------------
Exploratory feature/graph ablation runner (`python -m app.main mode-a ablate`).

Ablations (Elliptic: 165 features = 93 local + 72 aggregated; txId and timestep are never inputs):
  A. Local features only (93), random forest
  B. Aggregated features only (72), random forest
  C. All features (165), MLP (no message passing)
  D. Local features (93) + SparseGCN
  E. Aggregated features (72) + SparseGCN
  F. HybridGCN (dual encoder: local 93 / aggregated 72, symmetric GCN)
  G. DirectedHybridGCN (dual encoder, directed GCN)

Status: EXPLORATORY. Every runner is the production runner from baselines.py at its M1 default
settings (no tuning), so the numbers are not comparable with the tuned M2 results and are not
benchmark results. The feature-matched benchmark grid is mode_a_elliptic/experiment_grid.py (M1).

History (RB-16, fixed 2026-12-13): this module imported a non-existent
`train_eval_directed_sparse_gcn` and could not be imported at all. Ablation F ran SparseGCN although
labelled HybridGCN, the local block was 94 columns instead of 93, and labels said "166"/"94" (RB-08).
Ablations G (edge perturbation) and H (loss comparison) promised by the old docstring were never
implemented and are not offered. Any ablation result cited in older documents cannot come from
this code.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from typing import Any, Callable, Dict, List, Optional

# Ensure project root is in sys.path
root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

import numpy as np

from mode_a_elliptic.baselines import (
    train_eval_directed_hybrid_gcn,
    train_eval_hybrid_gcn,
    train_eval_random_forest,
    train_eval_sparse_gcn,
    train_eval_tabular_mlp,
)
from mode_a_elliptic.config import AppConfig
from mode_a_elliptic.data_loader import load_elliptic_dataset
from mode_a_elliptic.temporal_split import create_temporal_splits

logger = logging.getLogger(__name__)

N_LOCAL = 93   # Elliptic local features (columns 2-94 of the CSV)
N_AGG = 72     # Elliptic aggregated features (columns 95-166 of the CSV)

ABLATIONS = (
    ("A. Local features (93), RF", "rf", "local"),
    ("B. Aggregated features (72), RF", "rf", "agg"),
    ("C. All features (165), MLP (no graph)", "mlp", "all"),
    ("D. Local features (93) + SparseGCN", "gcn", "local"),
    ("E. Aggregated features (72) + SparseGCN", "gcn", "agg"),
    ("F. HybridGCN (165, symmetric graph)", "hybrid", "all"),
    ("G. DirectedHybridGCN (165, directed graph)", "dir_hybrid", "all"),
)


def _summarise(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Mean and sample SD (ddof = 1; 0 for one seed) over seeds. Undefined (None) metrics, e.g. PR-AUC
    on a single-class subset (RB-21), are excluded and counted."""
    out: Dict[str, Any] = {}
    for key in ("f1", "precision", "recall", "pr_auc"):
        vals = [r[key] for r in runs if r.get(key) is not None]
        out[f"{key}_mean"] = float(np.mean(vals)) if vals else None
        out[f"{key}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else (0.0 if vals else None)
        out[f"{key}_n_defined"] = len(vals)
    out["runs"] = runs
    return out


def run_feature_and_graph_ablations(
    config: Optional[AppConfig] = None,
    seeds: Optional[List[int]] = None,
    epochs: int = 100,
    data_dir: Optional[str] = None,
    out_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Runs the feature and message-passing ablations A-G and writes ablation_study_results.json."""
    if config is None:
        config = AppConfig()
    ds_cfg = config.dataset
    if data_dir is not None:
        paths = [os.path.join(data_dir, n) for n in
                 ("elliptic_txs_features.csv", "elliptic_txs_classes.csv", "elliptic_txs_edgelist.csv")]
    else:
        paths = [ds_cfg.features_csv, ds_cfg.classes_csv, ds_cfg.edgelist_csv]
    dataset = load_elliptic_dataset(features_path=paths[0], classes_path=paths[1], edgelist_path=paths[2])

    ts = config.temporal_split
    ranges = dict(train_range=(ts.train_min_ts, ts.train_max_ts), val_range=(ts.val_min_ts, ts.val_max_ts),
                  test_range=(ts.test_min_ts, ts.test_max_ts))

    total_dim = dataset.features.shape[1]
    if total_dim < N_LOCAL + 1:
        raise ValueError(f"expected at least {N_LOCAL + 1} feature columns, got {total_dim}")
    if total_dim != N_LOCAL + N_AGG:
        logger.warning("feature matrix has %d columns, not %d (fixture?)", total_dim, N_LOCAL + N_AGG)
    blocks = {"local": slice(0, N_LOCAL), "agg": slice(N_LOCAL, total_dim), "all": slice(0, total_dim)}

    # One split per feature block. The scaler is fitted on training nodes only (temporal_split.py),
    # so selecting columns before scaling is equivalent to selecting them after.
    splits = {name: create_temporal_splits(timesteps=dataset.timesteps, labels=dataset.labels,
                                           features=dataset.features[:, sl], **ranges)
              for name, sl in blocks.items()}

    runners: Dict[str, Callable[[str, int], Dict[str, Any]]] = {
        "rf": lambda b, s: train_eval_random_forest(splits[b], dataset.labels, seed=s),
        "mlp": lambda b, s: train_eval_tabular_mlp(splits[b], dataset.labels, seed=s, epochs=epochs),
        "gcn": lambda b, s: train_eval_sparse_gcn(dataset, splits[b], evaluation_mode=ts.evaluation_mode,
                                                  seed=s, epochs=epochs),
        "hybrid": lambda b, s: train_eval_hybrid_gcn(dataset, splits[b], local_dim=N_LOCAL,
                                                     evaluation_mode=ts.evaluation_mode, seed=s, epochs=epochs)[0],
        "dir_hybrid": lambda b, s: train_eval_directed_hybrid_gcn(dataset, splits[b], local_dim=N_LOCAL,
                                                                  evaluation_mode=ts.evaluation_mode, seed=s,
                                                                  epochs=epochs)[0],
    }

    eval_seeds = seeds if seeds is not None else [42, 123]
    results: Dict[str, Any] = {}
    for exp_name, model_type, block in ABLATIONS:
        logger.info("Running ablation: %s", exp_name)
        runs = []
        for seed in eval_seeds:
            res = dict(runners[model_type](block, seed))
            res["ablation"], res["seed"], res["feature_dim"] = exp_name, seed, int(splits[block].x_scaled.shape[1])
            runs.append(res)
        results[exp_name] = _summarise(runs)

    out_dir = out_dir or config.paths.ablations_dir
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "ablation_study_results.json")
    payload = {"status": "exploratory: M1 default settings, untuned; not a benchmark result",
               "seeds": eval_seeds, "epochs_max": epochs, "results": results}
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    logger.info("Ablation results saved to: %s", out_path)
    return results


def main(argv: Optional[List[str]] = None) -> Dict[str, Any]:
    parser = argparse.ArgumentParser(description="Exploratory feature/graph ablations (untuned; not a benchmark).")
    parser.add_argument("--config", default="mode_a_elliptic/configs/default.yaml")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123])
    parser.add_argument("--epochs", type=int, default=100, help="max epochs for the neural runners")
    parser.add_argument("--data-dir", default=None, help="directory with the three Elliptic CSVs (default: config)")
    parser.add_argument("--out-dir", default=None, help="default: outputs/mode_a/ablations")
    args = parser.parse_args(argv)

    cfg = AppConfig.from_yaml(args.config) if os.path.exists(args.config) else AppConfig()
    res = run_feature_and_graph_ablations(cfg, seeds=args.seeds, epochs=args.epochs,
                                          data_dir=args.data_dir, out_dir=args.out_dir)
    fmt = lambda m, s: "  n/a " if m is None else f"{m:.4f} ± {s:.3f}"
    print("\nABLATION STUDY (exploratory, untuned; temporal split)")
    print(f"{'Ablation':<46} | {'F1':<15} | {'PR-AUC':<15}")
    for name, s in res.items():
        print(f"{name:<46} | {fmt(s['f1_mean'], s['f1_std'] or 0):<15} | {fmt(s['pr_auc_mean'], s['pr_auc_std'] or 0):<15}")
    return res


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    main()
