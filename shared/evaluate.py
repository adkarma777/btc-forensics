"""
src/evaluate.py
---------------
Comprehensive forensic evaluation metrics for imbalanced illicit activity detection.
Includes:
  1. Vectorized optimal decision threshold calibration (validation split only).
  2. Full suite of forensic classification metrics: Precision, Recall, Minority F1, Macro F1,
     PR-AUC, ROC-AUC, FPR, FNR, Specificity, Balanced Accuracy, Precision@K.
  3. Per-timestep longitudinal forensic breakdown.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

logger = logging.getLogger(__name__)


def find_optimal_threshold(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    metric: str = "f1",
    num_steps: int = 100,
) -> Tuple[float, float]:
    """
    Finds optimal decision threshold on validation data.
    Never run on test labels to prevent threshold optimization leakage.
    Uses vectorized precision-recall curve computation for C-speed performance.

    Returns:
        (best_threshold, best_val_score)
    """
    if len(np.unique(y_true)) < 2:
        return 0.5, 0.0

    precisions, recalls, thresholds = precision_recall_curve(y_true, y_probs, pos_label=1)
    if len(thresholds) == 0:
        return 0.5, 0.0

    denominator = precisions[:-1] + recalls[:-1]
    f1_scores = np.zeros_like(thresholds)
    valid = denominator > 0
    f1_scores[valid] = 2.0 * (precisions[:-1][valid] * recalls[:-1][valid]) / denominator[valid]

    # Filter candidates to reasonable operational window [0.05, 0.95]
    valid_range = (thresholds >= 0.05) & (thresholds <= 0.95)
    if valid_range.any():
        valid_indices = np.where(valid_range)[0]
        best_sub_idx = np.argmax(f1_scores[valid_range])
        best_idx = valid_indices[best_sub_idx]
        best_thresh = float(thresholds[best_idx])
        best_score = float(f1_scores[best_idx])
    else:
        best_idx = int(np.argmax(f1_scores))
        best_thresh = float(thresholds[best_idx])
        best_score = float(f1_scores[best_idx])

    return best_thresh, best_score


def compute_precision_at_k(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    k_list: List[int] = [10, 20, 50, 100],
) -> Dict[str, float]:
    """
    Computes Precision@K: fraction of top-K highest-risk transactions that are truly illicit.
    Simulates real-world compliance / forensic investigation budget constraints.
    """
    n = len(y_true)
    if n == 0:
        return {f"precision@{k}": 0.0 for k in k_list}

    ranked_indices = np.argsort(-y_probs)
    ranked_labels = y_true[ranked_indices]

    results = {}
    for k in k_list:
        effective_k = min(k, n)
        top_k_labels = ranked_labels[:effective_k]
        prec_k = float(np.sum(top_k_labels == 1) / effective_k) if effective_k > 0 else 0.0
        results[f"precision@{k}"] = prec_k

    return results


def calculate_forensic_metrics(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    threshold: float = 0.5,
    top_k_list: List[int] = [10, 20, 50, 100],
) -> Dict[str, Any]:
    """
    Computes all standard and forensic evaluation metrics.
    Handles imbalanced datasets safely without crashing on edge cases.
    """
    if len(y_true) == 0:
        return {"error": "Empty evaluation set"}

    y_preds = (y_probs >= threshold).astype(int)

    prec = float(precision_score(y_true, y_preds, pos_label=1, zero_division=0))
    rec = float(recall_score(y_true, y_preds, pos_label=1, zero_division=0))
    f1 = float(f1_score(y_true, y_preds, pos_label=1, zero_division=0))
    macro_f1 = float(f1_score(y_true, y_preds, average="macro", zero_division=0))

    # ROC-AUC & PR-AUC (Average Precision)
    # RB-21 (Milestone M2): metrics that are mathematically undefined on this subset are returned as
    # None with a flag, never as placeholder numbers (formerly ROC-AUC 0.5 / PR-AUC 0.0 / F1 0).
    has_both_classes = len(np.unique(y_true)) > 1
    has_positives = bool(np.sum(y_true == 1) > 0)
    roc_auc: Optional[float] = None
    pr_auc: Optional[float] = None
    if has_both_classes:
        roc_auc = float(roc_auc_score(y_true, y_probs))
        pr_auc = float(average_precision_score(y_true, y_probs))

    # Confusion matrix
    cm = confusion_matrix(y_true, y_preds, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel() if cm.shape == (2, 2) else (0, 0, 0, 0)
    if not has_positives:  # recall needs an illicit transaction; F1 = 2TP/(2TP+FP+FN) needs a non-zero denominator
        rec = None
    f1_defined = bool((2 * tp + fp + fn) > 0)
    if not f1_defined:
        f1 = None
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else None
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else None
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else None
    balanced_acc = float(0.5 * (rec + specificity)) if (rec is not None and specificity is not None) else None

    # Precision@K
    prec_at_k = compute_precision_at_k(y_true, y_probs, top_k_list)

    metrics = {
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "macro_f1": macro_f1,
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "fpr": fpr,
        "fnr": fnr,
        "specificity": specificity,
        "balanced_accuracy": balanced_acc,
        "threshold": float(threshold),
        "auc_defined": has_both_classes,
        "f1_defined": f1_defined,
        "recall_defined": has_positives,
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
        "support": {
            "total_labeled": len(y_true),
            "illicit_count": int(np.sum(y_true == 1)),
            "licit_count": int(np.sum(y_true == 0)),
        },
        **prec_at_k,
    }

    return metrics


def evaluate_temporal_breakdown(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    timesteps: np.ndarray,
    threshold: float = 0.5,
) -> Dict[int, Dict[str, float]]:
    """
    Computes per-timestep metrics across test period.
    """
    unique_ts = np.unique(timesteps)
    breakdown = {}

    for ts in sorted(unique_ts):
        mask = (timesteps == ts)
        ts_true = y_true[mask]
        ts_probs = y_probs[mask]
        if len(ts_true) > 0:
            ts_metrics = calculate_forensic_metrics(ts_true, ts_probs, threshold=threshold)
            breakdown[int(ts)] = {  # RB-21: undefined values are None (see auc_defined / f1_defined)
                "f1": ts_metrics["f1"],
                "macro_f1": ts_metrics["macro_f1"],
                "precision": ts_metrics["precision"],
                "recall": ts_metrics["recall"],
                "pr_auc": ts_metrics["pr_auc"],
                "roc_auc": ts_metrics["roc_auc"],
                "auc_defined": ts_metrics["auc_defined"],
                "f1_defined": ts_metrics["f1_defined"],
                "illicit_count": ts_metrics["support"]["illicit_count"],
                "total_labeled": ts_metrics["support"]["total_labeled"],
            }

    return breakdown
