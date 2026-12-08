"""
shared/reporting.py
-------------------
LaTeX results-table writer used by both Mode A and Mode B trainers. Moved verbatim from
train_hybrid_gnn.py in migration Phase 2.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict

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


def print_results_summary(summary: Dict[str, Dict[str, Any]]) -> None:
    """Prints the console results table. Copied verbatim (migration Phase 4) from the end of
    train_hybrid_gnn.main(), so the single-mode CLIs print exactly what the legacy CLI prints."""
    print("\n" + "="*85)
    print(f"{'Model / Architecture':<30} | {'F1 (Minority)':<15} | {'Precision':<15} | {'Recall':<15} | {'PR-AUC':<10}")
    print("="*85)
    for model, s in summary.items():
        print(f"{model:<30} | {s['f1_mean']:.4f} ± {s['f1_std']:.3f} | {s['precision_mean']:.4f} ± {s['precision_std']:.3f} | {s['recall_mean']:.4f} ± {s['recall_std']:.3f} | {s['pr_auc_mean']:.4f}")
    print("="*85)

    print("\n" + "="*80)
    print(" GNN TRAINING & COMPARATIVE BASELINES COMPLETED SUCCESSFULLY")
    print("="*80)
