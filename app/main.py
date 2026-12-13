"""
app/main.py
-----------
Unified BTxC Forensix command line (migration Phase 4).

    python -m app.main                         # overview of both modes
    python -m app.main mode-a                  # list Mode A commands
    python -m app.main mode-a train --help     # help of one command
    python -m app.main mode-b analyze --input data/mode_b/synthetic/btc_transactions.csv

Design:
  * Dispatch only. Each command runs an existing module as `__main__` (exactly like
    `python -m <module>`), with the remaining arguments forwarded unchanged.
  * Mode isolation. This file imports neither mode. The chosen module is imported only when the
    command runs, so selecting a Mode A command never imports Mode B, and vice versa.
  * Safety. Commands whose module has no argument parser (it would start running) are marked
    `parses_args=False`; `--help` on them prints the description here and never runs them.
"""

from __future__ import annotations

import os
import runpy
import sys
from typing import Dict, List, NamedTuple, Optional

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)


class Command(NamedTuple):
    module: str
    summary: str
    parses_args: bool = True


MODES: Dict[str, Dict[str, object]] = {
    "mode-a": {
        "title": "Mode A: Elliptic AML graph machine learning",
        "data": "Elliptic CSVs in data/elliptic_bitcoin_dataset/ (labels 1=illicit, 2=licit, unknown). "
                "No raw-UTXO data is used. Results go to outputs/mode_a/.",
        "commands": {
            "train": Command("mode_a_elliptic.train",
                             "Multi-seed benchmark: LR, RF, MLP, SparseGCN, HybridGCN, DirectedHybridGCN "
                             "(TRAINS MODELS; long-running)."),
            "experiment-grid": Command("mode_a_elliptic.experiment_grid",
                                       "Milestone M1: feature-matched multi-seed benchmark with provenance -> "
                                       "outputs/mode_a/runs/<run_id>/ (TRAINS MODELS; long-running)."),
            "m2-tune": Command("mode_a_elliptic.m2.tune",
                               "Milestone M2: validation-only tuning, equal budget, test labels masked -> "
                               "outputs/mode_a/runs/m2_tune_<id>/ (TRAINS MODELS; long-running)."),
            "m2-final": Command("mode_a_elliptic.m2.final",
                                "Milestone M2: final evaluation of the committed lock file; saves checkpoints "
                                "(TRAINS MODELS; long-running)."),
            "m2-reproduce": Command("mode_a_elliptic.m2.reproduce",
                                    "Milestone M2: reload / retrain / M1 reproducibility checks (reload|retrain|m1)."),
            "m2-stats": Command("mode_a_elliptic.m2.stats",
                                "Milestone M2: statistics and per-timestep analysis of an M2 final run (evaluation only)."),
            "m3": Command("mode_a_elliptic.m3.run",
                          "Milestone M3: 8 structural pattern features (explore|final|verify|stats); final TRAINS MODELS."),
            "m4": Command("mode_a_elliptic.m4.ensemble",
                          "Milestone M4: score-level ensembles of saved M2 predictions + statistics (no training)."),
            "m5": Command("mode_a_elliptic.m5.run",
                          "Milestone M5: Advanced HybridGCN (tune|include|side|lock|final|verify|stats); TRAINS MODELS."),
            "m8": Command("mode_a_elliptic.m8.run",
                          "Milestone M8: forensic motif features + re-tuning (explore|tune|lock|final|verify|stats); TRAINS MODELS."),
            "m9": Command("mode_a_elliptic.m9.run",
                          "Milestone M9: Mode A + Mode B fusion on leakage-screened inputs "
                          "(verify-data|tune|lock|final|verify|stats); TRAINS MODELS."),
            "m10": Command("mode_a_elliptic.m10.run",
                           "Milestone M10: gradient boosting + within-timestep graph features on leakage-screened inputs "
                           "(tune|lock|final|verify|stats); TRAINS MODELS."),
            "m11": Command("mode_a_elliptic.m11.run",
                           "Milestone M11: causal address taint (cross-timestep address links, label-derived) on leakage-screened inputs "
                           "(verify-data|tune|lock|final|verify|stats); TRAINS MODELS."),
            "integrate": Command("mode_a_elliptic.elliptic_integration",
                                 "Elliptic benchmark with transaction-level predictions and explanations (TRAINS MODELS)."),
            "ablate": Command("mode_a_elliptic.ablations",
                              "Exploratory feature/graph ablations A-G (untuned M1 defaults; not a benchmark; RB-16 fixed)."),
            "audit-data": Command("mode_a_elliptic.audit_dataset",
                                  "Audit the Elliptic dataset and write outputs/mode_a/dataset_statistics.json. "
                                  "Usage: audit-data [DATA_DIR].", parses_args=False),
            "verify-leakage": Command("mode_a_elliptic.verify_adversarial_leakage",
                                      "Adversarial temporal-leakage suite on SYNTHETIC data (trains small models).",
                                      parses_args=False),
            "verify-acceptance": Command("mode_a_elliptic.verify_deep_acceptance",
                                         "Deep acceptance checks; requires prior Mode A outputs.", parses_args=False),
        },
    },
    "mode-b": {
        "title": "Mode B: raw Bitcoin UTXO forensics (rule-based heuristics + D3.js visualization)",
        "data": "Raw transaction CSV (transaction_id, input/output addresses and values); default "
                "data/mode_b/synthetic/ (SYNTHETIC data, see data/README.md). Never uses Elliptic "
                "data or labels. Results go to outputs/mode_b/.",
        "commands": {
            "analyze": Command("mode_b_bitcoin.main",
                               "Full pipeline: heuristics + DSU clustering -> results JSON -> D3.js dashboard -> 29-D features/NPZ."),
            "heuristics": Command("mode_b_bitcoin.tangle_heuristic_mapper", "Heuristics and clustering only -> results JSON."),
            "render": Command("mode_b_bitcoin.tangle_renderer", "Render a results JSON into the D3.js dashboard HTML."),
            "features": Command("mode_b_bitcoin.hybrid_feature_extractor", "Extract the 29-D feature CSV and graph NPZ."),
            "make-demo-data": Command("mode_b_bitcoin.generate_presentation_dataset",
                                      "Generate a SYNTHETIC demo CSV (default outputs/mode_b/btc_presentation.csv)."),
            "train-npz": Command("mode_b_bitcoin.experimental.train_npz",
                                 "EXPERIMENTAL: SparseGCN imitating the heuristic label from raw columns; not detection (RB-05)."),
        },
    },
}

_HELP = {"-h", "--help"}


def _overview() -> str:
    lines = ["BTxC Forensix: select a mode.", "", "usage: python -m app.main {mode-a,mode-b} <command> [args...]", ""]
    for mode, spec in MODES.items():
        lines += [f"  {mode:8s} {spec['title']}", f"           data: {spec['data']}", ""]
    lines.append("Run `python -m app.main <mode>` to list its commands.")
    return "\n".join(lines)


def _mode_help(mode: str) -> str:
    spec = MODES[mode]
    lines = [spec["title"], f"data: {spec['data']}", "", f"usage: python -m app.main {mode} <command> [args...]", "", "commands:"]
    for name, cmd in spec["commands"].items():
        lines.append(f"  {name:18s} {cmd.summary}")
    lines += ["", f"Run `python -m app.main {mode} <command> --help` for a command's options."]
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in _HELP:
        print(_overview())
        return 0
    mode = argv[0]
    if mode not in MODES:
        print(f"error: unknown mode {mode!r}\n\n{_overview()}", file=sys.stderr)
        return 2
    commands = MODES[mode]["commands"]
    if len(argv) < 2 or argv[1] in _HELP:
        print(_mode_help(mode))
        return 0
    name, rest = argv[1], argv[2:]
    if name not in commands:
        print(f"error: unknown {mode} command {name!r}\n\n{_mode_help(mode)}", file=sys.stderr)
        return 2
    cmd = commands[name]
    if not cmd.parses_args and any(a in _HELP for a in rest):
        print(f"{mode} {name}: {cmd.summary}\n(module {cmd.module}; it has no option parser, so --help does not run it)")
        return 0
    sys.argv = [f"app.main {mode} {name}"] + rest
    runpy.run_module(cmd.module, run_name="__main__", alter_sys=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
