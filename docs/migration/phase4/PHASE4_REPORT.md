# Migration Phase 4: Unified CLI (report)

**Pre-change commit:** `d6c40d0` (`.git/PHASE4_PRE_CHANGE_COMMIT`). Executed without a per-phase approval stop, per the user's instruction (2026-11-15).

## 1. Added

| File | Purpose |
|---|---|
| `app/__init__.py`, `app/main.py` | `python -m app.main {mode-a,mode-b} <command> [args…]`. Dispatch only: runs the chosen module as `__main__` via `runpy`, forwarding the arguments unchanged. It **statically imports neither mode** |
| `mode_a_elliptic/train.py` | Single-mode Mode A CLI: the Mode A branch of `train_hybrid_gnn.py` (same arguments, defaults and calls; `--elliptic` is accepted for compatibility) |
| `main()` in `mode_b_bitcoin/experimental/train_npz.py` | Single-mode EXPERIMENTAL Mode B CLI: the `--npz` branch of `train_hybrid_gnn.py` (same calls and the same outputs/mode_b defaults) |
| `print_results_summary()` in `shared/reporting.py` | The console results table, a **byte-identical** copy of the last 9 lines of the legacy `train_hybrid_gnn.main()` |
| `tests/test_app_cli.py` (8 tests); `tests/test_architecture.py` now also covers `app/` | See section 3 |

`train_hybrid_gnn.py` (the legacy dual-mode CLI) was **not modified**. Its old commands keep working.

## 2. Commands

| Mode | Command | Module | Notes |
|---|---|---|---|
| mode-a | `train` | `mode_a_elliptic.train` | trains models (long-running) |
| mode-a | `integrate` | `mode_a_elliptic.elliptic_integration` | trains models |
| mode-a | `ablate` | `mode_a_elliptic.ablations` | **known broken** (RB-16, pre-existing) |
| mode-a | `audit-data` | `mode_a_elliptic.audit_dataset` | no option parser: `--help` is answered by the CLI and never runs it |
| mode-a | `verify-leakage` | `mode_a_elliptic.verify_adversarial_leakage` | synthetic data; no option parser (same `--help` protection) |
| mode-a | `verify-acceptance` | `mode_a_elliptic.verify_deep_acceptance` | needs prior Mode A outputs; no option parser |
| mode-b | `analyze` | `mode_b_bitcoin.main` | full forensic pipeline + D3 dashboard |
| mode-b | `heuristics` / `render` / `features` | mapper / renderer / feature extractor | |
| mode-b | `make-demo-data` | `mode_b_bitcoin.generate_presentation_dataset` | synthetic CSV |
| mode-b | `train-npz` | `mode_b_bitcoin.experimental.train_npz` | **EXPERIMENTAL, not validated** (RB-05) |

## 3. Verification

| Check | Result |
|---|---|
| `python -m pytest -q` | **51 passed, 3 failed** (only the legacy `test_project.py` artifact checks; archived in Phase 5) |
| `python -m app.main`, `mode-a --help`, `mode-b --help` | exit 0 |
| Mode isolation (`python -X importtime`, fresh interpreter) | `mode-a train/integrate --help` imports **no** `mode_b_bitcoin` module and not `train_hybrid_gnn`; `mode-b analyze/train-npz --help` imports **no** `mode_a_elliptic` module. A real `mode-b analyze` run imported 0 Mode A modules |
| Equivalence with the legacy CLI (training mocked; nothing trained) | `mode_a_elliptic.train` vs `train_hybrid_gnn.py --elliptic`: identical `run_all_baselines` arguments, identical effective config, identical LaTeX table, JSON and console output. `train_npz.main` vs `train_hybrid_gnn.py --npz`: identical `train_from_npz` call and output paths |
| `--help` safety | `audit-data`, `verify-leakage` and `verify-acceptance` with `--help` print a description and **do not run** |
| Mode B end-to-end via the CLI (`mode-b analyze`; heuristics only, no training) | wrote only `outputs/mode_b/*`; legacy `output/` unchanged |
| Golden outputs | 8/8 identical |

The Phase-4 gate as literally written ("`mode-a train` runs") was **not executed**, because it trains six model families over several seeds on the real dataset, and training is out of scope during the migration. Its wiring is verified by the mocked equivalence test and the `--help`/import checks above.
