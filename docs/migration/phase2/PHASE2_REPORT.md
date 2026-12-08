# Migration Phase 2: Dependency Separation (report)

**Approved:** 2026-11-15 ("DO IT"). **Pre-move commit:** `cc50e81902368e73d050f57fc3fe882262774981` (`.git/PHASE2_PRE_MOVE_COMMIT`).

## 1. Commits

| Commit | Content |
|---|---|
| `1bc4cc4` (2a) | Pure `git mv` of 6 files, all `R100`, 0 insertions / 0 deletions. Done first so that each split file keeps its history |
| 2b | Verbatim splits, import rewrites, shims, `__init__.py` files, the architecture test, this report |

### 2a moves

| From | To |
|---|---|
| `src/models.py` | `shared/models.py` |
| `src/graph_builder.py` | `shared/graph_builder.py` |
| `src/evaluate.py` | `shared/evaluate.py` |
| `src/feature_extractor.py` | `mode_b_bitcoin/feature_extractor.py` |
| `tests/test_pipeline.py` | `mode_a_elliptic/tests/test_pipeline.py` |
| `scripts/verify_deep_acceptance.py` | `mode_a_elliptic/verify_deep_acceptance.py` |

## 2. Verbatim splits (2b)

Whole top-level blocks were cut and pasted; no block was edited. An AST comparison against `1bc4cc4` proves it: **38 of 38 functions, classes and test methods exist exactly once afterwards, with an identical AST, and no new logic was added.**

| Unit | From | To |
|---|---|---|
| `HybridGCN`, `DirectedHybridGCN` | `shared/models.py` | `mode_a_elliptic/models.py` (Elliptic 93/72 dual encoders) |
| `filter_temporal_edges` | `shared/graph_builder.py` | `mode_a_elliptic/graph_builder.py` (timestep semantics) |
| `generate_latex_table` | `train_hybrid_gnn.py` | `shared/reporting.py` (used by both trainers) |
| `train_from_npz` | `train_hybrid_gnn.py` | `mode_b_bitcoin/experimental/train_npz.py` (**EXPERIMENTAL, not validated**, RB-05; per decision 4) |
| `set_seed` (the copy in baselines) | `mode_a_elliptic/baselines.py` | `shared/seeding.py` (needed by Mode B without importing Mode A) |
| `TestForensicHeuristics` (5 tests) + `test_derive_btc_parents_uncapped` | `mode_a_elliptic/tests/test_pipeline.py` | `mode_b_bitcoin/tests/test_heuristics.py::TestForensicHeuristics` |

What stays in `shared/`:

- `shared/models.py`: `SparseGCNLayer`, `DirectedSparseGCNLayer`, `SparseGCN`, `DirectedSparseGCN`, `TabularMLP`, `FocalLoss`, `create_loss_function`.
- `shared/graph_builder.py`: the normalized symmetric and directed adjacency builders.
- `shared/evaluate.py`: metrics and the threshold search.

`train_hybrid_gnn.py` remains at the repository root as the **legacy dual-mode CLI**. Its `main()` is unchanged. It imports `run_all_baselines` / `AppConfig` from Mode A and `train_from_npz` from `mode_b_bitcoin.experimental`, and re-exports its former public names. It lives outside both mode packages; the unified CLI is Phase 4.

## 3. Import rewrites (2b)

58 import statements in `mode_a_elliptic/` and `mode_b_bitcoin/` were rewritten mechanically from legacy paths (`src.*`, bare `tangle_heuristic_mapper` / `dust_attack` / `tangle_renderer` / `hybrid_feature_extractor`, `train_hybrid_gnn`) to package paths. No legacy import remains unmapped.

Two more edits:

- In `mode_a_elliptic/baselines.py`, `from shared.seeding import set_seed` was added.
- In `mode_a_elliptic/tests/test_pipeline.py`, the two Mode B import statements were removed. They were unused by the remaining Mode A tests (AST-verified) and moved with their tests to `mode_b_bitcoin/tests/test_heuristics.py`.

**`mode_b_bitcoin/feature_extractor.py`:** only the import statement was staged. Your excluded 178-D bridge edit remains **unstaged** in the working tree, identical line for line to `archive/patches/2026-11-15_feature_extractor_178D_bridge.patch` (76 added lines).

## 4. New files

- **`__init__.py`** in `shared/`, `mode_a_elliptic/`, `mode_b_bitcoin/` and `mode_b_bitcoin/experimental/`: docstrings stating each package's boundary rule.
- **Shims (logic-free):**
  - `src/models.py` and `src/graph_builder.py` are composite: they re-export the same objects from both of their new homes.
  - `src/evaluate.py`, `src/feature_extractor.py` and `scripts/verify_deep_acceptance.py` are aliases.

  Together with Phase 1 that makes 20 shims.
- **`tests/test_architecture.py`:** 5 static (AST) tests:
  - packages exist;
  - no cross-mode or legacy imports (including constant-string `import_module` / `run_module`);
  - Mode A uses no raw-UTXO identifiers;
  - Mode B references no Elliptic data paths;
  - shims define no functions or classes.

## 5. Verification

| Check | Result |
|---|---|
| Architecture test | **5/5 pass: zero violations** |
| `python -m pytest -q` | **34 passed, 5 failed.** The 34 pre-existing tests have **identical per-test outcomes** to the pre-migration baseline (29 passed, 5 failed), plus 5 new architecture tests that pass. The same 5 pre-existing failures: `test_project.py` ×3 (missing artifacts) and `test_mode_b_isolation.py` ×2 (stub CSV / overwritten NPZ; RB-14, Phase 3) |
| Syntax | The unparsable `.py` files are the same 4 as in the original snapshot `eac43d7`: `dev_investigation/full_training.py`, `dev_investigation/inventory_hashes.py`, `dev_investigation/tmp_audit_stats.py`, and `scratch/extract_pdf.py` (the excluded accidental edit). None introduced. Everything else passes `py_compile` |
| Golden outputs (`PYTHONHASHSEED=0`) | All 8 identical to pre-migration, **via both old and new import paths**: Mode B results, 29-D features, edges, D3 HTML; Mode A masks, scaler, scaled features, adjacency |
| Shim identity | 15/15 old names resolve to the identical objects at their new homes |
| Mode isolation (fresh interpreters) | Importing `mode_a_elliptic.baselines`, `.elliptic_integration`, `.ablations`, `mode_b_bitcoin.main`, `mode_b_bitcoin.experimental.train_npz` or `shared.models` loads **no module of the other mode and no legacy module** |
| Checkpoints | E1–E6 load **strictly** into the classes at their new paths (`shared.models.TabularMLP`, `mode_a_elliptic.models.HybridGCN`); the state dicts are identical |
| Old and new commands (`--help`) | `main.py`, `elliptic_integration.py`, `train_hybrid_gnn.py`, `tangle_renderer.py`, `tangle_heuristic_mapper.py`, `python -m mode_b_bitcoin.main` and `python -m mode_a_elliptic.elliptic_integration` all OK. No files created |
| Manifests | Data, checkpoints and `output/` unchanged |

## 6. Known limitations (recorded, not fixed)

- `mode_a_elliptic/ablations.py` still fails to import. This is RB-16, pre-existing; the missing `train_eval_directed_sparse_gcn` was never defined.
- The committed `scripts/run_full_elliptic_pipeline.py` imports `compute_forensic_flags`, which exists only in the **unstaged** bridge edit. It works in the current working tree but would fail on a clean checkout. This has been true since the baseline commit, because you excluded the bridge.
- Running a moved file **by its file path** (e.g. `python mode_a_elliptic/elliptic_integration.py`) is not supported, because the repo root is not on `sys.path`. Use `python -m mode_a_elliptic.<module>` or the old command. The modules' own `sys.path` lines were left untouched (no edits beyond imports).
- Deferred consolidations (they are duplicates, not bugs, and merging them would change code):
  - `mode_a_elliptic/temporal_split.py::set_seed` vs `shared/seeding.py::set_seed` (they differ in the cudnn flags);
  - `mode_b_bitcoin/feature_extractor.py` vs `mode_b_bitcoin/hybrid_feature_extractor.py` (semantically identical feature functions).
- Tests: `python -m unittest discover tests` now runs only the architecture tests. Use `python -m pytest -q`.
