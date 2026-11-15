# Migration Phase 1: Structural Separation (report)

**Plan:** `PHASE1_MOVE_PLAN.md` (approved 2026-11-15: two commits; outputs/ + checkpoints/; legacy script tracked; CRLF fix first).

## 1. Commits on `migration/two-module-layout`

| Commit | Subject | Content |
|---|---|---|
| `dcf1e21` | chore: establish pre-migration baseline | (previous step) |
| `31ce288` | fix(data): store dataset CSVs byte-for-byte | `.gitattributes` (`data/**/*.csv -text`). `btc_presentation.csv` / `btc_presentation174.csv` blobs are now identical to the originals at `2174024` (`92dab2ba…`, `c67213dd…`) |
| `ce1e5ca` | chore: track legacy run_full_elliptic_pipeline.py unchanged | Same blob as snapshot `eac43d7`. **Pre-move commit** (`.git/PHASE1_PRE_MOVE_COMMIT`) |
| **1a** | refactor(phase1a): move single-mode files | 19 × `git mv`, all `R100`, 0 insertions / 0 deletions |
| **1b** | refactor(phase1b): add compatibility shims | 15 shims at the old paths, plus this report, the plan and bug-log entries RB-15…RB-17 |

## 2. Moved files (1a)

`src/config.py`, `src/data_loader.py`, `src/temporal_split.py`, `src/baselines.py`, `src/ablations.py` and `src/explain.py` moved to `mode_a_elliptic/` under the same names. The remaining 13 moves:

| From | To |
|---|---|
| `elliptic_integration.py` | `mode_a_elliptic/elliptic_integration.py` |
| `scripts/audit_dataset.py` | `mode_a_elliptic/audit_dataset.py` |
| `scripts/verify_adversarial_leakage.py` | `mode_a_elliptic/verify_adversarial_leakage.py` |
| `tests/test_temporal_leakage.py` | `mode_a_elliptic/tests/test_temporal_leakage.py` |
| `tests/test_models.py` | `mode_a_elliptic/tests/test_models.py` |
| `tests/test_explainability.py` | `mode_a_elliptic/tests/test_explainability.py` |
| `tangle_heuristic_mapper.py` | `mode_b_bitcoin/tangle_heuristic_mapper.py` |
| `dust_attack.py` | `mode_b_bitcoin/dust_attack.py` |
| `tangle_renderer.py` | `mode_b_bitcoin/tangle_renderer.py` |
| `hybrid_feature_extractor.py` | `mode_b_bitcoin/hybrid_feature_extractor.py` |
| `main.py` | `mode_b_bitcoin/main.py` |
| `generate_presentation_dataset.py` | `mode_b_bitcoin/generate_presentation_dataset.py` |
| `tests/test_mode_b_isolation.py` | `mode_b_bitcoin/tests/test_mode_b_isolation.py` |

No moved file was edited, and no `__init__.py` was created. Both packages are PEP 420 namespace packages. `shared/` and `app/` were not created, because nothing moves into them yet.

## 3. Shims (1b)

There are 15 files at the old paths:

- `src/{config,data_loader,temporal_split,baselines,ablations,explain}.py`
- `elliptic_integration.py`
- `scripts/{audit_dataset,verify_adversarial_leakage}.py`
- `tangle_heuristic_mapper.py`, `dust_attack.py`, `tangle_renderer.py`, `hybrid_feature_extractor.py`, `main.py`, `generate_presentation_dataset.py`

Each one aliases the old module name to the moved module (`sys.modules`), or forwards `python <old>.py` to it via `runpy`. They contain no logic.

## 4. Verification

| Check | Result |
|---|---|
| 1a contains only renames | 19 × `R100`; `git show --stat`: 0 insertions, 0 deletions |
| `py_compile` | All 19 moved files and all 15 shims OK |
| `python -m pytest -q` | **29 passed, 5 failed**. The **same 34 test IDs with the same outcomes** as at the pre-move commit. Failures: `test_project.py` ×3 (missing artifacts) and `test_mode_b_isolation.py` ×2 (stub CSV / overwritten NPZ, RB-14). **No regression from the migration** |
| Module identity (old name `is` new module) | 14 of 14 importable shims: SAME, and private names are reachable (`_derive_btc_parents`). `src.ablations` cannot be checked because it **fails to import at the pre-move commit too** (RB-16, pre-existing) |
| Golden outputs (in memory, `PYTHONHASHSEED=0`) | Identical before and after for all 8: Mode B heuristic results, 29-D feature matrix, edge index, **D3 HTML** (front-end unchanged), Mode A masks, scaler, scaled features, adjacency. Without a fixed hash seed the D3 HTML differs between *any* two runs (RB-15, pre-existing) |
| Old commands (`--help` only) | `main.py`, `elliptic_integration.py`, `train_hybrid_gnn.py`, `tangle_renderer.py`, `tangle_heuristic_mapper.py`: exit 0. `python -m mode_b_bitcoin.main --help` also works. No files were created |
| Datasets / checkpoints / `output/` | `data/MANIFEST.sha256`, `checkpoints_manifest.sha256` and `output_manifest.sha256` all verify |
| Architecture scan (informational) | 1 cross-mode import inside the new packages: `mode_b_bitcoin/tests/test_mode_b_isolation.py:26` → `train_hybrid_gnn` (mixed). The other mixed references are in files intentionally left in place (`src/feature_extractor.py`, `train_hybrid_gnn.py`, `tests/test_pipeline.py`, `scripts/verify_deep_acceptance.py`, `scripts/run_full_elliptic_pipeline.py`). Mode A modules still import the unsplit `src.models` / `src.graph_builder` / `src.evaluate`. All are for Phase 2 |

### Incident during verification (no data affected)

The identity check imported `generate_presentation_dataset`. That module has no `__main__` guard (RB-17, pre-existing), so the import **wrote a new file `btc_presentation.csv` at the repo root** (41,887 B, newly generated, blob `02074fd7…`).

- That path was empty: its deletion was committed in the baseline. **Nothing was overwritten**, and no other file was written (checked by mtime).
- Manifests verified afterwards.
- The stray file was moved out of the repository, not deleted, to `C:\Users\advis\AppData\Local\Temp\claude\72cc691f194825e1\26971449-eb2e-4788-b381-7bc7b6645df6\scratchpad\ACCIDENTAL_btc_presentation_generated_2026-11-15_1245.csv`.
- Cause: the side-effect pre-check covered other modules but not this one.

## 5. Command changes

- **Tests:** use `python -m pytest -q` from the repo root. `python -m unittest discover tests` now finds only `tests/test_pipeline.py`.
- **All other old commands are unchanged**, via the shims. The new module forms also work: `python -m mode_a_elliptic.<module>` and `python -m mode_b_bitcoin.<module>`.

## 6. Not changed in Phase 1

- Algorithms, hyperparameters, splits, configs (`configs/default.yaml` stays in place), datasets, checkpoints and `output/`.
- Front-end HTML/CSS/JS (embedded in `tangle_renderer.py`, byte-identical move).
- The unstaged excluded edits (`MODEL_ARCHITECTURE.md`, `project_structure.txt`, `scratch/extract_pdf.py`, `src/feature_extractor.py`) and the untracked files (`btc_transactions.csv` stub, `scripts/tmp_*.py`, `dev_investigation/SUSPICIOUS_TRANSACTION_DETECTION_AUDIT.md`).
