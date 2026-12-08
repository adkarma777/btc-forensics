# Migration Phase 5: Documentation & Cleanup (report)

**Pre-change commit:** `1475723` (`.git/PHASE5_PRE_CHANGE_COMMIT`).

## 1. Moves (5a, `d0d2afd`): 46 × `git mv`, all `R100`

| From | To |
|---|---|
| `dev_investigation/` (incl. the untracked `SUSPICIOUS_TRANSACTION_DETECTION_AUDIT.md`, moved along and still untracked) | `archive/dev_investigation/` |
| `scratch/`, `check_elliptic.py`, `test_project.py`, `project_structure.txt` | `archive/…` |
| `scripts/run_full_elliptic_pipeline.py` | `archive/run_full_elliptic_pipeline.py` (depth 1, so its `PROJECT_ROOT` still resolves) |
| `AUDIT_REPORT.md`, `FINAL_VERIFICATION_REPORT.md`, `reports/` | `archive/historical_reports/` |
| `MODEL_ARCHITECTURE.md`, `EXPERIMENT_PROTOCOL.md`, `EXPLAINABILITY.md`, `DATASET_AUDIT.md` | `docs/mode_a/` |
| `TangleForensix_Documentation.md/.pdf` | `docs/mode_b/` |
| `PRESENTATION_MASTER_GUIDE.md`, `docs/BTxC_Forensix_Complete_Documentation.md`, `docs/create_complete_pdf.py` (it reads that `.md` from its own folder, so the two moved together), `Hybrid_Graph_ML_Bitcoin_Forensics_Master_Guide.pdf` | `docs/overview/` |
| `generate_{master,hybrid_gcn,execution_gnn}_pdf.py` | `docs/generators/` |
| `docs/migration/RESEARCH_BUGS_DEFERRED.md` | `docs/RESEARCH_BUG_LOG.md` |

The excluded accidental edits moved with their files and **remain unstaged**: `docs/mode_a/MODEL_ARCHITECTURE.md`, `archive/project_structure.txt`, `archive/scratch/extract_pdf.py`.

## 2. Edits (5b)

| File | Change |
|---|---|
| `README.md` | Rewritten for the new layout, CLI and research status. The unverified "Measured Baseline Results" table was **not** carried over (no artifact supports it) |
| `CLAUDE.md` | Sections 1–3 rewritten for the new layout; **section 4 (methodological invariants) kept verbatim**; new section 5 (repository rules) |
| `archive/historical_reports/README_pre_migration.md`, `CLAUDE_pre_migration.md` | Verbatim copies of the replaced files (byte-compared) |
| `archive/README.md` | Index with a justification for every archived item |
| `docs/RESEARCH_BUG_LOG.md` | Restructured to ID / severity / affected module (current path) / issue / impact / status / found. All 17 entries kept. RB-14 is Resolved; all others are Open |
| `docs/ARCHITECTURE_MIGRATION_PLAN.md` | Status set to EXECUTED; new **§0 "as executed and deviations"**. Sections A–I are kept unchanged as the historical proposal |
| `docs/migration/MIGRATION_LOG.md` | All commits, invariants and test history |
| `scripts/run_full_elliptic_pipeline.py` | Logic-free shim (`runpy.run_path`) so the old command still works; its docstring warns that the default `--output-dir` is the frozen `output/` |
| `pytest.ini` | `testpaths = tests mode_a_elliptic/tests mode_b_bitcoin/tests`, so the archived `test_project.py` is no longer collected |
| `mode_a_elliptic/verify_deep_acceptance.py` | The required-documents list was repointed to the moved docs (path strings only) |
| `mode_b_bitcoin/experimental/__init__.py`, `checkpoints/…/VALIDITY.md`, `data/README.md` | References to moved files updated (documentation strings only) |
| `experiments/` | The empty directory tree was removed (`rmdir`; it held no files) |

## 3. Verification

| Check | Result |
|---|---|
| `python -m pytest -q` | **49 passed, 0 failed**. None collected from `archive/`. The 51 → 49 change is the 2 passing smoke tests of the archived `test_project.py` (its 3 failing legacy-artifact checks also leave the count) |
| Commands (`--help`) | `main.py`, `elliptic_integration.py`, `train_hybrid_gnn.py`, `tangle_renderer.py`, `tangle_heuristic_mapper.py`, `scripts/run_full_elliptic_pipeline.py`, `python -m app.main`, `mode-a --help`, `mode-b --help`: all OK |
| Golden outputs | 8/8 identical via both new and legacy import paths |
| Manifests | `data/` and the frozen `output/` unchanged; the checkpoint hashes are checked by `tests/test_paths.py` (passing) |
| Syntax | Unparsable files: the same 4 as before the migration (now under `archive/`) |
| Paths in the new/updated docs | Every repo path referenced in `README.md`, `CLAUDE.md`, `archive/README.md`, `docs/RESEARCH_BUG_LOG.md`, `docs/migration/MIGRATION_LOG.md`, `data/README.md`, `VALIDITY.md` and `archive/patches/README.md` resolves (one stale reference in `data/README.md` was found and fixed) |
| `git diff --stat` | 5a: renames only; 5b: only the files listed in section 2 |

## 4. Remaining (not changed; recorded)

- The 21 compatibility shims are **kept** (legacy commands are still documented and used). Removing them is a separate decision.
- Historical documents (`docs/mode_a/*`, `docs/overview/*`, `archive/historical_reports/*`, the Phase 0–4 reports) still use their original paths and claims; they are records. The claim-level corrections are tracked as RB-12.
- `docs/generators/generate_execution_gnn_pdf.py` writes into `output/` if run. `archive/run_full_elliptic_pipeline.py` overwrites `output/` with its defaults. Neither was run.
- Untracked and left untouched: the root `btc_transactions.csv` stub, `scripts/tmp_load_elliptic.py`, `scripts/tmp_validate_elliptic.py`, `archive/dev_investigation/SUSPICIOUS_TRANSACTION_DETECTION_AUDIT.md`.
