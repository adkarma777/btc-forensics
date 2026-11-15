# BTxC Forensix — Architecture Migration Plan

**Status:** **EXECUTED** on branch `migration/two-module-layout` (2026-11-15). Section 0 records the layout as built and every deviation from this proposal. Sections A–I below are the original proposal, kept unchanged as a record (their "current structure" describes the pre-migration repository).  
**Prepared:** 2026-11-15, on branch `feature/unified-btxc-forensics` (HEAD `2174024`, with a large staged/unstaged working tree).  
**Companion document:** `docs/CLAUDE_PROJECT_UNDERSTANDING.md` (the discovery audit; its findings are referenced here rather than repeated).  
**Execution log:** `docs/migration/MIGRATION_LOG.md` (commits) and `docs/migration/phase*/PHASE*_REPORT.md`.

## 0. As-executed layout and deviations from the proposal

The executed phases followed the user's later specification: 0 baseline, 1 structural separation, 2 dependency separation, 3 data and artifact isolation, 4 unified CLI, 5 documentation and cleanup. The layout as built is described in `README.md` ("Repository layout").

| Topic | Proposed (sections C/F below) | Executed | Reason |
|---|---|---|---|
| Package depth | Sub-packages (`data/`, `graph/`, `models/`, `benchmark/`, `heuristics/`, `shared/nn/`, …) | **Flat** packages. Only `tests/`, `configs/` and `mode_b_bitcoin/experimental/` are sub-folders; **file names unchanged** | User rule: "adjust sub-folders only when forced; do not create empty packages". Unchanged names kept the moves pure (`R100`) |
| Shared module names | `metrics.py`, `nn/layers.py`, `nn/losses.py`, `graph/sparse_adjacency.py`, `paths.py` | `shared/evaluate.py`, `shared/models.py`, `shared/graph_builder.py`, `shared/reporting.py`, `shared/seeding.py`. **No `paths.py` / run-id directories** | Original names kept. Outputs are namespaced per mode (`outputs/mode_a|mode_b/`), but files with the same name overwrite earlier runs *within* that namespace (not across modes, and never in `output/`) |
| CLI | `app/btxc.py` | `app/main.py` (`python -m app.main …`) | User specification |
| E1–E6 checkpoints | `archive/dev_investigation/…` | `checkpoints/mode_a/historical/run_20261103_121836/` + `VALIDITY.md` | User decision (Phase 3) |
| Elliptic data | optionally `data/mode_a/…` | stays at `data/elliptic_bitcoin_dataset/` | User decision 2 |
| Mode B CSVs | `data/mode_b/raw/` | `data/mode_b/synthetic/` | Address checksums show they are synthetic (RB-13) |
| Legacy `output/` | freeze / optionally relocate | **frozen in place**; SHA-256 checked by `tests/test_paths.py` | User decision 3 |
| Compatibility shims | removed in Phase 5 | **kept** (20 logic-free shims + 1 for the archived legacy pipeline) | Legacy commands are still documented and in use; removal needs a separate decision |
| `pyproject.toml` | add | not added | Not needed: everything runs from the repo root via `python -m`; `requirements.txt` was added in Phase 0 |
| `test_project.py` | archive or replace | archived; `pytest.ini` restricts collection to the active suites | It checked artifacts that never existed |
| Bug fixes | out of scope | out of scope. All issues are logged in `docs/RESEARCH_BUG_LOG.md` (RB-01…RB-17); only RB-14 (a test-data path) was resolved | Migration rule |

**Goal:** one BTxC Forensix project made of two independent modules.

- **Mode A** (Elliptic graph ML) and **Mode B** (raw Bitcoin UTXO forensics) each own their own data, features, models, results and tests.
- A thin `shared/` package holds only infrastructure that both modes genuinely reuse.
- A single `app/` entry point lets the user select a mode.
- Nothing from the existing research work (checkpoints, datasets, historical results, documents) is lost.

### Guiding principles

1. **Move before modify.** Relocate files using `git mv` (which preserves history) in phases that leave behavior unchanged. Code splits and fixes come later, as separate approved steps.
2. **No destructive operations.** Obsolete material goes to `archive/`; it is never deleted. Legacy outputs are frozen in place.
3. **Hard module boundaries, enforced by tests:**
   - `mode_a_elliptic` never imports `mode_b_bitcoin`, and the reverse is also true.
   - `shared` imports neither mode.
4. **Namespaced outputs.** Each mode writes only under its own `outputs/mode_*/<run_id>/` directory.
5. **Bug fixes are out of scope for this migration.** Behavior is preserved, including known bugs, so that the move can be verified. Fixes follow as separate milestones. The single exception is a safety neutralization of `cleanup_artifacts.py`; see Phase 0.

---

## A. Current Repository Structure (VERIFIED)

```
btc-forensics/
├── CLAUDE.md  README.md  project_structure.txt  .gitignore (ignores output/)
├── AUDIT_REPORT.md  DATASET_AUDIT.md  EXPERIMENT_PROTOCOL.md  EXPLAINABILITY.md
├── FINAL_VERIFICATION_REPORT.md  MODEL_ARCHITECTURE.md  PRESENTATION_MASTER_GUIDE.md
├── TangleForensix_Documentation.md/.pdf  Hybrid_Graph_ML_Bitcoin_Forensics_Master_Guide.pdf
├── main.py                      # Mode B pipeline entry
├── train_hybrid_gnn.py          # Mode A (--elliptic) AND Mode B (--npz) training entry
├── elliptic_integration.py      # Mode A benchmark + explanation export
├── tangle_heuristic_mapper.py   # Mode B heuristics, DSU, CSV loader, JSON writer
├── dust_attack.py               # Mode B dust detector
├── tangle_renderer.py           # Mode B D3.js renderer
├── hybrid_feature_extractor.py  # Mode B 29-D extractor (used by main.py)
├── generate_presentation_dataset.py   # Mode B synthetic CSV generator
├── generate_master_pdf.py  generate_hybrid_gcn_pdf.py  generate_execution_gnn_pdf.py
├── check_elliptic.py  test_project.py
├── btc_transactions.csv         # UNTRACKED, corrupted 112-byte stub (the real one is staged as deleted)
├── archive (1).zip              # UNTRACKED, original Elliptic Kaggle archive (153 MB)
├── configs/default.yaml
├── data/elliptic_bitcoin_dataset/   # UNTRACKED, real Elliptic CSVs (≈697 MB)
├── src/                         # mostly Mode A, but feature_extractor.py is Mode B
│   ├── __init__.py config.py data_loader.py temporal_split.py graph_builder.py
│   ├── models.py evaluate.py baselines.py ablations.py explain.py feature_extractor.py
├── tests/                       # mixed A/B: test_pipeline.py contains both
│   ├── test_temporal_leakage.py test_models.py test_explainability.py
│   ├── test_pipeline.py test_mode_b_isolation.py
├── scripts/
│   ├── audit_dataset.py verify_adversarial_leakage.py verify_deep_acceptance.py
│   ├── cleanup_artifacts.py     # DANGEROUS: recursively deletes *.csv/*.json/*.npz/...
│   ├── run_full_elliptic_pipeline.py   # UNTRACKED; mixes Mode A + Mode B (invalid)
│   ├── tmp_load_elliptic.py  tmp_validate_elliptic.py   # UNTRACKED
├── dev_investigation/           # E1–E6 grid, checkpoints, inspection scripts, adapters
│   ├── full_training.py pretraining_validation.py synthetic_experiments.py
│   ├── checkpoint_validation.py inspect_*.py tmp_*.py inventory_hashes.py
│   ├── adapters/raw_btc_adapter.py   # imports a non-existent dev_investigation.provenance
│   ├── common/schemas.py
│   ├── training_runs/run_20261103_121836/E1..E6_best.ckpt
│   ├── *.md (3 reports, 1 untracked)
├── docs/  BTxC_Forensix_Complete_Documentation.md  create_complete_pdf.py
│          CLAUDE_PROJECT_UNDERSTANDING.md  ARCHITECTURE_MIGRATION_PLAN.md
├── reports/  experimental_results.md feature_audit.md leakage_audit.md
│             limitations_and_future_work.md research_audit.md
├── experiments/{ablations,configs,metrics,predictions}/   # all EMPTY
├── output/                      # gitignored; legacy artifacts from run_full_elliptic_pipeline.py
│   └── btc_dashboard.html btc_results.json hybrid_features.csv(933 MB) hybrid_graph.npz
└── scratch/ extract_pdf.py extract_pdf2.py   # extract_pdf.py has a syntax error on line 1
```

Other notes:

- There is no `requirements.txt`, `pyproject.toml` or `setup.py`. `full_training.py` refers to a `requirements.txt` that does not exist.
- Every package is imported through `sys.path.insert(0, root)` hacks or by running from the repo root.

---

## B. File-by-File Classification

**Legend.**

- **Target module:** A = `mode_a_elliptic`, B = `mode_b_bitcoin`, S = `shared`, APP = `app`, DOC = `docs`, ARC = `archive`.
- **Action:** `mv` = move unchanged; `split` = later code split (Phase 4); `freeze` = leave in place, untouched.

### B.1 Root-level source

| File | Belongs to | Purpose | Target | Action | Notes |
|---|---|---|---|---|---|
| `main.py` | B | Heuristics → JSON → D3 HTML → 29-D CSV/NPZ | `mode_b_bitcoin/pipeline.py` | mv | Defaults point into `output/`; repoint to `outputs/mode_b/` in Phase 3 |
| `tangle_heuristic_mapper.py` | B | Alg 1–4, sweep, wash, peel, double-spend proxy, double-tagging, CSV loader, JSON writer | `mode_b_bitcoin/heuristics/mapper.py` | mv | Core of Mode B. Has unstaged edits (preserve them) |
| `dust_attack.py` | B | Dust attack / linkage | `mode_b_bitcoin/heuristics/dust.py` | mv | Imported by the mapper |
| `tangle_renderer.py` | B | D3.js v7 GUI (`build_html`) | `mode_b_bitcoin/visualization/renderer.py` | mv | **Preserve as-is.** Loads `https://d3js.org/d3.v7.min.js` |
| `hybrid_feature_extractor.py` | B | 29-D extractor + CSV/NPZ export | `mode_b_bitcoin/features/extractor.py` | mv | Canonical Mode B extractor; see the duplicate note in D.3 |
| `generate_presentation_dataset.py` | B | Synthetic demo CSV generator | `mode_b_bitcoin/tools/generate_presentation_dataset.py` | mv | Its output must be labelled synthetic |
| `train_hybrid_gnn.py` | A + B (mixed) | `--elliptic` → `run_all_baselines`; `--npz` → `train_from_npz` | Mode A part → `mode_a_elliptic/train.py`; `train_from_npz` → `mode_b_bitcoin/ml/train_npz.py` | split | `generate_latex_table` is used by both; goes to `shared/reporting.py`. A root shim is kept temporarily (F.4) |
| `elliptic_integration.py` | A | Elliptic benchmark + explanations | `mode_a_elliptic/integration.py` | mv | Defaults point into `output/elliptic_*` |
| `check_elliptic.py` | A (ad hoc) | Quick dataset check | `archive/scripts_adhoc/` | mv | Superseded by `scripts/audit_dataset.py` |
| `test_project.py` | mixed | Artifact-existence checks | `archive/legacy_tests/` | mv | Asserts on artifacts that never existed. Replaced by per-mode smoke tests (section I) |
| `generate_master_pdf.py`, `generate_hybrid_gcn_pdf.py`, `generate_execution_gnn_pdf.py` | DOC | ReportLab PDF generators (content hard-coded) | `docs/generators/` | mv | Contain historical, unverified claims. Keep them, but don't treat them as sources of truth |

### B.2 `src/`

| File | Belongs to | Target | Action | Notes |
|---|---|---|---|---|
| `src/__init__.py` | A | `mode_a_elliptic/__init__.py` | mv | |
| `src/config.py` | A | `mode_a_elliptic/config.py` | mv | Elliptic paths, temporal split, `in_dim: 166` (incorrect; fixing it is out of scope) |
| `src/data_loader.py` | A | `mode_a_elliptic/data/loader.py` | mv | Path fallback for `data/elliptic` ↔ `data/elliptic_bitcoin_dataset` |
| `src/temporal_split.py` | A | `mode_a_elliptic/data/temporal_split.py` | mv | Also contains a `set_seed` copy, which later moves to `shared/seeding.py` |
| `src/graph_builder.py` | S + A | `build_sparse_normalized_laplacian`, `_normalize_sparse_adjacency`, `build_directed_sparse_laplacians` → `shared/graph/sparse_adjacency.py`; `filter_temporal_edges` → `mode_a_elliptic/graph/temporal.py` | split | The generic normalization is used by both modes. Temporal (timestep) filtering is Elliptic-specific |
| `src/models.py` | S + A | `SparseGCNLayer`, `DirectedSparseGCNLayer`, `SparseGCN`, `DirectedSparseGCN`, `TabularMLP` → `shared/nn/layers.py`; `FocalLoss`, `create_loss_function` → `shared/nn/losses.py`; `HybridGCN`, `DirectedHybridGCN` → `mode_a_elliptic/models/hybrid.py` | split (Phase 4). Phase 1 moves the whole file to Mode A | HybridGCN's 93/72 local/aggregated split is Elliptic semantics, so it belongs to Mode A. Mode B uses `SparseGCN` + `FocalLoss` |
| `src/evaluate.py` | S | `shared/metrics.py` | mv | Generic binary-classification metrics plus the validation-threshold search, used by both modes |
| `src/baselines.py` | A | `mode_a_elliptic/benchmark/baselines.py` | mv | Production Mode A runner. Its `set_seed` copy later moves to `shared/seeding.py` |
| `src/ablations.py` | A | `mode_a_elliptic/benchmark/ablations.py` | mv | |
| `src/explain.py` | A (generic core) | `mode_a_elliptic/explain/` | mv | IG/saliency are model-agnostic, but the docket text is Elliptic-oriented. Keep it in A until Mode B needs it (no speculative sharing) |
| `src/feature_extractor.py` | **B, misplaced in A's namespace** | `FEATURE_DICTIONARY`, `compute_*`, `extract_hybrid_dataset_from_raw` → merge into `mode_b_bitcoin/features/`; `compute_forensic_flags`, `build_hybrid_feature_matrix` → `archive/invalid_bridges/` | split | Imports `tangle_heuristic_mapper`, which today couples `src` to Mode B. The two bridge functions produce the invalid 178-D Elliptic + pseudo-UTXO matrix (rule 12) |

### B.3 `tests/`

| File | Target | Action | Notes |
|---|---|---|---|
| `tests/test_temporal_leakage.py` | `mode_a_elliptic/tests/` | mv | |
| `tests/test_models.py` | `mode_a_elliptic/tests/` (HybridGCN) + `shared/tests/` (focal, layers) | mv, split later | |
| `tests/test_explainability.py` | `mode_a_elliptic/tests/` | mv | |
| `tests/test_pipeline.py` | **split:** Elliptic loader/split/laplacian/GCN tests → `mode_a_elliptic/tests/test_pipeline_a.py`; Alg 1–4, sweep/wash, `_derive_btc_parents`, 29-D dictionary → `mode_b_bitcoin/tests/test_heuristics.py`; focal/laplacian → `shared/tests/` | split | Today a single file imports both modes |
| `tests/test_mode_b_isolation.py` | `mode_b_bitcoin/tests/` | mv | Currently failing (corrupted CSV, overwritten NPZ). It will pass once Mode B data is restored and outputs are namespaced |

### B.4 `scripts/`

| File | Target | Action | Notes |
|---|---|---|---|
| `scripts/audit_dataset.py` | `mode_a_elliptic/scripts/audit_dataset.py` | mv | Writes `experiments/dataset_statistics.json` → repoint to `outputs/mode_a/` |
| `scripts/verify_adversarial_leakage.py` | `mode_a_elliptic/scripts/` | mv | Synthetic. Keep, but don't count it as production verification |
| `scripts/verify_deep_acceptance.py` | `mode_a_elliptic/scripts/` | mv | Checks artifacts of **both** modes; split later |
| `scripts/run_full_elliptic_pipeline.py` (untracked) | `archive/invalid_pipelines/` | track, then mv | Violates rule 12 (edges treated as UTXO transactions). Keep it as the provenance of the legacy `output/` |
| `scripts/cleanup_artifacts.py` | `archive/quarantine/` | mv + neutralize (Phase 0) | Would delete the datasets. See H |
| `scripts/tmp_load_elliptic.py`, `scripts/tmp_validate_elliptic.py` (untracked) | `archive/scripts_adhoc/` | track, then mv | |

### B.5 `dev_investigation/`

| Item | Target | Action | Notes |
|---|---|---|---|
| `full_training.py` | `archive/dev_investigation/` (whole tree moved as one unit) | mv | Produced the E1–E6 checkpoints. **Label leakage** (audit §J). Not runnable as-is. Keep for provenance |
| `training_runs/run_20261103_121836/E1..E6_best.ckpt` | `archive/dev_investigation/training_runs/...` | mv (tracked binary) | Add a `VALIDITY.md` next to them: "trained on all labeled nodes, including test; not valid test results" |
| `pretraining_validation.py`, `synthetic_experiments.py`, `checkpoint_validation.py`, `inspect_*.py`, `tmp_*.py`, `inventory_hashes.py` | `archive/dev_investigation/` | mv | Ad hoc investigation scripts |
| `adapters/raw_btc_adapter.py` | `archive/dev_investigation/adapters/` | mv | Broken import (`dev_investigation.provenance` does not exist) |
| `common/schemas.py` | `archive/dev_investigation/common/` | mv | A candidate for a future `shared/schemas.py`, once both modes actually use it (not now) |
| `*.md` (COMPLETE_WORKSPACE_INSPECTION, DOCUMENTATION_ACCURACY_AUDIT, SUSPICIOUS_TRANSACTION_DETECTION_AUDIT [untracked]) | `archive/dev_investigation/` | track, then mv | |

### B.6 Documentation & reports

| File | Target | Notes |
|---|---|---|
| `README.md`, `CLAUDE.md` | stay at the root | Rewritten in Phase 5 for the new layout and commands |
| `MODEL_ARCHITECTURE.md`, `EXPERIMENT_PROTOCOL.md`, `EXPLAINABILITY.md`, `DATASET_AUDIT.md` | `docs/mode_a/` | Mode A methodology. Need a correction pass later |
| `TangleForensix_Documentation.md/.pdf` | `docs/mode_b/` | Pre-rename Mode B docs (historical name) |
| `PRESENTATION_MASTER_GUIDE.md`, `docs/BTxC_Forensix_Complete_Documentation.md`, `Hybrid_Graph_ML_Bitcoin_Forensics_Master_Guide.pdf` | `docs/overview/` | Contains invalid E1–E6 numbers. Add a validity banner |
| `AUDIT_REPORT.md`, `FINAL_VERIFICATION_REPORT.md`, `reports/*.md` | `archive/historical_reports/` | Historical claims (synthetic results, "0 failed tests"). Add a banner; don't edit the bodies |
| `docs/CLAUDE_PROJECT_UNDERSTANDING.md`, `docs/ARCHITECTURE_MIGRATION_PLAN.md` | `docs/` (stay) | Current |
| `docs/create_complete_pdf.py` | `docs/generators/` | |
| `project_structure.txt` | `archive/` | Superseded by this plan and the new README |
| `scratch/extract_pdf.py`, `scratch/extract_pdf2.py` | `archive/scripts_adhoc/` | `extract_pdf.py` line 1 is `jbn import sys` (a syntax error) |

### B.7 Data, configs, outputs

| Item | Owner | Target | Action |
|---|---|---|---|
| `data/elliptic_bitcoin_dataset/*.csv` (untracked, ≈697 MB, MD5 `91a50dc8…`) | A | `data/mode_a/elliptic_bitcoin_dataset/` | **Optional; can be deferred.** Move only after recording a hash manifest. Phase 1 can leave it in place (config only) |
| `archive (1).zip` (untracked) | A | `data/mode_a/raw_download/elliptic_kaggle.zip` | mv after hashing; gitignore |
| `data/elliptic/*.csv` (synthetic 1,605-node fixture; in HEAD, staged as deleted) | A (tests) | `mode_a_elliptic/tests/fixtures/elliptic_synthetic/` | **Restore from HEAD**, then mv. Label it SYNTHETIC |
| `btc_transactions.csv` (HEAD: 200 rows real; working tree: 112-byte stub) | B | the real one → `data/mode_b/raw/btc_transactions.csv`; the stub → `archive/corrupted_inputs/btc_transactions_stub_2026-11-05.csv` | restore + mv (keep both) |
| `btc_transactions_1000.csv` (HEAD, staged as deleted) | B | `data/mode_b/raw/` | restore + mv |
| `btc_presentation.csv`, `btc_presentation174.csv` (HEAD, staged as deleted) | B | `data/mode_b/synthetic/` | restore + mv |
| `configs/default.yaml` | A | `mode_a_elliptic/configs/default.yaml` | mv |
| (none yet) | B | `mode_b_bitcoin/configs/default.yaml` | new in Phase 3 (paths and dust/peel parameters only, mirroring the current constants) |
| `output/` (gitignored, legacy, 2026-11-13) | legacy | **freeze in place**, then (Phase 5, optional) rename to `archive/legacy_outputs/output_2026-11-13_pseudo_utxo/` | No new code writes here after Phase 3 |
| `experiments/` (empty) | A | `outputs/mode_a/` replaces it | Leave the empty dirs until Phase 5 |

---

## C. Proposed Target Structure

```
btc-forensics/
├── README.md  CLAUDE.md  pyproject.toml (new)  requirements.txt (new, pinned from current env)
├── app/
│   ├── __init__.py
│   └── btxc.py                 # single CLI: `python -m app.btxc {mode-a|mode-b} <command> ...`
│                                 # dispatch only; no ML/forensic logic lives here
├── shared/                     # genuinely reused infrastructure ONLY
│   ├── __init__.py
│   ├── seeding.py              # set_seed (consolidates 3 copies)
│   ├── metrics.py              # from src/evaluate.py
│   ├── reporting.py            # generate_latex_table (used by both trainers)
│   ├── paths.py                # run-dir helper: outputs/<mode>/<run_id>/; refuses to overwrite
│   ├── graph/sparse_adjacency.py   # normalized symmetric/directed adjacency (no timestep logic)
│   ├── nn/layers.py            # SparseGCNLayer, DirectedSparseGCNLayer, SparseGCN, DirectedSparseGCN, TabularMLP
│   ├── nn/losses.py            # FocalLoss, create_loss_function
│   └── tests/
├── mode_a_elliptic/            # Elliptic AML graph ML — no raw-UTXO concepts
│   ├── __init__.py
│   ├── config.py   configs/default.yaml
│   ├── data/loader.py   data/temporal_split.py
│   ├── graph/temporal.py       # filter_temporal_edges (+ future intra-timestep assertion)
│   ├── models/hybrid.py        # HybridGCN, DirectedHybridGCN
│   ├── benchmark/baselines.py   benchmark/ablations.py
│   ├── explain/explain.py
│   ├── integration.py          # from elliptic_integration.py
│   ├── train.py                # Mode A CLI (from train_hybrid_gnn.py --elliptic)
│   ├── scripts/audit_dataset.py   verify_adversarial_leakage.py   verify_deep_acceptance.py
│   └── tests/  (+ fixtures/elliptic_synthetic/)
├── mode_b_bitcoin/             # raw Bitcoin UTXO forensics — no Elliptic labels or data
│   ├── __init__.py
│   ├── configs/default.yaml
│   ├── io/loader.py            # (Phase 4) load_transactions_csv, _derive_btc_parents, write_results_json
│   ├── heuristics/mapper.py    # Alg 1–4, DSU, sweep, wash, peel, double-spend proxy, double-tagging
│   ├── heuristics/dust.py
│   ├── features/extractor.py   # single 29-D extractor + FEATURE_DICTIONARY
│   ├── visualization/renderer.py   # D3.js GUI (preserved)
│   ├── ml/train_npz.py         # train_from_npz (EXPERIMENTAL; circular-label caveat in docstring)
│   ├── pipeline.py             # from main.py
│   ├── tools/generate_presentation_dataset.py
│   └── tests/
├── data/                       # gitignored except small fixtures/READMEs
│   ├── mode_a/elliptic_bitcoin_dataset/   (or left at data/elliptic_bitcoin_dataset/)
│   ├── mode_a/raw_download/
│   ├── mode_b/raw/  mode_b/synthetic/
│   └── MANIFEST.sha256         # hash manifest of every dataset file
├── outputs/                    # gitignored; all NEW results
│   ├── mode_a/<run_id>/  {config.yaml, provenance.json, metrics.json, predictions.json, checkpoints/}
│   └── mode_b/<run_id>/  {results.json, dashboard.html, features.csv, graph.npz}
├── docs/
│   ├── CLAUDE_PROJECT_UNDERSTANDING.md  ARCHITECTURE_MIGRATION_PLAN.md
│   ├── overview/  mode_a/  mode_b/  generators/
└── archive/                    # nothing here is imported by active code
    ├── README.md               # index + validity status of every item
    ├── dev_investigation/      # E1–E6 scripts + checkpoints (+ VALIDITY.md)
    ├── invalid_pipelines/run_full_elliptic_pipeline.py
    ├── invalid_bridges/        # compute_forensic_flags, build_hybrid_feature_matrix
    ├── quarantine/cleanup_artifacts.py (neutralized)
    ├── historical_reports/     # AUDIT_REPORT, FINAL_VERIFICATION_REPORT, reports/*
    ├── legacy_tests/test_project.py
    ├── scripts_adhoc/          # check_elliptic, tmp_*, scratch/*
    ├── corrupted_inputs/
    └── legacy_outputs/         # (optional, Phase 5) frozen output/
```

### C.1 Boundary rules

| Rule | How it is enforced |
|---|---|
| Mode A never imports Mode B | AST import-scan test (I.2) |
| Mode B never imports Mode A, never reads `data/mode_a/`, never uses Elliptic labels (req. 13) | AST import-scan test plus a grep test for `elliptic` / `data/mode_a` in `mode_b_bitcoin/` |
| `shared` imports neither mode | AST import-scan test |
| `archive/` is never imported | AST scan: no active module imports `archive` |
| Mode A has no UTXO concepts: no `Transaction`, address, DSU or `input_addresses` (req. 12) | grep test over `mode_a_elliptic/`. The invalid 178-D bridge lives only in `archive/` |
| Each mode writes only to `outputs/<own mode>/` | `shared/paths.py` + a test that runs each pipeline on fixtures inside a temp dir and asserts the written paths |
| `app/` holds no domain logic | Review rule: `app/btxc.py` only parses arguments and calls `mode_*.<entry>.main()` |

### C.2 What deliberately stays out of `shared`

- `explain.py`: currently used only by A.
- `common/schemas.py` (the unified RiskRecord): unused by active code, so it is archived.
- `temporal_split`: timestep semantics belong to Elliptic.
- `FEATURE_DICTIONARY`: B only.

Any of these is promoted to `shared` only when a second real consumer exists.

---

## D. Dependency Map (VERIFIED from import statements)

### D.1 Current internal imports

```
main.py ──▶ tangle_heuristic_mapper ──▶ dust_attack
       ├──▶ tangle_renderer
       └──▶ hybrid_feature_extractor ──▶ tangle_heuristic_mapper

train_hybrid_gnn.py ──▶ src.baselines ──▶ src.{config,data_loader,evaluate,graph_builder,models,temporal_split}
                    ├──▶ src.{config,evaluate,graph_builder,models}
                    (train_from_npz = Mode B logic, living in the Mode A trainer)

elliptic_integration.py ──▶ src.{baselines,config,data_loader,evaluate,explain,graph_builder,models,temporal_split}
src.ablations ──▶ src.{baselines,config,data_loader,temporal_split}

src.feature_extractor ──▶ tangle_heuristic_mapper        ◀── CROSS-MODE COUPLING (A namespace → B)
scripts/run_full_elliptic_pipeline.py ──▶ src.* + tangle_heuristic_mapper + src.feature_extractor
                                       + tangle_renderer ◀── CROSS-MODE (invalid)

tests/test_pipeline.py ──▶ src.* AND tangle_heuristic_mapper   ◀── mixed test file
tests/test_mode_b_isolation.py ──▶ hybrid_feature_extractor, tangle_heuristic_mapper,
                                   train_hybrid_gnn.train_from_npz  ◀── Mode B test imports the Mode A CLI module
test_project.py ──▶ dust_attack, elliptic_integration, tangle_*, hybrid_feature_extractor, generate_master_pdf

dev_investigation/* ──▶ src.{data_loader,graph_builder,models}  (+ a non-existent src.loss,
                                                                  dev_investigation.provenance)
scripts/{audit_dataset,verify_*} ──▶ src.*
```

### D.2 Cross-mode couplings to remove

| # | Coupling | Resolution |
|---|---|---|
| 1 | `src/feature_extractor.py` (in A's namespace) imports the Mode B mapper | The Mode B parts move to `mode_b_bitcoin/features/`; the bridge functions move to `archive/` |
| 2 | `train_hybrid_gnn.py` hosts both `--elliptic` and `--npz` | Split into `mode_a_elliptic/train.py` and `mode_b_bitcoin/ml/train_npz.py` |
| 3 | `run_full_elliptic_pipeline.py` feeds Elliptic edges into Mode B heuristics | Archive it (rule 12) |
| 4 | `tests/test_pipeline.py` tests both modes in one file | Split per mode |
| 5 | `tests/test_mode_b_isolation.py` imports `train_hybrid_gnn` | Repoint to `mode_b_bitcoin.ml.train_npz` |
| 6 | Mode B `train_from_npz` uses `src.models.SparseGCN`, `src.evaluate`, `src.graph_builder` | These become `shared.nn`, `shared.metrics` and `shared.graph`, so there is no A dependency |
| 7 | `scripts/verify_deep_acceptance.py` checks artifacts of both modes | Split per mode, or archive |

### D.3 Duplicates

| Duplicate | Copies | Relationship (VERIFIED by AST diff) | Resolution |
|---|---|---|---|
| 29-D extractor | `hybrid_feature_extractor.py` (`extract_hybrid_dataset`, exports) vs `src/feature_extractor.py` (`extract_hybrid_dataset_from_raw`, `FEATURE_DICTIONARY`) | `compute_raw_features` and `compute_forensic_features` are semantically identical; they differ only in `float(...)` casts and a comment | One module, `mode_b_bitcoin/features/extractor.py`, keeping both public names temporarily (an alias) so existing tests pass |
| `set_seed` | `src/baselines.py`, `src/temporal_split.py` (unstaged; defined before its imports), `run_full_elliptic_pipeline` (imports the latter) | Near-identical (`temporal_split` additionally sets cudnn flags) | `shared/seeding.py`, using the stricter version |
| Focal loss | `src/models.FocalLoss` vs `MaskedFocalLoss` defined inline in `dev_investigation/full_training.py` / `synthetic_experiments.py` | Different α semantics | Keep `shared.nn.losses.FocalLoss`; the inline copies stay in the archive |
| Elliptic path fallback | `src/data_loader.py` (`resolve_elliptic_path`, `DEFAULT_ELLIPTIC_DIR`), `src/config.py` (`DEFAULT_ELLIPTIC_DIR`), `check_elliptic.py`, `tmp_edge_stats.py` | Same logic | A single `mode_a_elliptic/config.py` setting |
| Peeling detector | the `_is_peel_link` / `detect_peeling_chains` comment refers to a removed `is_peeling_chain` | — | No action now |

### D.4 Third-party dependencies (VERIFIED from imports)

| Library | Used by |
|---|---|
| numpy, scikit-learn | A, B (`train_npz`), shared |
| torch | A, shared (nn) |
| scipy | shared/graph |
| pandas | A loader |
| reportlab, fpdf2, pdfminer | docs generators / archive |
| D3 v7 (CDN) | B renderer |

Phase 0 records exact versions into `requirements.txt` with `pip freeze`. That is the one new file Phase 0 creates; it is reversible.

---

## E. Dataset & Artifact Preservation Plan

### E.1 At-risk inventory (VERIFIED)

| Asset | Risk | Location / state | Protection |
|---|---|---|---|
| Real Elliptic CSVs (≈697 MB) | **HIGH**: untracked; `cleanup_artifacts.py` deletes `*.csv` recursively | `data/elliptic_bitcoin_dataset/` | Hash manifest; keep `archive (1).zip` as an independent copy; neutralize the cleanup script; gitignore `data/` |
| `archive (1).zip` (153 MB) | MEDIUM: untracked; the odd filename invites deletion | root | Hash, then move to `data/mode_a/raw_download/` |
| Mode B real CSVs (`btc_transactions.csv` 200 rows, `btc_transactions_1000.csv`) | **HIGH**: staged for deletion; the working-tree copy is a 112-byte stub | git HEAD only | Restore from HEAD before any commit; keep the stub in `archive/corrupted_inputs/` |
| Presentation CSVs | MEDIUM: staged for deletion | HEAD | Restore from HEAD |
| Synthetic Elliptic fixture (1,605 nodes) | MEDIUM: staged for deletion; it is the provenance of `reports/experimental_results.md` | HEAD `data/elliptic/` | Restore as a labelled test fixture |
| E1–E6 checkpoints (6 × 40–124 KB) | MEDIUM: the only real-data training artifacts | `dev_investigation/training_runs/run_20261103_121836/` (staged) | `git mv` (history kept); hash manifest; `VALIDITY.md` |
| Legacy `output/` (≈1.05 GB) | MEDIUM: gitignored, and any Mode A/B run would overwrite it today | `output/` | Freeze: after Phase 3 no code writes to `output/`. Hash manifest. Optionally relocate in Phase 5 |
| Unstaged edits (`tangle_heuristic_mapper.py`, `src/feature_extractor.py`, `src/temporal_split.py`, `MODEL_ARCHITECTURE.md`, `project_structure.txt`, `scratch/extract_pdf.py`) | **HIGH**: `git mv` of a file with unstaged changes keeps them, but a mistaken checkout or reset would lose them | working tree | Phase 0 safety snapshot (E.3) |
| Untracked research files (`scripts/run_full_elliptic_pipeline.py`, `dev_investigation/SUSPICIOUS_TRANSACTION_DETECTION_AUDIT.md`, `scripts/tmp_*.py`) | MEDIUM: no history at all | working tree | Add to git in Phase 0 before moving |
| PDFs (3) | LOW | root | `git mv` |

### E.2 Shared output paths that collide today (VERIFIED)

| Path | Written by | Collision |
|---|---|---|
| `output/btc_results.json` | `main.py` (B), `run_full_elliptic_pipeline.py` (A + B) | **Yes. Already happened**: Mode B results were overwritten by pseudo-UTXO results |
| `output/hybrid_features.csv` | `main.py` (B, 29-D), `run_full_elliptic_pipeline.py` (178-D) | **Yes. Already happened** |
| `output/hybrid_graph.npz` | `main.py` (B; has `x_hybrid`), `run_full_elliptic_pipeline.py` (edges only) | **Yes. Already happened**, and it broke `test_mode_b_artifact_isolation` |
| `output/btc_dashboard.html` vs `output/btc_btxc_forensix.html` | `run_full_elliptic_pipeline` vs `main.py` | Different names, same directory |
| `output/gnn_predictions.json` | `baselines.run_all_baselines` (always also writes it, l. 658), `train_hybrid_gnn --elliptic` (`--preds` default) | Overwritten on every Mode A run; no run ID |
| `output/ablation_results.json`, `output/thesis_results_table.tex` | `train_hybrid_gnn --elliptic` | Overwritten each run |
| `output/mode_b_*` | `train_hybrid_gnn --npz` | Overwritten each run |
| `output/elliptic_*` | `elliptic_integration.py` | Overwritten each run |
| `experiments/metrics/comparative_baselines.json` | `run_all_baselines` | Overwritten each run |
| `experiments/ablations/ablation_study_results.json` | `src/ablations.py` | Overwritten each run |
| `experiments/adversarial_leakage_results.json`, `experiments/dataset_statistics.json` | verify / audit scripts | Overwritten each run |
| `output/results.json`, `output/transactions.csv`, `output/btxc_forensix.html` | mapper / renderer CLIs | Overwritten each run |
| `output/test_mode_b_*` | `tests/test_mode_b_isolation.py` (creates, then deletes) | Tests write into the real output dir |
| `scratch/execution_gnn_text.txt` | `scratch/extract_pdf2.py` | Absolute path |
| `C:/Users/advis/.gemini/.../PHASE2L_...md` | `dev_investigation/full_training.py` | Writes outside the repo |

**Resolution (Phase 3):**

- Every writer goes through `shared.paths.new_run_dir(mode)`, which creates `outputs/<mode>/<YYYYmmdd_HHMMSS>_<shortsha>/` and **raises if the directory exists**.
- Existing `--json`/`--preds`/`--latex` flags remain, but they default to paths inside the run dir.
- Tests write to `tempfile.TemporaryDirectory()`.

### E.3 Phase 0 safety snapshot (requires your explicit approval: it involves git commits)

1. Write `data/MANIFEST.sha256`, plus manifests for `output/` and the checkpoints. These are SHA-256 hashes of every large or unique file.
2. Restore the deleted CSVs from HEAD into the working tree, under new names in the target dirs, so that the stub `btc_transactions.csv` is not overwritten.
3. Create branch `backup/pre-migration-2026-11-15` and commit the full current state: staged, unstaged and the relevant untracked files (excluding the large data and `output/`, which stay gitignored).
4. Tag it `pre-migration`.
5. Optionally, make an external copy (zip) of `data/` and `output/` outside the repo.

Every later phase is then reversible with `git checkout pre-migration`.

---

## F. Import & Execution Changes

### F.1 Package mechanism

- Add `__init__.py` to `app/`, `shared/`, `mode_a_elliptic/` and `mode_b_bitcoin/` (and their subpackages).
- Add a minimal `pyproject.toml`, so `pip install -e .` makes the packages importable from anywhere. Without installing, running from the repo root with `python -m ...` also works.
- Remove the `sys.path.insert(0, root_dir)` hacks in Phase 4. Until then they are harmless.
- Absolute imports only (`from shared.metrics import ...`, `from mode_a_elliptic.models.hybrid import HybridGCN`).

### F.2 Import rewrites (mechanical)

| Old | New |
|---|---|
| `from src.data_loader import ...` | `from mode_a_elliptic.data.loader import ...` |
| `from src.temporal_split import ...` | `from mode_a_elliptic.data.temporal_split import ...` |
| `from src.config import AppConfig` | `from mode_a_elliptic.config import AppConfig` |
| `from src.baselines import ...` / `src.ablations` | `from mode_a_elliptic.benchmark.baselines import ...` / `.ablations` |
| `from src.explain import ...` | `from mode_a_elliptic.explain.explain import ...` |
| `from src.models import HybridGCN, DirectedHybridGCN` | `from mode_a_elliptic.models.hybrid import ...` |
| `from src.models import SparseGCN, TabularMLP, FocalLoss, ...` | `from shared.nn.layers import ...` / `from shared.nn.losses import ...` |
| `from src.evaluate import ...` | `from shared.metrics import ...` |
| `from src.graph_builder import build_*laplacian*` | `from shared.graph.sparse_adjacency import ...` |
| `from src.graph_builder import filter_temporal_edges` | `from mode_a_elliptic.graph.temporal import ...` |
| `from tangle_heuristic_mapper import ...` | `from mode_b_bitcoin.heuristics.mapper import ...` |
| `from dust_attack import ...` | `from mode_b_bitcoin.heuristics.dust import ...` |
| `from tangle_renderer import build_html` | `from mode_b_bitcoin.visualization.renderer import build_html` |
| `from hybrid_feature_extractor import ...` / `from src.feature_extractor import FEATURE_DICTIONARY, ...` | `from mode_b_bitcoin.features.extractor import ...` |
| `from train_hybrid_gnn import train_from_npz` | `from mode_b_bitcoin.ml.train_npz import train_from_npz` |

**Phased approach to avoid a big-bang break:**

- In Phase 1, `src/models.py`, `src/graph_builder.py` and `src/evaluate.py` move whole into Mode A, and `shared/` re-exports from them.
- In Phase 4, the code physically moves into `shared/`, and Mode A re-exports from there.
- Either way, imports work at every commit.

### F.3 Commands after migration

| Task | Today | After |
|---|---|---|
| Mode A benchmark | `python train_hybrid_gnn.py --elliptic --epochs 100 --seeds 42 123` | `python -m app.btxc mode-a train --epochs 100 --seeds 42 123` (equivalently `python -m mode_a_elliptic.train ...`) |
| Mode A ablations | `python src/ablations.py` | `python -m app.btxc mode-a ablate` |
| Mode A dataset audit | `python scripts/audit_dataset.py` | `python -m app.btxc mode-a audit-data` |
| Mode A integration / explanations | `python elliptic_integration.py ...` | `python -m app.btxc mode-a explain ...` |
| Mode B forensics + D3 GUI | `python main.py --input btc_transactions.csv` | `python -m app.btxc mode-b analyze --input data/mode_b/raw/btc_transactions.csv` |
| Mode B render only | `python tangle_renderer.py` | `python -m app.btxc mode-b render --results <run>/results.json` |
| Mode B GNN (experimental) | `python train_hybrid_gnn.py --npz output/hybrid_graph.npz` | `python -m app.btxc mode-b train-npz --npz <run>/graph.npz` |
| Mode B demo data | `python generate_presentation_dataset.py` | `python -m app.btxc mode-b make-demo-data` |
| Tests (all) | `python -m unittest discover tests` | `python -m unittest discover -s . -p "test_*.py"` or `pytest` |
| Tests (one mode) | — | `pytest mode_a_elliptic/tests` · `pytest mode_b_bitcoin/tests` · `pytest shared/tests` |

`app/btxc.py` is **argument dispatch only**. With no arguments it prints both modes and their data requirements:

- Mode A needs the Elliptic CSVs and does not accept raw UTXO data.
- Mode B needs a raw transaction CSV with addresses and values, and does not use Elliptic labels.

### F.4 Backward-compatibility shims (temporary, Phases 1–5)

These keep the root files `train_hybrid_gnn.py`, `main.py` and `elliptic_integration.py` working, so the commands in CLAUDE.md, the docs and the presentation keep working during the transition. Each is a ~5-line wrapper that prints a deprecation notice and forwards to the new entry point. They are removed (moved to `archive/shims/`) only after you approve the documentation update.

### F.5 Checkpoint loading after the move (VERIFIED)

The E1–E6 `.ckpt` files are dicts of tensors, numpy arrays and primitives. They contain **no pickled `src.*` class references**: `torch.load(weights_only=False)` loaded them without `src` objects. Renaming `src` therefore cannot break them. They are reloaded by building the model from the new module and calling `load_state_dict`. This is confirmed by test I.6.

---

## G. Migration Phases

Each phase is a separate commit on a migration branch, needs your go-ahead, and must pass its verification gate before the next one starts.

| Phase | Content | Code edits? | Gate |
|---|---|---|---|
| **0. Safety** | (a) Hash manifests. (b) Restore deleted CSVs from HEAD into the target dirs. (c) Backup branch + tag `pre-migration` (git commit). (d) Neutralize `cleanup_artifacts.py`: move it to `archive/quarantine/` and add an immediate `sys.exit("disabled")` guard. (e) Record `requirements.txt` with `pip freeze`. (f) Extend `.gitignore` with `data/`, `outputs/`, `*.zip` (and keep `output/`) | Only (d) | The manifests match; the baseline test run (27/29) is recorded |
| **1. Skeleton + move** | Create the package dirs and `__init__.py`. `git mv` every file per section B. **Whole-file moves only** (no splits), apart from adding re-export modules where needed. Rewrite imports mechanically (F.2). Add the root shims (F.4) | Imports only | Same tests, same results: 27 pass, plus the 2 Mode B failures that already existed (they are data-caused) |
| **2. Archive** | Move the obsolete and invalid items to `archive/` with `archive/README.md`. Add validity banners: a new `VALIDITY.md` beside the checkpoints and in the historical reports dir. The bodies of historical docs are not edited | No | No active module imports `archive` (I.2) |
| **3. Output namespacing** | `shared/paths.py`. Repoint every writer default (E.2) to `outputs/<mode>/<run_id>/`. Tests use temp dirs. Add the Mode B config. `output/` is no longer written | Path defaults only | I.3 passes; legacy `output/` hashes are unchanged |
| **4. Splits** | Split `src/models.py`, `graph_builder.py`, `train_hybrid_gnn.py`, `tests/test_pipeline.py`, `src/feature_extractor.py` (B.2/B.3). Merge the duplicate extractors. Consolidate `set_seed`. Add boundary tests (I.2) | Yes (structural; no behavior change) | Golden-output equality (I.4), boundary tests green |
| **5. App + docs** | `app/btxc.py` dispatcher, `pyproject.toml`, rewritten README/CLAUDE.md commands, docs reorganized into `docs/overview|mode_a|mode_b`. Optionally relocate the frozen `output/` and the Elliptic data dir after hash verification. Retire the shims, with approval | Yes (new CLI) | All of section I green |

Out of scope for all phases: the bug fixes from the discovery report (the E1–E6 protocol, the circular Mode B labels, the peeling/double-spend implementations, the feature confound, dimension constants). They are behavior changes and belong to Milestone M1 and later, after the structure is stable. Moving before fixing keeps the migration verifiable by output equality.

---

## H. Risks & Rollback Strategy

| Risk | Likelihood | Impact | Mitigation | Rollback |
|---|---|---|---|---|
| Dataset loss (cleanup script, careless move) | Low after Phase 0 | Critical | Quarantine plus an exit guard; hash manifest; zip copy; large data moved only in Phase 5, optionally, with copy → verify hash → remove source | Restore from the zip / `archive (1).zip` / external copy |
| Losing the staged/unstaged work | Medium today | High | Phase 0 backup branch + tag before any move | `git checkout pre-migration` |
| Broken imports midway | Medium | Medium | Mechanical rewrites, re-export modules, a full test run at every commit | `git revert <phase commit>` |
| Hidden behavior change during the splits | Medium | High (research validity) | Golden-output tests (I.4) captured **before** Phase 4 on fixtures; byte-equal or tolerance-equal | Revert the Phase 4 commit |
| Mode B golden outputs can't be captured, because the current inputs are corrupted | Certain until Phase 0 restores the CSVs | Medium | Restore the 200-row CSV from HEAD first, then capture goldens into a temp dir | — |
| Overwriting the legacy `output/` | Medium today (any run) | Medium | Phase 3 stops all writes there; manifest check | Restore from the external copy |
| Checkpoints unloadable after `src` rename | Low (VERIFIED: no class pickles) | Medium | Test I.6 | — |
| Windows path issues (absolute paths, `archive (1).zip` space) | Medium | Low | Quote paths; move `archive (1).zip` to a space-free name only after hashing | Rename back |
| Docs, presentation and CLAUDE.md commands go stale | Certain | Medium | Shims (F.4) until the Phase 5 doc update | Keep the shims longer |
| Archiving something still used | Low | Medium | AST scan proves that no active import targets the item before it moves | `git mv` back |
| Large-file moves on git (checkpoints are tracked binaries) | Low | Low | `git mv` (rename detection keeps history); they're small (<130 KB each) | revert |

**Global rollback.** Every phase is one commit on `migration/two-module-layout`, so `git reset --hard pre-migration` restores the exact pre-migration state of tracked files. Untracked data is protected separately (manifest + copy). Destructive git commands are used only with your explicit instruction.

---

## I. Verification Tests After Migration

### I.1 Regression baseline

Before Phase 1, record the current `python -m unittest discover tests` result (27 pass / 1 fail / 1 error, all data-caused). After each phase, the same test IDs (at their new paths) must give the same result or better. After Phase 0 restores the Mode B CSV, the target is 29/29, with the NPZ test pointed at a freshly generated temp NPZ.

### I.2 Boundary tests (new, `tests_architecture/test_boundaries.py`)

- An AST scan of every `.py` file in `mode_a_elliptic/` finds no import of `mode_b_bitcoin`.
- An AST scan of `mode_b_bitcoin/` finds no import of `mode_a_elliptic`.
- `shared/` imports neither mode, and nothing active imports `archive`.
- No `Transaction`, `input_addresses`, `DisjointSet` or `tangle_` symbol in `mode_a_elliptic/` (req. 12).
- No `elliptic`, `data/mode_a` or `labels.csv` reference in `mode_b_bitcoin/` (req. 13).
- Each package imports cleanly in a fresh interpreter (`python -c "import mode_a_elliptic, mode_b_bitcoin, shared, app"`).

### I.3 Output-isolation tests

- Running the Mode B pipeline on the restored 200-row CSV with `--out <tmp>` writes only under `<tmp>/mode_b/<run_id>/`. It produces `results.json`, `dashboard.html`, `features.csv` (29 columns) and `graph.npz` (with `x_hybrid`, `edge_index`, `risk_scores`).
- A 1-epoch Mode A smoke test on the **synthetic fixture** (not the real data; no full training) writes only under `<tmp>/mode_a/<run_id>/`.
- `new_run_dir` refuses an existing directory.
- The `output/` SHA-256 manifest is unchanged after the test run.

### I.4 Golden-output equivalence (captured before Phase 4)

| Golden | Comparison |
|---|---|
| Mode B results JSON on the 200-row CSV (flags, change addresses, clusters) | Byte-identical |
| 29-D feature matrix | `np.allclose` |
| D3 HTML | Identical modulo the embedded payload ordering |
| Mode A: `create_temporal_splits` masks and scaler mean/var on the fixture | Exact |
| Mode A: `build_sparse_normalized_laplacian` | Exact |
| Mode A: a seeded 2-epoch forward pass of `SparseGCN` / `HybridGCN` / `DirectedHybridGCN` on the fixture | `allclose` |

### I.5 Data integrity

- `data/MANIFEST.sha256` verifies (`sha256sum -c`), including the Elliptic MD5 `91a50dc868bd3d0788c45a632740a644` recorded in the checkpoints.
- The fixture row counts (1,605) and Mode B row counts (200 / 1,000) match HEAD.

### I.6 Checkpoint integrity

All six E1–E6 checkpoints:

- load from `archive/dev_investigation/...`;
- `load_state_dict` into a model built from the new module paths with the recorded config (E1/E3 TabularMLP; E2/E6 HybridGCN `local_dim=93, in_dim=93`; E4/E5 HybridGCN `in_dim=165`) with `strict=True`;
- keep their file hashes unchanged.

### I.7 CLI smoke

`python -m app.btxc --help`, `mode-a --help` and `mode-b --help` exit 0. The old shim commands print a deprecation notice and forward correctly (checked with `--help` only; no training).

### I.8 D3 preservation

The generated dashboard contains the D3 v7 script tag and the `build_html` payload. A manual browser open is recommended once, at the end of Phase 5.

---

## Decisions Needed From You

1. **Approve Phase 0**, which includes git commits (backup branch, tag) and restoring the staged-for-deletion CSVs from HEAD.
2. **The real Elliptic data directory:** keep it at `data/elliptic_bitcoin_dataset/` (zero-risk; recommended for now) or relocate it to `data/mode_a/` in Phase 5.
3. **Legacy `output/`:** freeze it in place (recommended) or relocate it to `archive/legacy_outputs/` in Phase 5.
4. **`train_from_npz` (circular Mode B GNN):** keep it as `mode_b_bitcoin/ml/` marked EXPERIMENTAL (recommended), or archive it.
5. **Package layout:** top-level packages as proposed (`mode_a_elliptic/`, `mode_b_bitcoin/`, `shared/`, `app/`), or nested under a single `btxc_forensix/` package.

Once Phases 0–5 are complete and verified, the planned focus moves to **Mode A, Milestone M1** (valid baseline and leakage tests).
