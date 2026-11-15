# Phase 1: Structural Separation, File-Movement Plan (PROPOSAL; nothing moved yet)

**Pre-move commit:** `dcf1e2125da2603df593168a3c89f1d4c5eaf17c` (branch `migration/two-module-layout`; also recorded in `.git/BASE_COMMIT`).

**Pre-move test baselines:**

- `python -m pytest -q`: 34 collected, **29 passed, 5 failed**. Failures:
  - `test_project.py::test_heuristic_mapper`, `::test_graph_npz_and_gnn_artifacts`, `::test_output_artifacts`;
  - `tests/test_mode_b_isolation.py` ×2.
  - All are pre-existing and data/artifact-caused (RB-14).
- `python -m unittest discover tests`: 29 run, 27 ok, 1 fail, 1 error.

## Design rules applied

1. **Flat layout.** Sub-folders only where forced (only `tests/`, which keeps test discovery separate from library code). Files keep their **current names** (no renames), so module names change only by package prefix.
2. **No empty packages.** No `__init__.py` is created in Phase 1. `mode_a_elliptic` and `mode_b_bitcoin` work as PEP 420 namespace packages. `shared/` and `app/` are **not created** in Phase 1, because nothing moves into them yet. `__init__.py` files are added in Phase 2 ("where needed").
3. **Depth is preserved for `src/*` and `scripts/*` files** (depth 1 → depth 1). Their existing `root_dir = join(dirname(__file__), "..")` hacks therefore still resolve to the repo root, without any code edit.
4. **Only unambiguous single-mode files move.** Mixed or shared-candidate files stay in place until Phase 2 splits them, because splitting is a code change.
5. **No moved file is edited.** Old import paths and old commands keep working through **compatibility shims**: new tiny files at the old paths that alias the moved module (D).
6. **Two commits**, so that history stays clean and the move is provable:
   - **1a:** pure `git mv` only. `git status` and `git show --stat` show only `R100` renames. Imports are temporarily broken at this commit.
   - **1b:** add the shims only. Tests are green again.

   Reverting both commits undoes Phase 1. `git log --follow <new path>` works because 1a is a pure rename.

## A. Files that move (`git mv`, content unchanged)

| # | Source | Destination | Mode | Notes |
|---|---|---|---|---|
| 1 | `src/config.py` | `mode_a_elliptic/config.py` | A | |
| 2 | `src/data_loader.py` | `mode_a_elliptic/data_loader.py` | A | |
| 3 | `src/temporal_split.py` | `mode_a_elliptic/temporal_split.py` | A | Includes the committed `set_seed` |
| 4 | `src/baselines.py` | `mode_a_elliptic/baselines.py` | A | Production Mode A benchmark |
| 5 | `src/ablations.py` | `mode_a_elliptic/ablations.py` | A | |
| 6 | `src/explain.py` | `mode_a_elliptic/explain.py` | A | |
| 7 | `elliptic_integration.py` | `mode_a_elliptic/elliptic_integration.py` | A | Its `root_dir = dirname(__file__)` becomes `mode_a_elliptic/`. That is harmless when it is invoked through the shim, which puts the repo root first; recorded for the Phase 2 cleanup |
| 8 | `scripts/audit_dataset.py` | `mode_a_elliptic/audit_dataset.py` | A | |
| 9 | `scripts/verify_adversarial_leakage.py` | `mode_a_elliptic/verify_adversarial_leakage.py` | A | |
| 10 | `tests/test_temporal_leakage.py` | `mode_a_elliptic/tests/test_temporal_leakage.py` | A | |
| 11 | `tests/test_models.py` | `mode_a_elliptic/tests/test_models.py` | A | Tests HybridGCN and FocalLoss. The FocalLoss part moves to `shared` tests in Phase 2 |
| 12 | `tests/test_explainability.py` | `mode_a_elliptic/tests/test_explainability.py` | A | |
| 13 | `tangle_heuristic_mapper.py` | `mode_b_bitcoin/tangle_heuristic_mapper.py` | B | |
| 14 | `dust_attack.py` | `mode_b_bitcoin/dust_attack.py` | B | |
| 15 | `tangle_renderer.py` | `mode_b_bitcoin/tangle_renderer.py` | B | D3.js GUI; embedded HTML/CSS/JS unchanged (byte-identical move) |
| 16 | `hybrid_feature_extractor.py` | `mode_b_bitcoin/hybrid_feature_extractor.py` | B | |
| 17 | `main.py` | `mode_b_bitcoin/main.py` | B | Mode B pipeline entry |
| 18 | `generate_presentation_dataset.py` | `mode_b_bitcoin/generate_presentation_dataset.py` | B | Synthetic data generator |
| 19 | `tests/test_mode_b_isolation.py` | `mode_b_bitcoin/tests/test_mode_b_isolation.py` | B | Still imports `train_hybrid_gnn.train_from_npz` (a cross-mode reference, fixed in Phase 2) |

## B. Files that intentionally stay in place in Phase 1

| File | Why it stays | When it moves |
|---|---|---|
| `src/models.py` | Shared (`SparseGCN`, `FocalLoss`, …) + A (`HybridGCN`, …): needs a split | Phase 2 |
| `src/graph_builder.py` | Shared (adjacency) + A (`filter_temporal_edges`): needs a split | Phase 2 |
| `src/evaluate.py` | Shared candidate (metrics used by A and B) | Phase 2 (→ `shared/`) |
| `src/feature_extractor.py` | Mode B content inside A's namespace, and it **carries the excluded unstaged bridge edit**; not touched | Phase 2 |
| `src/__init__.py` | `src` remains a real package while models/graph/evaluate live there | Phase 2 |
| `train_hybrid_gnn.py` | Mixed: `--elliptic` (A) + `train_from_npz` (B) | Phase 2 split |
| `tests/test_pipeline.py` | Mixed A + B tests | Phase 2 split |
| `scripts/verify_deep_acceptance.py` | Checks artifacts of both modes | Phase 2 |
| `test_project.py` | Mixed artifact checks | Phase 5 (archive or replace) |
| `configs/default.yaml` | Read via the default path `configs/default.yaml` by `train_hybrid_gnn.py`. Moving it would make the code **silently fall back** to `AppConfig()` defaults | Phase 3 (config repoint) |
| `dev_investigation/**` (incl. E1–E6 checkpoints) | Archive / checkpoint isolation | Phase 3 (checkpoints) / Phase 5 (archive) |
| `check_elliptic.py`, `scratch/*`, `generate_*_pdf.py`, `docs/create_complete_pdf.py`, all `*.md` / `*.pdf` / `reports/*`, `project_structure.txt` | Docs / archive | Phase 5 |
| `data/**` | Already mode-separated in Phase 0 | unchanged |
| `output/` | Frozen legacy results (decision 2026-11-15) | never written |
| Untracked: `scripts/run_full_elliptic_pipeline.py`, `scripts/tmp_*.py`, `dev_investigation/SUSPICIOUS_TRANSACTION_DETECTION_AUDIT.md`, root `btc_transactions.csv` stub | Untracked files cannot be `git mv`'d; left untouched pending decision Q4 | — |
| Unstaged edits (`MODEL_ARCHITECTURE.md`, `project_structure.txt`, `scratch/extract_pdf.py`, `src/feature_extractor.py`) | None of these files moves in Phase 1, so the edits are unaffected | — |

## C. Expected cross-mode references after Phase 1 (fixed in Phase 2, not hidden)

- `mode_b_bitcoin/tests/test_mode_b_isolation.py` → `train_hybrid_gnn` (mixed A/B).
- `src/feature_extractor.py` (A namespace) → `tangle_heuristic_mapper` (B).
- `tests/test_pipeline.py` → both modes.
- `train_hybrid_gnn.py` → A and B.

The architecture scan (Phase 2 gate) will list these. In Phase 1 they are reported, not failed.

## D. Compatibility shims (commit 1b): 15 new files at the old paths

Each shim is about 10 lines. It makes the old module name resolve to **the same module object** as the new one (`sys.modules` alias), so private names (e.g. `_derive_btc_parents`, used by tests) and class identity are preserved. When run as a script, it forwards to the new module's `__main__` via `runpy`:

```python
"""COMPATIBILITY SHIM (migration Phase 1). Moved to mode_b_bitcoin/tangle_heuristic_mapper.py.
Keeps old imports and commands working; removed in Phase 5. Contains no logic."""
import importlib, os, runpy, sys
_ROOT = os.path.dirname(os.path.abspath(__file__))          # repo root for root-level shims
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
_TARGET = "mode_b_bitcoin.tangle_heuristic_mapper"
if __name__ == "__main__":
    runpy.run_module(_TARGET, run_name="__main__", alter_sys=True)
else:
    sys.modules[__name__] = importlib.import_module(_TARGET)
```

Shim paths:

- `src/{config,data_loader,temporal_split,baselines,ablations,explain}.py` (6)
- `elliptic_integration.py`
- `scripts/audit_dataset.py`
- `scripts/verify_adversarial_leakage.py`
- `tangle_heuristic_mapper.py`, `dust_attack.py`, `tangle_renderer.py`, `hybrid_feature_extractor.py`, `main.py`, `generate_presentation_dataset.py`

The `src/` and `scripts/` shims use `_ROOT = dirname(dirname(__file__))`.

Known limitation, recorded and not worked around: running a moved Mode B file **directly by its new path** (e.g. `python mode_b_bitcoin/main.py`) puts `mode_b_bitcoin/` on `sys.path`. Bare imports such as `from tangle_heuristic_mapper import …` then load the moved file under a second module name. This is harmless (no `isinstance` checks across modules), but the supported commands in Phase 1 are the old ones, plus `python -m mode_b_bitcoin.main` from the repo root. Phase 2 replaces the bare imports with package imports.

## E. Command changes after Phase 1

| Purpose | Before | After Phase 1 |
|---|---|---|
| Mode A benchmark | `python train_hybrid_gnn.py --elliptic …` | unchanged (the file doesn't move) |
| Mode A integration | `python elliptic_integration.py …` | unchanged (shim), or `python -m mode_a_elliptic.elliptic_integration …` |
| Mode B pipeline | `python main.py --input …` | unchanged (shim), or `python -m mode_b_bitcoin.main …` |
| Tests | `python -m unittest discover tests` | **changes:** `python -m pytest -q` (from the repo root) collects all tests at their new locations. `unittest discover tests` would only find the tests left in `tests/` |

## F. Phase 1 verification (gate)

1. After commit 1a, `git show --stat` lists only renames (`R100`), 19 files. `git diff -M100% --diff-filter=R` shows zero content changes.
2. `python -m py_compile` passes on all moved files and shims.
3. `python -m pytest -q` gives **29 passed, 5 failed, with the same 5 test IDs** (at their new paths). No new failures.
4. Module identity: `import tangle_heuristic_mapper as a, mode_b_bitcoin.tangle_heuristic_mapper as b; a is b` holds, and likewise for all 15 shims.
5. Old commands answer `--help` (argparse only; no pipelines run): `main.py`, `elliptic_integration.py`, `train_hybrid_gnn.py`, `tangle_renderer.py`, `tangle_heuristic_mapper.py`, `generate_presentation_dataset.py`. `scripts/audit_dataset.py` and `verify_adversarial_leakage.py` are **not executed**, since they read data and write results; only their import is checked.
6. The SHA-256 manifests (data, checkpoints, `output/`, PDFs) are unchanged.
7. The embedded D3 HTML is byte-identical: `build_html(<fixed payload>)` output from the moved `tangle_renderer` equals the pre-move output, captured to a temp dir (no writes to `output/`).
8. An architecture scan *report* lists the C-section references (informational in Phase 1).
