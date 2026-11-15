# Migration Phase 0: Safety (completed 2026-11-15)

Plan: `docs/ARCHITECTURE_MIGRATION_PLAN.md`, Phase 0. Phase 1 has **not** started.

## 1. Pre-change inventory (step A)

On branch `feature/unified-btxc-forensics`, HEAD `217402465e8e57cd5984d8d45cbdbce0d9ce2ef6`:

| Category | Count |
|---|---|
| Staged | 65 A, 8 M, 7 D |
| Unstaged modifications | 6 |
| Untracked | 11 |
| Ignored | `output/`, caches |

Full listing: `git_status_before_phase0.txt`.

- **Staged deletions:** `btc_presentation.csv`, `btc_presentation174.csv`, `btc_transactions.csv`, `btc_transactions_1000.csv`, `data/elliptic/elliptic_txs_{classes,edgelist,features}.csv`.
- **Unstaged modifications:** `MODEL_ARCHITECTURE.md`, `project_structure.txt`, `scratch/extract_pdf.py`, `src/feature_extractor.py`, `src/temporal_split.py`, `tangle_heuristic_mapper.py`.
- **Untracked:** `archive (1).zip`, `btc_transactions.csv` (112-byte stub), `data/elliptic_bitcoin_dataset/*.csv` (3 files), `dev_investigation/SUSPICIOUS_TRANSACTION_DETECTION_AUDIT.md`, `docs/ARCHITECTURE_MIGRATION_PLAN.md`, `docs/CLAUDE_PROJECT_UNDERSTANDING.md`, `scripts/run_full_elliptic_pipeline.py`, `scripts/tmp_load_elliptic.py`, `scripts/tmp_validate_elliptic.py`.

## 2. Backup (steps B, C): the primary safety net

- **Location:** `C:\Users\advis\Documents\btc-forensics_BACKUP_pre-migration_2026-11-15\`. It is a full `robocopy /E` copy of the whole directory, including `.git` (so the index and staged state are captured), unstaged edits, untracked and ignored files, the Elliptic data, `archive (1).zip` and `output/`.
- **Manifest:** `C:\Users\advis\Documents\btc-forensics_BACKUP_pre-migration_2026-11-15.sha256` (277 files).
- **Verification:**
  - SHA-256 of all 277 files is identical between source and backup.
  - `git status --porcelain -uall --ignored` is identical (129 entries).
  - The staged and unstaged diffs are byte-identical.
  - `git fsck` is clean in the backup.
  - A checkpoint loads from the backup.
- **To restore:** copy the backup folder back. Nothing in git is needed.

## 3. Git branch and tag (step D): secondary; they do NOT replace the file backup

Snapshot commits were built with `git write-tree` / `commit-tree` and a temporary index file. **HEAD, the current branch and `.git/index` were not modified** (the index file is byte-identical, VERIFIED).

| Ref | Commit | Content |
|---|---|---|
| `backup/pre-migration-2026-11-15` (branch), `pre-migration` (annotated tag) | `eac43d7387df0bae75df8e57f9794e63dbe78a9e` | Snapshot 2/2: the full working tree, including unstaged edits and untracked files (89 files). **Excludes** `data/elliptic_bitcoin_dataset/` and `archive (1).zip` (large; in the file backup only); `output/` is gitignored (file backup only) |
| (parent) | `02f43b47a264e421cde2d3012c2de1afffea231d` | Snapshot 1/2: the exact staged index |
| (grandparent) | `217402465e8e57cd5984d8d45cbdbce0d9ce2ef6` | Original HEAD |

## 4. Deleted-CSV comparison and restoration (steps E, F)

Every file was written from its HEAD blob to a **new path that did not exist** (`noclobber`). The result was verified with `git hash-object --no-filters` = HEAD blob. Nothing was overwritten, and the index was not touched: the staged deletions remain staged.

| Deleted file | HEAD blob / size | Local state before restore | Restored to |
|---|---|---|---|
| `btc_transactions.csv` | `f5c4d730…` / 41,686 B, 200 rows | root file **exists but differs**: 112-byte corrupted stub `1eea17cf…`, left untouched | `data/mode_b/synthetic/btc_transactions.csv` |
| `btc_transactions_1000.csv` | `8b0130e3…` / 277,320 B | absent (identical copy on Desktop, untouched) | `data/mode_b/synthetic/btc_transactions_1000.csv` |
| `btc_presentation.csv` | `92dab2ba…` / 41,887 B | absent (an older, different copy on Desktop) | `data/mode_b/synthetic/btc_presentation.csv` |
| `btc_presentation174.csv` | `c67213dd…` / 37,500 B | absent | `data/mode_b/synthetic/btc_presentation174.csv` |
| `data/elliptic/elliptic_txs_classes.csv` | `2a134b34…` / 17,306 B | absent | `data/mode_a/fixtures/elliptic_synthetic_1605/` |
| `data/elliptic/elliptic_txs_edgelist.csv` | `47fb73f3…` / 22,384 B | absent | same |
| `data/elliptic/elliptic_txs_features.csv` | `c8e7d701…` / 2,001,572 B | absent | same |

**Deviation from the plan (B.7):**

- The plan put `btc_transactions*.csv` under `data/mode_b/raw/`. They went to `data/mode_b/synthetic/` instead, because address-checksum validation shows they are not real Bitcoin data (RB-13; evidence in `data/README.md`).
- The plan put the synthetic Elliptic fixture under `mode_a_elliptic/tests/fixtures/`. It went to `data/mode_a/fixtures/` instead, because the package skeleton is Phase 1. Its final location will be decided in Phase 1.

## 5. Other Phase 0 changes

| Change | Type |
|---|---|
| `scripts/cleanup_artifacts.py` → `archive/quarantine/cleanup_artifacts.py` (`git mv`), plus an unconditional `sys.exit(...)` guard before any import of `os`/`shutil`. Checked statically with the AST; **the script was never executed** | moved + 12-line guard |
| `.gitignore`: adds `outputs/`, `data/elliptic_bitcoin_dataset/`, `*.zip`, `.pytest_cache/` (keeps `output/`). Checked with `git check-ignore` | modified |
| `requirements.txt` (new): direct dependencies pinned to the installed versions | new |
| `docs/migration/phase0/pip_freeze_2026-11-15.txt` (new): full environment freeze | new |
| `data/MANIFEST.sha256` (new): 10 data files + `archive (1).zip` | new |
| `docs/migration/phase0/output_manifest.sha256`, `checkpoints_manifest.sha256` (new) | new |
| `data/README.md` (new): dataset provenance | new |
| `docs/migration/RESEARCH_BUGS_DEFERRED.md` (new): RB-01…RB-14 | new |

No source file under `src/`, `tests/` or the root `*.py` was edited.

## 6. Tests

`python -m unittest discover tests -v` gives **29 run: 27 pass, 1 fail, 1 error**, identical to the pre-Phase-0 baseline. Log: `test_baseline_2026-11-15.txt`.

- FAIL `test_mode_b_pipeline_execution`: reads the root stub CSV, which yields 0 transactions.
- ERROR `test_mode_b_artifact_isolation`: `output/hybrid_graph.npz` lacks `x_hybrid` (it was overwritten on 2026-11-13).

Both are pre-existing and data/path-caused (RB-14).

## 7. Preservation check

The SHA-256 of every file in `output/` (4), `dev_investigation/training_runs/` (6), `data/elliptic_bitcoin_dataset/` (3), `archive (1).zip` and the root `btc_transactions.csv` stub is **identical to the pre-Phase-0 backup manifest**. It was re-verified after the test run. Nothing was deleted or overwritten.
