# archive/patches: working-tree edits kept out of the pre-migration baseline (2026-11-15)

These edits existed only as **unstaged** changes when the baseline commit `chore: establish pre-migration baseline` was made. By decision, they were excluded from that commit. They are preserved here (and remain unmodified in the working tree until you decide what to do with them). They are also in the file backup `C:\Users\advis\Documents\btc-forensics_BACKUP_pre-migration_2026-11-15\` and in git snapshot `eac43d7` (tag `pre-migration`).

| File | Content | Why it was excluded |
|---|---|---|
| `2026-11-15_feature_extractor_178D_bridge.patch` | +76 lines to `src/feature_extractor.py`: `compute_forensic_flags()` and `build_hybrid_feature_matrix()` (the 165 Elliptic + 13 forensic = 178-D matrix, used only by the untracked `scripts/run_full_elliptic_pipeline.py`) | **Invalid research logic**: flags are computed on Elliptic edges disguised as UTXO transactions and written onto unrelated node rows (RB-03). Kept for investigation |
| `2026-11-15_feature_extractor_WORKTREE_with_bridge.py.txt` | A full copy of the working-tree `src/feature_extractor.py` that includes the bridge (SHA-256 prefix `f9195ccbba322c1f`) | Redundant safety copy (`.txt`, so it can never be imported) |
| `2026-11-15_accidental_unstaged_edits.patch` | `MODEL_ARCHITECTURE.md` (+ a stray `/` line), `project_structure.txt` (+ a trailing space), `scratch/extract_pdf.py` (`import sys` → `jbn import sys`, a syntax error) | They look like accidental keystrokes |

Recovery, from the repo root:

```bash
git apply --check archive/patches/<name>.patch   # verify first
git apply archive/patches/<name>.patch
```

Both patches were verified on 2026-11-15 to apply cleanly to the baseline versions and to reproduce the working-tree edits exactly.
