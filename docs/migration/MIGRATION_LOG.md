# Architecture Migration Log (2026-11-15)

**Branch:** `migration/two-module-layout`. The original branch `feature/unified-btxc-forensics` is untouched at `2174024`.
**Rollback points:**

- tag `pre-migration` / branch `backup/pre-migration-2026-11-15` (`eac43d7`): the full pre-migration working tree, including uncommitted work;
- file backup `C:\Users\advis\Documents\btc-forensics_BACKUP_pre-migration_2026-11-15\` (all 277 files, incl. `.git`, data and `output/`; manifest alongside).

Every phase is one or two revertible commits. Commits ending in "a" are pure `git mv` (all `R100`, so `git log --follow` works); commits ending in "b" carry the edits.

| Phase | Commit | Summary | Report |
|---|---|---|---|
| 0 | `dcf1e21` | Baseline: the reviewed original staged work + Phase 0 safety (cleanup script quarantined, `.gitignore`, `requirements.txt`, manifests, deleted CSVs restored to `data/`) | `phase0/PHASE0_REPORT.md` |
| 0 | `31ce288` | `.gitattributes`: dataset CSVs stored byte-for-byte (CRLF fix) | `phase1/PHASE1_REPORT.md` |
| 0 | `ce1e5ca` | Track the legacy `run_full_elliptic_pipeline.py`, unchanged | `phase1/PHASE1_REPORT.md` |
| 1a | `df642ed` | 19 single-mode files → `mode_a_elliptic/`, `mode_b_bitcoin/` | `phase1/PHASE1_REPORT.md` |
| 1b | `cc50e81` | 15 compatibility shims at the old paths | `phase1/PHASE1_REPORT.md` |
| 2a | `1bc4cc4` | 6 files to be split → `shared/` / modes | `phase2/PHASE2_REPORT.md` |
| 2b | `163f72e` | Verbatim splits (38/38 units AST-identical), 58 import rewrites, `shared/`, architecture test | `phase2/PHASE2_REPORT.md` |
| 3a | `e193a21` | Config → `mode_a_elliptic/configs/`; E1–E6 → `checkpoints/mode_a/historical/` | `phase3/PHASE3_REPORT.md` |
| 3b | `d6c40d0` | Per-mode data and output paths; Mode B tests on Mode B data (RB-14 resolved); path tests | `phase3/PHASE3_REPORT.md` |
| 4 | `1475723` | Unified CLI `python -m app.main {mode-a,mode-b}`; single-mode entry points; CLI tests | `phase4/PHASE4_REPORT.md` |
| 5a | `d0d2afd` | 46 obsolete files / docs → `archive/`, `docs/<area>/`; bug log → `docs/RESEARCH_BUG_LOG.md` | `phase5/PHASE5_REPORT.md` |
| 5b | *(this commit)* | README, CLAUDE.md, archive index, bug-log format, `pytest.ini`, legacy-pipeline shim, doc path fixes | `phase5/PHASE5_REPORT.md` |

## Invariants held throughout (re-verified at each phase)

- No algorithm, hyperparameter, split or training procedure changed. Moved code is byte- or AST-identical.
- The 8 golden outputs are identical in every phase (Mode B results, 29-D features, edges, D3 HTML; Mode A masks, scaler, scaled features, adjacency; `PYTHONHASHSEED=0`).
- Datasets, fixtures, the E1–E6 checkpoints and the frozen `output/` match their SHA-256 manifests. The external backup is intact.
- No training was run. The cleanup script was never executed.
- The excluded 178-D bridge edit stayed unstaged (identical to `archive/patches/…bridge.patch`).

## Test history (`python -m pytest -q`)

| Point | Result |
|---|---|
| Pre-migration | 29 passed, 5 failed (3 × `test_project.py` artifacts, 2 × Mode B data) |
| After Phase 1 | 29 / 5 (identical per-test outcomes) |
| After Phase 2 | 34 / 5 (+5 architecture tests) |
| After Phase 3 | 43 / 3 (+7 path tests; the 2 Mode B tests fixed via their data path) |
| After Phase 4 | 51 / 3 (+8 CLI tests) |
| After Phase 5 | **49 passed, 0 failed**. `archive/test_project.py` is no longer collected (`pytest.ini`): its 2 passing smoke checks and 3 failing legacy-artifact checks left the count (51 − 2 = 49 passed) |

**Note:** the Phase 0–4 reports name the bug log by its old path, `docs/migration/RESEARCH_BUGS_DEFERRED.md` (now `docs/RESEARCH_BUG_LOG.md`), and the files at their pre-Phase-5 locations. They are kept unchanged as historical records.
