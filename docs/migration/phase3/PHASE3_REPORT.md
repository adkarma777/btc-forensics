# Migration Phase 3: Data & Artifact Isolation (report)

**Approved:** 2026-11-15 ("YES"). **Pre-change commit:** `163f72e` (`.git/PHASE3_PRE_CHANGE_COMMIT`).

## 1. Commits

| Commit | Content |
|---|---|
| `e193a21` (3a) | Pure `git mv` (8 × `R100`): `configs/default.yaml` → `mode_a_elliptic/configs/default.yaml`; `dev_investigation/training_runs/run_20261103_121836/` (E1–E6 checkpoints + `VALIDITY.md`) → `checkpoints/mode_a/historical/run_20261103_121836/`. The two directories left empty were removed with `rmdir` (it refuses non-empty directories) |
| 3b | Path defaults, the Mode B test fixtures, `tests/test_paths.py`, this report |

## 2. Path changes (3b)

Only path strings and path defaults changed (applied by an exact-match edit tool that aborts on any unexpected match count), plus two `os.makedirs` lines needed for the new default directories.

| Area | Before | After |
|---|---|---|
| Mode A config location | `configs/default.yaml` | `mode_a_elliptic/configs/default.yaml`; the `--config` defaults of `train_hybrid_gnn.py` and `ablations.py` were updated |
| Mode A dataset paths (YAML, `data_loader` CLI, `elliptic_integration`, `audit_dataset`, `test_pipeline`) | `data/elliptic/…`, which **resolved via a fallback** to `data/elliptic_bitcoin_dataset/…` | `data/elliptic_bitcoin_dataset/…` (the **same files**, verified; the dataset stays in place per decision 2) |
| Mode A config `paths.*` (YAML and dataclass defaults) | `output`, `experiments/{metrics,predictions,configs,ablations}` | `outputs/mode_a`, `outputs/mode_a/{metrics,predictions,configs,ablations}` |
| Mode A writers (`baselines` predictions + its hard-coded `output/gnn_predictions.json` copy, `train_hybrid_gnn --elliptic`, `elliptic_integration`, `audit_dataset`, `verify_adversarial_leakage`) | `output/…`, `experiments/…` | `outputs/mode_a/…` (same file names). `baselines` gained `os.makedirs` for the secondary predictions copy |
| `mode_a_elliptic/verify_deep_acceptance.py` checklist | Mode A + **Mode B** artifacts under `output/` | Mode A entries → `outputs/mode_a/…`; the 2 Mode B entries were **removed with a justification comment** (Mode A must not depend on Mode B outputs) |
| Mode A config keys `raw_btc_csv`, `presentation_btc_csv` | in YAML and dataclass; **read nowhere** | Removed from the YAML. Kept in the dataclass, marked **DEPRECATED**, so that older YAML files still load (removing them broke loading the pre-migration YAML; caught and restored before commit) |
| Mode B default input (`main.py`, plus its fallbacks; mapper and feature-extractor CLIs) | root `btc_transactions.csv` (**corrupted 112-byte stub**), `btc_presentation.csv`, `btc_transactions_1000.csv`, `output/transactions.csv` | `data/mode_b/synthetic/…` (**synthetic data**, RB-13) |
| Mode B writers (`main.py`, mapper / renderer / extractor CLIs, `experimental/train_npz.py`, `train_hybrid_gnn --npz`) | `output/…` | `outputs/mode_b/…` (same file names) |
| `generate_presentation_dataset.py` default output | `btc_presentation.csv` in the CWD | `outputs/mode_b/btc_presentation.csv`, plus `os.makedirs`. It still runs on import (RB-17), but can no longer litter the repo root |
| `mode_b_bitcoin/tests/test_mode_b_isolation.py` | Read the root stub. The artifact test used the legacy `output/hybrid_graph.npz` and **passed vacuously** when it was absent, writing into `output/` | Uses `data/mode_b/synthetic/btc_transactions.csv`. The artifact test builds its NPZ from that data inside a **temporary directory**, and all artifacts stay there |

The frozen legacy `output/` is never written. New results go to the gitignored `outputs/mode_a/` and `outputs/mode_b/`.

## 3. New tests: `tests/test_paths.py` (7)

- No active code (the mode packages, `shared/`, `train_hybrid_gnn.py`) or the Mode A YAML references `output/` or `experiments/`.
- Output paths are namespaced: Mode A → `outputs/mode_a`, Mode B → `outputs/mode_b`, `shared/` → none. Mode A never references `data/mode_b`.
- The Mode A config's dataset files resolve (skipped only if the gitignored dataset is absent). The Mode B default input exists.
- The E1–E6 checkpoints at `checkpoints/mode_a/historical/…` have **SHA-256 identical to the Phase 0 manifest**, sit next to `VALIDITY.md`, and load strictly into `shared.models.TabularMLP` / `mode_a_elliptic.models.HybridGCN`.
- The frozen `output/` and the `data/` files match their SHA-256 manifests (they become a regression guard for every future change).

## 4. Verification

| Check | Result |
|---|---|
| `python -m pytest -q` | **43 passed, 3 failed.** The 3 failures are only `test_project.py` (legacy checks for artifacts that were never generated; Phase 5). **Both Mode B tests now pass** (RB-14 resolved). All 5 architecture + 7 path tests pass. The run wrote no files into the repository |
| Effective configuration | Old YAML (`163f72e`) vs new: `model`, `temporal_split` and `evaluation` are identical; the dataset paths resolve to the same files. The new YAML equals the `AppConfig()` defaults in every section, so even the CLIs' silent fallback (if an old `--config` path is passed) gives the same configuration |
| Golden outputs (`PYTHONHASHSEED=0`) | 8/8 identical, via both old and new import paths |
| Mode B end-to-end (`python main.py`, forensic heuristics + rendering; no training) | 200 synthetic transactions processed. Wrote **only** `outputs/mode_b/{btc_results.json, btc_btxc_forensix.html, hybrid_features.csv, hybrid_graph.npz}`. The D3 v7 script tag is present; the NPZ holds `x_hybrid` (200 × 29). Legacy `output/` unchanged |
| Mode A writers | Verified statically by `test_paths.py` (no training was run, per the rules) |
| Checkpoints | `torch.load` from the new location OK; strict state-dict load OK; hashes unchanged |
| Old commands (`--help`) | `main.py`, `elliptic_integration.py`, `train_hybrid_gnn.py`, `tangle_renderer.py`, `tangle_heuristic_mapper.py`: OK |

## 5. Recorded, not changed

- `dev_investigation/{checkpoint_validation,inspect_all_ckpts,inspect_ckpt,tmp_inspect_ckpt*}.py` hard-code the **old absolute** checkpoint path, so they will not find the relocated files. They are legacy ad hoc scripts, left untouched and due for `archive/` in Phase 5. Use `checkpoints/mode_a/historical/run_20261103_121836/` instead.
- `dev_investigation/full_training.py` (not runnable; RB-01) still names `dev_investigation/training_runs/` as its output location.
- The legacy `scripts/run_full_elliptic_pipeline.py` keeps its own `--output-dir` default, which is the frozen `output/`. It is the invalid cross-mode pipeline (RB-03/04): **running it would overwrite the frozen legacy artifacts**. It was left unchanged per the "track, keep, archive in Phase 5" decision. **Do not run it** without `--output-dir outputs/legacy_run/`.
- `test_project.py` (root) still checks the old `output/` artifact names; to be archived or replaced in Phase 5.
- The Mode B synthetic data yields only 6 parent edges and no dust flags (a data limitation, not a migration effect).
