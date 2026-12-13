# CLAUDE.md
**Project:** BTxC Forensix  
**Research Focus:** Explainable, Leakage-Resistant Graph Learning for Bitcoin Transaction Forensics  

---

## 1. System Overview

One project, two independent modules plus shared infrastructure (layout established by the 2026-11-15 architecture migration, `docs/migration/MIGRATION_LOG.md`):

- **Mode A: Elliptic AML graph ML (`mode_a_elliptic/`).** The Elliptic benchmark (203,769 transactions, 234,355 directed edges, all intra-timestep, 49 timesteps, 165 features). Temporal splitting, LR/RF/MLP/SparseGCN baselines, the dual-encoder `HybridGCN`, `DirectedHybridGCN`, LayerNorm, Focal Loss, Integrated Gradients. Never uses raw UTXO data. Exception: milestone M9 (Mode A + B fusion) reads the Elliptic++ address-transaction edge lists in `data/ellipticpp/` (address strings and Elliptic txIds only; never Elliptic++ labels, wallet features or transaction features) to compute causal address heuristics (`mode_a_elliptic/address_features.py`).
- **Mode B: raw Bitcoin UTXO forensics (`mode_b_bitcoin/`).** Algorithms 1–4 (change-address heuristics, DSU clustering), sweep/peel/wash/dust indicators, 29-D feature extraction, D3.js dashboard. Never uses Elliptic data or labels. GNN training on its tensor is EXPERIMENTAL (`mode_b_bitcoin/experimental/`, RB-05).
- **`shared/`**: only infrastructure used by both modes (seeding, metrics and threshold search, reporting, sparse adjacency, generic GCN/MLP layers, FocalLoss).
- **`app/main.py`**: the single CLI that selects a mode (dispatch only).

**Research status:** no validated benchmark result exists yet. E1–E6 (`checkpoints/mode_a/historical/`) were trained with test labels, and the Mode B CSVs are synthetic. The Elliptic features themselves contain look-ahead address aggregates (RB-26, Safar et al. 2026): treat M1–M8 numbers as results on the published features, not as leakage-free estimates (M9: without the flagged columns RF test PR-AUC drops 0.79 → 0.60, 0.65 with causal address features; M10: 0.69 with gradient boosting on C51 + 5 address flags + within-timestep neighbour aggregates; M11: 0.72 adding causal, label-derived address taint, the best leakage-screened result; M12: causal forwarding-chain and peel/sweep pattern features add nothing on top, 0.72; M13, a second protocol with rolling refits on labels up to t − 1: 0.76, 0.85 when refitting on every label up to t − 1 (M13b: permuted-label gate passed; gain fades to +0.02–0.03, CI includes 0, at label delays 4–8), late window 0.06 → 0.15/0.40; not a fixed-split result). Bug log: `docs/RESEARCH_BUG_LOG.md` (no entry Open since 2026-12-13; RB-23 capacity matching partly open, RB-26 permanent); which docs to trust: `docs/README.md`. Discovery audit: `docs/CLAUDE_PROJECT_UNDERSTANDING.md`.

---

## 2. Core Commands & Workflows

```bash
python -m pytest -q                                   # all active tests (pytest.ini testpaths)

python -m app.main                                    # overview; `python -m app.main mode-a|mode-b` lists commands
python -m app.main mode-a audit-data                  # Elliptic dataset audit -> outputs/mode_a/
python -m app.main mode-a train --epochs 100 --seeds 42 123   # multi-seed benchmark (TRAINS; long-running)
python -m app.main mode-a verify-leakage              # adversarial leakage suite (synthetic data)
python -m app.main mode-b analyze --input data/mode_b/synthetic/btc_transactions.csv   # heuristics + D3 dashboard -> outputs/mode_b/
python -m app.main mode-b train-npz --npz outputs/mode_b/hybrid_graph.npz             # EXPERIMENTAL
```

Legacy commands (`python train_hybrid_gnn.py --elliptic`, `python main.py`, `python elliptic_integration.py`, …) still work through logic-free compatibility shims at the old paths. `mode-a ablate` is exploratory (untuned M1 defaults; RB-16 fixed 2026-12-13), not a benchmark.

---

## 3. Architecture & Key Modules

```
app/main.py                      unified CLI (runpy dispatch; imports neither mode statically)
mode_a_elliptic/                 config.py + configs/default.yaml, data_loader.py, temporal_split.py,
                                 graph_builder.py (filter_temporal_edges), models.py (HybridGCN, DirectedHybridGCN),
                                 baselines.py, train.py, elliptic_integration.py, ablations.py, explain.py,
                                 audit_dataset.py, verify_adversarial_leakage.py, verify_deep_acceptance.py, tests/,
                                 address_features.py + m9/ (M9 fusion; models.FusionHybridGCN),
                                 neighbour_features.py + m10/ (M10 gradient boosting + graph features),
                                 taint_features.py + m11/ (M11 causal address taint, label-derived),
                                 pattern_features.py + m12/ (M12 causal multi-hop patterns, label-free)
                                 m13/ (M13 rolling retraining with a label delay: second evaluation protocol)
mode_b_bitcoin/                  tangle_heuristic_mapper.py, dust_attack.py, hybrid_feature_extractor.py,
                                 feature_extractor.py, tangle_renderer.py (D3.js), main.py,
                                 generate_presentation_dataset.py, experimental/train_npz.py, tests/
shared/                          evaluate.py, models.py, graph_builder.py, reporting.py, seeding.py
tests/                           test_architecture.py (boundaries), test_paths.py (data/output isolation), test_app_cli.py
data/elliptic_bitcoin_dataset/   real Elliptic CSVs (gitignored; location fixed)
data/ellipticpp/                 Elliptic++ AddrTx/TxAddr edge lists for M9 (gitignored; SHA-256 in m9_preregistration.yaml)
data/mode_a/fixtures/, data/mode_b/synthetic/   synthetic data (see data/README.md, MANIFEST.sha256)
checkpoints/mode_a/historical/   E1-E6 checkpoints + VALIDITY.md (historical, invalid as test results)
outputs/mode_a/, outputs/mode_b/ all new results (gitignored)
output/                          FROZEN legacy artifacts: never write here
archive/                         inactive, preserved material (archive/README.md); never import it
```

---

## 4. Methodological Invariants (Do Not Violate)

1. **Strict Chronological Splitting:**
   - Train: Timesteps 1–30.
   - Validation: Timesteps 31–34 (Used *exclusively* for hyperparameter tuning & threshold calibration).
   - Test: Timesteps 35–49 (Zero lookahead; evaluated with fixed threshold $T^*$).
   - Exception 4 (rolling-retraining protocol, M13): a pre-registered SECOND evaluation protocol may score test timestep t with a model refitted on labels of timesteps ≤ t − d (label delay d ≥ 1; fit ≤ H − 4, threshold H − 3..H, H = t − d). Every label of a timestep > H must be masked before any feature, fit or threshold (unit-tested by label perturbation), hyperparameters stay those locked on ts ≤ 34, and results are reported next to, never instead of, the fixed split. Currently `mode_a_elliptic/m13/`.
2. **Preprocessing Anti-Leakage:**
   - Feature scalers (`StandardScaler`) must be fitted *strictly* on training period nodes ($t \le 30$).
3. **Layer Normalization vs Batch Normalization:**
   - Do NOT use `nn.BatchNorm1d` on the full graph. Monolithic BatchNorm leaks future node statistics into past node representations. Always use `nn.LayerNorm(hidden_dim)`.
4. **165 Numerical Features:**
   - The feature CSV contains 167 columns: column 0 is `txId`, column 1 is `timestep`. Exactly 165 features (93 local, 72 aggregated) must be used as numerical inputs for the main benchmark (M1, M2, M4); `txId` and `timestep` are never inputs.
   - Exception: a pre-registered extension may append derived features, provided they are computed without labels, are row-aligned and leakage-tested, and are reported as a separate, clearly labelled experiment. Currently M3 (`mode_a_elliptic/structural_features.py`, 165 + 8 edge-list features) and M8 (`mode_a_elliptic/motif_features.py`, + 11 motif features, 184 total; `mode_a_elliptic/m8/`). The invalid 178-D bridge (RB-03) never qualifies.
   - Exception 2 (stacking): a pre-registered extension may append a label-derived score only if it is cross-fitted out-of-timestep (a training node's score never comes from a model that saw its timestep's labels; all edges are intra-timestep), the cross-fitting is unit-tested, a shuffled-label leakage gate passes, and results are reported as a separate, clearly labelled stacking experiment, never as a 165-feature benchmark result. Currently T2G (M6 exploratory, M7 confirmatory: `mode_a_elliptic/m7/`) and M11 address taint (`mode_a_elliptic/taint_features.py`, `mode_a_elliptic/m11/`), whose rule is stricter than cross-fitting: a row at timestep t reads only labels of timesteps ≤ min(t − 1, H), H = 30 for fit/threshold and 34 for test (never a test label), unit-tested by label perturbation and truncation, plus a permuted-label gate.
   - Exception 3 (address fusion, M9): label-free address heuristics may be appended if every column of a transaction at timestep t depends only on address activity of timesteps ≤ t (prior counts strictly < t; clustering at the end of t), this is unit-tested by truncation, the source edge lists are SHA-256-pinned, and the experiment uses the screened Elliptic set C51 (indices 0–20, 93–110, 117–128; RB-26). Reported as a separate, clearly labelled experiment, never as a 165-feature benchmark result. Currently `mode_a_elliptic/address_features.py` (16 columns, `mode_a_elliptic/m9/`) and M10 (`mode_a_elliptic/neighbour_features.py`: within-timestep neighbour aggregates of C51 and the 5 binary address flags, intra-timestep edges only; `mode_a_elliptic/m10/`) and M12 (`mode_a_elliptic/pattern_features.py`: 14 causal multi-hop pattern columns (forwarding chains, peel/sweep/fan-out), same-timestep cycles collapsed into SCCs; `mode_a_elliptic/m12/`).
5. **Masking Unknown Nodes:**
   - Unknown transactions (`class == -1`) must never contribute to supervised cross-entropy or focal losses.

---

## 5. Repository Rules

1. **Module boundaries:** `mode_a_elliptic` and `mode_b_bitcoin` may import `shared` only; `shared` and `app` import neither mode statically; nothing imports `archive/` or the legacy shim paths (`src.*`, root-level modules). Enforced by `tests/test_architecture.py`.
2. **Outputs:** Mode A writes only under `outputs/mode_a/`, Mode B only under `outputs/mode_b/`. Never write to the frozen `output/` (checked against its SHA-256 manifest by `tests/test_paths.py`).
3. **Preservation:** never delete or overwrite datasets, checkpoints or historical results; move obsolete material to `archive/` with `git mv` and a justification. Never run `archive/quarantine/cleanup_artifacts.py`. `archive/run_full_elliptic_pipeline.py` is invalid (RB-03/RB-04); it now refuses to write into `output/`, but do not use its results.
4. **Research bugs** are logged in `docs/RESEARCH_BUG_LOG.md` and fixed only in approved milestones. Never present E1–E6 metrics, Mode B GNN metrics or archived report numbers as results.
5. **Excluded edits:** the unstaged 178-D bridge in `mode_b_bitcoin/feature_extractor.py` (RB-03) must never be committed; see `archive/patches/`.
