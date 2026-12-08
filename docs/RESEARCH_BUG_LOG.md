# Research Bug Log

Research-correctness issues found during the discovery audit and the 2026-11-15 architecture migration. Per the migration rules these are **logged, not fixed**. Each one will be corrected in a separately approved milestone.

**Evidence:** `docs/CLAUDE_PROJECT_UNDERSTANDING.md` (discovery audit; written before the migration, so it uses the old paths) and `docs/migration/phase*/PHASE*_REPORT.md`.

**History:** this file was `docs/migration/RESEARCH_BUGS_DEFERRED.md` until Phase 5. The "Affected module" column gives **current** paths.

| ID | Severity | Affected module (current path) | Issue | Impact | Status | Found |
|---|---|---|---|---|---|---|
| RB-01 | CRITICAL | `archive/dev_investigation/full_training.py`; `checkpoints/mode_a/historical/run_20261103_121836/` | The E1–E6 grid computes the loss, model selection, threshold and "test" metrics over **all** labeled nodes, including validation and test | E1–E6 metrics are in-sample (`num_labeled_test = 46,564`) and **invalid as test results**; the checkpoints were trained on test labels | **Superseded** (M1): the valid feature-matched grid is `mode_a_elliptic/experiment_grid.py`; the historical artifacts remain invalid and are kept as records | Discovery |
| RB-02 | CRITICAL | `archive/historical_reports/reports/experimental_results.md` | Reports results from the 1,605-node **synthetic fixture** (346 test nodes) as the Elliptic benchmark | Headline thesis numbers have no evidential value | Open | Discovery |
| RB-03 | CRITICAL | `archive/run_full_elliptic_pipeline.py`; the bridge in `archive/patches/2026-11-15_feature_extractor_178D_bridge.patch` | Treats Elliptic edges as UTXO transactions; the 13 forensic columns are misaligned with nodes; 8 of 13 are constant | The 178-D "forensic-enhanced" matrix in the frozen `output/` is meaningless | Superseded (2026-11-16): the bridge stays archived; M3 replaces it with 8 edge-list-only structural features (`mode_a_elliptic/structural_features.py`, tested for alignment and leakage, pre-registered; result: no significant effect) | Discovery |
| RB-04 | HIGH | `archive/run_full_elliptic_pipeline.py` | ts ≤ 30 adjacency used for all inference; unknown labels in threshold selection; no test evaluation; predictions not exported; SparseGCN labelled "E4 HybridGCN". **Default `--output-dir` is the frozen `output/`** | Invalid pipeline; running it with defaults overwrites the historical artifacts | Open | Discovery |
| RB-05 | HIGH | `mode_b_bitcoin/experimental/train_npz.py` | Label = `risk_score > 0.15`, while `risk_score` is also an input (circular); row-index split; SparseGCN labelled "Hybrid GCN" | Mode B GNN metrics do not measure detection | Open | Discovery |
| RB-06 | HIGH | `mode_a_elliptic/baselines.py` | "Pure GCN" (93 features) vs HybridGCN (165) confounds features with architecture | Hybrid-vs-GCN comparisons are not attributable | **Resolved for M1** (`experiment_grid.py` evaluates SparseGCN and MLP on both 93 and 165 features). The default `run_all_baselines` table is unchanged | Discovery |
| RB-07 | MEDIUM | `mode_b_bitcoin/tangle_heuristic_mapper.py` | `detect_double_spending` checks duplicate addresses within one tx (not a double-spend); `detect_double_tagging` ignores its time window; peeling does not match its docstring (`PEELING_CHAIN_MIN_LEN` undefined) | Detector names overclaim; flags unreliable | Open | Discovery |
| RB-08 | MEDIUM | `mode_a_elliptic/config.py`, `mode_a_elliptic/configs/default.yaml`, `mode_a_elliptic/ablations.py`, docs | Dimension constants and labels: `in_dim: 166`, "Local (94)", "Full (166)", external "179" | Inconsistent feature-dimension reporting (correct: 165 = 93 + 72; 178 for the invalid bridge) | Open | Discovery |
| RB-09 | MEDIUM | `mode_b_bitcoin/tangle_heuristic_mapper.py`, `mode_b_bitcoin/dust_attack.py` | DSU, peel, dust and double-tagging statistics use the whole (future-inclusive) dataset | Not causal; unsuitable as ML features without prefix-only variants | Open | Discovery |
| RB-10 | MEDIUM | `mode_a_elliptic/baselines.py`, tests | No production-level leakage test of `run_all_baselines` | Leakage resistance asserted only on helpers and synthetic data | **Resolved** (M1): `mode_a_elliptic/tests/test_production_leakage.py` runs all six production runners under test-label, future-feature and future-edge perturbations (it found RB-18). **M1 audit: coverage gaps for LR/RF/MLP/SparseGCN logged as RB-25 (Open)** | Discovery |
| RB-11 | MEDIUM | `mode_a_elliptic/baselines.py` | Population std (ddof = 0); no checkpoints or provenance saved | Reproducibility and uncertainty reporting are weak | **Partly resolved** (M1): `experiment_grid.py` records provenance (commit, dataset SHA-256, versions, config) and reports the sample std plus a paired bootstrap. Model checkpoints are still not saved. **M1 audit: checkpoint part re-scoped as RB-22 (Open)** | Discovery |
| RB-12 | MEDIUM | `docs/**`, `archive/historical_reports/**` | Overclaims ("court-admissible", "0 failed tests", "strictly leakage-resistant") | Thesis text must not reuse these claims | Open | Discovery |
| RB-13 | HIGH | `data/mode_b/synthetic/*.csv`; `mode_b_bitcoin/main.py` (default input) | All Mode B CSVs contain checksum-invalid Bitcoin addresses (0% valid Base58Check/Bech32): synthetic, not "real BTC data". `btc_transactions.csv` equals the generator's `btc_presentation.csv` with line endings normalized | No Mode B result on real Bitcoin data exists | Open | Phase 0 |
| RB-14 | LOW | `mode_b_bitcoin/tests/test_mode_b_isolation.py` | Tests hard-coded the corrupted root `btc_transactions.csv` stub and the overwritten legacy NPZ | 2 Mode B tests failed | **Resolved** (Phase 3: tests use `data/mode_b/synthetic/` and a temporary NPZ) | Phase 0 |
| RB-15 | LOW | `mode_b_bitcoin/tangle_heuristic_mapper.py` (`cluster_and_analyze`) | Cluster IDs are assigned by iterating a Python `set`, so they are non-deterministic across runs (hash randomization). Membership, flags and change addresses are deterministic | Results JSON / D3 HTML differ between runs unless `PYTHONHASHSEED` is fixed | Open | Phase 1 |
| RB-16 | MEDIUM | `mode_a_elliptic/ablations.py` | Imports the non-existent `train_eval_directed_sparse_gcn` from `baselines`, so it **cannot be imported** (also at the pre-migration commit) | The ablation runner is non-functional; the ablation results cited in older docs cannot come from this code | Open | Phase 1 |
| RB-17 | LOW | `mode_b_bitcoin/generate_presentation_dataset.py` | No `__main__` guard: **importing it writes a CSV** (default now `outputs/mode_b/btc_presentation.csv`) | Side effect on import | Open | Phase 1 |
| RB-18 | HIGH (latent) | `mode_a_elliptic/baselines.py` (`train_eval_hybrid_gcn`, `train_eval_directed_hybrid_gcn`) | After training, the validation probabilities used for the **decision threshold** and all exported predictions were computed with the full test-period graph (`test_adj`), so train/val nodes could see test-period neighbours (`train_eval_sparse_gcn` was already correct) | Future-information leakage into threshold selection on any graph with cross-period edges. **Numerically zero on Elliptic**: every edge is intra-timestep, and the period-restricted and full adjacency rows of all past nodes are identical (verified) | **Resolved** (M1): threshold from `val_adj`; each node exported with its own period's graph; guarded by `test_production_leakage.py` T2/T3 | M1 |
| RB-19 | MEDIUM | `mode_a_elliptic/baselines.py` (neural runners); `mode_a_elliptic/experiment_grid.py` (`runs.json`) | Selected (best-validation) epoch and number of epochs trained are not recorded | "100 epochs" is only the maximum; training length cannot be reported. Details below | Open | M1 audit |
| RB-20 | MEDIUM | `mode_a_elliptic/experiment_grid.py` (`_paired_bootstrap`) | Bootstrap resamples test transactions as i.i.d.; excludes seed variance; no multiplicity correction; PR-AUC only | CIs probably too narrow; per-seed "significance" overstated. Details below | Open | M1 audit |
| RB-21 | LOW (latent) | `shared/evaluate.py` (`calculate_forensic_metrics`, `evaluate_temporal_breakdown`) | Single-class subsets get placeholder PR-AUC 0.0 / ROC-AUC 0.5 instead of "undefined" | Would fabricate per-timestep values; not triggered in M1. Details below | Open | M1 audit |
| RB-22 | MEDIUM | `mode_a_elliptic/baselines.py`; `mode_a_elliptic/experiment_grid.py` | No model checkpoints are saved (re-scoped remainder of RB-11) | Predictions cannot be reproduced from weights; real-data reproducibility not demonstrated. Details below | Open | M1 audit |
| RB-23 | HIGH | `mode_a_elliptic/experiment_grid.py`; `mode_a_elliptic/baselines.py`; `mode_a_elliptic/configs/default.yaml` | No per-model tuning; unmatched parameter counts; RF-93 / LR-93 missing | Model ranking reflects shared default settings, not each model at its best. Details below | Open | M1 audit |
| RB-24 | LOW | `mode_a_elliptic/experiment_grid.py` (`main`) | `provenance.json` is written only when the run finishes | A crashed run leaves metrics without provenance. Details below | Open | M1 audit |
| RB-25 | MEDIUM | `mode_a_elliptic/tests/test_production_leakage.py` | Production leakage tests check only the **threshold** of LR, RF, MLP and SparseGCN, not their weights or probabilities; reduced settings (12 epochs, 25 trees); no test of the `experiment_grid.py` probability-capture wrapper | A leak that changes these models' outputs without moving the threshold would go undetected. Details below | Open | M1 audit |
| RB-26 | CRITICAL | the Elliptic dataset itself (`data/elliptic_bitcoin_dataset/elliptic_txs_features.csv`); every Mode A result M1-M8 | Safar et al. (2026, FSI: Digital Investigation 57, 302124) show by exact reconstruction that local features 23-94 (column indices 21-92) are aggregates of the participating addresses computed at block 575,059, after the test period, and that aggregated features summarise all neighbours at that time (successors = later spends) | Look-ahead (temporal) leakage and train/test entity coupling in the 165 input columns; M1-M8 test metrics are likely optimistic. Our train-fitted StandardScaler cancels the dataset's global z-score (affine), so their normalisation leak does not apply | Open; quantified by M9: removing the flagged columns costs RF −0.19 and HybridGCN −0.40 test PR-AUC (section 9f) | 2026-11-23 |

---

## Detailed entries from the M1 independent verification (RB-19 to RB-24)

Source: `docs/research/M1_INDEPENDENT_VERIFICATION_REPORT.md` (audit of commit `bb788e5`, run `outputs/mode_a/runs/m1_baseline_20261115/`). Added on approval, 2026-11-15. None of these entries is resolved. An entry may be marked resolved only after the corrective work is implemented **and** independently verified.

### RB-19: Selected epoch and training length not recorded

- **Affected module:** `mode_a_elliptic/baselines.py` (`train_eval_tabular_mlp`, `train_eval_sparse_gcn`, `train_eval_hybrid_gcn`, `train_eval_directed_hybrid_gcn`); `mode_a_elliptic/experiment_grid.py` (`runs.json`).
- **Description:** each neural runner trains for at most `epochs` (100) with early stopping (patience 15 on validation F1) and restores the best-validation state. Neither the selected (best) epoch nor the number of epochs actually run is returned or stored.
- **Evidence:** report §5 F-5 and §11. The 40 records in `runs.json` contain no epoch field, and the claim "100 epochs per training run" could not be verified.
- **Research impact:** training length and convergence cannot be reported or compared between models. Early stopping at very different epochs could partly explain the seed instability (e.g. HybridGCN F1 0.538–0.695). The M1 table can only state "max 100 epochs".
- **Recommended corrective action:** return `best_epoch`, `epochs_run`, `stopped_early` and the best validation F1 from every neural runner. Store them in `runs.json` and add a test asserting they are present and consistent (`best_epoch ≤ epochs_run ≤ epochs`).
- **Status:** Open.

### RB-20: Bootstrap ignores dependence and seed variance

- **Affected module:** `mode_a_elliptic/experiment_grid.py` (`_paired_bootstrap` and its use in `main`).
- **Description:** the paired bootstrap resamples the 16,670 test transactions independently. Test transactions are clustered by timestep and connected in the transaction graph. The intervals are conditional on one trained model per seed, so they exclude training (seed) variance. Seven comparisons are made without a multiple-comparison correction, and only ΔPR-AUC is bootstrapped (not F1).
- **Evidence:** report §9 B-1(a)–(d). Hybrid-vs-Directed and Hybrid-vs-SparseGCN-165 have per-seed CIs that exclude 0 **in opposite directions** on different seeds, so the per-seed CIs overstate certainty.
- **Research impact:** the confidence intervals are probably too narrow, and "significant" per-seed differences cannot be cited as statistical significance of a model difference. The thesis may report only the seed-level means/SDs and the per-seed CIs with this caveat.
- **Recommended corrective action:** add a timestep-block (cluster) bootstrap that resamples whole test timesteps, pooled over seeds (hierarchical: seeds × timesteps). Report seed-level paired tests with enough seeds, a Holm correction across comparisons, and F1 intervals too. Keep the transaction-level bootstrap only as a labelled secondary analysis.
- **Status:** Open.

### RB-21: Placeholder metrics for single-class subsets

- **Affected module:** `shared/evaluate.py` (`calculate_forensic_metrics`, the AUC helper and `evaluate_temporal_breakdown`).
- **Description:** when a subset contains only one class, the metric code returns PR-AUC 0.0, ROC-AUC 0.5 and F1 0 instead of marking the values undefined.
- **Evidence:** report §10 T-1. Not triggered in M1: every test timestep has ≥ 2 illicit transactions.
- **Research impact:** latent. On other data, or on finer per-timestep or per-cluster slices, the code would produce fabricated numbers that then enter means and plots.
- **Recommended corrective action:** return `None`/NaN with a `defined: false` flag (plus counts) for undefined metrics. Exclude undefined cells from aggregates explicitly, and add a unit test for single-class input.
- **Status:** Open (latent).

### RB-22: No model checkpoints (re-scoped from RB-11)

- **Affected module:** `mode_a_elliptic/baselines.py` (all runners); `mode_a_elliptic/experiment_grid.py`.
- **Description:** the runners return metrics and probabilities only. No `state_dict`, fitted sklearn estimator, architecture description or threshold is written per run. RB-11 was "partly resolved" because provenance is recorded, but its checkpoint part remains open and is tracked here.
- **Evidence:** report §11. Loading weights or reproducing the saved predictions from them is impossible, and reproducibility was demonstrated only on the fixture, not on real data.
- **Research impact:** the M1 predictions cannot be regenerated or re-scored without retraining. The trained models cannot be explained (e.g. with Integrated Gradients) or re-evaluated on new slices. Reproducibility is documented but not demonstrated.
- **Recommended corrective action:** for every completed (model, seed), save the weights (`state_dict`, or a joblib estimator for LR/RF), the constructor arguments (`in_dim`, `local_dim`, hidden size, …), the scaler, the selected threshold, the selected epoch (RB-19) and a SHA-256 manifest. Write them to a new milestone directory and never into the frozen M1 run. Add a reload-and-reproduce test that reproduces the saved probabilities exactly (or within float32 tolerance).
- **Status:** Open.

### RB-23: Fairness: untuned shared settings, unequal capacity, incomplete grid

- **Affected module:** `mode_a_elliptic/experiment_grid.py`; `mode_a_elliptic/baselines.py`; `mode_a_elliptic/configs/default.yaml`.
- **Description:** every neural model uses the same hidden size 64, dropout 0.2, lr 0.005, weight decay 1e-4, focal(0.75, 2), patience 15 and max 100 epochs, and LR/RF use fixed settings. No model was tuned. Parameter counts differ widely (SparseGCN-165: 10,882; HybridGCN: 28,034 (2.6×); DirectedHybridGCN: 44,418 (4.1×)). RF-93 and LR-93 were not run. How the shared constants were chosen originally is unknown, and they may have been informed by earlier leaky experiments (RB-01).
- **Evidence:** report §5 F-1, F-2, §3.2 (assumption), §13 L-c and L-i.
- **Research impact:** the M1 ranking (RF > MLP-93 > Hybrid ≈ Directed ≫ SparseGCN, MLP-165 ≫ LR) compares models at shared defaults, not at their best. Weak results (MLP-165, SparseGCN) may reflect untuned settings. Hybrid-vs-SparseGCN and Directed-vs-Hybrid confound architecture with capacity. Neither superiority nor inferiority of HybridGCN can be claimed beyond "under shared default settings".
- **Recommended corrective action:** run validation-only hyperparameter tuning with an equal, pre-declared budget for every configuration, and select on the validation split (ts 31–34) only. Report parameter counts and compute costs, add capacity-matched variants, and complete the 93/165 grid for LR and RF.
- **Status:** Open.

### RB-24: Provenance written only at the end of a run

- **Affected module:** `mode_a_elliptic/experiment_grid.py` (`main`).
- **Description:** `runs.json` is rewritten after every model, but `provenance.json` is written only after all runs finish.
- **Evidence:** report §2 P-1. It did not affect M1, because the run completed.
- **Research impact:** a crash mid-run leaves per-run metrics without the commit, dataset hashes, versions and config needed to interpret them.
- **Recommended corrective action:** write `provenance.json` at start-up (status `running`) and update it at the end (status `completed`/`failed`, timings). Add a test that a run interrupted after the first model still has provenance.
- **Status:** Open.

### RB-25: Partial production leakage tests for LR, RF, MLP and SparseGCN

- **Affected module:** `mode_a_elliptic/tests/test_production_leakage.py`; indirectly `mode_a_elliptic/experiment_grid.py` (the probability-capture wrapper).
- **Description:** tests T1–T3 compare the train/val probabilities only for HybridGCN and DirectedHybridGCN. For LR, RF, MLP and SparseGCN the test helper records only the selected threshold and stores `None` for the probabilities. The tests also run with reduced settings (12 epochs, RF with 25 trees) rather than the benchmark settings (max 100 epochs, 150 trees). The `experiment_grid.py` wrapper that captures test probabilities is covered only by a smoke test asserting the captured labels equal the test labels. Nothing bounds how much validation labels influence a model, which is legitimate but untested.
- **Evidence:** report §3.3 OBSERVATION L-1 and §13 L-g; `test_production_leakage.py` lines 58–61 (threshold-only capture for LR/RF/MLP/SparseGCN). The audit's runtime trace (§3.2) found no leak in the current code, so this is a **coverage gap, not a detected leak**.
- **Research impact:** the claim "verified free of test-label, future-feature and future-edge leakage" rests on the runtime trace and code review for these four runners, not on a regression test. A future code change could introduce a leak that the suite would miss. RB-10 stays resolved for its original scope (a production-level test now exists).
- **Recommended corrective action:** extend T1–T3 so that every runner returns its probabilities, and assert that the train/val-node probabilities (and, where they exist, the weights) are unchanged under the test-period perturbations. Add one test at the benchmark settings (100 epochs / 150 trees, on the fixture) and a test of the `experiment_grid.py` capture wrapper under the same perturbations. Planned as part of M2.0 (`docs/research/M2_PLAN.md`).
- **Status:** Open.

### RB-26: Look-ahead address aggregates inside the Elliptic features

- **Affected module:** the Elliptic feature CSV itself; therefore every Mode A experiment that uses the 165 columns (M1-M8).
- **Description:** Safar, Pluskal, Vesely, Rysavy (2026), "The enemy of reproducibility is opacity: What's inside the Elliptic bitcoin dataset (and why it is wrong)", Forensic Science International: Digital Investigation 57, 302124, recovered the meaning of 91 of 94 local and 60 of 72 aggregated features (mapping: github.com/nesfit/DeanonymizedEllipticBitcoinDataset). Only local features 2-22 (column indices 0-20) describe the transaction itself. Local features 23-94 (indices 21-92) aggregate the received/sent BTC, balance, transaction counts and lifetime of the input and output addresses **as of block 575,059**, after the end of the test period. Aggregated features 95-130 (indices 93-128) summarise predecessor transactions, 131-166 (indices 129-164) successor (spending) transactions, both computed from all neighbours at dataset construction; 113-118 and 149-154 have no recovered meaning.
- **Evidence:** the paper's end-to-end reconstruction (exact agreement for all deanonymised features). Our own label-free check (M9 `verify-data`, 2026-11-23) independently confirms the semantics of two columns: the Elliptic++ unique input/output address counts are exact affine functions of features 7 and 15 (R^2 = 1.0000 / 0.9996).
- **Research impact:** training and test transactions carry information about future address activity, and transactions that share an address share feature values across splits. All M1-M8 numbers are likely optimistic as estimates of detecting new transactions at their own time. The global z-score anonymisation does **not** affect our pipeline: our StandardScaler is re-fitted on training nodes, and re-standardising an affine transform of a column gives exactly the same result.
- **Recommended corrective action:** report M1-M8 as results on the published Elliptic features, with this caveat; use the screened set C51 (indices 0-20, 93-110, 117-128) for leakage-aware experiments; M9 quantifies the dependence (Q3) and replaces the address information with causal features.
- **Status:** Open. Quantified by M9 (2026-11-23, `outputs/mode_a/runs/m9_stats_20261123/`).
  - **Removing the flagged columns (165 → C51):** RF loses 0.194 test PR-AUC and HybridGCN loses 0.397 (both 0/10 seeds, Holm p = 0.010).
  - **Adding 16 causal address features (C51 + A):** RF recovers +0.051 and reaches 0.649, still 0.142 below RF-165.
  - See `docs/research/MODE_A_RESULTS_DRAFT.md` section 9f.
  - **M10 (2026-11-24):** HGB on C51 + 5 address flags + within-timestep neighbour aggregates reaches 0.694 (section 9g).
  - **M11 (2026-12-08):** adding causal address taint (labels of timesteps ≤ min(t − 1, H) only) reaches 0.723, about two thirds of the lost PR-AUC recovered with causal inputs; still 0.068 below RF-165 (section 9h).

