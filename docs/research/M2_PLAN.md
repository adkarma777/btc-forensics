# M2 Plan: Fair Model Tuning and Reproducibility

**Status:** PROPOSAL, awaiting approval. Nothing in this plan has been started: no tuning, retraining, checkpoint generation or M2 experiment.
**Prepared:** 2026-11-15, after commit `990dc7d` (M1 independent verification report and RB-19 to RB-24).
**Inputs:** `docs/research/M1_INDEPENDENT_VERIFICATION_REPORT.md` (verdict PASS WITH LIMITATIONS); `docs/RESEARCH_BUG_LOG.md` (RB-19 to RB-25).

---

## 1. Purpose and principle

M2 asks whether the M1 ranking survives a fair comparison, in which every configuration gets the same validation-only tuning budget. In M1, RF-165 came first and MLP-93 second, while HybridGCN and DirectedHybridGCN tied.

- The result is reported **whichever way it goes**. M2 does not assume that tuning will make HybridGCN the best model.
- Test-set results must never influence model, hyperparameter or threshold selection.
- The M1 results stay **frozen**. M2 results are stored separately and never overwrite M1 outputs.

## 2. Keeping M1 frozen

- **Branch:** `milestone/m2-fair-tuning`, created from the M1 branch.
- **Outputs:** new directories only, `outputs/mode_a/runs/m2_tune_<date>/` and `outputs/mode_a/runs/m2_final_<date>/`.
- **M1 manifest:** before any M2 run, a SHA-256 manifest of `outputs/mode_a/runs/m1_baseline_20261115/` is committed. A test verifies it, the same way `tests/test_paths.py` checks the frozen `output/`.
- **Runner guards:** the M2 runner refuses any output path inside an M1 run directory, and it refuses an existing directory (as it does now).

## 3. Phases

### M2.0: Infrastructure (fixture data only, no real-data training)

| Item | Bug |
|---|---|
| Neural runners return `best_epoch`, `epochs_run`, `stopped_early` and the best validation score; these are stored per run | RB-19 |
| Save a checkpoint for every completed (model, seed): weights (`state_dict`, or joblib for LR/RF), constructor arguments, scaler, threshold, selected epoch, plus a SHA-256 manifest | RB-22 |
| Reload-and-reproduce test: reloaded checkpoints reproduce the saved probabilities (within float32 tolerance) | RB-22 |
| `provenance.json` written at the start of a run (status `running`) and updated at the end | RB-24 |
| Undefined metrics on single-class subsets become `null` plus a flag instead of placeholder numbers | RB-21 |
| Production leakage tests extended to LR, RF, MLP and SparseGCN: compare train/val-node probabilities (not only the threshold) under test-label, test-feature and future-edge perturbations; one test at benchmark settings; a test of the `experiment_grid.py` capture wrapper | RB-25 |
| Record parameter count, wall time and peak memory per run, plus an approximate cost per forward pass | RB-23 |

### M2.1: Pre-registration (committed before any tuning run)

- **Search space** for each configuration:
  - neural models: hidden size, dropout, learning rate, weight decay, focal α/γ, patience;
  - LR: C;
  - RF: number of trees, max depth, min samples per leaf.

  Hidden size is part of the search, so model capacity is tuned rather than fixed.
- **Equal budget:**
  - the same number of random-search trials for every configuration (proposed: 20);
  - each trial is averaged over 2 tuning seeds;
  - the sampler seed is fixed.

  Compute per configuration is reported alongside, because equal trial counts are not equal compute.
- **Selection rule:** the metric is validation PR-AUC on ts 31–34 (proposed), and ties go to the configuration with fewer parameters. Decision thresholds are still chosen on validation F1.
- **Pre-declared primary comparisons:**
  - HybridGCN vs RF-165;
  - HybridGCN vs MLP-93;
  - HybridGCN vs SparseGCN-165;
  - DirectedHybridGCN vs HybridGCN.

  All other comparisons are secondary.
- **Known limitation:** validation (ts 31–34) is used for early stopping, tuning and threshold selection. Validation scores are therefore optimistic. The test set (ts 35–49) remains untouched.

### M2.2: Tuning (validation only)

- **Test labels are removed before tuning starts.** The tuning entry point sets every ts 35–49 label to −1 before passing data on, and asserts this. A test confirms that tuning results do not change when test labels are flipped.
- **Test-period features and edges** are excluded by the same period-restricted graphs as in M1.
- **Lock file:** the selected configurations are written to `selected_configs.json`, hashed and committed **before** any test-set evaluation. Nothing is re-selected after test results are seen.

### M2.3: Final evaluation

- Each locked configuration is run once on **10 seeds**: the 5 M1 seeds (42, 123, 456, 789, 2026) plus 5 new ones fixed at pre-registration.
- Every seed saves its checkpoint, selected epoch, predictions and cost figures.
- LR is deterministic, so all its seeds give the same result and it is reported as one observation.

### M2.4: Reproducibility on real data

- Every checkpoint is reloaded and re-scored, and the result must match the saved predictions.
- One seed per model is retrained from scratch and must reproduce the saved predictions bit-for-bit. If it does not, the size of the difference is reported.

### M2.5: Statistics (RB-20)

- **Primary:** paired differences across seeds, using a Wilcoxon signed-rank test over the 10 seeds with Holm correction across the pre-declared comparisons. Both F1 and PR-AUC are reported.
- **Secondary:** a hierarchical bootstrap that resamples seeds and whole test timesteps (block bootstrap). There are only 15 test timesteps and the collapse from ts 43 dominates, so these intervals will be wide. That is the honest result.
- **Sensitivity:** the M1-style per-transaction paired bootstrap is kept only as a clearly labelled sensitivity analysis.
- **Comparison with M1:** tuned M2 results are shown next to the frozen M1 results and are never merged with them.

### M2.6: Per-timestep analysis

- F1, PR-AUC and recall per test timestep, with illicit and labelled counts; undefined cells are flagged (RB-21).
- Separate totals for ts 35–42 and ts 43–49 (the collapse).
- Label-share and feature-distribution shift are described, with **no causal claim** about concept drift or its cause.
- This analysis is evaluation-only and cannot feed back into model selection. For example, a model cannot be chosen because it does better after ts 43.

## 4. Deliverables and acceptance criteria

- The M2 tuning and final run directories, with checkpoints, provenance, manifests, `selected_configs.json` and its hash.
- An M2 report comparing tuned results with the frozen M1 results.
- Bug-log updates. RB-19 to RB-25 move to "implemented, pending verification" and are marked resolved **only** after an independent re-audit confirms the fixes.
- All active tests pass, including the new M1-manifest, reload-and-reproduce and extended leakage tests.

## 5. Estimated cost (from M1 run times, CPU)

| Stage | Estimate |
|---|---|
| Tuning, per trial over the six neural configurations (2 seeds each) | ≈ 25 min |
| Tuning, 20 trials | ≈ 8–9 h |
| Final evaluation, 10 seeds | ≈ 2–3 h |
| LR / RF | small |

## 6. Open decisions (needed before approval)

1. **Trial budget:** 20 trials per configuration (≈ 9 h of tuning), or another number.
2. **Selection metric:** validation PR-AUC (recommended; it does not depend on the threshold) or validation F1.
3. **Number of final seeds:** 10 (proposed) or 5.
4. **Additional configurations** beyond the eight from M1: RF-93 and LR-93, and/or capacity-matched SparseGCN and HybridGCN variants (RB-23).

## 7. Stopping rule

No M2 work begins (tuning, retraining, checkpoint generation or experiments) until this plan and the decisions in section 6 are approved.
