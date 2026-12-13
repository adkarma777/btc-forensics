# Mode A Results: Leakage-Audited Illicit-Transaction Detection on Elliptic

**Status:** DRAFT; M1–M11 complete. Sources:

- M1: frozen run `outputs/mode_a/runs/m1_baseline_20261115/`, independently recomputed in `docs/research/M1_INDEPENDENT_VERIFICATION_REPORT.md` (verdict: PASS WITH LIMITATIONS).
- M2 tuning: `outputs/mode_a/runs/m2_tune_20261115/` (validation only, test labels masked).
- M2 lock: `mode_a_elliptic/configs/m2_selected_configs.json`, commit `3a653f5`, committed before any test evaluation.
- M2 final: `outputs/mode_a/runs/m2_final_20261116/` (10 configurations × 10 seeds; `lock_committed_unchanged: true`, `test_overrides_used: false`).
- M2 statistics: `outputs/mode_a/runs/m2_stats_20261116/stats.{json,md}`.
- Reproducibility: `outputs/mode_a/runs/m2_repro_reload_20261116_064341/` and the retrain check (section 10).
- M3 (structural pattern features): pre-registration `mode_a_elliptic/configs/m3_preregistration.yaml` (commit `c5783cf`), exploration `outputs/mode_a/runs/m3_explore_20261116/`, final `outputs/mode_a/runs/m3_final_20261116/`, statistics `outputs/mode_a/runs/m3_stats_20261116/`.
- M4 (score-level ensembles): pre-registration `mode_a_elliptic/configs/m4_preregistration.yaml` (commit `3f608e9`), results `outputs/mode_a/runs/m4_ensemble_20261116/`.
- M5 (Advanced HybridGCN ablation): plan `docs/research/M5_ADVANCED_HYBRIDGCN_PLAN.md`, pre-registration `mode_a_elliptic/configs/m5_preregistration.yaml` (commit `982fe4c`), tuning `outputs/mode_a/runs/m5_tune_20261116/`, lock `mode_a_elliptic/configs/m5_selected_configs.json` (commit `9ce78b8`, before any M5 test metric), final `outputs/mode_a/runs/m5_final_20261116/`, statistics `outputs/mode_a/runs/m5_stats_20261116/`.
- M6 (rolling-origin validation, post hoc): pre-registration `mode_a_elliptic/configs/m6_preregistration.yaml` and lock `m6_selected_configs.json` (commit `8c87042`, before any M6 test metric), development `outputs/mode_a/kaggle_m6/returned/`, final `outputs/mode_a/runs/m6_final_20261119/`, statistics `outputs/mode_a/runs/m6_stats_20261119/`.
- M7 (T2G stacking defence): pre-registration `mode_a_elliptic/configs/m7_preregistration.yaml` and lock `m7_selected_configs.json` (commit `2de3aea`, before any M7 run), final `outputs/mode_a/runs/m7_final_20261120/`, statistics `outputs/mode_a/runs/m7_stats_20261120/`.
- M8 (forensic motif features + re-tuning): pre-registration `mode_a_elliptic/configs/m8_preregistration.yaml` (commit `9702c60`), tuning `outputs/mode_a/runs/m8_tune_20261122/`, lock `mode_a_elliptic/configs/m8_selected_configs.json` (commit `369180b`, before any M8 test metric), final `outputs/mode_a/runs/m8_final_20261122/`, statistics `outputs/mode_a/runs/m8_stats_20261122/`.
- M11 (causal address taint, leakage-screened): pre-registration `mode_a_elliptic/configs/m11_preregistration.yaml` (commit `abd8218`), real-data gate `outputs/mode_a/runs/m11_verify_data_20261207/`, tuning `m11_tune_20261207/` (Kaggle), lock `mode_a_elliptic/configs/m11_selected_configs.json` (commit `dd2f77c`, before any M11 test metric), final `m11_final_20261208/` (Kaggle), statistics `m11_stats_20261208/`.

**Rule for this document:** a claim appears here only if the saved artifacts support it. Claims ruled out by the M1 verification (section 12.10) are not made: superiority of HybridGCN or of graph learning, statistical significance beyond the stated tests, and any causal explanation of the temporal drift.

---

## 1. Research question

Does a dual-encoder graph convolutional network (HybridGCN) detect illicit Bitcoin transactions better than tabular models and plain GCNs **under a strictly chronological protocol with no information from the future**?

The question has three parts:

1. **Detection quality** on the illicit (minority) class: F1 and PR-AUC.
2. **Validity:** the evaluation must be free of test-label, future-feature and future-edge leakage.
3. **Fairness:** every model gets the same split, the same features where meaningful, and (in M2) the same validation-only tuning budget.

## 2. Data

Elliptic Bitcoin dataset.

| Item | Value |
|---|---|
| Transactions (nodes) | 203,769 |
| Directed payment edges | 234,355 (100% connect transactions in the same timestep) |
| Timesteps | 49 |
| Features per transaction | 165 = 93 local + 72 aggregated (one-hop neighbourhood summaries) |
| Labels | 4,545 illicit · 42,019 licit · 157,205 unknown (77%) |

Unknown transactions are used as graph nodes but never contribute to the loss or the metrics.

## 3. Protocol

| Split | Timesteps | Nodes | Labeled (illicit) | Use |
|---|---|---|---|---|
| Train | 1–30 | 123,287 | 26,905 (2,954) | fitting; feature scaler fitted here only |
| Validation | 31–34 | 12,978 | 2,989 (508) | early stopping, tuning (M2), decision threshold |
| Test | 35–49 | 67,504 | 16,670 (1,083) | reported once, at the fixed validation threshold |

- **Scaling:** `StandardScaler` fitted on train-period nodes only.
- **Normalisation:** LayerNorm (per node) instead of BatchNorm, so that no statistic mixes nodes from different periods.
- **Graph at inference:** each period uses only edges among nodes up to that period. On Elliptic this is numerically neutral, because every edge is within one timestep (bug RB-18 fixed and verified).
- **Loss:** focal loss over labeled training nodes only.
- **Threshold:** maximises validation F1 over [0.05, 0.95]; test metrics use that fixed threshold.
- **Leakage tests:** production-level tests perturb test labels, test features and future edges and check that training-period outputs do not change (`mode_a_elliptic/tests/test_production_leakage.py`; since M2 they cover every runner's probabilities and weights at benchmark settings, RB-25).

Validation is used for early stopping, tuning and the threshold, so validation scores are optimistic. The test period is never used for any choice.

## 4. Models

| Name | Graph | Input | Description |
|---|---|---|---|
| LR-93 / LR-165 | no | 93 / 165 | logistic regression, balanced class weights |
| RF-93 / RF-165 | no | 93 / 165 | random forest, balanced class weights |
| MLP-93 / MLP-165 | no | 93 / 165 | 2-layer MLP with LayerNorm |
| SparseGCN-93 / SparseGCN-165 | yes, symmetric | 93 / 165 | standard 2-layer GCN |
| **HybridGCN-165** (proposed) | yes, symmetric | 165 | separate local (93) and aggregated (72) encoders → fusion with residual → 2 GCN layers with residual → classifier |
| DirectedHybridGCN-165 | yes, directed | 165 | HybridGCN with separate incoming / outgoing / self weights |

LR-93 and RF-93 are new in M2 (they complete the 93/165 grid; RB-23).

## 5. Results

### 5.1 M1: shared default settings (frozen)

Five seeds (42, 123, 456, 789, 2026); max 100 epochs; lr 0.005; no per-model tuning. Test period ts 35–49. Mean ± sample SD over seeds.

| Model | F1 (illicit) | Precision | Recall | PR-AUC | ROC-AUC |
|---|---|---|---|---|---|
| LR-165 | 0.313 ± 0.000 | 0.193 ± 0.000 | 0.825 ± 0.000 | 0.216 ± 0.000 | 0.859 ± 0.000 |
| **RF-165** | **0.779 ± 0.011** | **0.844 ± 0.033** | **0.723 ± 0.006** | **0.789 ± 0.003** | **0.933 ± 0.003** |
| MLP-93 | 0.726 ± 0.021 | 0.812 ± 0.113 | 0.666 ± 0.042 | 0.733 ± 0.018 | 0.892 ± 0.002 |
| MLP-165 | 0.494 ± 0.030 | 0.479 ± 0.049 | 0.514 ± 0.024 | 0.387 ± 0.122 | 0.846 ± 0.018 |
| SparseGCN-93 | 0.464 ± 0.041 | 0.416 ± 0.052 | 0.528 ± 0.037 | 0.409 ± 0.062 | 0.853 ± 0.024 |
| SparseGCN-165 | 0.455 ± 0.098 | 0.551 ± 0.141 | 0.396 ± 0.095 | 0.426 ± 0.118 | 0.870 ± 0.014 |
| HybridGCN-165 | 0.650 ± 0.064 | 0.802 ± 0.049 | 0.547 ± 0.069 | 0.671 ± 0.062 | 0.900 ± 0.016 |
| DirectedHybridGCN-165 | 0.649 ± 0.035 | 0.772 ± 0.118 | 0.569 ± 0.042 | 0.676 ± 0.040 | 0.905 ± 0.008 |

LR is deterministic, so its five seeds are one observation.

**Paired PR-AUC difference, HybridGCN-165 minus the other model** (per-transaction bootstrap per seed; a sensitivity analysis only, because it ignores seed variance and dependence between transactions, RB-20):

| Other model | Mean Δ PR-AUC | Seeds where HybridGCN is better |
|---|---|---|
| RF-165 | −0.118 | 0 / 5 |
| MLP-93 | −0.062 | 0 / 5 |
| SparseGCN-165 | +0.246 | 4 / 5 |
| SparseGCN-93 | +0.263 | 5 / 5 |
| MLP-165 | +0.284 | 5 / 5 |
| DirectedHybridGCN-165 | −0.005 | 2 / 5 |

### 5.2 M2: equal validation-only tuning budget

Tuning protocol (pre-registered in `mode_a_elliptic/configs/m2_preregistration.yaml` before any run):

- 20 random-search trials per configuration (trial 0 = M1 defaults), each the mean of tuning seeds 1001 and 1002, which are disjoint from the final seeds;
- all six neural configurations receive the identical 20 trials;
- selection metric: validation PR-AUC; ties go to fewer parameters;
- test labels are set to −1 before tuning starts, and no test metric is computed during tuning;
- the selected configurations are committed as a lock file before any test evaluation (commit `3a653f5`; the final run verified it as committed and unchanged).

**Test results with the locked settings.** Ten seeds: 42, 123, 456, 789, 2026, 17, 271, 828, 1729, 31415. Test period ts 35–49, fixed validation threshold. Mean ± sample SD.

| Model | F1 (illicit) | Precision | Recall | PR-AUC | ROC-AUC |
|---|---|---|---|---|---|
| **RF-165** | **0.773 ± 0.019** | 0.828 ± 0.048 | **0.726 ± 0.004** | **0.791 ± 0.002** | **0.934 ± 0.003** |
| RF-93 | 0.767 ± 0.010 | 0.823 ± 0.029 | 0.719 ± 0.006 | 0.783 ± 0.000 | 0.906 ± 0.001 |
| MLP-93 | 0.731 ± 0.023 | 0.812 ± 0.098 | 0.674 ± 0.047 | 0.737 ± 0.008 | 0.892 ± 0.002 |
| DirectedHybridGCN-165 | 0.671 ± 0.020 | **0.898 ± 0.043** | 0.537 ± 0.026 | 0.683 ± 0.015 | 0.898 ± 0.012 |
| HybridGCN-165 | 0.665 ± 0.067 | 0.766 ± 0.077 | 0.592 ± 0.075 | 0.668 ± 0.068 | 0.880 ± 0.015 |
| SparseGCN-165 | 0.505 ± 0.047 | 0.572 ± 0.100 | 0.459 ± 0.032 | 0.476 ± 0.093 | 0.873 ± 0.005 |
| SparseGCN-93 | 0.481 ± 0.026 | 0.443 ± 0.072 | 0.546 ± 0.067 | 0.438 ± 0.071 | 0.860 ± 0.012 |
| MLP-165 | 0.491 ± 0.028 | 0.478 ± 0.036 | 0.508 ± 0.042 | 0.360 ± 0.097 | 0.860 ± 0.018 |
| LR-165 | 0.397 ± 0.000 | 0.272 ± 0.000 | 0.735 ± 0.000 | 0.259 ± 0.000 | 0.879 ± 0.000 |
| LR-93 | 0.484 ± 0.000 | 0.377 ± 0.000 | 0.676 ± 0.000 | 0.243 ± 0.000 | 0.863 ± 0.000 |

Per-seed PR-AUC range: RF-165 0.789–0.794, MLP-93 0.718–0.744, DirectedHybridGCN-165 0.662–0.710, HybridGCN-165 **0.509–0.708**. HybridGCN is by far the least stable model across seeds.

**Selected hyperparameters** (`selected_configs.json`; validation PR-AUC is optimistic because the same split was used to choose):

| Config | Trial | Hyperparameters | Val PR-AUC selected | Val PR-AUC M1 default |
|---|---|---|---|---|
| LR-93 | 16 | C=63.2 | 0.860 | 0.742 |
| LR-165 | 17 | C=70.1 | 0.831 | 0.670 |
| RF-93 | 1 | 500 trees, max_depth 30, sqrt, leaf 1 | 0.992 | 0.992 |
| RF-165 | 9 | 300 trees, max_depth 30, sqrt, leaf 1 | 0.993 | 0.992 |
| MLP-93 | 16 | hidden 128, dropout 0.5, lr 0.0036, wd 9e-5, α 0.75, γ 0, patience 15 | 0.962 | 0.962 |
| MLP-165 | 1 | hidden 32, dropout 0.2, lr 0.0074, wd 1.2e-4, α 0.75, γ 0, patience 25 | 0.941 | 0.906 |
| SparseGCN-93 | 12 | hidden 64, dropout 0, lr 0.0134, wd 4.4e-4, α 0.75, γ 0, patience 15 | 0.875 | 0.795 |
| SparseGCN-165 | 4 | hidden 64, dropout 0.3, lr 0.0125, wd 1.2e-4, α 0.9, γ 0, patience 15 | 0.870 | 0.750 |
| HybridGCN-165 | 17 | hidden 32, dropout 0.3, lr 0.0288, wd 6e-5, α 0.5, γ 0, patience 10 | 0.941 | 0.789 |
| DirectedHybridGCN-165 | 1 | hidden 32, dropout 0.2, lr 0.0074, wd 1.2e-4, α 0.75, γ 0, patience 25 | 0.979 | 0.962 |

Every neural configuration selected focal γ = 0, which makes the focal loss an α-weighted cross-entropy.

**Cost** (`stats.md`, cost table): parameters RF-165 208,360 tree nodes (not comparable), MLP-93 20,802, DirectedHybridGCN 14,018, SparseGCN-165 10,882, HybridGCN 9,922. After tuning, HybridGCN has *fewer* parameters than SparseGCN-165, so its advantage over SparseGCN in M2 is not a capacity effect. This does not hold for M1, where the M1 caveat applies. Mean wall time per final run on CPU: RF-165 10.5 s, HybridGCN 74 s, DirectedHybridGCN 195 s, MLP-93 130 s.

**Selected epochs.** Runs that used all 100 epochs, from the final runs: MLP-93 9/10, MLP-165 8/10, DirectedHybridGCN 8/10, SparseGCN-165 7/10, SparseGCN-93 3/10, HybridGCN 0/10. During tuning, the share of trials whose best epoch was 100 was MLP-93 11/40, MLP-165 4/40, SparseGCN-93 13/40 and SparseGCN-165 3/40. Several configurations were therefore probably still improving at the epoch cap, which the pre-registration fixed at 100. HybridGCN instead stopped early, with best epochs between 3 and 65. It has the largest selected learning rate (0.029) and the highest threshold variance across seeds (0.47 ± 0.22). Together these explain its seed instability.

**Validation–test gap.** Validation PR-AUC for the selected settings was RF-165 0.993, DirectedHybridGCN 0.979, MLP-93 0.962 and HybridGCN 0.941. Test PR-AUC was 0.791, 0.683, 0.737 and 0.668. The validation ranking does not predict the test ranking well, which is what one expects when ts 31–34 differs from ts 35–49 and from the collapse after ts 43.

### 5.3 M2: pre-declared primary comparisons

Two-sided exact Wilcoxon signed-rank test over the 10 seed-paired differences, Holm-corrected across the four comparisons, separately for PR-AUC and F1; α = 0.05. With n = 10 the smallest attainable p is 0.002 (0.0078 after Holm), reached only when all 10 differences have the same sign. Bootstrap = hierarchical (seeds × whole test timesteps, 2,000 resamples).

| Comparison (a − b) | Δ PR-AUC (a better) | p (Holm) | Bootstrap 95% CI | Δ F1 (a better) | p (Holm) | Bootstrap 95% CI |
|---|---|---|---|---|---|---|
| HybridGCN-165 − RF-165 | −0.123 (0/10) | **0.008** | [−0.194, −0.072] | −0.109 (0/10) | **0.008** | [−0.173, −0.046] |
| HybridGCN-165 − MLP-93 | −0.069 (0/10) | **0.008** | [−0.139, −0.002] | −0.067 (0/10) | **0.008** | [−0.129, −0.006] |
| HybridGCN-165 − SparseGCN-165 | +0.192 (10/10) | **0.008** | [+0.100, +0.286] | +0.159 (10/10) | **0.008** | [+0.097, +0.229] |
| DirectedHybridGCN-165 − HybridGCN-165 | +0.015 (3/10) | 0.49 | [−0.078, +0.088] | +0.006 (3/10) | 0.49 | [−0.084, +0.079] |

- **HybridGCN is significantly worse than RF-165 and than MLP-93** on both metrics. It loses on every seed, and both bootstrap intervals exclude 0. The MLP-93 interval comes close to 0 (upper bound −0.002 for PR-AUC).
- **HybridGCN is significantly better than SparseGCN-165** on both metrics: it wins on every seed, and the intervals are well clear of 0.
- **Directed vs undirected: no significant difference.** "Directed is better on 3/10 seeds" counts strict wins; the mean difference is near 0.

The M1-style transaction-level bootstrap (sensitivity analysis only) agrees: its interval excludes 0 against HybridGCN on 10/10 seeds vs RF-165 and on 9/10 vs MLP-93, and in HybridGCN's favour on 10/10 seeds vs SparseGCN-165.

Exploratory comparisons (unadjusted; `stats.md`):

- HybridGCN beats LR-93, LR-165, MLP-165 and SparseGCN-93 on 10/10 seeds, and loses to RF-93 on 10/10.
- Aggregated features: they hurt the MLP (MLP-165 − MLP-93: PR-AUC −0.377, 0/10 seeds). They give RF a small, consistent PR-AUC gain (+0.009, 10/10). For SparseGCN they make no consistent difference (5/10).

### 5.4 M1 vs M2

| Model | M1 F1 | M2 F1 (10 seeds) | M1 PR-AUC | M2 PR-AUC (M1 seeds) | M2 PR-AUC (10 seeds) |
|---|---|---|---|---|---|
| RF-165 | 0.779 | 0.773 | 0.789 | 0.791 | 0.791 |
| RF-93 | – | 0.767 | – | 0.783 | 0.783 |
| MLP-93 | 0.726 | 0.731 | 0.733 | 0.735 | 0.737 |
| DirectedHybridGCN-165 | 0.649 | 0.671 | 0.676 | 0.685 | 0.683 |
| HybridGCN-165 | 0.650 | 0.665 | 0.671 | 0.701 | 0.668 |
| SparseGCN-165 | 0.455 | 0.505 | 0.426 | 0.540 | 0.476 |
| SparseGCN-93 | 0.464 | 0.481 | 0.409 | 0.427 | 0.438 |
| MLP-165 | 0.494 | 0.491 | 0.387 | 0.406 | 0.360 |
| LR-165 | 0.313 | 0.397 | 0.216 | 0.259 | 0.259 |
| LR-93 | – | 0.484 | – | 0.243 | 0.243 |

- **Tuning did not change the ranking.** RF > MLP-93 > the Hybrid variants > plain GCNs ≈ MLP-165 > LR, as in M1.
- Tuning helped the weak models most: SparseGCN-165 PR-AUC +0.05 and LR-165 +0.04. On the 10 seeds it barely moved the strong ones: RF-165 +0.002, MLP-93 +0.004, HybridGCN −0.003, Directed +0.007.
- The M1 conclusion was therefore not an artefact of default settings that happened to suit the tabular models.

## 6. Detection over time

M2 mean F1 per test timestep (tuned models, 10 seeds):

| Model | 35 | 36 | 37 | 38 | 39 | 40 | 41 | 42 | 43 | 44 | 45 | 46 | 47 | 48 | 49 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| RF-165 | 0.96 | 0.82 | 0.78 | 0.92 | 0.89 | 0.76 | 0.94 | 0.85 | 0.00 | 0.03 | 0.00 | 0.16 | 0.00 | 0.00 | 0.03 |
| MLP-93 | 0.94 | 0.79 | 0.69 | 0.89 | 0.84 | 0.63 | 0.85 | 0.81 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| HybridGCN-165 | 0.82 | 0.56 | 0.71 | 0.73 | 0.78 | 0.60 | 0.75 | 0.81 | 0.00 | 0.00 | 0.00 | 0.02 | 0.00 | 0.05 | 0.01 |
| DirectedHybridGCN-165 | 0.92 | 0.70 | 0.67 | 0.75 | 0.58 | 0.58 | 0.58 | 0.83 | 0.00 | 0.02 | 0.00 | 0.08 | 0.00 | 0.00 | 0.00 |
| SparseGCN-165 | 0.73 | 0.24 | 0.49 | 0.51 | 0.50 | 0.45 | 0.45 | 0.69 | 0.00 | 0.03 | 0.00 | 0.24 | 0.00 | 0.01 | 0.00 |
| *illicit / labeled* | 182/1341 | 33/1708 | 40/498 | 111/756 | 81/1183 | 112/1211 | 116/1132 | 239/2154 | 24/1370 | 24/1591 | 5/1221 | 2/712 | 22/846 | 36/471 | 56/476 |

Early (ts 35–42) vs late (ts 43–49) windows (evaluation only, never used for selection):

| Model | F1 early | F1 late | PR-AUC early | PR-AUC late | Recall late |
|---|---|---|---|---|---|
| RF-165 | 0.882 ± 0.012 | 0.023 ± 0.003 | 0.914 | 0.044 | 0.018 |
| MLP-93 | 0.827 ± 0.020 | 0.001 ± 0.003 | 0.877 | 0.024 | 0.001 |
| HybridGCN-165 | 0.756 ± 0.062 | 0.011 ± 0.007 | 0.801 | 0.028 | 0.008 |
| DirectedHybridGCN-165 | 0.754 ± 0.020 | 0.006 ± 0.009 | 0.796 | 0.049 | 0.004 |
| SparseGCN-165 | 0.568 ± 0.052 | 0.013 ± 0.006 | 0.557 | 0.055 | 0.009 |

- **Every model fails from timestep 43 onward, tuned or not.** These timesteps hold 169 of the 1,083 test illicit transactions (15.6%). Late-window recall is below 2% for every model.
- Tuning on ts 31–34 did not change the late-period behaviour. This was expected: no choice could see ts 43–49.
- Before the collapse (ts 35–42) RF-165 reaches F1 0.88 and PR-AUC 0.91, so the whole-test-period numbers combine a good early period with a near-zero late period.
- The illicit share drops from 11.1% at ts 42 to 1.8% at ts 43. Values at ts 45–46 rest on 5 and 2 positives and cannot be interpreted.
- The literature attributes this to a dark-market shutdown around ts 43. That attribution is reported, not verified here. These results do not establish concept drift (a change in P(y | x)) or its cause. `stats.md` adds a descriptive feature-shift table per timestep, which is also not a causal test.

## 7. Explainability

Case reports for the three highest-scoring test transactions of the M2 HybridGCN-165 (seed 42), in `outputs/mode_a/runs/m2_final_20261116/explain_cases/`:

- Method: Integrated Gradients (32 steps, zero baseline in standardised space).
- 2-hop fund-flow subgraph.
- Perturbation check: mask the top-5 attributed features to the training mean and re-score.

| txId | ts | P(illicit) | Threshold | Ground truth | Top-5 attributed features | Subgraph | After masking top 5 |
|---|---|---|---|---|---|---|---|
| 68982016 | 35 | 0.975 | 0.571 | illicit | local 89, 52, 54, 51, 90 | 3 nodes, 0 in / 1 out | 0.701 |
| 68984781 | 35 | 0.975 | 0.571 | illicit | local 89, 52, 54, 51, 90 | 3 nodes, 0 in / 1 out | 0.693 |
| 68957072 | 35 | 0.975 | 0.571 | illicit | local 89, 52, 54, 51, 90 | 3 nodes, 0 in / 1 out | 0.693 |

- All three are true positives. Their scores are reproduced exactly from the saved checkpoint and match the saved predictions.
- Masking the five top features lowers the probability by about 0.27 in each case. The model is genuinely sensitive to these features, but the prediction stays above the threshold, so the decision does not rest on these five alone.
- The three cases are near-identical: same timestep, same top features, same small subgraph shape. The top of the ranking is one family of very similar transactions, not three independent findings. A thesis case study should therefore also pick cases from different score bands and timesteps.
- All top attributions are *local* features. In these cases the graph part contributes little to the decision, which is consistent with the discussion below.

Wording constraint: attributions describe model sensitivity, not causation, and a high score is a lead for investigation, not evidence of crime. The features are anonymised, so "local feature 89" has no known real-world meaning. Earlier documents described these reports as "court-admissible"; that claim is withdrawn (RB-12).

## 8. M3: structural pattern features (165 + 8)

**Question.** Do forensic-style graph patterns help? The 8 features are computed from the edge list only (`mode_a_elliptic/structural_features.py`; no labels, addresses or amounts):

- log in-degree and log out-degree;
- fan-in (sweep-like);
- fan-out;
- chain hop and chain length (peeling-chain-like);
- split-and-rejoin (wash-like proxy);
- 2-hop sources.

Tests check hand-computed values, row alignment under node relabelling, the absence of label input, and that later timesteps cannot change earlier features. These are **shape-based proxies**: without amounts, a chain hop cannot be confirmed as a peeling step. M3 replaces the invalid 13-column bridge (RB-03).

**Protocol.**

- Pre-registered and committed before any primary M3 run.
- Hyperparameters are **not re-tuned**: each M3 configuration uses the locked M2 settings of its counterpart, on the same 10 seeds, so the feature set is the only difference.
- The 165-feature counterparts are the M2 final runs, which are bit-identically reproducible.
- Disclosure: a smoke test showed the test metrics of the secondary configuration RF-8 before the commit; nothing was changed afterwards.

**Training-period exploration** (ts 1–30; validation and test labels not read; `m3_explore_20261116`):

| Feature | Illicit | Licit | Illicit / licit | Max abs corr with the 165 |
|---|---|---|---|---|
| in-degree (mean count) | 1.180 | 1.821 | 0.65 | 0.25 |
| out-degree (mean count) | 0.757 | 1.146 | 0.66 | 0.19 |
| fan-in (share) | 0.018 | 0.091 | 0.20 | 0.25 |
| fan-out (share) | 0.000 | 0.031 | 0.00 | 0.26 |
| chain hop (share) | 0.381 | 0.195 | 1.95 | 0.20 |
| chain length (mean) | 1.511 | 0.488 | 3.10 | 0.25 |
| split-rejoin (share) | 0.001 | 0.007 | 0.09 | 0.12 |
| 2-hop sources (mean count) | 0.698 | 1.613 | 0.43 | 0.16 |

In training data, illicit transactions are about twice as often chain hops and sit in about three times longer chains. Fan-in, fan-out and split-rejoin shapes are *rarer* among illicit transactions. No feature correlates linearly with any existing feature above 0.26.

**Test results** (10 seeds, mean ± SD):

| Model | Features | F1 | PR-AUC |
|---|---|---|---|
| RF-165 (M2) | 165 | 0.773 ± 0.019 | 0.791 ± 0.002 |
| RF-173 | 165 + 8 | 0.779 ± 0.019 | 0.791 ± 0.002 |
| RF-93 (M2) | 93 | 0.767 ± 0.010 | 0.783 ± 0.000 |
| RF-101 | 93 + 8 | 0.778 ± 0.010 | 0.783 ± 0.000 |
| MLP-93 (M2) | 93 | 0.731 ± 0.023 | 0.737 ± 0.008 |
| MLP-101 | 93 + 8 | 0.749 ± 0.036 | 0.720 ± 0.036 |
| HybridGCN-165 (M2) | 165 | 0.665 ± 0.067 | 0.668 ± 0.068 |
| HybridGCN-173 | 165 + 8 | 0.667 ± 0.060 | 0.676 ± 0.059 |
| RF-8 | 8 only | 0.174 ± 0.002 | 0.100 ± 0.000 |

**Pre-declared comparisons** (exact Wilcoxon, Holm over 3 comparisons per metric; hierarchical bootstrap):

| Comparison (a − b) | Δ PR-AUC (a better) | p (Holm) | 95% CI | Δ F1 (a better) | p (Holm) | 95% CI |
|---|---|---|---|---|---|---|
| RF-173 − RF-165 | −0.001 (4/10) | 0.83 | [−0.003, +0.001] | +0.006 (7/10) | 0.86 | [−0.008, +0.024] |
| HybridGCN-173 − HybridGCN-165 | +0.008 (6/10) | 0.83 | [−0.039, +0.060] | +0.002 (6/10) | 0.86 | [−0.052, +0.048] |
| MLP-101 − MLP-93 | −0.017 (4/10) | 0.83 | [−0.051, +0.007] | +0.018 (8/10) | 0.58 | [−0.017, +0.056] |

- **No significant effect for any model on either metric.** Under the pre-registered decision rule, the structural features do not help.
- The 8 features alone are weak. RF-8 reaches PR-AUC 0.10, against a test illicit share of 6.5%, and ROC-AUC 0.67.
- Exploratory, unadjusted results:
  - RF-101 − RF-93 F1: +0.011, 9/10 seeds, p = 0.049. A small hint, not a finding (unadjusted, one of six exploratory tests).
  - RF-173 still beats HybridGCN-173 on 10/10 seeds, so the M2 ranking is unchanged.
- No improvement after ts 43: late-window F1 is at most 0.025 for every M3 model.

**Interpretation.** The chain-like shapes are clearly more common among illicit transactions in the training data, yet adding them does not improve detection. The most likely reason is that the information is already present, non-linearly, in the 165 Elliptic features, especially the 72 aggregated neighbourhood features, and in what message passing provides. This fits the M2 observation that graph structure adds little on Elliptic. It is an interpretation, not a tested mechanism.

**Reproducibility.** A retrain of seed 42 for all five M3 configurations reproduces the saved predictions bit-identically (max abs diff 0.0 for every configuration; `outputs/mode_a/runs/m3_final_20261116/verify_retrain.json`).

## 9. M4: HybridGCN + random forest ensembles

**Origin (disclosed).** M4 was conceived *after* the M2 results showed RF-165 beating HybridGCN-165, so the idea is post hoc. The analysis plan was committed before any ensemble metric was computed (commit `3f608e9`).

**Method.** No training. Per seed, the ensemble probability is the mean of the members' saved M2 final probabilities (validation and test). The threshold is re-derived on validation exactly as in M2. Ensembles:

- HybridGCN-165 + RF-165;
- MLP-93 + RF-165 (control: a non-graph partner);
- DirectedHybridGCN-165 + RF-165;
- HybridGCN + RF with the weight chosen on validation (secondary).

**Test results** (10 seeds, mean ± SD):

| Model | F1 | PR-AUC | Precision | Recall |
|---|---|---|---|---|
| RF-165 (M2) | 0.773 ± 0.019 | **0.791 ± 0.002** | 0.828 | 0.726 |
| ENS HybridGCN + RF | 0.789 ± 0.011 | 0.785 ± 0.004 | 0.919 | 0.693 |
| ENS MLP + RF | **0.809 ± 0.007** | 0.779 ± 0.001 | 0.939 | 0.711 |
| ENS DirectedHybridGCN + RF | 0.725 ± 0.015 | 0.767 ± 0.008 | 0.919 | 0.600 |
| ENS HybridGCN + RF, validation weight | 0.785 ± 0.017 | 0.792 ± 0.002 | 0.855 | 0.727 |
| HybridGCN-165 (M2) | 0.665 ± 0.067 | 0.668 ± 0.068 | 0.766 | 0.592 |

**Pre-declared comparisons** (exact Wilcoxon, Holm over 2 comparisons per metric; hierarchical bootstrap):

| Comparison (a − b) | Δ PR-AUC (a better) | p (Holm) | 95% CI | Δ F1 (a better) | p (Holm) | 95% CI |
|---|---|---|---|---|---|---|
| ENS Hybrid+RF − RF-165 | **−0.007** (2/10) | **0.010** | [−0.015, −0.001] | +0.016 (7/10) | 0.065 | [−0.006, +0.046] |
| ENS Hybrid+RF − ENS MLP+RF | +0.005 (9/10) | 0.008 | [−0.005, +0.018] | **−0.020** (0/10) | **0.004** | [−0.038, −0.005] |

**What this shows.**

- **Adding HybridGCN to the random forest does not beat the random forest.** PR-AUC is slightly but significantly *lower* (−0.007). F1 is higher but not significantly (p = 0.065). Under the pre-registered decision rule, there is **no significant improvement**.
- **The graph partner is not better than a non-graph partner.** Against the MLP + RF control, HybridGCN + RF has slightly higher PR-AUC (Wilcoxon significant, but the timestep bootstrap interval includes 0) and significantly lower F1. There is no consistent graph-specific benefit.
- When the HybridGCN weight is chosen on validation, it is 0.0–0.2 on every seed, so validation itself gives the graph model little weight. That ensemble ends up essentially equal to RF-165 (PR-AUC +0.001, n.s.).
- Ensembling mainly raises precision (0.92–0.94 vs 0.83) at a small cost in recall. Exploratory, unadjusted: MLP + RF has the highest F1 of any model in the study (0.809, 10/10 seeds above RF-165), but lower PR-AUC. This is a lead for future work, not a confirmed finding.
- Ensembling makes HybridGCN itself much better and stable (+0.12 PR-AUC), but only because the random forest carries the signal.
- No ensemble survives the ts 43 change (late-window F1 ≤ 0.025).

## 9b. M5: Advanced HybridGCN (architecture ablation)

**Origin (disclosed).** M5 is post hoc. It was motivated by the M2 result (RF-165 > HybridGCN-165), and the test period had already been seen in M1–M4. So:

- every architectural and hyperparameter choice was made on validation (ts 31–34) only;
- the pre-registration (commit `982fe4c`) fixed the variants, search space, decision rules and V7 inclusion rule before tuning;
- the lock file (commit `9ce78b8`) fixed every selected configuration before any M5 test metric was computed;
- the test was then used once.

**Design.** `AdvancedHybridGCN` keeps the dual-encoder idea and adds five switchable components. Each variant V1–V6 changes one thing relative to V0, which is the original HybridGCN design re-tuned in the M5 search space. V7 combines every component whose validation PR-AUC was at least V0 + 0.005.

| Variant | Change vs V0 | Validation PR-AUC (selected trial) | Params |
|---|---|---|---|
| V0_Original | none (original design, re-tuned) | 0.962 | 28,034 |
| V1_NoGraph | graph branch removed (feature encoder only) | 0.968 | 19,458 |
| V2_EnhancedEncoder | residual MLP encoders | 0.960 | 117,570 |
| V3_GatedFusion | learned node-wise fusion gate | 0.964 | 32,194 |
| V4_AdaptiveProp | direction-aware adaptive propagation | 0.983 | 44,550 |
| V5_MultiScale | global multi-scale combination of hops | 0.973 | 88,837 |
| V6_MultiAggregator | mean + max + SD aggregation | 0.983 | 60,802 |
| V7_AdvancedFull | V4 + V5 + V6 (the components that passed the inclusion rule) + MLP head | 0.983 | 27,625 |

Tuning: 12 trials × 2 seeds per variant (192 runs, validation labels only). Final: 10 seeds per variant (80 runs). Training recipe as in M2, with a maximum of 200 epochs; threshold chosen on validation (F1-max).

**Test results** (ts 35–49, 10 seeds, mean ± SD; RF-165 and MLP-93 from M2):

| Model | F1 | PR-AUC | ROC-AUC | Precision | Recall |
|---|---|---|---|---|---|
| V0_Original | 0.690 ± 0.024 | 0.725 ± 0.012 | 0.918 | 0.882 | 0.569 |
| V1_NoGraph | 0.622 ± 0.063 | 0.669 ± 0.034 | 0.905 | 0.841 | 0.500 |
| V2_EnhancedEncoder | 0.686 ± 0.020 | 0.712 ± 0.018 | 0.909 | 0.798 | 0.605 |
| V3_GatedFusion | 0.661 ± 0.042 | 0.700 ± 0.032 | 0.908 | 0.864 | 0.538 |
| V4_AdaptiveProp | 0.647 ± 0.060 | 0.694 ± 0.058 | 0.911 | 0.864 | 0.521 |
| **V5_MultiScale** | **0.715 ± 0.022** | **0.739 ± 0.011** | 0.909 | 0.860 | 0.615 |
| V6_MultiAggregator | 0.660 ± 0.011 | 0.703 ± 0.018 | 0.910 | 0.930 | 0.512 |
| V7_AdvancedFull | 0.673 ± 0.035 | 0.695 ± 0.063 | 0.920 | 0.834 | 0.572 |
| MLP-93 (M2) | 0.731 ± 0.023 | 0.737 ± 0.008 | 0.892 | 0.812 | 0.674 |
| RF-165 (M2) | **0.773 ± 0.019** | **0.791 ± 0.002** | 0.934 | 0.828 | 0.726 |

**Pre-registered primary comparisons** (exact Wilcoxon over 10 seeds, Holm over 3 comparisons per metric; hierarchical timestep/seed bootstrap):

| Comparison (a − b) | Δ PR-AUC (a better) | p (Holm) | 95% CI | Δ F1 (a better) | p (Holm) | 95% CI |
|---|---|---|---|---|---|---|
| V7 − RF-165 | **−0.096** (0/10) | **0.006** | [−0.201, −0.030] | **−0.100** (0/10) | **0.006** | [−0.195, −0.026] |
| V7 − V0 | −0.030 (5/10) | 0.232 | [−0.083, +0.006] | −0.018 (3/10) | 0.232 | [−0.056, +0.009] |
| V7 − V1 | +0.026 (8/10) | 0.211 | [−0.023, +0.079] | **+0.051** (9/10) | **0.020** | [−0.010, +0.130] |

**Verdict under the pre-registered decision rules.**

- **AdvancedFull does not beat the random forest.** It is significantly *worse* on both metrics (0/10 seeds; the bootstrap intervals exclude 0).
- **The new components do not improve HybridGCN.** V7 − V0: no significant difference on either metric, and the means point the wrong way.
- **The graph part contributes on F1 only.** V7 − V1 F1 is +0.051 (Holm p = 0.020, 9/10 seeds). PR-AUC shows no significant difference. The timestep bootstrap interval for F1 includes 0, so this effect is fragile.
- **The targets (PR-AUC > 0.791, F1 > 0.773) were not met by any variant.**

**Ablation (secondary, exploratory, unadjusted Wilcoxon):**

| Vk − V0 | Δ PR-AUC (seeds better, p) | Δ F1 (seeds better, p) |
|---|---|---|
| V1 (no graph) | −0.056 (1/10, 0.004) | −0.068 (1/10, 0.027) |
| V2 (encoder) | −0.013 (3/10, 0.131) | −0.004 (3/10, 0.322) |
| V3 (gated fusion) | −0.025 (3/10, 0.027) | −0.029 (1/10, 0.027) |
| V4 (adaptive propagation) | −0.031 (4/10, 0.106) | −0.043 (1/10, 0.027) |
| V5 (multi-scale) | **+0.014** (7/10, 0.037) | **+0.025** (8/10, 0.020) |
| V6 (multi-aggregator) | −0.021 (1/10, 0.014) | −0.031 (1/10, 0.014) |

Also exploratory: V6 − V1 PR-AUC +0.034 (8/10, p = 0.037); V7 − MLP-93 PR-AUC −0.042 (1/10, p = 0.010).

**What this shows.**

1. **No architectural upgrade closes the gap to RF-165.** The best variant, V5 (multi-scale), reaches PR-AUC 0.739 and F1 0.715. That equals MLP-93 on PR-AUC and is still 0.05 below RF-165. Its gain over V0 is small and exploratory (unadjusted, one of 16 secondary tests).
2. **Removing the graph hurts within this architecture** (V1 − V0: 1/10 seeds, unadjusted p = 0.004). This goes in the same direction as the M2 HybridGCN > SparseGCN result: the graph branch is useful inside the dual-encoder model, even though it does not beat strong tabular models.
3. **Validation did not predict the test ranking.**
   - Spearman ρ between selected validation PR-AUC and mean test PR-AUC across V0–V7 is −0.40 (n = 8, p = 0.32).
   - V4, V6 and V7, the three best on validation (0.983), are among the weakest on test (0.694–0.703).
   - V5, the best on test, was fourth on validation.
   - Validation spans 0.960–0.983; test spans 0.669–0.739.
   - With 4 validation timesteps, selecting among many configurations overfits the validation period. This is the main methodological lesson of M5.
4. **V7 is the least stable variant** (PR-AUC SD 0.063, seed range 0.538–0.744), followed by V4 (SD 0.058).
5. **No variant survives the ts 43 change.** Late-window (ts 43–49) F1 is at most 0.012 for every variant.
6. **Re-tuned V0 (0.725) is higher than M2 HybridGCN-165 (0.668).** M5 used a different search space and a 200-epoch cap; 9/10 V0 runs reached that cap. This shows that HybridGCN results are sensitive to the training budget. It does not change any ranking: re-tuned V0 is still below MLP-93 and RF-165.

**Compute and reproducibility (disclosed).** M5 ran on two kinds of machine with the same committed code (git bundle at commit `9ce78b8`), SHA-256-verified data and pinned library versions:

- V0 and V1 ran on the laptop (Python 3.12);
- V2–V7 ran on Kaggle CPU kernels (Python 3.13);
- tuning was split the same way.

Checks:

- A cross-machine check (V6, tuning trial 0, seed 1002) gave validation PR-AUC 0.49963 vs 0.49967 (|Δ| = 3 × 10⁻⁵) at the same best epoch. Results are therefore reproducible across machines to about 1e-4, not bit-identical.
- A same-machine from-scratch retrain of seed 42 was bit-identical (max abs diff 0.0) for all 8 variants (`verify_retrain_{lap,f1,f3,f4,f5}.json`).
- Every merged run used the same test index (txId, timestep, labels), asserted at merge time.

## 9c. M6: HybridGCN under rolling-origin validation

**Origin (disclosed).** M6 is post hoc. It followed M2 and M5, after the test period had been examined. Development used rolling-origin cross-validation inside ts 1–34 only (folds: train ≤ 18/22/26/30, validate the next 4 timesteps), with test labels masked (`mode_a_elliptic/m6/dev.py`). It screened **144 configurations**, so the selected CV scores are optimistic (winner's curse). Only the test evaluation is confirmatory.

**Protocol.** Pre-registration `mode_a_elliptic/configs/m6_preregistration.yaml` and lock `m6_selected_configs.json` were committed together (commit `8c87042`) before any M6 test metric. Final run `outputs/mode_a/runs/m6_final_20261119/`: 5 Kaggle lanes, all from commit `8c87042`, `test_overrides_used: false`. Statistics are in `m6_stats_20261119/`. The 10 M2 final seeds were used, and RF-165 and MLP-93 are the M2 references.

**Locked configurations:**

- M6_Graph: the best HybridGCN-family model with graph propagation, by CV.
- M6_NoGraph: the best without propagation.
- M6_V0: the M5-selected V0 under the M6 protocol, as an in-protocol control.
- M6_HGB: default HistGradientBoosting on the 165 features, as a new tree reference.
- M6_T2G: a label-derived stacking extension, exploratory only (see 9d).

**Test results** (10 seeds, mean ± SD):

| Model | F1 | PR-AUC | ROC-AUC |
|---|---|---|---|
| RF-165 (M2) | 0.773 ± 0.019 | 0.791 ± 0.002 | 0.934 ± 0.003 |
| M6_HGB | 0.796 ± 0.000 | 0.793 ± 0.000 | 0.928 ± 0.000 |
| M6_NoGraph | 0.717 ± 0.028 | 0.785 ± 0.004 | 0.919 ± 0.006 |
| M6_Graph | 0.728 ± 0.061 | 0.782 ± 0.010 | 0.907 ± 0.008 |
| MLP-93 (M2) | 0.731 ± 0.023 | 0.737 ± 0.008 | 0.892 ± 0.002 |
| M6_V0 | 0.686 ± 0.023 | 0.725 ± 0.009 | 0.919 ± 0.009 |
| M6_T2G (exploratory) | 0.791 ± 0.009 | 0.801 ± 0.001 | 0.940 ± 0.001 |

**Primary comparisons** (Holm over 3 per metric):

| Comparison (a − b) | Δ PR-AUC (a better) | Holm p | 95% CI | Δ F1 (a better) | Holm p | 95% CI |
|---|---|---|---|---|---|---|
| M6_Graph − RF-165 | −0.010 (2/10) | **0.020** | [−0.021, +0.005] | −0.046 (0/10) | **0.006** | [−0.096, −0.005] |
| M6_Graph − M6_V0 | **+0.056 (10/10)** | **0.006** | [+0.016, +0.124] | +0.042 (8/10) | 0.17 | [−0.035, +0.127] |
| M6_Graph − M6_NoGraph | −0.003 (4/10) | 0.49 | [−0.015, +0.009] | +0.010 (6/10) | 0.56 | [−0.036, +0.056] |

**Answer under the pre-registered decision rules.**

- **M6 does not beat the random forest.** M6_Graph is significantly *below* RF-165 on both metrics. On PR-AUC the bootstrap CI includes 0, so the gap is small.
- **The M6 protocol improves HybridGCN** on PR-AUC (+0.056 over M6_V0, 10/10 seeds). M6_Graph's PR-AUC of 0.782 is far above M2's HybridGCN-165 (0.668), so rolling-origin selection closes most, but not all, of the gap to RF.
- **The graph part does not contribute**: M6_Graph and M6_NoGraph do not differ significantly.

**Exploratory (unadjusted).**

- M6_HGB is slightly above RF-165 (PR-AUC +0.0015, F1 +0.023, 8/10 seeds). HGB is deterministic, so its seed SD is 0 and the seed-level test ignores test-set sampling uncertainty.
- M6_NoGraph beats MLP-93 on PR-AUC (+0.048, 10/10).
- M6_T2G has the highest PR-AUC; it is tested properly in M7 (9d).

## 9d. M7: defending the tree-to-GNN stacking model (T2G)

**What T2G is.** A gradient-boosted tree (HGB) is trained on the 165 features. Its score is **cross-fitted out-of-timestep**: one tree is trained on odd training timesteps and one on even ones, and each training node gets the score of the tree that did not see its timestep. The logit of that score is appended as one column and used as a residual offset for a HybridGCN-style model. Because the column is label-derived, T2G is a **separately labelled stacking extension** (CLAUDE.md invariant 4, exception 2), **never a 165-feature benchmark result**.

**Origin (disclosed).** T2G was fixed in the M6 lock before any M6 test metric, but its M6 test result was known before M7. M7 tunes nothing. It copies T2G unchanged from the M6 lock, adds single-factor controls and a leakage gate, re-runs every reference in the same environment, and uses **10 fresh seeds** not used in M1–M6. It is a confirmatory test of a locked model on a **previously viewed** test period, not a fresh holdout.

**Protocol.** Pre-registration and lock committed before any M7 run (commit `2de3aea`). Final run `outputs/mode_a/runs/m7_final_20261120/`: 3 Kaggle lanes, all from commit `2de3aea`, `test_overrides_used: false`. Statistics are in `m7_stats_20261120/`. A primary claim needs a positive mean, Holm p < 0.05 **and** a hierarchical-bootstrap 95% CI entirely above 0.

**Leakage gate: PASSED.** With all ts ≤ 34 labels permuted, T2G reaches mean test PR-AUC 0.073 (max 0.108), below the limit of 0.115 (prevalence 0.065 + 0.05). The pipeline cannot reach its score without real training labels.

**Test results** (10 fresh seeds, mean ± SD; all in one environment):

| Model | F1 | PR-AUC | ROC-AUC |
|---|---|---|---|
| T2G | 0.796 ± 0.007 | 0.800 ± 0.002 | 0.940 ± 0.002 |
| T2G_ShuffledEdges (rewired graph) | 0.792 ± 0.006 | 0.800 ± 0.001 | 0.939 ± 0.002 |
| T2G_NoGraph (no edges) | 0.794 ± 0.008 | 0.798 ± 0.002 | 0.937 ± 0.003 |
| T2G_Naive (non-cross-fitted score) | 0.805 ± 0.012 | 0.795 ± 0.001 | 0.926 ± 0.003 |
| HGB_T2Gtree (T2G's own tree) | 0.813 ± 0.000 | 0.794 ± 0.000 | 0.927 ± 0.000 |
| HGB_M6 | 0.796 ± 0.000 | 0.793 ± 0.000 | 0.928 ± 0.000 |
| TreeCalib (calibrated tree score, no GNN) | 0.737 ± 0.000 | 0.789 ± 0.000 | 0.925 ± 0.000 |
| RF-165 (re-run, same environment) | 0.784 ± 0.015 | 0.786 ± 0.002 | 0.922 ± 0.004 |
| T2G_PermutedLabels (leakage gate) | 0.102 ± 0.048 | 0.073 ± 0.019 | 0.537 ± 0.115 |

**Primary comparisons** (Holm over 3 per metric):

| Comparison (a − b) | Δ PR-AUC (a better) | Holm p | 95% CI | Claim | Δ F1 (a better) | Holm p | 95% CI | Claim |
|---|---|---|---|---|---|---|---|---|
| T2G − HGB_T2Gtree | +0.006 (10/10) | 0.006 | [−0.001, +0.013] | no | −0.017 (0/10) | 0.006 | [−0.035, −0.005] | no (worse) |
| T2G − T2G_NoGraph | +0.002 (9/10) | 0.065 | [+0.000, +0.005] | no | +0.002 (5/10) | 0.63 | [−0.004, +0.009] | no |
| T2G − RF-165 | **+0.014 (10/10)** | **0.006** | **[+0.004, +0.026]** | **YES** | +0.012 (8/10) | 0.039 | [−0.005, +0.037] | no |

**Answer under the pre-registered decision rules.**

- **T2G beats the random forest on PR-AUC** (+0.014, every seed, CI above 0). This is the **only** pre-registered claim in M1–M8 where any model beats RF-165. It does not hold for F1.
- **T2G is not shown to be better than its own tree.** The PR-AUC gain over HGB_T2Gtree is consistent across seeds, but its bootstrap CI includes 0. On F1, T2G is *worse* than its own tree.
- **The graph is not shown to contribute.** T2G vs T2G_NoGraph is not significant. Exploratory: rewired edges give the same PR-AUC as the real graph (+0.0004, CI includes 0).

**Exploratory (unadjusted).**

- HGB_T2Gtree alone already beats RF-165: PR-AUC +0.008, F1 +0.029, 10/10 seeds, CI above 0.
- T2G beats TreeCalib (+0.012 PR-AUC), so the second stage adds more than re-calibration. T2G_NoGraph does too (+0.010), so the gain does not need edges.
- Cross-fitting matters: the leaky T2G_Naive has lower PR-AUC (−0.006) and ROC-AUC.

**Interpretation.** T2G's advantage over the random forest comes from its **gradient-boosted tree score**, not from the graph. The tree alone beats RF, removing or rewiring the edges changes nothing detectable, and only a non-graph second stage on that score is needed to reproduce most of the gain. The defensible statement is: *a cross-fitted tree-score stacking model beats the random forest on PR-AUC on Elliptic*. Do not state it as "a GNN beats the random forest". This is an interpretation of the controls, not a separately tested mechanism.

**Environment note.** RF-165 re-run on Kaggle with the fresh seeds reaches PR-AUC 0.786, against 0.791 in M2 on the laptop with the M2 seeds. Cross-environment and cross-seed numbers are therefore compared only descriptively; every M7 comparison uses the same environment and seeds.

## 9e. M8: forensic motif features with re-tuning (165 + 8 + 11)

**Questions** (pre-registered, `mode_a_elliptic/configs/m8_preregistration.yaml`, commit `9702c60`):

1. Do the 8 M3 structural features help once the models are **re-tuned** with them? (M3 reused the M2 hyperparameters, see section 11.)
2. Do 11 new **forensic motif** features add anything beyond the M3 features?
3. Overall: does 165 + 8 + 11 beat the tuned 165-feature M2 model?

**The 11 motif features** (`mode_a_elliptic/motif_features.py`; edge list only, same-timestep edges, no labels, thresholds fixed a priori):

- peel node: one input and one or two outputs (payment + change shape);
- longest run of peel nodes upstream and downstream of the transaction (capped at 100);
- neighbour motif mix: share of parents that fan out or are peel nodes, and of children that are fan-ins or peel nodes;
- distinct ancestors and descendants within 3 steps;
- proximity (1/d, d ≤ 4) below a distribution hub (out-degree ≥ 10) and above a consolidation hub (in-degree ≥ 10).

Like M3, they are **shape-based proxies**. Before the pre-registration, a label-free check found no directed cycles on Elliptic, so a planned cycle feature would be constant and was dropped (disclosed). Tests check hand-computed values, row alignment under relabelling, the absence of label input, duplicate edges, and that later timesteps cannot change earlier features.

**Protocol.**

- Six tuned configurations get exactly the M2 tuning protocol: the same 20 trials from the same sampler stream (verified trial by trial at lock time), tuning seeds 1001/1002, validation PR-AUC selection, and test labels set to −1 in memory. Each tuned M8 model therefore had the same tuning budget as its M2 counterpart.
- Lock `mode_a_elliptic/configs/m8_selected_configs.json`, commit `369180b`, made before any M8 test metric.
- 10 final seeds (the M2 seeds). M2 and M3 counterparts are reused from their bit-identically reproducible final runs.
- 9 primary comparisons, exact Wilcoxon, Holm across all 9 per metric.
- Runs: tune `outputs/mode_a/runs/m8_tune_20261122/`, final `m8_final_20261122/`, stats `m8_stats_20261122/`, exploration `m8_explore_20261122/` (run after the pre-registration commit).

**Training-period exploration** (ts 1–30, descriptive only):

- Illicit transactions start much longer downstream peel runs (mean 4.9 vs 1.1, ratio 4.3).
- They sit close below a distribution hub far less often (ratio 0.20).
- They have about half the 3-hop reach of licit transactions.
- `log_reach_up3` is largely redundant with M3's 2-hop count (r = 0.92).

**Validation (tuning) vs test, PR-AUC:**

| Model | M2 (165) val | M8 tuned val | M2 test | M8 test (173T / 184) |
|---|---|---|---|---|
| RF | 0.993 | 0.993 / 0.993 | 0.791 | 0.792 / 0.792 |
| HybridGCN | 0.941 | 0.964 / 0.964 | 0.668 | 0.658 / 0.668 |
| MLP | 0.962 (MLP-93) | 0.962 / 0.963 | 0.737 | 0.692 / 0.586 |

The +0.023 validation gain of HybridGCN after re-tuning does **not** carry over to test, and MLP-112 loses 0.38 between validation and test.

**Test results** (10 seeds, mean ± SD):

| Model | Features | Tuned | F1 | PR-AUC |
|---|---|---|---|---|
| RF-165 (M2) | 165 | yes | 0.773 ± 0.019 | 0.791 ± 0.002 |
| RF-173T | 165 + 8 | yes | 0.784 ± 0.013 | 0.792 ± 0.001 |
| RF-184 | 165 + 8 + 11 | yes | 0.789 ± 0.011 | 0.792 ± 0.001 |
| HybridGCN-165 (M2) | 165 | yes | 0.665 ± 0.067 | 0.668 ± 0.068 |
| HybridGCN-173T | 165 + 8 | yes | 0.629 ± 0.034 | 0.658 ± 0.041 |
| HybridGCN-184 | 165 + 8 + 11 | yes | 0.649 ± 0.038 | 0.668 ± 0.042 |
| MLP-93 (M2) | 93 | yes | 0.731 ± 0.023 | 0.737 ± 0.008 |
| MLP-101T | 93 + 8 | yes | 0.698 ± 0.055 | 0.692 ± 0.044 |
| MLP-112 | 93 + 8 + 11 | yes | 0.638 ± 0.019 | 0.586 ± 0.080 |
| RF-8 (M3) | 8 only | no | 0.174 ± 0.002 | 0.100 ± 0.000 |
| RF-19 | 8 + 11 only | no | 0.206 ± 0.001 | 0.177 ± 0.001 |

**Primary comparisons** (Holm over 9 per metric; full table with bootstrap CIs in `m8_stats_20261122/stats.md`):

| Question | Comparison (a − b) | Δ PR-AUC (a better) | Holm p | Δ F1 (a better) | Holm p |
|---|---|---|---|---|---|
| (1) re-tune M3 | RF-173T − RF-165 | +0.001 (6/10) | 1.00 | +0.011 (7/10) | 0.97 |
| | HybridGCN-173T − HybridGCN-165 | −0.010 (2/10) | 1.00 | −0.036 (2/10) | 0.97 |
| | MLP-101T − MLP-93 | **−0.045 (1/10)** | **0.041** | −0.033 (3/10) | 0.63 |
| (2) motifs beyond M3 | RF-184 − RF-173T | −0.000 (3/10) | 1.00 | +0.004 (5/10) | 0.98 |
| | HybridGCN-184 − HybridGCN-173T | +0.009 (6/10) | 1.00 | +0.020 (7/10) | 0.97 |
| | MLP-112 − MLP-101T | **−0.105 (1/10)** | **0.031** | −0.060 (2/10) | 0.22 |
| (3) overall | RF-184 − RF-165 | +0.000 (6/10) | 1.00 | +0.015 (7/10) | 0.45 |
| | HybridGCN-184 − HybridGCN-165 | −0.001 (4/10) | 1.00 | −0.016 (3/10) | 0.98 |
| | MLP-112 − MLP-93 | **−0.151 (0/10)** | **0.018** | **−0.094 (0/10)** | **0.018** |

**Answer under the pre-registered decision rule.**

- **No feature set helps any model** on either metric.
- **RF and HybridGCN: no significant effect** for all three questions. Re-tuning does not unlock the M3 features, and the motifs add nothing beyond them.
- **MLP: the extra features hurt.** Re-tuned MLP-101T is below MLP-93 on PR-AUC, MLP-112 is below MLP-101T, and MLP-112 is below MLP-93 on both metrics (0/10 seeds). Validation did not detect this: MLP-112 had the *highest* MLP validation PR-AUC.

**Exploratory (unadjusted).**

- The motifs carry signal on their own: RF-19 − RF-8 PR-AUC +0.078, 10/10 seeds. That signal is redundant once the 165 features are present.
- RF-184 still beats HybridGCN-184 on every seed (PR-AUC +0.124), so the M2 ranking is unchanged.
- No model improves after ts 43: late-window F1 ≤ 0.026 everywhere.

**Interpretation.** M8 closes the main M3 limitation. With an equal tuning budget, neither the M3 structural features nor the richer M8 motifs improve detection. For a model without trees or message passing (MLP) they make it worse, plausibly by adding features whose relation to the label shifts after the training period, which validation (ts 31–34) is too close in time to reveal. This is an interpretation, not a tested mechanism. The result strengthens the M3 reading: on Elliptic, forensic-style topology is already captured by the 165 features (especially the 72 aggregated ones) and adds no usable information.

**Reproducibility.** A from-scratch retrain of seed 42 for all seven M8 configurations reproduces the saved predictions bit-identically (max abs diff 0.0; `outputs/mode_a/runs/m8_final_20261122/verify_retrain.json`).

**Disclosures.** Tuning was started in two parallel lanes; the HybridGCN lane was stopped after one completed trial because of CPU contention and resumed with `--resume` after the other lane finished. Each run is deterministic and independent, so only wall time changed.

## 9f. M9: Mode A + Mode B fusion on leakage-screened inputs (C51 + 16 causal address features)

**Why.** Šafář et al. (2026, FSI: Digital Investigation 57, 302124) show that Elliptic local features 23–94 are address aggregates computed at block 575,059, after the test period, and that features 131–166 summarise later (successor) spends (RB-26). M9 removes those columns and asks whether causal Mode B address heuristics can replace them.

**Questions** (pre-registered, `mode_a_elliptic/configs/m9_preregistration.yaml`, commit `825e91c`):

1. **Q1, fusion value.** Do 16 causal address heuristics improve detection beyond the screened Elliptic columns, for RF and for the graph model?
2. **Q2, fusion vs tabular.** Does the Mode A + B fusion GNN beat RF given the same inputs?
3. **Q3, leakage dependence.** How much do the models lose when the look-ahead, successor and unknown columns are removed (C51 vs the full 165)?

**Inputs.**

- **C51** = Elliptic column indices 0–20 (transaction-intrinsic) + 93–110 and 117–128 (predecessor aggregates of known meaning).
- **A** = 16 address columns from `mode_a_elliptic/address_features.py`, computed from the Elliptic++ address–transaction edge lists. Only address strings and Elliptic txIds are used; no Elliptic++ labels or features are read. The edge lists are SHA-256-pinned.
  - The columns cover: prior use of input and output addresses (counts, age, reuse share), fresh outputs, self-change, output to the input cluster, multi-input (co-spend) cluster size and age, a sweep flag and a peel flag.
  - A transaction at timestep *t* sees only address activity of timesteps < *t*, plus the clustering at the end of *t*. A unit test checks this by truncation.
- **Linkage gate** (label-free, `m9_verify_data_20261123`), passed:
  - 99.53% of transactions have address edges;
  - Elliptic features 7 and 15 are exact affine functions of the unique input/output address counts (R² = 1.0000 / 0.9996);
  - 100% valid Base58Check;
  - 99.99% of tx–tx edges share an output → input address.
- **FusionGCN** (`models.FusionHybridGCN`) is a tri-encoder: 21 intrinsic | 30 predecessor | 16 address columns, fused and passed to the HybridGCN message-passing stack.

**Protocol.**

- Five tuned configurations follow exactly the M2 tuning protocol (20 trials, same sampler stream, tuning seeds 1001/1002, validation PR-AUC, test labels set to −1 in memory). RF-A reuses the RF-165 hyperparameters.
- Lock `mode_a_elliptic/configs/m9_selected_configs.json`, commit `47a2ea6`, made before any M9 test metric.
- 10 final seeds (the M2 seeds). RF-165 and HybridGCN-165 are reused from `m2_final_20261116`.
- 5 primary comparisons, exact Wilcoxon, Holm × 5 per metric.
- Runs: tune `outputs/mode_a/runs/m9_tune_20261123/`, final `m9_final_20261123/`, stats `m9_stats_20261123/`.

**Validation (tuning) vs test, PR-AUC:**

| Model | Columns | Params | Val (tuning) | Test (10 seeds) |
|---|---|---|---|---|
| RF-C51 | 51 | 635,666 | 0.718 | 0.598 |
| RF-C51A | 51 + 16 | 105,966 | 0.722 | 0.649 |
| HybridGCN-C51 | 51 | 20,738 | 0.726 | 0.271 |
| HybridGCN-C51A | 51 + 16 | 6,786 | **0.892** | 0.293 |
| FusionGCN-C51A | 21 \| 30 \| 16 | 26,050 | 0.754 | 0.396 |

Validation was a poor guide for the graph models. HybridGCN-C51A had by far the best validation PR-AUC but loses 0.60 on test, and FusionGCN-C51A loses 0.36. RF loses 0.07–0.12.

**Test results** (10 seeds, mean ± SD):

| Model | Columns | F1 | PR-AUC | ROC-AUC |
|---|---|---|---|---|
| RF-165 (M2) | 165 | 0.773 ± 0.019 | 0.791 ± 0.002 | 0.934 ± 0.003 |
| HybridGCN-165 (M2) | 165 | 0.665 ± 0.067 | 0.668 ± 0.068 | 0.880 ± 0.015 |
| RF-C51 | C51 | 0.570 ± 0.004 | 0.598 ± 0.005 | 0.917 ± 0.004 |
| RF-C51A | C51 + A | 0.596 ± 0.006 | 0.649 ± 0.003 | 0.914 ± 0.004 |
| HybridGCN-C51 | C51 | 0.294 ± 0.111 | 0.271 ± 0.131 | 0.747 ± 0.061 |
| HybridGCN-C51A | C51 + A | 0.389 ± 0.074 | 0.293 ± 0.026 | 0.844 ± 0.017 |
| FusionGCN-C51A | C51 + A (tri-encoder) | 0.476 ± 0.055 | 0.396 ± 0.108 | 0.842 ± 0.031 |
| RF-A | A only | 0.291 ± 0.000 | 0.166 ± 0.002 | 0.745 ± 0.003 |

**Primary comparisons** (Holm over 5 per metric; bootstrap CIs in `m9_stats_20261123/stats.md`). Each cell shows the difference (a − b), the number of seeds where a is better, and the Holm p.

| Question | Comparison (a − b) | Δ PR-AUC (a better), Holm p | Bootstrap 95% CI | Δ F1 (a better), Holm p |
|---|---|---|---|---|
| Q1 | RF-C51A − RF-C51 | **+0.051 (10/10), 0.010** | [+0.003, +0.111] | **+0.026 (10/10), 0.010** |
| Q1 | FusionGCN-C51A − HybridGCN-C51 | **+0.125 (7/10), 0.049** | [+0.009, +0.241] | **+0.182 (10/10), 0.010** |
| Q2 | FusionGCN-C51A − RF-C51A | **−0.253 (0/10), 0.010** | [−0.337, −0.154] | **−0.120 (0/10), 0.010** |
| Q3 | RF-C51 − RF-165 | **−0.194 (0/10), 0.010** | [−0.319, −0.102] | **−0.203 (0/10), 0.010** |
| Q3 | HybridGCN-C51 − HybridGCN-165 | **−0.397 (0/10), 0.010** | [−0.494, −0.279] | **−0.371 (0/10), 0.010** |

**Answer under the pre-registered decision rule.**

- **Q1: the causal address features help**, for RF and for the fusion GNN, on both metrics.
  - **RF:** PR-AUC +0.051 on every seed. The F1 bootstrap CI over test timesteps, [−0.007, +0.060], includes 0, so the RF F1 gain is consistent across seeds but not across timesteps.
  - **FusionGCN vs HybridGCN-C51:** the PR-AUC gain is just significant (Holm p = 0.049, 7/10 seeds); the F1 gain holds on all 10 seeds.
- **Q2: no. The fusion GNN is far below RF given the same inputs** (PR-AUC −0.25, 0/10 seeds). This repeats the M2 ranking (RF > HybridGCN), and the gap is larger on the screened inputs.
- **Q3: the M2 performance depends heavily on the excluded columns.**
  - **RF:** loses 0.19 PR-AUC and 0.20 F1.
  - **HybridGCN:** loses 0.40 on both.
  - **After adding the 16 causal address columns,** RF-C51A is still 0.14 PR-AUC below RF-165. The address heuristics replace about a quarter of the lost PR-AUC.
  - This is evidence that M1–M8 performance relies on the columns that Šafář et al. identify as look-ahead, successor or unknown. It is **not** a proof that every excluded column leaks: some may carry legitimate information.

**Exploratory (unadjusted).**

- **Tri-encoder vs appending:** the tri-encoder beats appending A to the dual encoder (FusionGCN − HybridGCN-C51A: PR-AUC +0.104, 7/10, p = 0.027; F1 +0.087, 10/10, p = 0.002).
- **Appending A to HybridGCN:** this alone does not significantly change PR-AUC (+0.022, 5/10, p = 0.56).
- **A on its own** is weak (RF-A PR-AUC 0.166). It helps only in combination with C51.
- **Late window:** every model collapses after ts 43 (late-window PR-AUC 0.02–0.10), as in M1–M8. On screened inputs, RF-C51 has a *higher* late-window PR-AUC (0.081) than RF-165 (0.044); RF-A is highest at 0.096. All of these are near the late-window base rate.

**Interpretation.**

- On leakage-screened inputs the best detector is still a random forest, now at PR-AUC 0.65 instead of 0.79.
- The Mode B address heuristics add real, causal signal. They do not close the gap left by the look-ahead columns.
- The graph models are much less stable without those columns (HybridGCN-C51 PR-AUC SD 0.13), and their validation scores over-predict test performance badly. ts 31–34 is too short a window to select GNN configurations reliably on these inputs. This is an interpretation, not a tested mechanism.
- The fusion architecture is the best graph model of M9, but it gives no reason to prefer a GNN over RF.

**Reproducibility.** A from-scratch retrain of seed 42 for all six M9 configurations reproduces the saved predictions bit-identically (max abs diff 0.0; `outputs/mode_a/runs/m9_final_20261123/verify_retrain.json`).

**Disclosures.**

- **Tuning:** three parallel lanes; all three processes were killed at the same moment by an external session restart (no Python error) and resumed with `--resume`.
- **Final runs:** the FusionGCN lane (`c`) was stopped right after it wrote seed 2026. Its remaining seeds were run in lanes `d`/`e`/`f` (`--seeds`), so `provenance_c.json` still reads `running`. No (config, seed) was run twice, and the runner rejects duplicates.
- Each run is deterministic and independent, so only wall time changed.
- The verify retrain ran concurrently with the last final lanes.

## 9g. M10: gradient boosting + within-timestep graph features on leakage-screened inputs

**Why M10.** M9 left two gaps:

- the best leakage-screened model was a random forest (RF-C51A, test PR-AUC 0.649), and every graph network trailed it;
- selecting models on the four validation timesteps was unreliable (HybridGCN-C51A: validation 0.892, test 0.293).

M10 asks whether a tabular learner can use the transaction graph better than the GNNs, under exactly the M9 input rules.

**Inputs (all label-free).**

- **C51:** the 51 screened Elliptic columns of M9.
- **N:** for each transaction, its in-degree and out-degree, and the mean and maximum of the features over its predecessors and over its successors (`mode_a_elliptic/neighbour_features.py`). All Elliptic edges are intra-timestep, so a transaction's aggregates depend only on rows of its own timestep. This is the information one GCN layer already uses, and it is unit-tested by perturbing and truncating other timesteps.
- **Ab:** the 5 binary M9 address flags (self-change, one fresh output, change to the inputs' cluster, sweep, peel-like). The other 11 address columns (prior counts, ages, cluster sizes) are running totals that grow with the observed history. They degraded the inner validation window in exploration, so M10 leaves them out.

**Protocol.**

- Pre-registration 84f61de, committed before any M10 tuning or test run.
- **Learner:** sklearn HistGradientBoosting (HGB), no early stopping.
- **Tuning:** 20 trials from a fixed sampler, seeds 1001/1002. Each trial is scored on two windows: inner (train ts 1–26, score 27–30, inside the training period) and official (train 1–30, score 31–34). Selection uses the mean of the two.
- **Threshold:** calibrated on ts 31–34 only, as in M2–M9.
- **Lock:** 2ea41be, committed before any test metric.
- **Final runs:** 10 seeds. The M9 and M2 counterparts are read from their saved predictions, so the comparisons are seed-paired on the same test index.
- **Statistics:** exact Wilcoxon, Holm across the 4 primary comparisons per metric.
- **Decision rule:** a comparison counts as significant only if Holm p < 0.05 **and** the hierarchical-bootstrap 95% CI (seeds × test timesteps) excludes 0. The second condition is needed because HGB-C51 (max_features = 1.0) is deterministic: its 10 seeds are identical, which makes a Wilcoxon p carry no evidence on its own.

**Disclosure.** The M10 design was chosen from two exploration rounds on validation labels, with test labels masked in memory: HGB over RF, the neighbour aggregates, the 5 flags instead of all 16, and dropping per-timestep ranking. M10's validation numbers are therefore optimistic. The test period was used once.

**Test results** (ts 35–49, mean ± SD over 10 seeds; M9/M2 rows are the saved counterparts):

| Config | Features | Test PR-AUC | Test F1 | ROC-AUC | Validation score (selection) |
|---|---|---|---|---|---|
| HGB-C51 | C51 | 0.600 ± 0.000 | 0.568 ± 0.000 | 0.905 | 0.800 |
| HGB-C51N | C51 + N | 0.659 ± 0.005 | 0.608 ± 0.007 | 0.917 | 0.856 |
| **HGB-C51AbN** | C51 + 5 flags + N | **0.694 ± 0.005** | **0.639 ± 0.007** | 0.926 | 0.864 |
| RF-C51N (M9 RF-C51 hp) | C51 + N | 0.566 ± 0.004 | 0.600 ± 0.003 | 0.870 | — |
| RF-C51 (M9) | C51 | 0.598 | 0.570 | 0.917 | — |
| RF-C51A (M9 best) | C51 + 16 address | 0.649 | 0.596 | 0.914 | — |
| FusionGCN-C51A (M9) | C51 + 16 address | 0.396 | 0.476 | 0.842 | — |
| RF-165 (M2, leaky columns) | 165 | 0.791 | 0.773 | 0.934 | — |
| HybridGCN-165 (M2, leaky columns) | 165 | 0.668 | 0.665 | 0.880 | — |

**Primary comparisons** (difference a − b; Holm p; bootstrap 95% CI):

| Question | a − b | Δ PR-AUC (seeds a better) | Holm p | CI | Δ F1 | CI | Decision |
|---|---|---|---|---|---|---|---|
| Q1 | HGB-C51AbN − RF-C51A | +0.045 (10/10) | 0.008 | [+0.013, +0.074] | +0.043 | [+0.009, +0.073] | improvement (both metrics) |
| Q2 | HGB-C51N − HGB-C51 | +0.059 (10/10) | 0.008 | [−0.005, +0.134] | +0.041 | [+0.008, +0.073] | F1 improvement; PR-AUC not significant (CI includes 0) |
| Q3 | HGB-C51AbN − HGB-C51N | +0.035 (10/10) | 0.008 | [+0.018, +0.047] | +0.031 | [+0.011, +0.058] | improvement (both metrics) |
| Q4 | HGB-C51 − RF-C51 | +0.002 (6/10) | 0.19 | [−0.021, +0.025] | −0.002 | [−0.024, +0.016] | no significant effect |

**Answers.**

- **Q1: yes.** HGB on the screened columns + 5 address flags + neighbour aggregates is the best leakage-screened model so far: PR-AUC 0.694 vs 0.649, F1 0.639 vs 0.596.
- **Q2: partly.** Neighbour aggregates improve F1 significantly. The PR-AUC gain (+0.059 on every seed) is not significant across test timesteps. The gain is all in the early window (0.783 vs 0.727); in the late window HGB-C51N is lower (0.055 vs 0.079).
- **Q3: yes.** On top of the graph features, the 5 Mode B flags add +0.035 PR-AUC and +0.031 F1.
- **Q4: no.** The learner alone does not matter: HGB and RF tie on C51. The validation advantage of HGB (+0.05) did not transfer to test.

**Exploratory (unadjusted).**

- **Neighbour features need the right learner.** The same aggregates hurt the RF (RF-C51N − RF-C51: PR-AUC −0.032, 0/10). The RF ran with M9's RF-C51 settings, untuned, so this does not show that RF cannot use them.
- **Against the graph networks.** HGB-C51AbN beats the M9 fusion GNN by +0.30 PR-AUC (10/10). On these inputs, explicit neighbour aggregation in a tree model uses the graph far better than message passing does.
- **Against the leaky benchmark.** HGB-C51AbN is still 0.10 PR-AUC below RF-165 (0/10). It ties HybridGCN-165 (+0.025, p = 1.0), the M2 graph model that uses the look-ahead columns.
- **Late window:** the collapse after ts 43 remains (late PR-AUC 0.03–0.08 for every model). M10 improves the early window (HGB-C51AbN 0.813 vs RF-C51A 0.766) and does not fix the late one.

**Interpretation.**

- Of the 0.19 PR-AUC lost when the look-ahead columns are removed (RF-165 → RF-C51), M9's address features recovered 0.05; M10 recovers 0.10, about half.
- The gain comes from combining causal Mode B flags with within-timestep graph context, not from a better learner.
- The validation-to-test gap narrowed (selection score 0.864 vs test 0.694, against 0.892 vs 0.293 for HybridGCN-C51A in M9). Validation still over-predicts test, partly because the feature design was chosen on validation.

**Reproducibility.** From-scratch retrains of seed 42 reproduce the saved predictions bit-identically for all four configurations (max abs diff 0.0; `outputs/mode_a/runs/m10_final_20261124/verify_retrain_{a,b,c}.json`). Each configuration was retrained with the thread count of its final run.

**Disclosures.**

- **Tuning:** lanes ran with OMP_NUM_THREADS 2/3/3. After lane a finished, lanes b and c were stopped between rows and resumed with 4 threads (`--resume`). Tuning rows only enter selection, so this changes wall time only.
- **Final runs:** lane a (HGB-C51, RF-C51N) used 2 threads; lanes b and c used 3.
- **Code change after the final runs:** `m10 verify` gained a `--configs` filter and a per-lane output file, so that each configuration could be verified with its own thread count. No final run or statistic was affected.

## 9h. M11: causal address taint on leakage-screened inputs (cross-timestep links through addresses)

**Why M11.** Elliptic's transaction edges never cross timesteps, but addresses do. A transaction can be linked to earlier, already-labelled transactions through the addresses it spends from or pays to, and through those addresses' multi-input clusters. This is the information a compliance blacklist uses. M11 asks whether it improves on M10's best leakage-screened model.

**Taint columns (T, 10, label-derived; `mode_a_elliptic/taint_features.py`).**

- Whether an input or output address, or the inputs'/outputs' multi-input cluster, took part in a known-illicit or a known-licit transaction (binary flags and shares; no running totals).
- **Label rule:** a row at timestep *t* reads only labels of timesteps ≤ min(*t* − 1, *H*). It never reads its own timestep (so never its own label) and never a test label. *H* = 30 for training and threshold calibration, *H* = 34 for the test period, and *H* = the last training timestep inside each tuning window.
- Guarded four ways:
  - unit tests (own-timestep, future and after-*H* label perturbation; truncation);
  - a real-data gate: invented test labels change no row (`m11_verify_data_20261207`, passed);
  - tuning rows and final predictions bit-identical when every test label is flipped (fixture);
  - a permuted-label gate at test time.
- Reported as a separate, label-derived stacking-type experiment (CLAUDE.md invariant 4, exception 2), never as a 165-feature result.

**Protocol.**

- Pre-registration `abd8218`, committed before any M11 run. No validation or test score of any taint feature was computed before it (stricter than M10).
- Learner and search space identical to M10 (HGB, 20 trials, seeds 1001/1002).
- Selection is rolling-origin over three windows inside ts 1–34 (train ≤22/≤26/≤30, score the next four timesteps).
- Lock `dd2f77c`, committed before any M11 test metric.
- 10 final seeds, exact Wilcoxon, Holm over 3 primary comparisons per metric. Decision rule as M10 (Holm p < 0.05 **and** hierarchical-bootstrap CI excluding 0), and only if the leakage gate passes.
- Controls:
  - HGB-C51AbN-R: the M10 model re-tuned under the M11 protocol;
  - HGB-C51AbTN-ShufT: taint built from labels shuffled within each timestep, so the same transactions are labelled with the same per-timestep counts, but which ones are illicit is destroyed;
  - HGB-C51AbTN-PermAll: the leakage gate, with all known labels of ts ≤ 34 permuted for fitting, threshold and taint.
- Runs: tune `outputs/mode_a/runs/m11_tune_20261207/`, final `m11_final_20261208/`, stats `m11_stats_20261208/`.

**Compute and reproducibility.**

- Tuning, final runs and the retrain check ran on Kaggle CPU kernels. They used a git bundle of the committed code, SHA-256-checked data and the pinned `requirements.txt` versions (sklearn 1.9.0, numpy 2.5.2); verify-data, lock and stats ran on the laptop.
- **Same-environment retrain** of seed 42: bit-identical for all 5 configurations (max abs diff 0.0).
- **Cross-environment check:** M10's HGB-C51AbN seed 42, retrained on Kaggle with the committed M10 code, matches the saved laptop prediction to 5.6 × 10⁻¹⁷. The M11 control reproduces M10's saved predictions to 2.2 × 10⁻¹⁶ on all 10 seeds. Comparisons with M10/M9/M2 counterparts are therefore valid across environments.

**Validation (selection) vs test, PR-AUC:**

| Config | Selection score (3 windows) | Test |
|---|---|---|
| HGB-C51AbN-R (control) | 0.819 | 0.694 |
| HGB-C51AbT (taint, no neighbours) | 0.899 | 0.674 |
| HGB-C51AbTN (the M11 model) | 0.921 | 0.723 |

Validation over-predicted the taint gain: +0.10 on selection, +0.03 on test. The scoring windows sit 1–4 timesteps after the label horizon; the test period sits 1–15 after it.

**Leakage gate: PASSED.** With all labels up to ts 34 permuted, mean test PR-AUC is 0.090, below the limit of 0.115 (test prevalence 0.065 + 0.05). Disclosed: one of the 10 seeds (0.124) is above the limit; the pre-registered criterion is the mean. Per seed: 0.057–0.124.

**Test results** (ts 35–49, 10 seeds, mean ± SD):

| Model | Columns | F1 | PR-AUC | ROC-AUC | Precision | Recall |
|---|---|---|---|---|---|---|
| **HGB-C51AbTN** | C51 + 5 flags + 10 taint + neighbours | **0.657 ± 0.006** | **0.723 ± 0.005** | 0.931 | 0.669 | 0.647 |
| HGB-C51AbN-R (control) | C51 + 5 flags + neighbours | 0.639 ± 0.007 | 0.694 ± 0.005 | 0.926 | 0.716 | 0.579 |
| HGB-C51AbTN-ShufT | as TN, taint from shuffled labels | 0.601 ± 0.046 | 0.694 ± 0.004 | 0.932 | 0.617 | 0.618 |
| HGB-C51AbT | C51 + 5 flags + 10 taint | 0.602 ± 0.000 | 0.674 ± 0.000 | 0.922 | 0.646 | 0.564 |
| HGB-C51AbTN-PermAll (gate) | permuted labels | 0.127 ± 0.009 | 0.090 ± 0.023 | 0.578 | 0.069 | 0.896 |
| HGB-C51AbN (M10, saved) | C51 + 5 flags + neighbours | 0.639 | 0.694 | 0.926 | 0.716 | 0.579 |
| RF-C51A (M9, saved) | C51 + 16 address | 0.596 | 0.649 | 0.914 | 0.655 | 0.547 |
| RF-165 (M2, leaky columns) | 165 | 0.773 | 0.791 | 0.934 | 0.828 | 0.726 |

**Primary comparisons** (Holm over 3 per metric):

| Question | a − b | Δ PR-AUC (a better) | Holm p | 95% CI | Δ F1 (a better) | Holm p | 95% CI | Decision |
|---|---|---|---|---|---|---|---|---|
| Q1 taint value | TN − AbN-R | +0.029 (10/10) | 0.006 | [+0.008, +0.058] | +0.018 (10/10) | 0.006 | [−0.010, +0.063] | PR-AUC improvement; F1 n.s. |
| Q2 identity vs presence | TN − TN-ShufT | +0.029 (10/10) | 0.006 | [+0.010, +0.053] | +0.056 (10/10) | 0.006 | [+0.025, +0.093] | improvement (both) |
| Q3 new best | TN − M10 AbN | +0.029 (10/10) | 0.006 | [+0.008, +0.058] | +0.018 (10/10) | 0.006 | [−0.010, +0.063] | PR-AUC improvement; F1 n.s. |

Q1 and Q3 are numerically the same comparison. The rolling-origin re-tune selected the same trial (15) as M10, so the M11 control reproduces M10's saved model. Holm still counts them as two tests, which only makes the correction more conservative.

**Answers under the pre-registered decision rule.**

- **Q1: yes, on PR-AUC.** Causal address taint raises test PR-AUC by +0.029 on every seed, with a bootstrap CI above 0. The F1 gain (+0.018) is consistent across seeds but not across test timesteps.
- **Q2: yes, on both metrics.** Taint built from shuffled labels gives no PR-AUC gain over the control (+0.000, 4/10 seeds, exploratory) and lowers F1. The gain therefore comes from **which addresses were linked to illicit activity**, not from which addresses have labelled history. This rules out the dataset-construction explanation set out in the pre-registration.
- **Q3: yes, on PR-AUC.** HGB-C51AbTN is the best leakage-screened model so far: PR-AUC 0.723 (M10: 0.694), F1 0.657 (n.s. vs M10).

**Exploratory (unadjusted).**

- **Neighbour aggregates still matter with taint.** HGB-C51AbTN − HGB-C51AbT: PR-AUC +0.049, F1 +0.055 (10/10). Taint alone is below the M10 control (0.674 vs 0.694).
- **Ranking quality (precision@k, labelled test set).** P@1000 is 0.690 for M11 against 0.652 for M10, 0.612 for RF-C51A and 0.790 for RF-165. P@100 is 1.00 for every screened HGB model.
- **Against the leaky benchmark.** M11 is still 0.068 PR-AUC below RF-165 (0/10 seeds).
- **Against the graph networks.** M11 is above HybridGCN-165, the M2 graph model that uses the look-ahead columns (+0.055 PR-AUC, 10/10).
- **Late window:** the gain is entirely in the early window (ts 35–42: PR-AUC 0.848 vs 0.813). In ts 43–49, M11's PR-AUC (0.055) is slightly *below* the control's (0.065). The collapse after ts 43 remains, and taint does not fix it.
- **Coverage** (label-free, `m11_verify_data`): directly tainted addresses are rare in the test period (input addresses: 0.07% of test transactions; in training, 10% of illicit vs 0.05% of licit transactions). Cluster-level taint is more common (in-cluster 1.8%, out-cluster 9.5% of test transactions). The test gain therefore rests mostly on cluster links, not on direct address reuse.

**Interpretation.**

- Of the 0.193 PR-AUC lost when the look-ahead columns are removed (RF-165 0.791 → RF-C51 0.598), M9 recovered 0.051, M10 0.096 and M11 0.125, about two thirds. Every step uses only information available at the transaction's own time.
- The shuffled control shows that the M11 gain is a forensic signal: proximity, through shared addresses and clusters, to earlier known-illicit activity. It is not an artefact of which transactions Elliptic chose to label.
- The validation-to-test gap persisted (+0.10 on validation vs +0.03 on test), consistent with taint decaying as the gap to the last known label grows. Rolling retraining with a label delay (M12) is the natural test of that decay. This is an interpretation, not a tested mechanism.

**Disclosures.**

- **Code change after the pre-registration:** the lock's sampler check now allows a relative float tolerance of 1e-12. Trial 5's log-uniform learning rate differed by 1 ulp between Kaggle (Linux) and laptop (Windows) `np.exp`, identically in all three tuning lanes. Non-float fields stay exact (unit-tested). No feature, model, selection rule or threshold changed (commit `dd2f77c`).
- **Leakage gate:** one seed above the limit, as stated above.
- **Test period:** previously viewed in M1–M10, so M11 is confirmatory on a viewed period, not a fresh holdout.
- **Label lag:** training rows see labels one timestep old; test rows see labels 1–15 timesteps old, by design.

## 9i. M12: causal multi-hop transaction patterns on leakage-screened inputs (forwarding chains)

**Why M12.** Mode B's "suspicious" patterns (peel chains, sweeps, fan-out) were the obvious next features. A label-free count on ts 1–22 showed that in Elliptic they mark **licit** service behaviour: peel-like transactions were 11 illicit vs 5,138 licit, sweeps 12 vs 1,157 and fan-out 0 vs 892. The pattern that does separate the classes is simple forwarding: 1→1 transactions were 1,512 illicit vs 506 licit. M12 therefore centres on causal **forwarding chains** (successive 1→1 hops through freshly paid addresses), keeps the Mode B patterns as descriptive columns, and asks whether multi-hop patterns improve the best leakage-screened model (M11).

**Pattern columns (P, 14 computed, 11 retained; `mode_a_elliptic/pattern_features.py`, label-free).**

- **Forwarding:** 1→1 flag, number of 1→1 hops before the transaction, whether the chain started at a splitting transaction, both-outputs-fresh, and pass-through shares (inputs paid in the same timestep; outputs spent in the same timestep).
- **Mode B-style:** peel-chain length, fan-out, cluster-merge count, CoinJoin-like flag, 2-hop round trip, and the cluster's sweep share.
- **Causality** (as M9): every column of a transaction at timestep *t* uses only address activity of timesteps ≤ *t*. Same-timestep cycles are collapsed into strongly connected components before the chain DP.
- **Tests:** 12 unit tests (hand examples, truncation, row-order, address-name invariance, label-free), plus a real-data truncation gate at cuts 22/30/34 (`m12_verify_data_20261210`, passed).
- **Column screening** was a label-free rule fixed before exploration: nonzero share in [0.001, 0.999], |r| ≤ 0.95. It dropped `fwd_chain_member` (r = 0.952 with `fwd_chain_len`), `fwd_chain_from_fresh` (r = 0.980 with `fwd_1to1`) and `coinjoin_like` (nonzero share 0.0008).
- Uses only the two SHA-256-pinned Elliptic++ edge lists (address strings and txIds). No Elliptic++ labels, wallet features or transaction features. Reported under CLAUDE.md invariant 4, exception 3 (combined with M11 taint, exception 2), never as a 165-feature result.

**Protocol.**

- Pre-registration `df81e5f`, committed before any M12 tuning or test run. Exploration read labels of ts ≤ 22 only.
- Learner, search space, tuning budget, windows and seeds identical to M11.
- Lock `bccd07d`, committed before any final run. 10 final seeds; decision rule as M11 (Holm p < 0.05 **and** hierarchical-bootstrap CI excluding 0), conditional on the leakage gate.
- Configurations:
  - HGB-C51AbTNP: the M12 model, M11 inputs + 11 pattern columns;
  - HGB-C51AbTN-R: M11 re-tuned under M12;
  - HGB-C51AbTNF: forwarding columns only;
  - HGB-C51AbNP: patterns without taint;
  - HGB-C51AbTNP-ShufP: pattern rows shuffled within each timestep;
  - HGB-C51AbTNP-PermAll: the leakage gate.
- Runs: tune `outputs/mode_a/runs/m12_tune_20261210/`, final `m12_final_20261210/`, stats `m12_stats_20261210_193327/`, explainability `m12_explain_20261210_193648/`. All ran on Kaggle CPU kernels from a git bundle (commit checked in-kernel; 18 M12 tests passed in every kernel); stats and explainability ran on the laptop.
- **Reproducibility:**
  - same-environment retrain of seed 42: bit-identical for all 6 configurations;
  - HGB-C51AbTN-R reselected M11's hyperparameters and reproduces the saved M11 test predictions exactly (Δ = 0 on all 10 seeds);
  - the explainability checkpoint reproduces the saved probabilities to 1.1 × 10⁻¹⁶.

**Validation (selection score, mean PR-AUC over 3 windows):** TN-R 0.9209, TNF 0.9208, TNP 0.9195, NP 0.8554. The patterns added nothing on validation either.

**Leakage gate: PASSED.** With all labels of ts ≤ 34 permuted, mean test PR-AUC is 0.074 (max 0.129), below the limit of 0.115. Disclosed: as in M11, one seed exceeds the limit; the pre-registered criterion is the mean.

**Test results** (ts 35–49, 10 seeds, mean ± SD):

| Model | Columns | F1 | PR-AUC | ROC-AUC | Precision | Recall |
|---|---|---|---|---|---|---|
| HGB-C51AbTNP | M11 + 11 patterns | 0.671 ± 0.000 | 0.724 ± 0.000 | 0.933 | 0.809 | 0.573 |
| HGB-C51AbTN-R (= M11) | C51 + 5 flags + 10 taint + neighbours | 0.657 ± 0.006 | 0.723 ± 0.005 | 0.931 | 0.669 | 0.647 |
| HGB-C51AbTNF | M11 + 6 forwarding | 0.650 ± 0.011 | 0.722 ± 0.010 | 0.938 | 0.679 | 0.624 |
| HGB-C51AbTNP-ShufP | as TNP, patterns shuffled | 0.665 ± 0.013 | 0.712 ± 0.002 | 0.928 | 0.748 | 0.599 |
| HGB-C51AbNP | M10 + 11 patterns | 0.579 ± 0.030 | 0.691 ± 0.008 | 0.920 | 0.516 | 0.674 |
| HGB-C51AbTNP-PermAll (gate) | permuted labels | 0.124 ± 0.002 | 0.074 ± 0.022 | 0.538 | 0.066 | 0.961 |
| HGB-C51AbN (M10, saved) | C51 + 5 flags + neighbours | 0.639 | 0.694 | 0.926 | 0.716 | 0.579 |
| RF-165 (M2, leaky columns) | 165 | 0.773 | 0.791 | 0.934 | 0.828 | 0.726 |

HGB-C51AbTNP has zero seed variance: its selected configuration uses all features per split and no class weights, so HGB is deterministic.

**Primary comparisons** (Holm over 3 per metric):

| Question | a − b | Δ PR-AUC (a better) | Holm p | 95% CI | Δ F1 (a better) | Holm p | 95% CI | Decision |
|---|---|---|---|---|---|---|---|---|
| Q1 pattern value | TNP − TN-R | +0.001 (7/10) | 0.98 | [−0.019, +0.020] | +0.013 (10/10) | 0.006 | [−0.028, +0.043] | no significant effect |
| Q2 information vs columns | TNP − TNP-ShufP | +0.012 (10/10) | 0.006 | [+0.004, +0.025] | +0.006 (7/10) | 0.28 | [−0.008, +0.021] | PR-AUC improvement; F1 n.s. |
| Q3 new best | TNP − M11 TN | +0.001 (7/10) | 0.98 | [−0.019, +0.020] | +0.013 (10/10) | 0.006 | [−0.028, +0.043] | no significant effect |

Q1 and Q3 are numerically the same comparison, because the re-tuned control reproduces M11. The F1 gain is consistent across seeds (Holm p = 0.006) but not across test timesteps (CI includes 0), so under the rule it is not significant.

**Answers under the pre-registered decision rule.**

- **Q1: no.** Adding the pattern columns does not improve the M11 model (PR-AUC +0.001, CI [−0.019, +0.020]).
- **Q2: yes, on PR-AUC, but not as a gain.** Real patterns beat shuffled patterns (+0.012, 10/10, CI above 0), so the columns carry transaction-level information. The shuffled model, however, sits *below* the no-pattern model (0.712 vs 0.723). The real patterns only offset the cost of 55 extra columns; they add no net signal over taint and neighbour aggregates. The pre-registered "Q1 and Q2 both positive" conclusion does not apply.
- **Q3: no.** M11 (PR-AUC 0.723) remains the best leakage-screened model; M12's 0.724 is not significantly different.

**Exploratory (unadjusted).**

- **Forwarding only (TNF):** no different from M11 (PR-AUC −0.001, F1 −0.008).
- **Patterns without taint (NP) vs M10:** PR-AUC −0.002 (n.s.), F1 −0.061 (1/10 seeds). The patterns do not substitute for taint either.
- **Operating point:** TNP trades recall for precision (0.809/0.573 vs 0.669/0.647 for M11). P@500 is 0.962 vs 0.946, P@1000 0.666 vs 0.690.
- **Late window (ts 43–49):** PR-AUC 0.052 vs 0.055. The collapse remains.
- **Against the leaky benchmark:** still 0.067 PR-AUC below RF-165 (0/10 seeds).

**Explainability** (descriptive, HGB-C51AbTNP seed 42; permutation importance on validation rows ts 31–34, each column permuted with its 4 neighbour aggregates):

- **Importance:** taint block −0.520 PR-AUC; all patterns −0.092; forwarding group −0.067, almost all from `fwd_1to1` (−0.039). Every other pattern column, including chain length, peel chain, fan-out and sweep share, scores ≤ 0.003; the 5 address flags score 0.000. Inside this model the patterns matter mostly through the 1→1 flag. Yet removing them and re-tuning (TN-R) loses nothing, so the same information is also available from C51, taint and neighbours.
- **Why chains did not help (coverage shift):** in exploration (ts ≤ 22), 93.8% of the 112 labelled transactions with an earlier 1→1 hop were illicit. In the test period, only **39 of 1,083 illicit transactions** have a forwarding chain (all 39 flagged by the model), while 675 are 1→1. Multi-hop forwarding is too rare at test time to move PR-AUC.
- **Case studies:** 8 correctly flagged illicit test transactions with a forwarding chain (scores 0.993–0.999 vs threshold 0.585). Each has a plain-language description, e.g. "simple 1→1 transfer, hop 2 of a forwarding chain that started from a split; inputs paid and outputs spent within the same timestep". Each also has a JSON causal subgraph (payers up to 2 hops, ts ≤ t, labels shown only for ts ≤ 34) in `cases/*.json`. These describe what the model saw; they are not evidence of wrongdoing.

**Interpretation.**

- On Elliptic, the Mode B "suspicious" patterns characterise licit services (exchanges, payment processors), not illicit actors, so a Mode B-style rule set would mostly flag licit activity here.
- Forwarding is strongly associated with the illicit class in the training period. But at the transaction level the signal is already captured by M11's inputs, and multi-hop chains almost disappear in the test period.
- M9–M11 recovered about two thirds of the 0.19 PR-AUC lost by removing the look-ahead columns; M12 adds nothing to that.

**Disclosures.**

- **Leakage gate:** one seed above the limit (mean criterion passed).
- **Test period:** previously viewed in M1–M11, so M12 is confirmatory on a viewed period.
- **Exploration:** the decision to centre M12 on forwarding chains came from a label-based count on ts 1–22 (training period only), before pre-registration.
- **Kaggle dataset:** re-uploaded at the lock commit so the final kernels could check out `bccd07d`. The edge lists were unchanged (SHA-256 checked in-kernel).

## 9j. M13: rolling retraining with a label delay (second evaluation protocol)

**Why M13.** Every earlier milestone trains once, on ts 1–30, with labels up to ts 34, and then scores all of ts 35–49. A deployed system would refit as new labels arrive. M13 asks what the best leakage-screened model (M11) scores under that protocol, and whether refitting helps after the ts 43 shift, where every fixed model collapses. **This is a second evaluation protocol, reported next to the fixed split, not instead of it** (CLAUDE.md invariant 1, exception 4).

**Protocol.**

- **Refit at horizon *H*.** Every label of a timestep > *H* is set to unknown before any feature, fit or threshold. The model is fitted on labelled rows ts ≤ *H* − 4, and the F1-optimal threshold is set on ts *H* − 3..*H*. The taint horizon is *H* − 4 for fit and threshold rows and *H* for the scored rows. At *H* = 34 this is exactly M11.
- **Delay *d*.** Test timestep *t* is scored by the refit at *H* = *t* − *d*.
- **No re-tuning.** Hyperparameters are M11's locked ones, chosen on ts ≤ 34, so M13 has no tuning phase.
- **Configurations:**
  - FIX-TN: the M11 model, *H* = 34 for every *t*;
  - ROLL-TN-d1, d2, d4, d8: rolling refits at delay 1, 2, 4 and 8;
  - FRESH-T: the fixed M11 model, but test rows read taint labels up to *t* − 1 (fresher taint, no refit);
  - ROLL-AbN-d1: rolling refits without taint (M10 features);
  - ROLL-TN-d1-PermAll: the leakage gate, every visible label permuted at each *H*;
  - **variant B, ROLL-TN-d1-Full (secondary):** same threshold as ROLL-TN-d1, but the model is then refitted on all labelled rows ts ≤ *H*.
- **Variant B was added before the pre-registration commit, at the user's choice.** The *H* − 4 fit window means labels after the shift enter training only *d* + 4 timesteps later.
- **Metrics:** pooled over the window's labelled test rows. F1 uses each row's own threshold. A macro (per-timestep mean) PR-AUC is reported descriptively, because pooled PR-AUC mixes scores from different refits.
- **Label-rule tests:**
  - perturbation unit tests: a refit at *H* is bit-identical when every label of ts > *H* changes, for the standard refit, the full refit and the permuted variant;
  - FRESH-T scores at *t* are unchanged when labels of ts ≥ *t* change;
  - a full-pipeline check on a fixture whose labels of ts ≥ 42 are flipped;
  - a real-data taint gate at *H* = 27/34/41/48 (`m13_verify_data_20261211`, passed).
- **Commits:** pre-registration `97caaed`, committed before any M13 fit on real data. Amendment `a58bdd9`, made before any fit: the pinned M11-lock hash is now line-ending-independent. The first Kaggle launch had stopped in its pre-run tests (laptop CRLF vs Kaggle LF), so nothing was fitted.
- **Runs:** final `outputs/mode_a/runs/m13_final_20261211/` (5 Kaggle CPU kernels, 10 seeds, 68 refits per seed), stats `m13_stats_20261211/`.
- **Reproducibility:**
  - FIX-TN reproduces the saved M11 test predictions exactly (max |Δ| = 0 on all 10 seeds);
  - a same-environment retrain of 9 seed-42 refits is bit-identical.

**Leakage gate: PASSED.** Mean PR-AUC is 0.082 (max 0.100) against a limit of 0.115; unlike M11 and M12, every seed is below the limit.

**Results** (labelled test rows, 10 seeds, mean ± SD; early = ts 35–42, late = ts 43–49):

| Config | PR-AUC all | F1 all | PR-AUC early | PR-AUC late | F1 late | Macro PR-AUC |
|---|---|---|---|---|---|---|
| FIX-TN (= M11) | 0.723 ± 0.005 | 0.657 ± 0.006 | 0.848 | 0.055 | 0.055 | 0.494 |
| ROLL-TN-d1 | 0.756 ± 0.002 | 0.713 ± 0.004 | 0.849 | 0.149 | 0.295 | 0.582 |
| ROLL-TN-d2 | 0.734 ± 0.003 | 0.688 ± 0.007 | 0.827 | 0.141 | 0.254 | 0.561 |
| ROLL-TN-d4 | 0.752 ± 0.002 | 0.672 ± 0.005 | 0.841 | 0.174 | 0.082 | 0.547 |
| ROLL-TN-d8 | 0.684 ± 0.004 | 0.627 ± 0.007 | 0.788 | 0.102 | 0.090 | 0.483 |
| FRESH-T | 0.754 ± 0.004 | 0.686 ± 0.005 | 0.855 | 0.092 | 0.131 | 0.522 |
| ROLL-AbN-d1 (no taint) | 0.661 ± 0.008 | 0.659 ± 0.008 | 0.779 | 0.084 | 0.168 | 0.520 |
| ROLL-TN-d1-PermAll (gate) | 0.082 ± 0.014 | 0.124 | 0.121 | 0.028 | 0.050 | 0.098 |
| **ROLL-TN-d1-Full (variant B)** | **0.848 ± 0.002** | **0.752 ± 0.011** | 0.907 | **0.399** | **0.453** | 0.662 |
| RF-165 (M2, fixed split, leaky columns) | 0.791 | 0.773 | 0.914 | 0.044 | 0.023 | 0.557 |

**Primary comparisons** (Holm over 3 per metric; every primary difference is positive on 10/10 seeds, Holm p = 0.006):

| Question | a − b | Window | Δ PR-AUC | 95% CI | Δ F1 | 95% CI | Decision |
|---|---|---|---|---|---|---|---|
| Q1 retraining value | ROLL-TN-d1 − FIX-TN | all | +0.033 | [−0.020, +0.099] | +0.056 | [+0.009, +0.123] | F1 improvement; PR-AUC n.s. |
| Q2 late collapse | ROLL-TN-d1 − FIX-TN | late | +0.094 | [+0.041, +0.184] | +0.240 | [+0.064, +0.395] | improvement (both) |
| Q3 fresh taint only | FRESH-T − FIX-TN | all | +0.031 | [+0.012, +0.062] | +0.029 | [+0.013, +0.054] | improvement (both) |

**Answers under the pre-registered decision rule.**

- **Q1: partly.** Refitting with a one-timestep label delay improves pooled F1 (+0.056). The PR-AUC gain (+0.033) is consistent across seeds, but its bootstrap CI over test timesteps includes 0, so under the rule it is not significant. The early window is unchanged (PR-AUC +0.001); the gain is in the late window.
- **Q2: yes.** Refitting raises late-window PR-AUC from 0.055 to 0.149 and F1 from 0.055 to 0.295, both with CIs above 0. The ts 43 collapse is partly recoverable by refitting, but late-window PR-AUC stays far below the early window's 0.85.
- **Q3: yes.** The fixed M11 model with fresher taint (labels up to *t* − 1) gains as much pooled PR-AUC as refitting (+0.031 vs +0.033; ROLL-TN-d1 − FRESH-T +0.002, n.s., exploratory). Fresher labels help even without refitting. Taint decay explains most of M11's pooled validation-to-test gap; the late window, though, needs refitting (FRESH-T late 0.092 vs ROLL 0.149).

**Exploratory (unadjusted; variant B is secondary).**

- **Variant B (refit on all labels ≤ *H*) is the strongest model in the project.** Pooled PR-AUC 0.848 (+0.125 over FIX-TN, +0.092 over ROLL-TN-d1, 10/10 seeds), F1 0.752, late PR-AUC 0.399, P@1000 0.804.
  - The gain comes from training on the 4 most recent labelled timesteps, which the standard refit reserves for the threshold. E.g. ts 39: 0.819 vs 0.534; ts 48: 0.838 vs 0.668.
  - It is above RF-165 on pooled PR-AUC (0.848 vs 0.791), but this compares **different protocols**: variant B uses labels up to *t* − 1, RF-165 trains once. It is not evidence that the screened features beat the leaky ones under equal conditions.
  - **Its own permuted-label gate was run afterwards (M13b, below) and passed.**
- **Staleness** (TN family, mean per-timestep PR-AUC over ts 35–49 at delay *d*): 0.582, 0.561, 0.542, 0.547, 0.531, 0.529, 0.512, 0.483 for *d* = 1..8. Performance falls steadily as labels age. At *d* = 8, refits train on less data than the fixed model (*H* down to 27) and score below it (pooled −0.040, 0/10).
- **Taint under refitting:** ROLL-TN-d1 − ROLL-AbN-d1 is +0.095 PR-AUC (10/10). Taint matters more under refitting than in the fixed split (M11: +0.029), consistent with fresher taint.
- **Ranking:** P@500 0.975 (ROLL-TN-d1), 0.980 (FRESH-T) and 0.995 (variant B), vs 0.946 for FIX-TN.

**Interpretation.**

- Label freshness is the dominant remaining factor on leakage-screened inputs. Fresher taint, refitting, and above all training on the most recent labelled timesteps each add more than any feature milestone after M11 (M12: +0.001).
- The ts 43 collapse is partly a staleness effect, not only a change no model can learn. With labels up to *t* − 1 in training, late-window PR-AUC rises from 0.055 to 0.40 (variant B), still far below the early window.
- Every rolling number assumes labels arrive one timestep (about two weeks) after the transaction. Real label delays are usually longer; the staleness curve shows the cost of each extra timestep of delay.

**Disclosures.**

- **Protocol:** a second protocol using test-period labels up to *t* − *d*; never comparable as a fixed-split result.
- **Variant B:** secondary; its gate was pre-registered and run separately (M13b), after its M13 test numbers were known.
- **Test period:** viewed in M1–M12, so M13 is confirmatory on a viewed period.
- **Amendment** `a58bdd9`: hash normalisation only, before any fit.

### M13b: variant B leakage gate and label-delay curve

- **Why:** variant B (0.848) had no permuted-label gate of its own, and its delay curve was unknown beyond *d* = 1.
- **Commits:** pre-registration `mode_a_elliptic/configs/m13b_preregistration.yaml` and runner `mode_a_elliptic/m13/addendum.py`, both in `a320765`, committed before any M13b fit. It pins the M13 pre-registration and runner (LF-normalised SHA-256).
- **Runs:**
  - Final: `outputs/mode_a/runs/m13b_final_20261211/`, 5 Kaggle CPU kernels at commit `a320765`, 12/12 tests passed before fitting, 10 seeds, 22 refits per seed.
  - Stats: `m13b_stats_20261211/`.
- **Jobs:**
  - Full: variant B at *H* = 27–33. These are needed for *d* = 2, 4, 8; *H* ≥ 34 is reused from M13.
  - FullPerm: variant B on labels permuted across all timesteps, *H* = 34–48 (the gate, *d* = 1).
- **Gate rule (pre-registered):** mean pooled test PR-AUC of ROLL-TN-d1-Full-PermAll < prevalence + 0.05 = 0.1150. Variant B is admissible only if the gate passes.

**Gate: passed.**

- Mean 0.0758 (prevalence 0.0650).
- One seed (2026) reached 0.1198, just above the limit. The other nine lie between 0.062 and 0.080.
- The rule is on the mean, so the gate passes. The one seed is disclosed rather than hidden: a permuted-label variant B can occasionally reach about prevalence + 0.055 by chance, slightly more than the standard refit (M13 gate max 0.100).

**Consistency checks (all as expected).**

- M13b's *d* = 1 assembly equals M13's ROLL-TN-d1-Full.
- Permuted-run thresholds equal M13 TN-Perm.
- The standard refits inside the Full job equal M13 TN.
- Retrains on Kaggle (Full *H* 30, FullPerm *H* 41, seed 42) are bit-identical.
- Re-running M13 TN-Full *H* 34 seed 42 on the laptop differs by at most 1.1 × 10⁻¹⁶. This is a floating-point difference between Windows and Linux, as in M11, not a code difference.

**Variant B by label delay** (pooled over ts 35–49, 10 seeds, exploratory, unadjusted vs FIX-TN):

| Config | PR-AUC all | F1 all | PR-AUC early | PR-AUC late | F1 late | Δ PR-AUC vs FIX (95% CI) |
|---|---|---|---|---|---|---|
| FIX-TN | 0.723 ± 0.005 | 0.657 ± 0.006 | 0.848 | 0.055 | 0.055 | – |
| ROLL-TN-d1-Full | 0.848 ± 0.002 | 0.752 ± 0.011 | 0.907 | 0.399 | 0.453 | +0.125 [+0.062, +0.250] |
| ROLL-TN-d2-Full | 0.822 ± 0.002 | 0.727 ± 0.011 | 0.894 | 0.246 | 0.331 | +0.099 [+0.051, +0.196] |
| ROLL-TN-d4-Full | 0.749 ± 0.003 | 0.646 ± 0.016 | 0.846 | 0.132 | 0.098 | +0.026 [−0.017, +0.090] |
| ROLL-TN-d8-Full | 0.740 ± 0.002 | 0.673 ± 0.005 | 0.840 | 0.130 | 0.262 | +0.017 [−0.032, +0.076] |
| ROLL-TN-d1-Full-PermAll (gate) | 0.076 ± 0.016 | 0.125 | 0.113 | 0.032 | 0.048 | – |

**Reading.**

- **The gain decays quickly with label delay.**
  - At *d* = 2, variant B is still clearly above FIX-TN (+0.099, CI above 0).
  - At *d* = 4 and 8 the pooled gain is small and its CI includes 0. The early window is flat or slightly below FIX.
  - The late window stays above FIX at every delay (+0.075 to +0.344, CIs above 0), but late-window F1 at *d* = 4 and 8 is not (CIs include 0).
- **Under realistic delays the advantage mostly disappears.** Variant B's 0.848 depends on labels arriving within about two weeks; with a two-month delay (*d* = 4) the model is close to the fixed split.
- **Variant B beats the standard refit at every delay.** For example *d* = 8 gives 0.740 vs 0.684, because it trains on the timesteps the standard refit reserves for the threshold.
- **RF-165 comparison:** still cross-protocol. Variant B is above RF-165 (0.791) only at *d* ≤ 2.

## 10. Discussion

### What the evidence supports (M1 and M2 agree)

1. **RF on all 165 features is the best and most stable detector.** M2: F1 0.773 ± 0.019, PR-AUC 0.791 ± 0.002, seed range 0.789–0.794.
2. **HybridGCN does not beat the strongest tabular models.** It is significantly below RF-165 and MLP-93 on both metrics after equal tuning (0/10 seeds, Holm p = 0.008).
3. **The dual-encoder design clearly improves on a plain GCN.** HybridGCN beats SparseGCN-165 on every seed: ΔPR-AUC +0.19, Holm p = 0.008, bootstrap CI [+0.10, +0.29]. In M2 this holds with fewer parameters (9,922 vs 10,882), so it is not just extra capacity.
4. **Edge direction gives no benefit** (Directed − Hybrid: Holm p = 0.49). It does make the model more stable: PR-AUC SD 0.015 vs 0.068.
5. **Aggregated features hurt a plain MLP and help RF only slightly.**
6. **Equal tuning did not change the ranking.** The M1 conclusion is robust to tuning effort.
7. **No model survives the ts 43 change.**
8. **Forensic-style structural features (M3) give no significant improvement** to RF, MLP or HybridGCN, although chain-like shapes are more common among illicit training transactions.
9. **Combining HybridGCN with the random forest (M4) does not beat the random forest alone** (PR-AUC −0.007, significant; F1 +0.016, not significant), and the validation-chosen HybridGCN weight is 0–0.2.
10. **Architectural upgrades (M5) do not make HybridGCN competitive.** The combined Advanced HybridGCN (V7) is significantly below RF-165 and not significantly different from the original design (V0). The best single upgrade (multi-scale, V5) only matches MLP-93. Validation rankings did not transfer to test (ρ = −0.40).
11. **Re-tuning does not rescue the structural features, and richer forensic motifs (M8) add nothing.** Under an equal tuning budget, no feature set helps RF, HybridGCN or MLP; for MLP the extra features significantly hurt (MLP-112 − MLP-93 PR-AUC −0.151, Holm p = 0.018, 0/10 seeds).
12. **Rolling-origin selection (M6) makes HybridGCN much stronger but still not better than RF.** M6_Graph reaches PR-AUC 0.782 (M2 HybridGCN: 0.668) yet stays significantly below RF-165, and its graph propagation adds nothing significant over the same model without it.
13. **The only model that beats RF-165 under a pre-registered test is a label-derived stacking model (M7 T2G), on PR-AUC only (+0.014, 10/10 seeds, CI above 0).** Its controls place the gain in the cross-fitted gradient-boosted tree score: the tree alone beats RF, and removing or rewiring the graph changes nothing detectable. It is a stacking extension, not a 165-feature benchmark result, and it was tested on a previously viewed test period.

14. **On leakage-screened inputs, causal address taint gives the best model (M11).** HGB on C51 + 5 address flags + 10 taint columns + neighbour aggregates reaches test PR-AUC 0.723, against 0.694 for M10 (+0.029, 10/10 seeds, Holm p = 0.006, CI above 0). The gain disappears when the taint is built from labels shuffled within each timestep, so it comes from links to known-illicit activity, not from label presence. M9–M11 together recover about two thirds of the 0.19 PR-AUC lost when the look-ahead columns are removed. RF-165 on the leaky columns stays 0.07 higher, and the ts 43 collapse remains.

15. **Causal multi-hop transaction patterns add nothing on top of taint (M12).** Forwarding chains and Mode B-style patterns (peel, sweep, fan-out, CoinJoin-like, round trips) do not improve M11 (PR-AUC +0.001, CI [−0.019, +0.020]). Real patterns beat within-timestep shuffled ones (+0.012), but only offset the cost of the extra columns. On Elliptic, peel, sweep and fan-out mark licit services, and multi-hop forwarding chains are rare in the test period (39 of 1,083 illicit transactions).

16. **Under rolling retraining (M13, a second protocol), label freshness matters more than any feature added after M11.** Refitting M11 with a one-timestep label delay improves F1 (+0.056) and the late window (PR-AUC 0.055 → 0.149, F1 0.055 → 0.295; CIs above 0). Fresher taint alone matches its pooled PR-AUC gain (+0.031). Refitting on all labels up to *t* − 1 (variant B, secondary) reaches PR-AUC 0.848 and late-window 0.399. That number assumes a one-timestep label delay and is not a fixed-split result. Variant B passes its own permuted-label gate (M13b), but its gain over the fixed model shrinks to +0.03 or less (CI includes 0) at label delays of 4 or 8 timesteps.

Plausible reasons why the graph adds little, both hypotheses not tested here:

- The 72 aggregated features already summarise each transaction's one-hop neighbourhood, so one or two rounds of message passing repeat information the tabular models already have.
- Tree ensembles handle the heavy-tailed, anonymised features well.

The explainability cases point the same way: the top HybridGCN decisions are driven by local features.

### Answer to the research question

No. Under a leakage-audited, pre-registered, equal-budget protocol on Elliptic, the proposed HybridGCN detects illicit transactions significantly better than a plain GCN, but significantly worse than a random forest and a tuned MLP. It is also the least stable model across seeds. The contribution of the work is therefore:

- the validated, leakage-safe evaluation protocol;
- an honest negative result for graph learning on this benchmark;
- a positive result for the dual-encoder design *within* GNNs.

It is not a new state-of-the-art detector. M5 shows that this conclusion survives a systematic, pre-registered attempt to improve the architecture: five component upgrades, alone or combined, do not close the gap. M6 (better model selection) and M8 (forensic features with re-tuning) do not close it either. M7 finds a stacking model that edges past the random forest on PR-AUC, but its own controls attribute the gain to a gradient-boosted tree score, not to the graph. That supports the same conclusion: on Elliptic, the graph adds no detectable value beyond strong tabular models.

## 11. Limitations

- One dataset and one temporal split (M13 adds a rolling protocol on the same data, which uses test-period labels up to *t* − *d* and assumes a label delay of 1–8 timesteps).
- Validation (ts 31–34) is used for early stopping, tuning and the threshold, so validation scores are optimistic (section 5.2: validation 0.94–0.99 vs test 0.67–0.79).
- Edges are intra-timestep, so the graph allows within-timestep lookahead by construction. This is inherent to Elliptic.
- Capacity is not matched across architectures (RB-23). M2 reports parameter counts but does not equalise them.
- The 100-epoch cap was reached by most MLP, SparseGCN-165 and DirectedHybridGCN final runs. A higher cap might help them; the pre-registration fixed 100.
- Only 10 seeds, so the smallest attainable Holm-adjusted p is 0.0078. The tests show consistent direction, not effect size; effect sizes are the mean differences and bootstrap intervals.
- The bootstrap uses 15 test timesteps, 7 of them almost signal-free, so its intervals are wide and depend on the collapse.
- M4 was conceived after seeing the M2 results (disclosed); its analysis plan was fixed before computing it.
- M3 reuses the M2 hyperparameters instead of re-tuning with the new features. M8 (section 9e) re-tunes with the same budget and finds no benefit either, so this limitation is now addressed.
- M6 is post hoc and screened 144 configurations on rolling-origin CV, so its CV scores carry a winner's-curse bias. Only its test evaluation is confirmatory.
- M7 tests a locked model with fresh seeds, but on a test period already examined in M1–M6, so it is not a fresh holdout. M6 and M7 ran on Kaggle (GPU for the GNNs). Their numbers are compared with laptop runs only descriptively; every M7 comparison is within one environment.
- Deterministic tree references (HGB) have zero seed variance. For comparisons against them, the seed-level Wilcoxon test ignores test-set sampling uncertainty, which is why M7 also requires the bootstrap CI.
- M8's motif features saturate at a peel-run cap of 100, and one of them is largely redundant with an M3 feature (r = 0.92); both were fixed a priori and disclosed.
- M5 is post hoc (disclosed). Its validation-only selection proved unreliable (ρ = −0.40 between validation and test rankings), so the V7 composition, chosen by the pre-registered validation rule, is not the best test configuration. Picking V5 after seeing the test would be test-set selection and is not done.
- M5 ran on a laptop and Kaggle CPU kernels (Python 3.12 vs 3.13, same pinned libraries). Cross-machine agreement is about 1e-4, not bit-identical; same-machine retrains are bit-identical.
- In M5, most V0, V1, V3 and V4 final runs reached the 200-epoch cap.
- The leakage tests are regression tests on a synthetic fixture with cross-timestep edges; they cover all six runners, on probabilities and weights, at short and benchmark settings (RB-25, resolved in M2). They cannot detect leakage that is inside the data itself (RB-26). The ablation script was repaired (RB-16) but is exploratory and untuned; the M1 feature-matched grid is the reference.
- **Reproducibility (RB-22):**
  - All 100 saved checkpoints were reloaded and re-scored. Test and validation probabilities, thresholds and metric thresholds are bit-identical (max abs diff 0.0), and the refitted scaler is identical.
  - From-scratch retrain of seed 42 for all 10 configurations (`outputs/mode_a/runs/m2_repro_retrain_20261116_065325/`): predictions are bit-identical to the final run (max abs diff 0.0 for every configuration). The pipeline is deterministic on this machine and software stack; other hardware or library versions were not tested.

## 12. Claims checklist for the thesis

| Claim | Allowed? |
|---|---|
| The protocol is free of test-label, future-feature and future-edge leakage (as tested) | ✅ |
| The M2 selection was fixed and committed before any test result existed | ✅ |
| RF-165 is the best model, with default and with tuned settings | ✅ |
| HybridGCN is significantly better than a plain GCN (SparseGCN-165) | ✅ (Holm p = 0.008, 10/10 seeds) |
| HybridGCN is significantly worse than RF-165 and MLP-93 | ✅ (Holm p = 0.008, 0/10 seeds) |
| HybridGCN is the best detector | ❌ |
| Graph learning beats traditional ML on Elliptic | ❌ (the opposite was found) |
| Edge direction helps | ❌ (no significant difference) |
| Tuning changes the conclusions | ❌ (ranking unchanged) |
| All models fail after ts 43 | ✅ |
| The ts 43 failure is caused by the dark-market shutdown | ❌ (literature attribution only) |
| Saved results are exactly reproducible from the checkpoints | ✅ |
| Forensic-style structural features (fan-in, chain, split-rejoin) improve detection | ❌ (no significant effect, M3) |
| Chain-like shapes are more common among illicit transactions (training period) | ✅ (descriptive) |
| Mode A detects sweeps, peeling chains or wash trading | ❌ (no addresses or amounts in Elliptic; the M3 and M8 features are proxies) |
| Re-tuning with the M3 structural features improves detection | ❌ (M8: no significant effect for RF or HybridGCN; significantly worse for MLP) |
| Forensic motif features (M8: peel runs, neighbour motifs, reach, hub proximity) improve detection | ❌ (no significant effect for RF or HybridGCN; MLP significantly worse) |
| Illicit transactions start longer peel-like runs (training period) | ✅ (descriptive, M8 exploration) |
| Higher validation PR-AUC after re-tuning predicts a better test result | ❌ (M8: HybridGCN val +0.023, test unchanged; MLP-112 best on val, worst on test) |
| A HybridGCN + RF ensemble beats the random forest | ❌ (M4: PR-AUC slightly lower, F1 gain not significant) |
| The Advanced HybridGCN (M5, V7) beats the random forest | ❌ (significantly worse, Holm p = 0.006, 0/10 seeds) |
| The M5 components improve HybridGCN | ❌ (V7 − V0 not significant on either metric) |
| The graph branch contributes within the M5 architecture | ⚠️ F1 only (V7 − V1 +0.051, Holm p = 0.020; PR-AUC not significant; bootstrap CI includes 0) |
| Multi-scale (V5) is the best M5 variant | ⚠️ exploratory only (unadjusted; identified after seeing the test) |
| Validation ranks architectures reliably on Elliptic | ❌ (M5: ρ = −0.40 between validation and test rankings) |
| Explanations are legal evidence | ❌ |
| Rolling-origin selection (M6) improves HybridGCN | ✅ PR-AUC only (M6_Graph − M6_V0 +0.056, Holm p = 0.006, 10/10; post hoc, 144 configs screened) |
| The M6 HybridGCN beats the random forest | ❌ (significantly worse on both metrics) |
| Graph propagation contributes in M6 | ❌ (M6_Graph − M6_NoGraph not significant) |
| T2G passes the shuffled-label leakage gate | ✅ (M7: PR-AUC 0.073 < 0.115) |
| T2G (label-derived stacking) beats the random forest on PR-AUC | ✅ (M7: +0.014, Holm p = 0.006, CI [+0.004, +0.026], fresh seeds; previously viewed test period; stacking extension, not a 165-feature result) |
| T2G beats the random forest on F1 | ❌ (CI includes 0) |
| T2G beats its own gradient-boosted tree | ❌ (PR-AUC CI includes 0; F1 worse) |
| The graph contributes to T2G | ❌ (T2G − NoGraph not significant; rewired edges equal real ones) |
| "A GNN beats the random forest on Elliptic" | ❌ (the T2G gain is attributable to its tree score) |
| Removing the look-ahead columns (Šafář et al.) costs RF 0.19 test PR-AUC | ✅ (M9: RF-165 0.791 → RF-C51 0.598, Holm p = 0.010) |
| Causal address taint improves the best leakage-screened model (PR-AUC) | ✅ (M11: +0.029, Holm p = 0.006, CI [+0.008, +0.058]; label-derived stacking-type extension, gate passed) |
| Causal address taint improves F1 | ❌ (M11: +0.018, CI includes 0) |
| The taint gain comes from label identity, not label presence | ✅ (M11 Q2: vs shuffled-taint control +0.029 PR-AUC, +0.056 F1, both CIs above 0) |
| Leakage-screened models match the published-feature benchmark | ❌ (best screened 0.723 vs RF-165 0.791) |
| Address taint fixes the ts 43 collapse | ❌ (M11 late-window PR-AUC 0.055 vs control 0.065) |
| Causal multi-hop patterns (forwarding chains, peel/sweep/fan-out) improve the best leakage-screened model | ❌ (M12: +0.001 PR-AUC, CI [−0.019, +0.020]) |
| The M12 pattern columns carry transaction-level information | ✅ PR-AUC only (vs shuffled patterns +0.012, Holm p = 0.006, CI above 0; no net gain over no patterns) |
| Mode B "suspicious" patterns (peel, sweep, fan-out) indicate illicit activity in Elliptic | ❌ (ts 1–22: peel-like 11 illicit vs 5,138 licit; sweep 12 vs 1,157; fan-out 0 vs 892; descriptive) |
| 1→1 forwarding is more common among illicit transactions (training period) | ✅ (descriptive: 1,512 illicit vs 506 licit, ts 1–22) |
| Rolling retraining (label delay 1) improves the fixed M11 model | ⚠️ F1 only overall (M13: +0.056, CI above 0; PR-AUC +0.033, CI includes 0); second protocol |
| Rolling retraining partly recovers the post-ts-43 window | ✅ (M13 Q2: late PR-AUC 0.055 → 0.149, F1 0.055 → 0.295, CIs above 0; second protocol) |
| Fresher taint alone (no refit) improves the fixed M11 model | ✅ (M13 Q3: +0.031 PR-AUC, +0.029 F1, CIs above 0; uses test-period labels up to t − 1) |
| A leakage-screened model beats RF-165 on Elliptic | ❌ (M13 variant B 0.848 vs 0.791 compares different protocols: labels up to t − 1 vs one fixed fit; above RF-165 only at label delay ≤ 2) |
| Variant B (refit on all labels ≤ t − d) passes a permuted-label leakage gate | ✅ (M13b: mean 0.076 vs limit 0.115; 1/10 seeds at 0.120, disclosed) |
| Variant B's gain survives realistic label delays | ❌ (M13b: +0.125 at d = 1, +0.099 at d = 2, +0.026 at d = 4 and +0.017 at d = 8, CIs include 0 from d = 4; exploratory) |
| Detection degrades as labels get staler | ✅ (descriptive: mean per-timestep PR-AUC 0.58 at d = 1 → 0.48 at d = 8) |
