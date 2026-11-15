# M1 Independent Verification Report: Valid Mode A Baseline

**Audited:** commit `bb788e55bc36e8960eab9f46d1abc31259702355` on `milestone/m1-valid-mode-a-baseline`; run `outputs/mode_a/runs/m1_baseline_20261115/`.
**Audit date:** 2026-11-15, after the run completed (15:50:25).
**Mode:** read-only. No source, data, weights, results, thresholds or splits were modified, and no model was retrained. This report is the only file the audit created.
**Record status:** committed on approval (2026-11-15) together with bug-log entries RB-19 to RB-24 (`docs/RESEARCH_BUG_LOG.md`). The M1 run `outputs/mode_a/runs/m1_baseline_20261115/` is **frozen**: later milestones write elsewhere and never overwrite it.

**Labels used in this report**

- **VERIFIED:** independently recomputed or inspected in this audit.
- **CLAIM:** a previous implementation statement, shown with its audit outcome.
- **OBSERVATION:** an auditor finding.
- **RECOMMENDATION:** a proposed corrective task. Each one needs your approval.
- **ASSUMPTION:** not verifiable from the artifacts.

---

## 1. Executive summary

- **Methodology and provenance: they hold up.** Every critical check passed: no test information reaches training, model selection or threshold selection; the RB-18 fix is present and effective; inputs are feature-matched; the real dataset was used; all 40 runs are complete and unique; every metric recomputes from the saved predictions; summary statistics and bootstrap intervals reproduce exactly.
- **Research result: it does not support the proposed model.** Under one fair protocol, **Random Forest on the 165 features is the best model** (F1 0.779 ± 0.011, PR-AUC 0.789 ± 0.003). It beats HybridGCN-165 (F1 0.650 ± 0.064, PR-AUC 0.671 ± 0.062) on 5/5 seeds, and every per-seed bootstrap interval excludes zero. **MLP on the 93 local features also beats HybridGCN** (PR-AUC 0.733 vs 0.671, 5/5 seeds).
- **Where HybridGCN does win:** it clearly beats LR, MLP-165 and both SparseGCN variants. DirectedHybridGCN and HybridGCN are indistinguishable.
- **Every model collapses from timestep 43 onward** (F1 ≈ 0).
- **Limitations that remain:**
  - no model checkpoints are saved (RB-11 stays open; RB-22);
  - the epoch actually selected by early stopping, and the number of epochs trained, are not recorded (RB-19);
  - hyperparameters are shared and untuned, and parameter counts differ between models (RB-23);
  - the bootstrap ignores temporal and transaction (graph) dependence, so its intervals may be too narrow (RB-20);
  - the automated leakage tests are partial for LR, RF, MLP and SparseGCN: they check only the threshold, not weights or probabilities (L-1);
  - HybridGCN has **not** shown overall superiority over Random Forest or MLP-93;
  - only one temporal split.

**Verdict: PASS WITH LIMITATIONS** (section 15). The benchmark is a valid, reproducible-from-artifacts *negative-leaning* result for the proposed architecture. It is **not** evidence that the hybrid approach is superior.

---

## 2. Git and dataset provenance

| Item | Finding | Status |
|---|---|---|
| Branch / HEAD | `milestone/m1-valid-mode-a-baseline` @ `bb788e5`; 0 commits after it | VERIFIED |
| Code used by the run | Commit time 14:39:16; run started 14:39:39 (`provenance.json`). `git diff bb788e5 -- mode_a_elliptic shared app tests` is empty. `provenance.git_commit` = `bb788e5…` | VERIFIED |
| Dirty files recorded in provenance | `archive/project_structure.txt`, `archive/scratch/extract_pdf.py`, `docs/mode_a/MODEL_ARCHITECTURE.md`, `mode_b_bitcoin/feature_extractor.py` (the excluded edits), plus 4 untracked files. **None is imported by the Mode A path** (the architecture test forbids Mode A → Mode B imports) | VERIFIED |
| Configuration | `run/config.yaml` is byte-identical to `mode_a_elliptic/configs/default.yaml` @ `bb788e5`; `provenance.config` was recorded (seeds, epochs 100, lr 0.005, focal α 0.75 / γ 2) | VERIFIED |
| Dataset | `provenance.dataset_paths` = `data/elliptic_bitcoin_dataset/…` (real data, **not** the fixture). Recorded SHA-256 (features `fd7f8357…`, classes `93e2e7b2…`, edgelist `a35053ba…`) equals the hashes recomputed in this audit and `data/MANIFEST.sha256`. MD5 of the three files equals the `91a50dc8…` stored in the historical checkpoints | VERIFIED |
| Package versions | Python 3.12.10, numpy 2.5.2, pandas 3.0.5, scipy 1.18.0, scikit-learn 1.9.0, torch 2.13.0+cpu, Windows 11 | VERIFIED (recorded) |
| Seeds | Each of the 40 `runs.json` records has `seed` and `metrics.seed`, consistent | VERIFIED |
| Overwriting | One run directory exists (`m1_baseline_20261115`). The runner refuses an existing directory (tested). No earlier M1 run existed | VERIFIED |
| Output location | Gitignored `outputs/mode_a/runs/`; the frozen legacy `output/` is unchanged (manifest test passes) | VERIFIED |

**OBSERVATION P-1:** `provenance.json` is written only when the run finishes, and `runs.json` is rewritten after every model. A crash mid-run would leave per-run metrics without provenance. This did not happen here.

---

## 3. RB-18 leakage verification

### 3.1 Code inspection (VERIFIED)

`mode_a_elliptic/baselines.py` @ `bb788e5`:

- **`train_eval_hybrid_gcn` and `train_eval_directed_hybrid_gcn`, final block:**
  - the threshold is selected from `val_probs_all[val_idx]`, computed with `val_adj` / `(val_in, val_out)`;
  - test metrics use `test_adj`;
  - exported probabilities are assembled per period with `np.where(train_node_mask, train_adj-probs, np.where(val_node_mask, val_adj-probs, test_adj-probs))`.
- **`train_eval_sparse_gcn`** already used `val_adj` for its threshold.
- **Graph construction** (`mode_a_elliptic/graph_builder.py::filter_temporal_edges`) keeps an edge only if **both** endpoints have timestep ≤ k (k = 30 / 34 / 49).
- **Graph cache:** none. The adjacencies are rebuilt inside each runner call. **No neighbour sampling**: everything is full-batch.

### 3.2 Runtime trace of the production runners (VERIFIED)

The real `baselines.py` functions were instrumented with `unittest.mock` (no source change) and run on the fixture. Adjacency sizes: `train_adj` nnz 3,577 (directed 2,597), `val_adj` 3,817 (2,718), `test_adj` 4,785 (3,203).

| Runner | Training forward passes | Per-epoch model selection | Final threshold | Test scoring | Loss targets | Threshold labels | Metric labels |
|---|---|---|---|---|---|---|---|
| TabularMLP (93 / 165) | no graph | no graph | no graph | no graph | 696 labeled train, 0 unknowns | 88 = validation | 346 = test |
| SparseGCN (93 / 165) | `train_adj` only | `val_adj` | `val_adj` | `test_adj` (×1) | same | same | same |
| HybridGCN | `train_adj` only | `val_adj` | `val_adj` | `test_adj` (×1); `train_adj` (×1, export of train nodes) | same | same | same |
| DirectedHybridGCN | `(A_in, A_out)` of train | val | val | test (×1) | same | same | same |
| LR / RF | `fit` on (696 × 166) labeled train rows, 0 unknowns | — | validation | test | — | same | same |

(The fixture has 166 features; on the real data the inputs are 165, see section 5.)

**Each kind of test-period information against what it could influence:**

| Test-period information | Threshold | Model selection / early stopping | Scaler | Training loss | Graph used for the threshold |
|---|---|---|---|---|---|
| Labels | ✗ | ✗ | ✗ | ✗ | ✗ |
| Features | ✗ (T2) | ✗ (validation forward uses `val_adj`) | ✗ (fitted on ts ≤ 30) | ✗ | ✗ |
| Edges | ✗ (T3) | ✗ | n/a | ✗ (`train_adj`) | ✗ (`val_adj` excludes them) |

(✗ = cannot influence; VERIFIED.)

- **Hyperparameter and feature selection:** the hyperparameters are hard-coded constants and the 93/72 split is fixed by the dataset, so no selection happens inside M1. **ASSUMPTION:** how these constants were originally chosen, before the audit trail, is unknown. They may have been informed by earlier, leaky experiments.

### 3.3 Production leakage tests (VERIFIED by re-running, plus code review)

`python -m pytest mode_a_elliptic/tests/test_production_leakage.py` passes 4/4 at `bb788e5`:

- **T1:** flipping every labeled test label leaves the threshold of all 6 runners unchanged, and leaves every probability of both hybrid models unchanged.
- **T2:** N(0, 5²) noise on test-period features leaves the thresholds and the hybrid models' train/val probabilities unchanged.
- **T3:** 400 added future edges (test→past and test→test) leave the same quantities unchanged.
- **T4:** the real-data graph property holds.

The tests call `mode_a_elliptic.baselines.train_eval_*` directly, so they do **not** bypass production code.

**OBSERVATION L-1 (test-coverage loopholes; no leak found):**

- For LR, RF, MLP and SparseGCN the tests compare **only the threshold**, not the weights or the probabilities. A leak that changed weights without moving the threshold would go undetected. The runtime trace in 3.2 covers this gap for the current code.
- The tests use 12 epochs and RF with 25 trees, not 100 epochs and 150 trees. They exercise the same code with different arguments.
- There is no test of `experiment_grid.py`'s probability-capture wrapper beyond its smoke test (which asserts that the captured labels equal the test labels).
- Validation labels may legitimately influence the model; no test bounds how much.

### 3.4 RB-18 impact on Elliptic (VERIFIED)

- For ts ≤ 30 and ts ≤ 34, the adjacency rows of every past node are identical under the period-restricted and full graphs (symmetric, `A_in`, `A_out`).
- Because all edges are intra-timestep, the 2-hop neighbourhoods are also unchanged.
- RB-18 therefore had **zero numerical effect** on Elliptic. It was a latent protocol defect.

---

## 4. Temporal graph audit (recomputed independently from the raw CSVs)

| Quantity | Value |
|---|---|
| Nodes (unique txIds) | 203,769 (203,769) |
| Edges | 234,355 |
| Edges with source ts = destination ts | **234,355** |
| Cross-timestep edges | **0** |
| Missing timestep references (src / dst) | 0 / 0 |
| Self-loops / duplicate edges | 0 / 0 |
| Reciprocal directed pairs | 0 |

**Labeled nodes by split (raw `class` values):**

| Split | Timesteps | Illicit ("1") | Licit ("2") | Unknown |
|---|---|---|---|---|
| Train | 1–30 | 2,954 | 23,951 | 96,382 |
| Val | 31–34 | 508 | 2,481 | 9,989 |
| Test | 35–49 | 1,083 | 15,587 | 50,834 |

- **Fixture:** 1,605 nodes, 1,598 edges, **647 cross-timestep edges** (all Δt = +1), 166 feature columns, 346 labeled test nodes. **CLAIM** "647 cross-timestep edges": VERIFIED.
- **Inherent limitation (not a bug):** neighbours within one ~2-week timestep may postdate the node. Edges carry no timestamps, so this cannot be resolved.

---

## 5. Eight-model configuration audit

| Config | Actual input (real data) | Implementation | Parameters |
|---|---|---|---|
| LR-165 | `x_scaled` (203,769 × 165), fit on 26,905 labeled train rows | `LogisticRegression(class_weight="balanced", max_iter=1000)` | — |
| RF-165 | same | `RandomForestClassifier(150, max_depth=15, class_weight="balanced")` | — |
| MLP-93 | `x_scaled[:, :93]` (exactly equal to a scaler refit on the 93 local features) | TabularMLP 93→64→32→2, LayerNorm | 8,354 |
| MLP-165 | 165 | TabularMLP | 12,962 |
| SparseGCN-93 | `features_to_use = x_scaled[:, :93]` | GCN(93→64) + GCN(64→2), LayerNorm; 2 propagations | 6,274 |
| SparseGCN-165 | 165 | same | 10,882 |
| HybridGCN-165 | 165, split as local `[:, :93]` / aggregated `[:, 93:]` | local and aggregated encoders → fusion (+ residual) → 2 GCN layers (+ residual) → linear head | 28,034 |
| DirectedHybridGCN-165 | 165 | same encoders/fusion; layers `Â_in H W_in + Â_out H W_out + H W_self` | 44,418 |

**VERIFIED:**

- **Scaler:** identical to a `StandardScaler` fitted on the 123,287 training-period rows (`n_samples_seen_` = 123,287; it differs from a fit on all rows).
- **Same split and masks for every model:** labeled 26,905 / 2,989 / 16,670, pairwise disjoint.
- **Same test set for every model:** all 40 prediction sets cover exactly the 16,670 labeled test txIds.
- **Validation-only model selection and threshold** (section 3.2).
- **SparseGCN and HybridGCN are genuinely different:** HybridGCN has separate encoders, a fusion layer, residuals and a linear head.
- **DirectedHybridGCN genuinely uses direction:** `A_in` is exactly the transpose of `A_out`, there are no reciprocal edges, and the layer has separate weights for each direction.

**OBSERVATIONS (fairness):**

- **F-1 Capacity is not matched.** HybridGCN has 2.6× and DirectedHybridGCN 4.1× the parameters of SparseGCN-165. Directed vs Hybrid confounds direction with capacity and with the extra `W_self` term.
- **F-2 No per-model tuning.** Every neural model shares hidden size 64, dropout 0.2, lr 0.005, weight decay 1e-4, focal(0.75, 2), patience 15 and at most 100 epochs. LR and RF use fixed settings. The comparison is "equal default settings", not "each model at its best". Weak results (e.g. MLP-165, SparseGCN) may partly reflect untuned settings.
- **F-3 Unlabeled training-period nodes help only the graph models.** The GNNs receive the features of unlabeled training-period neighbours through message passing. This is legitimate semi-supervised use, not leakage.
- **F-4 The 72 aggregated features already encode one-hop neighbourhood statistics** (REPORTED, Elliptic dataset description). So "MLP-165 vs GCN" is not a clean "graph vs no-graph" contrast.
- **F-5 Epochs.** "100 epochs" is the **maximum**. Early stopping (patience 15 on validation F1) can stop earlier, and the epoch actually used is **not recorded** anywhere. **CLAIM** "100 epochs per training run": **not verifiable / inaccurate as stated.**

---

## 6. Forty-run completion table

Every metric below was recomputed by the auditor from `predictions_seed<S>.npz`. Ground truth was rebuilt by `txId` from the raw `elliptic_txs_classes.csv`.

| # | Model | Seed | Status | Max epochs (actual not recorded) | Test F1 | PR-AUC | ROC-AUC | Threshold | TP/FP/FN/TN | Recomputed = reported | Wall s | Predictions file |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | LR-165 | 42 | completed | n/a (sklearn) | 0.3127 | 0.2156 | 0.8592 | 0.926 | 893/3735/190/11852 | yes (Δ≤0e+00) | 1 | `predictions_seed42.npz` |
| 2 | LR-165 | 123 | completed | n/a (sklearn) | 0.3127 | 0.2156 | 0.8592 | 0.926 | 893/3735/190/11852 | yes (Δ≤0e+00) | 2 | `predictions_seed123.npz` |
| 3 | LR-165 | 456 | completed | n/a (sklearn) | 0.3127 | 0.2156 | 0.8592 | 0.926 | 893/3735/190/11852 | yes (Δ≤0e+00) | 1 | `predictions_seed456.npz` |
| 4 | LR-165 | 789 | completed | n/a (sklearn) | 0.3127 | 0.2156 | 0.8592 | 0.926 | 893/3735/190/11852 | yes (Δ≤0e+00) | 1 | `predictions_seed789.npz` |
| 5 | LR-165 | 2026 | completed | n/a (sklearn) | 0.3127 | 0.2156 | 0.8592 | 0.926 | 893/3735/190/11852 | yes (Δ≤0e+00) | 1 | `predictions_seed2026.npz` |
| 6 | RF-165 | 42 | completed | n/a (sklearn) | 0.7740 | 0.7921 | 0.9353 | 0.547 | 786/162/297/15425 | yes (Δ≤1e-16) | 2 | `predictions_seed42.npz` |
| 7 | RF-165 | 123 | completed | n/a (sklearn) | 0.7674 | 0.7868 | 0.9288 | 0.540 | 787/181/296/15406 | yes (Δ≤2e-07) | 3 | `predictions_seed123.npz` |
| 8 | RF-165 | 456 | completed | n/a (sklearn) | 0.7809 | 0.7915 | 0.9354 | 0.574 | 784/141/299/15446 | yes (Δ≤1e-06) | 3 | `predictions_seed456.npz` |
| 9 | RF-165 | 789 | completed | n/a (sklearn) | 0.7758 | 0.7869 | 0.9313 | 0.559 | 787/159/296/15428 | yes (Δ≤3e-08) | 3 | `predictions_seed789.npz` |
| 10 | RF-165 | 2026 | completed | n/a (sklearn) | 0.7953 | 0.7887 | 0.9340 | 0.612 | 773/88/310/15499 | yes (Δ≤1e-16) | 3 | `predictions_seed2026.npz` |
| 11 | MLP-93 | 42 | completed | 100 | 0.7168 | 0.7012 | 0.8899 | 0.590 | 734/231/349/15356 | yes (Δ≤0e+00) | 111 | `predictions_seed42.npz` |
| 12 | MLP-93 | 123 | completed | 100 | 0.7386 | 0.7436 | 0.8939 | 0.698 | 654/34/429/15553 | yes (Δ≤0e+00) | 76 | `predictions_seed123.npz` |
| 13 | MLP-93 | 456 | completed | 100 | 0.7167 | 0.7426 | 0.8938 | 0.581 | 754/267/329/15320 | yes (Δ≤0e+00) | 64 | `predictions_seed456.npz` |
| 14 | MLP-93 | 789 | completed | 100 | 0.7562 | 0.7351 | 0.8914 | 0.649 | 698/65/385/15522 | yes (Δ≤0e+00) | 66 | `predictions_seed789.npz` |
| 15 | MLP-93 | 2026 | completed | 100 | 0.7018 | 0.7441 | 0.8920 | 0.552 | 766/334/317/15253 | yes (Δ≤0e+00) | 78 | `predictions_seed2026.npz` |
| 16 | MLP-165 | 42 | completed | 100 | 0.4690 | 0.2927 | 0.8541 | 0.551 | 511/585/572/15002 | yes (Δ≤0e+00) | 80 | `predictions_seed42.npz` |
| 17 | MLP-165 | 123 | completed | 100 | 0.5157 | 0.4300 | 0.8681 | 0.655 | 560/529/523/15058 | yes (Δ≤0e+00) | 78 | `predictions_seed123.npz` |
| 18 | MLP-165 | 456 | completed | 100 | 0.4576 | 0.2867 | 0.8198 | 0.592 | 567/828/516/14759 | yes (Δ≤0e+00) | 46 | `predictions_seed456.npz` |
| 19 | MLP-165 | 789 | completed | 100 | 0.5292 | 0.5798 | 0.8513 | 0.619 | 571/504/512/15083 | yes (Δ≤0e+00) | 23 | `predictions_seed789.npz` |
| 20 | MLP-165 | 2026 | completed | 100 | 0.5007 | 0.3446 | 0.8381 | 0.618 | 572/630/511/14957 | yes (Δ≤0e+00) | 34 | `predictions_seed2026.npz` |
| 21 | SparseGCN-93 | 42 | completed | 100 | 0.4535 | 0.4258 | 0.8551 | 0.580 | 537/748/546/14839 | yes (Δ≤0e+00) | 60 | `predictions_seed42.npz` |
| 22 | SparseGCN-93 | 123 | completed | 100 | 0.4971 | 0.4301 | 0.8602 | 0.633 | 596/719/487/14868 | yes (Δ≤0e+00) | 83 | `predictions_seed123.npz` |
| 23 | SparseGCN-93 | 456 | completed | 100 | 0.4887 | 0.4548 | 0.8742 | 0.618 | 563/658/520/14929 | yes (Δ≤0e+00) | 92 | `predictions_seed456.npz` |
| 24 | SparseGCN-93 | 789 | completed | 100 | 0.4851 | 0.4317 | 0.8625 | 0.619 | 627/875/456/14712 | yes (Δ≤0e+00) | 48 | `predictions_seed789.npz` |
| 25 | SparseGCN-93 | 2026 | completed | 100 | 0.3966 | 0.3003 | 0.8118 | 0.686 | 535/1080/548/14507 | yes (Δ≤0e+00) | 36 | `predictions_seed2026.npz` |
| 26 | SparseGCN-165 | 42 | completed | 100 | 0.4659 | 0.3655 | 0.8731 | 0.582 | 506/583/577/15004 | yes (Δ≤0e+00) | 78 | `predictions_seed42.npz` |
| 27 | SparseGCN-165 | 123 | completed | 100 | 0.5876 | 0.6228 | 0.8864 | 0.555 | 505/131/578/15456 | yes (Δ≤0e+00) | 101 | `predictions_seed123.npz` |
| 28 | SparseGCN-165 | 456 | completed | 100 | 0.4006 | 0.3547 | 0.8547 | 0.582 | 379/430/704/15157 | yes (Δ≤0e+00) | 46 | `predictions_seed456.npz` |
| 29 | SparseGCN-165 | 789 | completed | 100 | 0.4926 | 0.4480 | 0.8805 | 0.568 | 483/395/600/15192 | yes (Δ≤0e+00) | 65 | `predictions_seed789.npz` |
| 30 | SparseGCN-165 | 2026 | completed | 100 | 0.3263 | 0.3370 | 0.8566 | 0.545 | 269/297/814/15290 | yes (Δ≤0e+00) | 48 | `predictions_seed2026.npz` |
| 31 | HybridGCN-165 | 42 | completed | 100 | 0.6607 | 0.6878 | 0.9053 | 0.685 | 624/182/459/15405 | yes (Δ≤0e+00) | 245 | `predictions_seed42.npz` |
| 32 | HybridGCN-165 | 123 | completed | 100 | 0.5376 | 0.5610 | 0.8724 | 0.345 | 461/171/622/15416 | yes (Δ≤0e+00) | 61 | `predictions_seed123.npz` |
| 33 | HybridGCN-165 | 456 | completed | 100 | 0.6832 | 0.7046 | 0.8992 | 0.690 | 619/110/464/15477 | yes (Δ≤0e+00) | 186 | `predictions_seed456.npz` |
| 34 | HybridGCN-165 | 789 | completed | 100 | 0.6947 | 0.7083 | 0.9053 | 0.665 | 645/129/438/15458 | yes (Δ≤0e+00) | 205 | `predictions_seed789.npz` |
| 35 | HybridGCN-165 | 2026 | completed | 100 | 0.6718 | 0.6940 | 0.9159 | 0.676 | 614/131/469/15456 | yes (Δ≤0e+00) | 374 | `predictions_seed2026.npz` |
| 36 | DirectedHybridGCN-165 | 42 | completed | 100 | 0.6761 | 0.7047 | 0.9129 | 0.650 | 643/176/440/15411 | yes (Δ≤0e+00) | 273 | `predictions_seed42.npz` |
| 37 | DirectedHybridGCN-165 | 123 | completed | 100 | 0.6050 | 0.6747 | 0.9042 | 0.598 | 641/395/442/15192 | yes (Δ≤0e+00) | 337 | `predictions_seed123.npz` |
| 38 | DirectedHybridGCN-165 | 456 | completed | 100 | 0.6522 | 0.6636 | 0.8923 | 0.548 | 542/37/541/15550 | yes (Δ≤0e+00) | 418 | `predictions_seed456.npz` |
| 39 | DirectedHybridGCN-165 | 789 | completed | 100 | 0.6238 | 0.6165 | 0.9066 | 0.644 | 602/245/481/15342 | yes (Δ≤0e+00) | 231 | `predictions_seed789.npz` |
| 40 | DirectedHybridGCN-165 | 2026 | completed | 100 | 0.6893 | 0.7194 | 0.9085 | 0.658 | 651/155/432/15432 | yes (Δ≤0e+00) | 316 | `predictions_seed2026.npz` |

**Totals:**

- **Completed:** 40 of 40 (8 configurations × 5 seeds).
- **Failed / missing / duplicate / unexpected:** 0 / 0 / 0 / 0.
- **Artifacts:** all present (`runs.json`, `summary.json`/`.md`, `per_timestep.json`, `provenance.json`, `config.yaml`, 5 prediction files).

All 40 runs share one unique run directory; there is no per-run sub-directory. Wall time (`seconds`) was inflated for some runs by the concurrent audit scripts. This does not affect the deterministic results.

---

## 7. Independently recomputed metrics (VERIFIED)

| Aspect | Finding |
|---|---|
| Label mapping | Raw `"1"` = illicit → 1 (positive class); `"2"` = licit → 0; `"unknown"` → −1, excluded. Verified against the raw CSV for all 5 prediction files (`y_true` and `timestep` arrays equal the raw values by `txId`) |
| Test nodes | Exactly the 16,670 labeled nodes with ts 35–49: no duplicates, none missing, no training/validation/unknown nodes, no fixture data |
| Agreement with reported values | Precision, recall, F1, PR-AUC (average precision), ROC-AUC: max \|recomputed − reported\| = **1.2e-6** over 40 runs. Confusion matrices identical for **40/40**. (The residual comes from predictions stored as float32.) |
| Threshold-based vs threshold-free | F1 / precision / recall / confusion matrix use the validation-chosen threshold; PR-AUC and ROC-AUC are threshold-free over all test probabilities. They are correctly distinguished |
| Imbalance | Test prevalence 1,083 / 16,670 = **0.065**, which is the PR-AUC of a random ranker. ROC-AUC (0.85–0.93 for every model) hides large differences that PR-AUC reveals (0.22–0.79) |
| Threshold window | `find_optimal_threshold` restricts candidates to [0.05, 0.95] |

---

## 8. Five-seed statistics (recomputed; sample SD with ddof = 1)

| Model | n | F1 mean | F1 sample SD | F1 range | PR-AUC mean | PR-AUC sample SD | PR-AUC range | Precision mean | Recall mean | ROC-AUC mean |
|---|---|---|---|---|---|---|---|---|---|---|
| LR-165 | 5 | 0.3127 | 0.0000 | 0.313–0.313 | 0.2156 | 0.0000 | 0.216–0.216 | 0.1930 | 0.8246 | 0.8592 |
| RF-165 | 5 | 0.7787 | 0.0105 | 0.767–0.795 | 0.7892 | 0.0025 | 0.787–0.792 | 0.8439 | 0.7234 | 0.9329 |
| MLP-93 | 5 | 0.7260 | 0.0214 | 0.702–0.756 | 0.7333 | 0.0183 | 0.701–0.744 | 0.8122 | 0.6659 | 0.8922 |
| MLP-165 | 5 | 0.4944 | 0.0304 | 0.458–0.529 | 0.3868 | 0.1223 | 0.287–0.580 | 0.4788 | 0.5136 | 0.8463 |
| SparseGCN-93 | 5 | 0.4642 | 0.0412 | 0.397–0.497 | 0.4086 | 0.0616 | 0.300–0.455 | 0.4162 | 0.5278 | 0.8527 |
| SparseGCN-165 | 5 | 0.4546 | 0.0983 | 0.326–0.588 | 0.4256 | 0.1182 | 0.337–0.623 | 0.5505 | 0.3956 | 0.8703 |
| HybridGCN-165 | 5 | 0.6496 | 0.0639 | 0.538–0.695 | 0.6711 | 0.0621 | 0.561–0.708 | 0.8020 | 0.5472 | 0.8996 |
| DirectedHybridGCN-165 | 5 | 0.6493 | 0.0351 | 0.605–0.689 | 0.6758 | 0.0400 | 0.616–0.719 | 0.7717 | 0.5686 | 0.9049 |

- **Agreement:** `summary.json` means and sample SDs equal the auditor's values exactly. The population SD (ddof = 0) is ~10% smaller and is **not** what is reported (correct).
- **LR-165 has SD = 0:** lbfgs is deterministic and the seed has no effect, so LR contributes **one** effective observation, not five.
- **Variation across seeds:**
  - RF: very stable (PR-AUC SD 0.0025).
  - HybridGCN: unstable (F1 range 0.538–0.695; threshold SD 0.150).
  - SparseGCN-165: very unstable (PR-AUC 0.337–0.623).

**Distinguishing four different statements:**

- **Performance difference (mean):** RF > MLP-93 > DirectedHybridGCN ≈ HybridGCN ≫ SparseGCN-165 ≈ SparseGCN-93 ≈ MLP-165 ≫ LR.
- **Stability across seeds:** see the sample SDs above.
- **Statistical significance:** five seeds per model are too few for a seed-level test with meaningful power; see section 9.
- **Practical significance:** RF exceeds HybridGCN by about 0.12 PR-AUC and 0.13 F1, a large practical gap in the direction **against** the proposed model.

---

## 9. Paired bootstrap analysis

**Implementation (VERIFIED)** (`experiment_grid._paired_bootstrap`):

- Pairing: the same resampled transaction indices are used for both models.
- 1,000 resamples with replacement of the 16,670 test transactions; resamples with a single class are skipped (none occurred).
- 95% percentile interval of ΔPR-AUC = PR-AUC(HybridGCN-165) − PR-AUC(other).
- The bootstrap RNG seed equals the training seed. This is implicit in the code, not stored explicitly; the per-seed key identifies it.
- No missing predictions: identical test sets were asserted.
- **Independent re-implementation** for seed 42 vs RF, MLP-165, SparseGCN-165 and DirectedHybridGCN reproduces every reported interval to 6 decimals.

| Comparison (HybridGCN-165 − other) | Seed-level ΔPR-AUC mean ± SD | Seeds Hybrid better | Seed-level ΔF1 mean ± SD | Per-seed bootstrap ΔPR-AUC [95% CI]: 42 · 123 · 456 · 789 · 2026 |
|---|---|---|---|---|
| vs LR-165 | +0.4555 ± 0.0621 | 5/5 | +0.3369 ± 0.0639 | +0.472 [+0.449, +0.494] · +0.345 [+0.319, +0.370] · +0.489 [+0.466, +0.511] · +0.493 [+0.471, +0.515] · +0.478 [+0.457, +0.499] |
| vs RF-165 | -0.1181 ± 0.0610 | 0/5 | -0.1291 ± 0.0586 | -0.104 [-0.121, -0.087] · -0.226 [-0.249, -0.204] · -0.087 [-0.102, -0.073] · -0.079 [-0.096, -0.065] · -0.095 [-0.112, -0.078] |
| vs MLP-93 | -0.0622 ± 0.0687 | 0/5 | -0.0764 ± 0.0710 | -0.013 [-0.034, +0.008] · -0.183 [-0.207, -0.159] · -0.038 [-0.056, -0.021] · -0.027 [-0.046, -0.011] · -0.050 [-0.068, -0.031] |
| vs MLP-165 | +0.2844 ± 0.1433 | 5/5 | +0.1552 ± 0.0781 | +0.395 [+0.373, +0.415] · +0.131 [+0.098, +0.160] · +0.418 [+0.394, +0.442] · +0.129 [+0.105, +0.152] · +0.349 [+0.325, +0.370] |
| vs SparseGCN-93 | +0.2626 ± 0.0934 | 5/5 | +0.1854 ± 0.0869 | +0.262 [+0.236, +0.287] · +0.131 [+0.099, +0.161] · +0.250 [+0.226, +0.277] · +0.277 [+0.248, +0.303] · +0.394 [+0.370, +0.417] |
| vs SparseGCN-165 | +0.2455 ± 0.1760 | 4/5 | +0.1950 ± 0.1503 | +0.322 [+0.295, +0.345] · -0.062 [-0.090, -0.036] · +0.350 [+0.323, +0.373] · +0.260 [+0.235, +0.284] · +0.357 [+0.333, +0.381] |
| vs DirectedHybridGCN-165 | -0.0046 ± 0.0772 | 2/5 | +0.0003 ± 0.0526 | -0.017 [-0.029, -0.005] · -0.114 [-0.137, -0.092] · +0.041 [+0.024, +0.059] · +0.092 [+0.067, +0.114] · -0.025 [-0.038, -0.013] |

**What the intervals support:**

| Comparison | Conclusion |
|---|---|
| HybridGCN vs **RF-165** | **Worse**: 5/5 seeds, every CI excludes 0 |
| HybridGCN vs **MLP-93** | **Worse**: 5/5 seeds; 4 CIs exclude 0, 1 includes 0 |
| HybridGCN vs **LR-165**, **MLP-165**, **SparseGCN-93** | **Better**: 5/5 seeds, every CI excludes 0 |
| HybridGCN vs **SparseGCN-165** | **Better on 4/5 seeds**; seed 123 is significantly *worse* |
| HybridGCN vs **DirectedHybridGCN** | **No consistent difference**: CIs exclude 0 in *both* directions (2 better, 3 worse); mean Δ −0.005 |

**OBSERVATION B-1 (limitations of this bootstrap):**

- (a) It measures only *test-sample* uncertainty for one trained model. It does **not** include seed (training) variance. The Hybrid-vs-Directed and Hybrid-vs-SparseGCN-165 results flip sign across seeds although each per-seed CI excludes 0, which shows that seed variance dominates and that per-seed CIs overstate certainty.
- (b) Transactions are resampled as if independent. Test transactions are clustered by timestep and connected in the graph, so the intervals are likely **too narrow**. A timestep-block bootstrap would be more defensible.
- (c) Seven comparisons are made without a multiple-comparison correction.
- (d) Only PR-AUC is bootstrapped, not F1.

---

## 10. Per-timestep analysis

**Implementation (VERIFIED):** `shared.evaluate.evaluate_temporal_breakdown` evaluates each test timestep separately at the run's fixed threshold.

- 600 cells (8 models × 5 seeds × 15 timesteps) were recomputed. 599 match exactly. One cell (seed 123, RF-165, ts 39) differs in PR-AUC by 9e-6 because float32 storage changes ties in RF's discrete probabilities; its F1 is identical.
- The illicit and labeled counts per timestep are correct.

**Mean F1 over 5 seeds, per test timestep:**

| Model | 35 | 36 | 37 | 38 | 39 | 40 | 41 | 42 | 43 | 44 | 45 | 46 | 47 | 48 | 49 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LR-165 | 0.66 | 0.13 | 0.44 | 0.49 | 0.39 | 0.39 | 0.35 | 0.50 | 0.03 | 0.03 | 0.03 | 0.03 | 0.10 | 0.50 | 0.33 |
| RF-165 | 0.95 | 0.83 | 0.78 | 0.93 | 0.90 | 0.76 | 0.93 | 0.85 | 0.00 | 0.03 | 0.00 | 0.18 | 0.00 | 0.00 | 0.02 |
| MLP-93 | 0.93 | 0.80 | 0.70 | 0.89 | 0.83 | 0.64 | 0.82 | 0.80 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.01 |
| MLP-165 | 0.77 | 0.36 | 0.43 | 0.50 | 0.45 | 0.51 | 0.37 | 0.70 | 0.00 | 0.03 | 0.00 | 0.00 | 0.01 | 0.01 | 0.03 |
| SparseGCN-93 | 0.71 | 0.20 | 0.58 | 0.63 | 0.46 | 0.49 | 0.58 | 0.70 | 0.00 | 0.02 | 0.00 | 0.02 | 0.00 | 0.00 | 0.01 |
| SparseGCN-165 | 0.67 | 0.22 | 0.47 | 0.45 | 0.44 | 0.37 | 0.38 | 0.65 | 0.00 | 0.06 | 0.00 | 0.33 | 0.00 | 0.03 | 0.00 |
| HybridGCN-165 | 0.84 | 0.56 | 0.69 | 0.70 | 0.71 | 0.59 | 0.69 | 0.79 | 0.00 | 0.00 | 0.00 | 0.04 | 0.00 | 0.04 | 0.02 |
| DirectedHybridGCN-165 | 0.90 | 0.56 | 0.69 | 0.74 | 0.61 | 0.61 | 0.59 | 0.81 | 0.00 | 0.01 | 0.00 | 0.08 | 0.00 | 0.01 | 0.01 |
| *illicit / labeled* | 182/1341 | 33/1708 | 40/498 | 111/756 | 81/1183 | 112/1211 | 116/1132 | 239/2154 | 24/1370 | 24/1591 | 5/1221 | 2/712 | 22/846 | 36/471 | 56/476 |

**Observations:**

- **Every model's F1 collapses to ≈ 0 for ts 43–49**, except sporadic small values and LR's low-threshold behaviour at ts 48–49. These timesteps contain 169 of the 1,083 test illicit transactions (15.6%).
- Illicit support falls from 239 (ts 42) to 24, 24, 5 and 2 (ts 43–46). Per-timestep metrics at ts 45–46 rest on 5 and 2 positives and are not interpretable.
- **What this shows:** strong *temporal performance variation*, and a change in the label distribution (illicit share 11.1% at ts 42 vs 1.8% at ts 43). The literature attributes this to a dark-market shutdown around ts 43 (REPORTED; not verified here).
- **What it does not show:** these results alone do **not** establish *concept drift* in the sense of a changed P(y | x), nor its cause. Distinguishing covariate/prior shift from concept drift needs a dedicated analysis (e.g. feature-distribution tests or re-training on later windows).
- **OBSERVATION T-1 (latent):** for a single-class timestep, `calculate_forensic_metrics` returns placeholder values (PR-AUC 0.0, ROC-AUC 0.5, F1 0). That was not triggered here (every test timestep has ≥ 2 illicit), but it would fabricate values on other data.

---

## 11. Checkpoints and reproducibility

| Item | Finding |
|---|---|
| Model checkpoints | **None saved.** The runners return metrics/probabilities only; no weights are written |
| Loading / reproducing predictions from weights | Not possible (no weights) |
| Reproducibility evidence available | Code commit + byte-identical config + dataset SHA-256 + package versions + seeds + saved test predictions. Determinism was shown on the **fixture** (two identical HybridGCN runs; the leakage tests rely on exact equality). **Re-running on the real data to reproduce the saved predictions was not done** (retraining is prohibited in this audit) |
| Training-resumption state | Not needed for evaluation; not saved |
| Epochs actually trained | Not recorded (F-5) |

**RB-11 remains OPEN.** Reproducibility is *documented*, but not *demonstrated* on the real data.

---

## 12. Research interpretation (answers to the ten questions)

1. **HybridGCN vs MLP-165:** yes, HybridGCN is better: PR-AUC +0.284 (5/5 seeds, all CIs exclude 0), F1 +0.155. **Caveat:** MLP-165 is anomalously weak. It is far worse than MLP-93, which suggests the aggregated features hurt a plain MLP under these shared settings. The Hybrid "advantage" is therefore mainly an advantage over a poor configuration, and **HybridGCN is worse than MLP-93**.
2. **HybridGCN vs SparseGCN-165:** yes on average (+0.246 PR-AUC; 4/5 seeds). It is not uniform (seed 123 is reversed), and HybridGCN has 2.6× the parameters (F-1).
3. **DirectedHybridGCN vs HybridGCN:** **no**. The means are equal (F1 0.649 vs 0.650; PR-AUC 0.676 vs 0.671); seed-level wins split 3/2, and the bootstrap CIs point in both directions.
4. **Graph learning vs traditional ML:** **no, on this evidence.** The best model is a non-graph RF; MLP-93 is second; the plain GCNs are below both. Graph models beat only LR and MLP-165.
5. **165 vs 93 features:** for **MLP, 93 is much better** (PR-AUC 0.733 vs 0.387). For **SparseGCN there is no clear difference** (0.409 vs 0.426, overlapping wide spreads). The only 165-feature model at the top is RF; RF-93 was not run, so the effect for RF is untested.
6. **Consistency across seeds:** RF is consistent; HybridGCN, DirectedHybridGCN and especially SparseGCN-165 vary substantially.
7. **Support from paired CIs:** yes for "Hybrid < RF" and "Hybrid > LR/MLP-165/SparseGCN-93"; mostly for "Hybrid > SparseGCN-165" and "Hybrid < MLP-93"; no for Directed vs Hybrid. Bear in mind B-1 (the CIs are probably too narrow and exclude seed variance).
8. **Across timesteps:** yes, a large change. Every model fails from ts 43 onward (section 10).
9. **Is the proposed hybrid approach justified?** **Not as a superior detector.** It is justified only as "an improvement over plain GCNs and over an MLP on all 165 features, under shared default settings". It is **not** competitive with RF or a local-feature MLP.
10. **Claims that can safely be made in the thesis:**
    - Under a leakage-audited temporal protocol on Elliptic (train 1–30 / val 31–34 / test 35–49; validation-only threshold; five seeds), RF on all 165 features achieved the best illicit-class detection (F1 0.779 ± 0.011, PR-AUC 0.789 ± 0.003).
    - The proposed dual-encoder HybridGCN substantially outperformed plain 2-layer GCNs and an MLP on all features, but **underperformed** RF and an MLP on the 93 local features.
    - Modelling edge direction gave no consistent benefit.
    - All models failed to detect illicit transactions after timestep 43, consistent with a distribution change in the test period.
    - The protocol was verified to be free of test-label, future-feature and future-edge leakage (RB-18 found and fixed; numerically neutral on Elliptic).
    - **Do not claim** that HybridGCN, or graph learning, is superior; that any result is statistically significant beyond the stated per-seed bootstrap; or any causal explanation of the drift.

---

## 13. Remaining limitations

| ID | Limitation |
|---|---|
| L-a | One temporal split; one dataset |
| L-b | Five seeds; LR is effectively one observation |
| L-c | Shared, untuned hyperparameters (F-2) and unmatched capacity (F-1); RF-93 / LR-93 not evaluated |
| L-d | Epochs actually trained not recorded (F-5); no checkpoints (RB-11) |
| L-e | Bootstrap: transaction-iid resampling, no seed variance, no multiple-comparison correction (B-1) |
| L-f | Intra-timestep lookahead inherent to the dataset (section 4) |
| L-g | Leakage-test coverage gaps for the non-hybrid runners (L-1); no real-data reproduction run |
| L-h | Per-timestep single-class placeholders (T-1, latent); predictions stored as float32 (≤ 1.2e-6 metric difference) |
| L-i | Hyperparameter provenance before the audit is unknown (assumption in section 3.2) |

---

## 14. Open research bugs

From `docs/RESEARCH_BUG_LOG.md` @ `bb788e5`, re-assessed:

- **RB-18:** fix verified.
- **RB-10:** resolved (with coverage gaps L-1).
- **RB-06:** resolved for the M1 grid.
- **RB-01:** superseded.
- **RB-11:** **stays OPEN** (it was "partly resolved"; checkpoints are still missing).
- **Unchanged and open:** RB-02–RB-05, RB-07–RB-09, RB-12, RB-13, RB-15, RB-16, RB-17.

**RECOMMENDED new entries.** All six were approved and added to `docs/RESEARCH_BUG_LOG.md` (status Open) when this report was committed. The table below keeps the wording as proposed:

| Proposed ID | Issue | Suggested corrective task |
|---|---|---|
| RB-19 | Actual training epochs / best epoch not recorded | Return `best_epoch` / `epochs_run` from the runners; store them in `runs.json` |
| RB-20 | Bootstrap ignores temporal/graph dependence and seed variance; no multiplicity correction | Add a timestep-block bootstrap pooled over seeds (or a seed-level permutation/Wilcoxon test with more seeds); apply Holm correction |
| RB-21 | Single-class per-timestep placeholders (PR-AUC 0.0, ROC-AUC 0.5) | Return `null` plus a flag instead of placeholder numbers |
| RB-22 | No checkpoints (re-scoped RB-11) | Save each run's `state_dict`, `in_dim`/`local_dim`/architecture and threshold; add a reload-and-reproduce test |
| RB-23 | Fairness: no per-model tuning, capacity not matched, RF-93 / LR-93 missing | A validation-only tuning budget per model; a capacity-matched variant; complete the 93/165 grid for LR/RF |
| RB-24 | `provenance.json` is written only at the end of a run | Write provenance at start, update at end |

---

## 15. Final M1 verdict

**PASS WITH LIMITATIONS.**

**Passed (critical):**

- leakage resistance (labels, features, edges; RB-18 fixed and neutral on Elliptic);
- feature-matched inputs (exact 93/165);
- an identical split and test set across all models;
- real-data provenance (commit, config, SHA-256, versions, seeds);
- 40/40 complete and unique runs;
- every metric, statistic and bootstrap interval independently reproduced from the saved artifacts.

**Limitations that prevent a full PASS:**

- no checkpoints and no real-data reproduction run (RB-11, RB-22);
- the selected / early-stopping epoch is not recorded (RB-19);
- untuned shared settings and unequal parameter counts (RB-23);
- bootstrap intervals that ignore transaction and temporal dependence and probably understate uncertainty (RB-20);
- leakage tests that are partial for LR, RF, MLP and SparseGCN (L-1).

**Scientific bottom line:** the benchmark is valid and defensible as **evidence that, under this protocol, the proposed HybridGCN does not outperform a Random Forest or a local-feature MLP on Elliptic**. It is not evidence for the thesis claim that the hybrid graph approach is superior. Any such claim would need the corrective tasks above, especially fair per-model tuning, and a positive result under them.
