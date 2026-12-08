# BTxC Forensix — Project Understanding & Discovery Audit

**Prepared:** 2026-11-15  
**Branch inspected:** `feature/unified-btxc-forensics` (HEAD `2174024`, with a large staged + unstaged working-tree diff)  
**Scope:** Read-only discovery. No source files, checkpoints, datasets or outputs were modified. The only file created is this report.  
**Commands executed during discovery** (all read-only apart from temporary test files that the test suite creates and deletes itself):

| Purpose | Command / action |
|---|---|
| Inventory | `git status`, `find`, `wc -l`, `git ls-tree -r -l HEAD` |
| Dataset statistics | pandas script reading `data/elliptic_bitcoin_dataset/*.csv` (timesteps, labels, edge Δtimestep) |
| Dataset hash | MD5 over the three real Elliptic CSVs → `91a50dc868bd3d0788c45a632740a644` |
| Checkpoint inspection | `torch.load(..., weights_only=False)` on `dev_investigation/training_runs/run_20261103_121836/E*_best.ckpt` |
| Output inspection | `np.load(output/hybrid_graph.npz)`, `json.load(output/btc_results.json)`, column stats on `output/hybrid_features.csv` |
| Fixture check | `git show HEAD:data/elliptic/*.csv` (synthetic fixture, now staged as deleted) |
| Tests | `python -m unittest discover tests` → 29 run, **27 pass, 1 fail, 1 error** |

Not executed: `test_project.py` (it imports PDF generators and asserts on artifacts that don't exist), and any training run.

### Verification labels

- **VERIFIED**: inspected in source or reproduced in this session.
- **REPORTED**: stated in earlier project documentation, not independently checked here.
- **INFERRED**: reasoned from the available evidence.
- **UNKNOWN**: not enough evidence.

---

## A. Project Overview & Research Objective

BTxC Forensix is an M.Tech thesis project with two subsystems:

- **Mode A**: supervised illicit/licit node classification on the Elliptic Bitcoin dataset, with a temporal split and graph neural networks. The proposed model is the dual-encoder `HybridGCN`.
- **Mode B**: rule-based forensic heuristics on raw Bitcoin UTXO transactions (change-address heuristics, DSU address clustering, sweep, peeling, wash trading, dust), plus a D3.js dashboard and a 29-D feature tensor.

Research question (from the brief): *can domain-specific forensic indicators plus leakage-resistant graph learning improve illicit-transaction detection and interpretability over tabular and plain-graph baselines?*

**Current state, in short (VERIFIED, details below):** the infrastructure for answering the Mode A part of the question exists in `src/baselines.py`. However, **no valid real-data results exist anywhere in the repository**. The only real-data model results (E1–E6 checkpoints) were trained and evaluated with test labels included. The multi-seed table in `reports/experimental_results.md` comes from a 1,605-node synthetic fixture. The "forensic indicators" half of the question cannot currently be tested on Elliptic, because Elliptic lacks the raw UTXO data the indicators need.

---

## B. Actual Repository Architecture

### B.1 Active code paths (VERIFIED)

| Entry point | What it actually does | Model actually instantiated |
|---|---|---|
| `train_hybrid_gnn.py --elliptic` | Calls `src.baselines.run_all_baselines`: LR, RF, MLP, Pure GCN, HybridGCN and DirectedHybridGCN, multi-seed, temporal split | `TabularMLP`, `SparseGCN`, **`HybridGCN`**, **`DirectedHybridGCN`** |
| `train_hybrid_gnn.py --npz X` | `train_from_npz`: Mode B training on the heuristic-derived labels | **`SparseGCN`** (reported under the name "Mode B Hybrid GCN") |
| `scripts/run_full_elliptic_pipeline.py` | Elliptic + "forensic flags" (178-D), one SparseGCN run, writes `output/*` | **`SparseGCN`** (comments call it "Hybrid GCN (E4)") |
| `dev_investigation/full_training.py` | The E1–E6 experiment grid; produced the 6 checkpoints | `TabularMLP`, `HybridGCN` |
| `elliptic_integration.py` | Elliptic benchmark plus explanation export | `SparseGCN` on a full adjacency |
| `src/ablations.py` | Ablations A–G, written to `experiments/ablations/` | RF / MLP / SparseGCN / DirectedHybridGCN |
| `main.py` | Mode B: heuristics → JSON → D3 HTML → 29-D CSV/NPZ | none |

### B.2 Modules (VERIFIED)

| File | Role |
|---|---|
| `src/data_loader.py` | `load_elliptic_dataset`: 165 features, label map, edge alignment, path fallback |
| `src/temporal_split.py` | `create_temporal_splits`: masks plus a StandardScaler fitted on training-period nodes; also `set_seed` (unstaged addition, defined above its own imports) |
| `src/graph_builder.py` | Symmetric normalized adjacency, directed in/out adjacencies, `filter_temporal_edges` |
| `src/models.py` | `SparseGCNLayer`, `DirectedSparseGCNLayer`, `SparseGCN`, `DirectedSparseGCN`, `HybridGCN`, `DirectedHybridGCN`, `TabularMLP`, `FocalLoss`, `create_loss_function` |
| `src/evaluate.py` | `find_optimal_threshold` (F1-max on PR curve, restricted to [0.05, 0.95]), `calculate_forensic_metrics`, per-timestep breakdown |
| `src/baselines.py` | The production Mode A benchmark (see G) |
| `src/explain.py` | Gradient saliency, Integrated Gradients (zero baseline, 20 steps), k-hop subgraph, perturbation check, text "docket" |
| `src/feature_extractor.py` | 29-D `FEATURE_DICTIONARY`; `compute_forensic_flags` and `build_hybrid_feature_matrix` (unstaged additions, used only by `run_full_elliptic_pipeline.py`) |
| `hybrid_feature_extractor.py` | Mode B 29-D extractor used by `main.py` (largely duplicates `src/feature_extractor.py`) |
| `tangle_heuristic_mapper.py` | Algorithms 1–4, sweep, wash trading, peeling, plus unstaged `detect_double_spending` and `detect_double_tagging` |
| `dust_attack.py` | Gaussian dust model (phase 1 dusting, phase 2 linkage) |
| `tangle_renderer.py` | D3.js HTML renderer |
| `src/config.py`, `configs/default.yaml` | Config dataclasses (`in_dim: 166`, `data/elliptic` paths, 5 seeds) |

### B.3 Historical inventory vs reality

| Item named in the brief | Status |
|---|---|
| `scripts/run_full_elliptic_pipeline.py`, `verify_adversarial_leakage.py`, `cleanup_artifacts.py` | Exist (VERIFIED). The first is **untracked**. |
| `src/ablations.py`, `dust_attack.py` | Exist (VERIFIED) |
| `src/loss.py` (cited by `AUDIT_REPORT.md` SEC-07) | **Does not exist** (VERIFIED) |
| `RESEARCH_AUDIT_CORRECTIONS.md` | **Does not exist** (VERIFIED) |
| `experiments/` | Exists, but **all four subdirectories are empty** (VERIFIED) |
| `output/` | Contains only `btc_dashboard.html`, `btc_results.json`, `hybrid_features.csv` (933 MB), `hybrid_graph.npz`, all from `run_full_elliptic_pipeline.py` on 2026-11-13 (VERIFIED by contents) |
| `ablation_results.json`, `thesis_results_table.tex`, `gnn_predictions.json`, `elliptic_*` outputs | **Do not exist** (VERIFIED) |

### B.4 Repository hygiene (VERIFIED)

- **Staged deletions:** `btc_transactions.csv`, `btc_transactions_1000.csv`, `btc_presentation*.csv` and `data/elliptic/*.csv` (a synthetic fixture). They can be recovered from HEAD.
- **Corrupted Mode B input:** `btc_transactions.csv` now exists untracked as a **112-byte file with literal `\n` characters**. It parses to 0 transactions. HEAD has the real 200-row file (41,686 bytes).
- **Untracked real dataset:** the real Elliptic dataset sits untracked in `data/elliptic_bitcoin_dataset/`. It is identical in size to the contents of `archive (1).zip` (untracked, 153 MB).
- **Destructive cleanup script (INFERRED to be dangerous):** `scripts/cleanup_artifacts.py` recursively deletes every `*.csv`, `*.json`, `*.npz`, `*.html`, `*.tex` and `output/` under the repo root, **including the Elliptic dataset and the Mode B input CSVs**. It plausibly explains the earlier data deletions (INFERRED). It must not be run.
- **Non-portable paths:** hard-coded absolute Windows paths in `run_full_elliptic_pipeline.py`, `dev_investigation/full_training.py` (which also writes its report into `C:/Users/advis/.gemini/...`, outside the repo), and the README links.

---

## C. Mode A / Mode B Separation

| Aspect | Mode A | Mode B |
|---|---|---|
| Data | Elliptic CSVs (anonymized features + tx→tx edges + labels) | `transaction_id, input_addresses, input_values, output_addresses, output_values` |
| Labels | Ground truth (illicit/licit/unknown) | **None.** `train_from_npz` uses `risk_score > 0.15` as the label |
| Graph | Elliptic edge list (intra-timestep) | Parents derived by address matching (`_derive_btc_parents`) |
| Time | 49 timesteps | **CSV row order** used as a time proxy (`timestamp="btc-row-NNNNN"`) |

**Separation violations (VERIFIED):**

1. `run_full_elliptic_pipeline.py` runs **Mode B heuristics on Elliptic data**. `load_transactions_csv` raises `KeyError` on the features file. The fallback then turns **each Elliptic edge into a fake "transaction"** with `input_addresses=[txId1]`, `output_addresses=[txId2]` and values `[1]`. The result: 234,355 pseudo-transactions, and 112,709 "address clusters" made of Elliptic transaction IDs (see `output/btc_results.json`). This is exactly the "Elliptic edge list as a substitute for UTXO data" anti-pattern that the brief prohibits.
2. Mode A and Mode B write to the **same output paths** (`output/btc_results.json`, `output/hybrid_features.csv`, `output/hybrid_graph.npz`). The 2026-11-13 Elliptic run overwrote the Mode B NPZ. The new NPZ has no `x_hybrid` key, so Mode B training now fails (test error, see K).

---

## D. Dataset Structure & Data Availability

### D.1 Real Elliptic dataset, `data/elliptic_bitcoin_dataset/` (VERIFIED, computed this session)

| Property | Value |
|---|---|
| Nodes | 203,769 (unique txIds) |
| Edges | 234,355 directed, **0 orphans** |
| Feature CSV columns | 167 = `txId` + `timestep` + **165 features** (no header) |
| Classes | `unknown` 157,205 · `2` (licit) 42,019 · `1` (illicit) 4,545 |
| **Edge Δtimestep** | **All 234,355 edges have Δt = 0 (intra-timestep only)** |
| Isolated nodes | 0 |
| MD5 (3 files concatenated) | `91a50dc868bd3d0788c45a632740a644`, which matches the hash stored in the E1–E6 checkpoints |

| Split | Timesteps | Nodes | Illicit | Licit | Unknown | Internal edges |
|---|---|---|---|---|---|---|
| Train | 1–30 | 123,287 | 2,954 | 23,951 | 96,382 | 142,784 |
| Val | 31–34 | 12,978 | 508 | 2,481 | 9,989 | 14,059 |
| Test | 35–49 | 67,504 | 1,083 | 15,587 | 50,834 | 77,512 |

These numbers agree with `EXPERIMENT_PROTOCOL.md` and `DATASET_AUDIT.md` (VERIFIED).

**Label mapping** (`src/data_loader.py::load_elliptic_dataset`, line ~114): `"1"→1 (illicit)`, `"2"→0 (licit)`, `"unknown"→-1`. Unmapped values are filled with −1 (VERIFIED).

**Not available in Elliptic:** addresses, output values, prev-outpoints `(txid, vout)`, fees, and exact timestamps. The features are anonymized, so the brief's warning holds: no dust, change, clustering or double-spend detection is possible in Mode A (VERIFIED by schema).

### D.2 Synthetic fixture, `data/elliptic/` (in HEAD, now staged as deleted) (VERIFIED)

1,605 nodes, **166** feature columns (168 total), txIds starting at 100001. Test split: 346 labeled (44 illicit), 149 unknown. **This is the data behind `reports/experimental_results.md`** (see J).

### D.3 Mode B raw BTC CSVs (VERIFIED from HEAD)

- `btc_transactions.csv`: 200 rows. `btc_transactions_1000.csv`: 277 KB. Presentation CSVs: synthetic (`generate_presentation_dataset.py`).
- None of them has prev-outpoints, block height or timestamps. The address-matching parent derivation links a transaction to the *most recent earlier row that paid that address*. That approximates true UTXO spending; it is not true UTXO spending.

---

## E. Feature Schema & Exact Dimensions

### E.1 Dimension ledger (VERIFIED unless marked)

| Dimension | Where | Composition |
|---|---|---|
| **165** | `load_elliptic_dataset`, all of `src/baselines.py`, E1–E6 | Elliptic columns 2..166 |
| **93 / 72** | `HybridGCN(local_dim=93)` slices `x[:, :93]` / `x[:, 93:]` | 93 local (Weber's 94 "local" minus the timestep) + 72 aggregated. The split position is VERIFIED in code; that it matches Weber's semantic split is REPORTED |
| **166** | `configs/default.yaml` and `src/config.py` (`in_dim: 166`), `src/ablations.py` labels ("Full Features (166)", "Local (94)"), `elliptic_integration.py` docstring, synthetic fixture | Weber et al. count the timestep as local feature #1 (94 + 72 = 166). The fixture also had 166 columns. `in_dim` from config is **not used** by `baselines.py`, which infers the dimension from data |
| **29** | Mode B, `src/feature_extractor.py` and `hybrid_feature_extractor.py` | 16 raw/topological + 13 forensic |
| **178** | `scripts/run_full_elliptic_pipeline.py` → `output/hybrid_features.csv` (178 columns, VERIFIED) | 165 Elliptic + 13 forensic |
| **179** | **Not found** in any tracked file or anywhere in git history (`git log -S179`), VERIFIED | **INFERRED source:** 166 (timestep counted as a feature, or the 166-column fixture) + 13 = 179. It probably lives in external documents or PDFs. **Do not add a feature to reach 179**; the correct number for the real data is 178 |

### E.2 The 13 forensic extensions (indices 16–28 of the 29-D vector; columns 165–177 of the 178-D matrix)

Source function for all of them: `src/feature_extractor.py::compute_forensic_features` (duplicated in `hybrid_feature_extractor.py`). Each one is a read of a flag that `tangle_heuristic_mapper.cluster_and_analyze` / `detect_wash_trading_pass` has already computed. Per the brief, the wrapper is not evidence of the detector; detector status is in section I.

"Varies on Elliptic `output/`" was measured on `output/hybrid_features.csv` (VERIFIED).

| # | Name | Definition | Required input | Type | Genuinely implemented? | Varies on Elliptic `output/` | Tests |
|---|---|---|---|---|---|---|---|
| 16 | `flag_excess_input` | Alg 1: n>1, m=2, an output < min(input) | input/output values | binary | Yes (Mode B) | **Constant 0** | positive only |
| 17 | `flag_large_value_examiner` | Alg 2: (Omax − Σothers)/Omax > 0.85 | output values | binary | Yes | **Constant 0** | positive only |
| 18 | `flag_first_time_recipient` | Alg 3: exactly one new output address | addresses + ordered history H | binary | Yes | varies, **but computed on pseudo-transactions (meaningless)** | positive only |
| 19 | `flag_sweep` | \|I\|>1, \|O\|=1 | addresses | binary | Yes | **Constant 0** | positive only |
| 20 | `flag_wash_trading` | ≥2 outputs, all in a sender DSU cluster | addresses + DSU | binary | Partial (see I) | **Constant 0** | positive only |
| 21 | `flag_peeling_chain` | 1-in/2-out, remainder spent elsewhere | addresses + values | binary | Partial | **Constant 0** | **none** |
| 22 | `flag_dust_attack` | Many dataset-relative micro outputs | output values | binary | Yes | **Constant 0** | **none** |
| 23 | `flag_dust_linkage` | Co-spends previously received dust | addresses + ordering | binary | Yes | **Constant 0** | **none** |
| 24 | `has_change_detected` | Any of Alg 1/2/3/peel produced a change address | as above | binary | Yes | varies (pseudo-transactions) | indirect |
| 25 | `sender_cluster_size` | DSU cluster size of input[0] | addresses + DSU | count | Yes | varies (txId "clusters") | none |
| 26 | `receiver_cluster_size_mean` | Mean DSU size of outputs | addresses + DSU | float | Yes | varies (txId "clusters") | none |
| 27 | `cluster_internal_ratio` | Fraction of outputs in the sender cluster | addresses + DSU | float | Yes | varies (txId "clusters") | none |
| 28 | `heuristic_risk_score` | min(1, .35·wash + .25·peel + .20·dust_link + .10·sweep + .10·dust_att + .10·[internal>.5 & m≥2]) | all flags | float | Yes (rule) | **Constant 0** | none |

Notes:

- **8 of the 13 columns are constant** in the current 178-D Elliptic matrix. The 5 that vary are artefacts of the edge-as-transaction fallback (VERIFIED).
- **Row misalignment (VERIFIED):** `compute_forensic_flags` writes `flags[tx.id]`, where `tx.id` is the **edge row index** (0..234,354), into a matrix indexed by **Elliptic node index** (0..203,768). Edges with id ≥ N are dropped. So the forensic flags attached to node *i* belong to edge *i*, which is unrelated to node *i*.
- **Formula mismatch (VERIFIED):** the dictionary's formula for `heuristic_risk_score` omits the `internal_ratio` term that the code actually adds.
- **Lookahead (VERIFIED):** the dictionary labels the cluster features "leakage_risk: None". In fact the DSU is built over the full dataset before features are read, so cluster sizes include future unions (see H.3).

### E.3 Raw 16 Mode B features (indices 0–15) (VERIFIED)

`in_degree`, `out_degree`, `total_input_sat`, `total_output_sat`, `fee_sat`, `fee_ratio`, mean/std/min/max of inputs, mean/std/min/max of outputs, `output_discrepancy_ratio`, `dag_parent_count` (`compute_raw_features`). `in_degree` / `out_degree` count *addresses after placeholder stripping*, not inputs or outputs.

---

## F. Model Architecture & Actual Pipeline Model Selection

### F.1 Architectures (`src/models.py`, VERIFIED)

- **`SparseGCN`**: L GCN layers ($\hat A H W$), LayerNorm, ReLU, dropout; the output layer is also a GCN layer.
- **`DirectedSparseGCN`**: $\hat A_{in} H W_{in} + \hat A_{out} H W_{out} + H W_{self}$, 2 layers.
- **`HybridGCN`**:
  - local encoder: Linear(93→h) + LN + ReLU + dropout;
  - aggregated encoder: Linear(72→h) + LN + ReLU + dropout;
  - fusion: Linear(2h→h) + LN + ReLU + dropout, **plus a residual from h_local**;
  - GCN1 + LN + ReLU + dropout, **plus a residual from h_fused**;
  - GCN2 + LN + ReLU + dropout;
  - linear head.
  - If `in_dim == local_dim`, `agg_dim = 0`: the aggregated encoder is dropped and the model is **single-encoder**. This is the case in E2 and E6.
- **`DirectedHybridGCN`**: the same encoders and fusion, with `DirectedSparseGCNLayer` ×2.
- **`TabularMLP`**: 165→64→32→2 with LayerNorm.
- **No `nn.BatchNorm1d` anywhere in `src/`** (VERIFIED by reading `src/models.py`).
- **`FocalLoss`**: α_t = α for class 1 and 1−α for class 0 (α = 0.75), γ = 2. Ignores label −1 (`ignore_index=-1`).

### F.2 Which model each pipeline really trains (VERIFIED)

| Pipeline | Claimed | Actual |
|---|---|---|
| `train_hybrid_gnn.py --elliptic` → `run_all_baselines` | 6 models | Correct: HybridGCN **is** instantiated and trained (`train_eval_hybrid_gcn`, `src/baselines.py:298`) |
| `train_hybrid_gnn.py --npz` | "Mode B Hybrid GCN (X_hybrid)" | **SparseGCN** (`train_hybrid_gnn.py:127`) |
| `run_full_elliptic_pipeline.py` | "Train the Hybrid GCN (model E4)" | **SparseGCN** (`:235`) |
| `elliptic_integration.py` | "Hybrid GNN framework" | **SparseGCN** (`:144`) |
| `full_training.py` E2/E4 | Docs say "Directed Hybrid GCN" | **HybridGCN** (symmetric GCN layer) fed the *incoming-only* adjacency `adj_in`. `DirectedHybridGCN` is not used in E1–E6 |

**The historical finding "the main pipeline uses SparseGCN by default" is now only partly true.** It is false for the `--elliptic` benchmark. It is still true for the Mode B path, the full Elliptic pipeline script, and `elliptic_integration.py`.

### F.3 HybridGCN lifecycle

| Stage | Status |
|---|---|
| Class defined | VERIFIED |
| Unit-tested (forward/backward) | VERIFIED (`tests/test_models.py`, passing) |
| Instantiated in the production benchmark | VERIFIED (`src/baselines.py:336`) |
| Trained on real data, production protocol | **UNKNOWN / no evidence.** No artifact from `run_all_baselines` exists (`experiments/metrics/` is empty, there is no `output/ablation_results.json`) |
| Checkpoint saved (production) | **Never.** `run_all_baselines` saves no model weights at all (VERIFIED) |
| Trained on real data (E2/E4/E5/E6) | VERIFIED (hash match), **but with test labels in the loss** (see J) |
| Validly evaluated | **No** |
| Results reproduced | **No** |

---

## G. Training & Inference Data Flow

### G.1 Production Mode A: `python train_hybrid_gnn.py --elliptic` (VERIFIED)

```
configs/default.yaml → AppConfig
  dataset paths "data/elliptic/..."  ──resolve_elliptic_path──▶ data/elliptic_bitcoin_dataset/...
load_elliptic_dataset → features[N,165], timesteps, labels{1,0,-1}, edge_index[2,E]
create_temporal_splits
  train/val/test_node_mask by timestep; *_mask = node_mask & label != -1
  StandardScaler.fit(features[train_node_mask])  (includes unlabeled train-period nodes)
  x_scaled = transform(all nodes)
for seed in seeds:
  LR / RF          : fit on train_mask; threshold on val_mask; metrics on test_mask
  MLP              : full-batch; FocalLoss on train_idx; per-epoch val F1 → best state (patience 15)
  Pure GCN         : x_scaled[:, :93] only; SparseGCN
  HybridGCN        : x_scaled (165); dual encoder
  DirectedHybridGCN: x_scaled (165); A_in / A_out
    GNN adjacencies: train_adj = edges with both ts ≤ 30
                     val_adj   = edges with both ts ≤ 34
                     test_adj  = edges with both ts ≤ 49 (= full graph)
    training forward uses train_adj; validation uses val_adj; final uses test_adj
    threshold T* = argmax F1 on val labeled nodes, restricted to [0.05, 0.95]
    test metrics at the fixed T* on test_mask
summary (mean / population std over seeds) → experiments/metrics/comparative_baselines.json
                                          → output/ablation_results.json, thesis_results_table.tex
predictions for all N nodes (DirectedHybridGCN, last seed) → output/gnn_predictions.json
```

Observations:

- **Feature confound (VERIFIED):** "Pure GCN" sees 93 features while HybridGCN sees 165. A Hybrid vs Pure GCN gap therefore mixes architecture with feature set. There is no SparseGCN-on-165 and no MLP-on-93 control in this runner.
- **Std (VERIFIED):** `np.std` is the population std (ddof = 0). With 2–3 seeds this understates spread.
- **Predictions export (VERIFIED):** every node, including the train/val ones and the unknowns, gets `predicted_class`. The `split` field defaults to `"test"` for any node not in the train/val ranges.

### G.2 `scripts/run_full_elliptic_pipeline.py` (VERIFIED; produced the current `output/`)

```
Elliptic → splits → run_heuristics(features.csv) → KeyError → edge-list fallback
  (234,355 pseudo-transactions) → DSU / heuristics → compute_forensic_flags (misaligned)
  → 178-D → StandardScaler(train nodes) → adj = edges ts ≤ 30 ONLY
  → SparseGCN, 50 epochs, no early stopping, no checkpoint
  → threshold from val_node_mask labels *including -1*
  → all_probs → NOT written to the JSON (write_results_json drops model fields)
  → btc_results.json (heuristics on pseudo-transactions), dashboard,
    hybrid_features.csv (scaled), hybrid_graph.npz (edge_index only)
```

Defects (all VERIFIED):

- (i) Unknown labels (−1) reach `find_optimal_threshold`, which treats them as negatives.
- (ii) There is **no test evaluation at all**.
- (iii) Val/test nodes have only self-loops at inference (see H.2).
- (iv) Model predictions never reach any output file: `model_prediction` appears in 0 of 234,355 JSON records.
- (v) It runs SparseGCN while calling it E4 HybridGCN.

### G.3 Mode B: `main.py` → `train_hybrid_gnn.py --npz` (VERIFIED)

`load_transactions_csv` → `cluster_and_analyze` → wash-trading pass → JSON + HTML → 29-D CSV + NPZ (`x_hybrid`, `risk_scores`, ...). Then `train_from_npz`:

- the label is `risk_scores > 0.15`, where `risk_scores` equals **input feature column 28** (it is both an input and the target, which is circular);
- 70/15/15 split **by row index** (no shuffle);
- the scaler is fitted on the first 70% of rows;
- SparseGCN, fixed epochs, no checkpoint selection.

The reported "metrics" therefore measure how well a GCN reproduces a hand-written rule whose output it receives as an input. They do not measure illicit-activity detection.

---

## H. Temporal Split & Leakage Safeguards

### H.1 What is correct (VERIFIED)

| Safeguard | Evidence |
|---|---|
| Split 1–30 / 31–34 / 35–49 | `create_temporal_splits`. Disjoint masks; tests pass |
| Scaler fitted on train-period nodes only | `temporal_split.py:~87`. Fitting on unlabeled train nodes uses features only, no labels |
| Unknown nodes excluded from loss | `FocalLoss(ignore_index=-1)`; also `train_idx` comes from the labeled `train_mask` in `baselines.py` |
| Unknown nodes excluded from val/test metrics and threshold selection | `baselines.py` always uses `splits.val_mask` / `test_mask`, which are labeled-only |
| Threshold on validation only, fixed on test | `train_eval_*`. `find_optimal_threshold` is never called on test labels in `baselines.py` |
| Checkpoint selection on validation only | Per-epoch val F1 with patience, in `baselines.py` |
| LayerNorm, not BatchNorm | `src/models.py` |

### H.2 Graph inference protocol: the central question

**Key empirical fact (VERIFIED this session): every Elliptic edge connects two transactions in the same timestep.** Consequences:

- `filter_temporal_edges(max_timestep=k)` simply keeps the subgraphs for timesteps ≤ k. No edge ever crosses a timestep boundary, so **message passing can never move information between timesteps** in any adjacency built from this dataset.
- **Production (`src/baselines.py`):** every node is predicted using its complete same-timestep neighbourhood:
  - train nodes under `train_adj`;
  - val nodes under `val_adj`;
  - test nodes under `test_adj`.

  Test nodes are **not** isolated. The protocol is an inductive per-timestep-snapshot protocol (as in Weber et al. 2019). Under the dataset's granularity it is causal: a prediction for a node at timestep *t* uses only nodes from timestep *t*. The historical concern about "≤30 adjacency reused for all nodes" **does not apply to `baselines.py`** (VERIFIED).
- **`run_full_elliptic_pipeline.py`:** the historical concern **is confirmed**. One `adj` built from edges with ts ≤ 30 is used for inference on all nodes. The **80,482 val/test nodes therefore have only self-loops**: they get no neighbourhood information, and the model faces a train/inference distribution shift (VERIFIED).
- **`elliptic_integration.py` and `full_training.py`** use the full adjacency during training. Because edges are intra-timestep, this introduces no cross-time graph leakage. It is equivalent to the production protocol for the graph (INFERRED from the Δt = 0 finding).

**Proposed explicit causal inference protocol (for approval, not implemented):**

> For a node *v* at timestep *t*, the prediction may use: (a) features of nodes with timestep ≤ *t*; (b) edges with both endpoints at timestep ≤ *t*; (c) model parameters, scaler and threshold fitted on timesteps 1–30 (scaler, weights) and 31–34 (threshold, model selection) only; and (d) no labels from timesteps > 30, with validation labels used only for selection.
>
> Because Elliptic edges are intra-timestep, (b) reduces to "the subgraph of timestep *t*". Training, validation and test can therefore share a single full-graph forward pass, provided labels are masked correctly. This should be asserted in code, so that the property is guaranteed by construction and not by a dataset accident.

### H.3 Unresolved leakage risks

1. **Intra-timestep lookahead (INFERRED, dataset-level):** a timestep spans about 2 weeks (REPORTED, Weber). A same-timestep neighbour can be a *later* transaction (e.g. a child spending the node's output). This cannot be fixed without block timestamps. It should be stated as a limitation.
2. **Aggregated features (REPORTED, Weber):** the 72 aggregated features are precomputed one-hop neighbourhood statistics within the same timestep. They carry the same intra-timestep caveat, and they mean "MLP on 165" already contains graph information. That weakens any claim that "graph structure helps".
3. **No production-level leakage test (VERIFIED):** `tests/test_temporal_leakage.py` and `scripts/verify_adversarial_leakage.py` use synthetic data and helper functions, and their own training loops. Nothing perturbs future labels, features or edges and then re-runs `train_eval_hybrid_gcn`. The future-edge test is close to tautological: it filters the edges it just added.
4. **E1–E6 label leakage (VERIFIED, critical):** see J.
5. **Mode B lookahead (VERIFIED):** the following are computed over the whole dataset (future rows included) and then used as per-transaction features:
   - final DSU clusters (cluster sizes, wash trading);
   - `detect_peeling_chains` (`all_input_addrs` includes later rows);
   - the dust percentile ceiling and Gaussian parameters;
   - `detect_double_tagging`.

   This is acceptable for *retrospective* forensic reporting, but not for causal ML features. `first_time_recipient` and dust phase 2 are causal.
6. **Threshold with unknown labels (VERIFIED)** in `run_full_elliptic_pipeline.py`.
7. **Unknown-node transductivity (INFERRED, low risk):** unknown nodes take part in message passing at all times. That is legitimate (their features are observable), but it should be documented.

---

## I. Forensic Detector Implementation Status

Mode A applicability: **all detectors are UNAVAILABLE DUE TO DATA LIMITATIONS on Elliptic.** Elliptic has no addresses or values, and running them on the edge-list fallback produces meaningless output (VERIFIED). The statuses below refer to Mode B.

| # | Detector | Source | Status | Evidence & limitations | Tests |
|---|---|---|---|---|---|
| 1 | Sweep | `is_sweep` | **IMPLEMENTED** | \|I\|>1 ∧ \|O\|=1 over *addresses*. Normal consolidations also match (high FP) | positive only |
| 2 | Peeling chain | `detect_peeling_chains`, `_is_peel_link` | **PARTIALLY IMPLEMENTED** | The docstring promises a multi-hop walk, value carry-forward and a minimum chain length (`PEELING_CHAIN_MIN_LEN` is referenced, but **the constant does not exist**). The code checks one-hop shape plus "remainder address is an input anywhere in the dataset", with no ordering and no value link. That is the very flaw its own comment describes | **none** |
| 3 | Wash trading | `is_wash_trading`, `detect_wash_trading_pass` | **PARTIALLY IMPLEMENTED** | Flags a ≥2-output self-transfer within one DSU cluster. That is a self-churn indicator, not market wash trading. It depends on noisy change heuristics and uses the final (future-inclusive) DSU | positive only |
| 4 | Change address | Alg 1–3 + peel in `cluster_and_analyze` | **IMPLEMENTED** (heuristic) | First match wins. No ground truth to validate against. Alg 3 depends on row order | positive only (Alg 1–3) |
| 5 | Dust attack | `dust_attack.detect_dust_attacks` (phase 1) | **IMPLEMENTED** (not a stub; the historical finding is outdated) | Dataset-relative 5th-percentile ceiling, so "dust" always exists by construction. Global statistics, so not causal | **none** |
| 6 | Dust linkage | `dust_attack.py` phase 2 | **IMPLEMENTED** (not a stub) | Causal (past dust only). Any multi-input spend that includes a dusted address matches | **none** |
| 7 | Address clustering | `DisjointSet`, `cluster_and_analyze` | **IMPLEMENTED** | Common-input-ownership plus change unions. Over-merging risk (CoinJoin, false change). Ineffective on Elliptic | positive + negative |
| 8 | Excess input | `excess_input_filter` | **IMPLEMENTED** | Faithful to Alg 1 | positive only |
| 9 | Large value | `large_value_examiner` | **IMPLEMENTED** | Faithful to Alg 2, plus an address-reuse guard | positive only |
| 10 | First-time recipient | `first_time_recipient` | **IMPLEMENTED** | Faithful to Alg 3. Row order is the time proxy | positive only |
| 11 | Double-spend | `detect_double_spending` | **NOT IMPLEMENTED (misnamed proxy) / UNAVAILABLE DUE TO DATA LIMITATIONS** | Checks for *duplicate input addresses inside one transaction*. That is ordinary address reuse, not a double-spend. A real detector needs `(txid, vout)` outpoints across transactions, which the CSV lacks. Not part of the feature vector | **none** |
| 12 | Double-tagging (extra, unstaged) | `detect_double_tagging` | **PARTIALLY IMPLEMENTED** | Timestamps are not numeric, so `parse_ts` returns 0 and the time window is ignored entirely. O(k²) per address. Flagged 105,496 Elliptic pseudo-transactions. Undefined forensic meaning | **none** |

Common gaps (VERIFIED): detectors return flags and a change address only. There is **no structured evidence object** (related tx IDs, rule trace, limitation text). No detector has negative or false-positive tests. The FEATURE_DICTIONARY lacks "limitations" and "false-positive" fields.

---

## J. E1–E6 Experiment Status

### J.1 Definition (source: `dev_investigation/full_training.py`, VERIFIED; hypotheses INFERRED)

Common settings for all six:

- **Split:** masks are defined as 1–30 / 31–34 / 35–49, **but they are not used** (see J.2).
- **Scalers:** two scalers fitted on train-period nodes.
- **Graph:** full graph, no temporal filtering.
- **Loss:** a local `MaskedFocalLoss` with α = 0.5 for *both* classes, which is not class-balancing, and γ = 2. `src.loss` does not exist, so the fallback is always used.
- **Optimizer:** Adam lr = 1e-3, no weight decay; StepLR(50, 0.5); up to 200 epochs, patience 20; selection by the "val" F1 at 0.5.
- **Seed:** 42 only.
- **Checkpoints:** `dev_investigation/training_runs/run_20261103_121836/E{1..6}_best.ckpt`.

| Exp | Features | Model | Graph | Inferred hypothesis |
|---|---|---|---|---|
| E1 | 93 local | TabularMLP | none | Tabular baseline |
| E2 | 93 local | HybridGCN, **agg_dim = 0 (single encoder)** | `adj_in` (incoming-only) | Does directed-incoming graph help local features? |
| E3 | 165 | TabularMLP | none | Value of aggregated features |
| E4 | 165 | HybridGCN (dual) | `adj_in` | Proposed model, directed |
| E5 | 165 | HybridGCN (dual) | symmetric | Proposed model, undirected |
| E6 | 93 local | HybridGCN (single encoder) | symmetric | Graph vs E1, symmetric |

### J.2 Critical defect (VERIFIED, results invalid)

- `loss = criterion(logits, Y)` is computed over **all labeled nodes, including validation and test**. The model was trained on test labels.
- `compute_metrics(val_logits, Y)` and `select_best_threshold(val_logits, Y)` also use all labeled nodes.
- The "test" metrics are computed over all labeled nodes too. **Every checkpoint records `num_labeled_test = 46,564`** (= 4,545 + 42,019), not 16,670. Each confusion matrix sums to 46,564 with 4,545 positives.
- Every run ended at epoch 199/200, so early stopping never triggered.
- The script **is not currently runnable**: lines 1–2 are `pip install -r requirements.txt` and free text, which is a `SyntaxError`.

Checkpoint metrics (in-sample, **invalid as test results**), F1/PR-AUC: E1 0.822/0.881 · E2 0.811/0.867 · E3 0.860/0.916 · E4 0.841/0.896 · E5 0.869/0.935 · E6 0.844/0.906.

**These numbers appear as "Single-seed test results (Phase 2L)" in `docs/BTxC_Forensix_Complete_Documentation.md` §7.4 and in `dev_investigation/DOCUMENTATION_ACCURACY_AUDIT.md`, where E2/E4 are mislabelled "Directed Hybrid GCN".** They must not be used in the thesis.

### J.3 `reports/experimental_results.md` (VERIFIED)

It reports a "multi-seed benchmark" over "346 labeled test transactions (44 illicit, 302 licit), 149 unknown". These counts **match the 1,605-node synthetic fixture exactly**, and do not match the real data (16,670 labeled test nodes). The cited `experiments/metrics/comparative_baselines.json` and `experiments/ablations/ablation_study_results.json` do not exist. Signs of a trivially separable fixture: LR F1 = 1.000, recall = 1.000 for 4 models, PR-AUC = 1.000. **Every result table in this report is synthetic-fixture output and has no evidential value for the thesis.**

### J.4 Production benchmark (`run_all_baselines`)

The runner is methodologically sound (see H.1) apart from the feature confound in G.1. There is **no evidence it has ever been run on the real dataset** (UNKNOWN). It saves no checkpoints and no per-epoch logs, and records no config snapshot, git hash or dataset hash.

---

## K. Existing Tests & Coverage

`python -m unittest discover tests` → **29 tests, 27 pass** (VERIFIED, 2026-11-15).

| File | Tests | Coverage | Result |
|---|---|---|---|
| `test_temporal_leakage.py` | 4 | Mask disjointness, scaler invariance, future-edge filter, LayerNorm independence (all on synthetic data) | pass |
| `test_models.py` | 4 | HybridGCN / DirectedHybridGCN forward/backward, FocalLoss ignore index, loss factory | pass |
| `test_explainability.py` | 5 | Saliency, IG, subgraph, perturbation, docket, on untrained models | pass |
| `test_pipeline.py` | 14 | Real-data load and alignment, splits; Alg 1–4, sweep, wash (positive cases); Laplacians; SparseGCN / DirectedSparseGCN; focal; parent derivation | pass |
| `test_mode_b_isolation.py` | 2 | Mode B pipeline; Mode B training artifacts | **FAIL**: 0 transactions (corrupted `btc_transactions.csv`). **ERROR**: `x_hybrid` missing from `output/hybrid_graph.npz` (overwritten by the Mode A script) |

`test_project.py` was not run. Per `.pytest_cache/v/cache/lastfailed`, 3 of its checks failed previously (REPORTED). `FINAL_VERIFICATION_REPORT.md` claims "0 failed of 29" (REPORTED), which is now **false** (VERIFIED).

**Coverage gaps:**

- Peeling, dust, dust linkage, double-spend and double-tagging have no tests.
- No negative or false-positive cases for Alg 1–3, sweep or wash.
- No test of `run_all_baselines`, `train_eval_hybrid_gcn`, the `train_hybrid_gnn` CLI, `run_full_elliptic_pipeline.py` or `full_training.py`. A simple "labels outside train_mask do not change training" test would have caught the E1–E6 bug.
- No test that predictions are aligned to `txId`.
- No semantic validation of output artifacts.
- No test that forensic columns are non-constant or correctly aligned.
- Explainability is tested only on random untrained models (shape checks, not faithfulness).

---

## L. Output Artifacts & Checkpoints

| Artifact | Producer | Content (VERIFIED) | Validity |
|---|---|---|---|
| `output/btc_results.json` (59 MB) | `run_full_elliptic_pipeline.py` | 234,355 edge-pseudo-transactions, 112,709 txId "clusters". Flags: normal 143,295, double_tagging 105,496, first_time_recipient 91,060. **No model fields** | **Invalid** (Mode B logic on Mode A edges) |
| `output/btc_dashboard.html` (59 MB) | same | Renders the above | Invalid |
| `output/hybrid_features.csv` (933 MB) | same | [203,769 × 178], **scaled**; 8/13 forensic columns constant; the rest misaligned | Invalid as forensic features. Columns 0–164 are simply the scaled Elliptic features |
| `output/hybrid_graph.npz` | same | `edge_index` [2, 142,784] (ts ≤ 30 only), `num_nodes`, `num_edges`. No `x_hybrid`/`risk_scores` | Breaks the Mode B consumer |
| `E1–E6_best.ckpt` | `full_training.py` | state_dict, scaler mean/scale, config, best threshold, in-sample metrics, dataset MD5 that matches the real data | Weights are reproducible artifacts, but **trained on test labels**. Not valid for evaluation |
| `experiments/*` | — | Empty | — |
| PDFs (`Hybrid_Graph_ML_...pdf`, `TangleForensix_Documentation.pdf`) | generators | Not inspected | UNKNOWN (likely contain the 179 references) |

---

## M. Known Bugs, Contradictions & Incomplete Features

Each item has a severity and a verification label.

1. **[CRITICAL, VERIFIED]** E1–E6 train, select and "test" on all labeled nodes (`full_training.py:212, 224, 227, 251`). The results are in-sample and are reported as test results in the docs.
2. **[CRITICAL, VERIFIED]** `reports/experimental_results.md` presents synthetic-fixture results (n = 346) as the thesis benchmark. The JSON files it cites don't exist.
3. **[CRITICAL, VERIFIED]** `run_full_elliptic_pipeline.py` builds "forensic features" from Elliptic edges disguised as transactions, then writes them misaligned onto node rows (`compute_forensic_flags`, `flags[tx.id]`).
4. **[HIGH, VERIFIED]** The same script: ts ≤ 30 adjacency for inference on all nodes; unknown labels in threshold selection; no test evaluation; predictions not exported; SparseGCN mislabelled as E4.
5. **[HIGH, VERIFIED]** Mode B training is circular: the label is `risk_score > 0.15`, and `risk_score` is an input column. The split is by row index, and the model (SparseGCN) is mislabelled "Hybrid GCN".
6. **[HIGH, VERIFIED]** Mode A and Mode B share output filenames. A Mode A run broke Mode B (test error).
7. **[HIGH, VERIFIED]** `scripts/cleanup_artifacts.py` recursively deletes all CSV/JSON/NPZ, **including the datasets**.
8. **[HIGH, VERIFIED]** Mode B input is corrupted (112-byte `btc_transactions.csv`); the originals are staged for deletion.
9. **[HIGH, VERIFIED]** "Pure GCN" vs HybridGCN in `baselines.py` confounds features (93 vs 165) with architecture.
10. **[MEDIUM, VERIFIED]** `detect_double_spending` is not a double-spend detector. `detect_double_tagging` ignores its time window. The peeling-chain implementation doesn't match its own docstring (`PEELING_CHAIN_MIN_LEN` is undefined).
11. **[MEDIUM, VERIFIED]** Dimension inconsistencies: `in_dim: 166` in config, "Local (94)" / "Full (166)" in ablation labels, 179 in external docs, versus 165 / 178 in code and data.
12. **[MEDIUM, VERIFIED]** `run_all_baselines` saves no checkpoints, configs, git hash or dataset hash. Std uses ddof = 0. Defaults are 2 seeds (CLI) versus 5 (config).
13. **[MEDIUM, VERIFIED]** `full_training.py` cannot run (SyntaxError on lines 1–2) and writes outside the repo.
14. **[MEDIUM, VERIFIED]** The docs overclaim:
    - "court-admissible" (README, EXPLAINABILITY);
    - "methodologically sound, strictly leakage-resistant" (AUDIT_REPORT);
    - "ACCEPTED, 0 failed tests" (FINAL_VERIFICATION_REPORT);
    - `src/loss.py` cited but absent;
    - "Directed Hybrid GCN" used as the label for E2/E4.
15. **[LOW, VERIFIED]** `temporal_split.py` defines `set_seed` before its imports (it works at call time, but it is fragile). There are duplicate extractors (`hybrid_feature_extractor.py` vs `src/feature_extractor.py`), dead code after a `return` in `run_heuristics` and `compute_forensic_flags`, and an unused `config.model.*` (hidden_dim, dropout, loss type and α are hard-coded in `baselines.py`).
16. **[LOW, INFERRED]** IG uses a zero baseline in standardized space (= the training-mean transaction). That is defensible, but it should be stated, and IG faithfulness has not been evaluated on a trained model.

---

## N. Research Limitations

1. **Elliptic cannot test the forensic-indicator hypothesis.** The features are anonymized and there are no addresses, values or outpoints. Any "165 + 13" experiment on Elliptic needs a different forensic signal source, or the hypothesis must be re-scoped (VERIFIED by schema).
2. **Mode B has no ground truth.** Heuristic flags are not labels. Performance claims there would need an external labelled source, for example known-entity or sanction-list addresses, plus a temporally ordered raw dataset (INFERRED).
3. **Intra-timestep granularity:** about 2-week snapshots allow same-window lookahead that no code change can remove (INFERRED).
4. **Aggregated features already encode one-hop structure.** "Does the graph help?" must be answered with the local-only (93) arms as the primary evidence (INFERRED; REPORTED in the Weber paper).
5. **Known Elliptic distribution shift:** illicit activity collapses after the dark-market shutdown around timestep 43, as reported in the Elliptic literature (REPORTED, not re-verified here). Per-timestep test metrics are essential.
6. **Small Mode B datasets** (200 / 1,000 rows), with row order as the clock (VERIFIED).
7. **Novelty:** there has been no literature review in the repository. Dual-encoder fusion on Elliptic and directed GCNs on Elliptic have prior art (INFERRED). No superiority or novelty claims should be made yet.
8. **Heuristic flags are not proof of crime.** Every detector needs explicit FP discussion.

---

## O. Prioritized Next Steps

The proposed order. Nothing here is implemented; each step awaits your authorization.

1. **Protect the data first.** Unstage the deletions or restore the BTC CSVs from HEAD; quarantine or neutralize `scripts/cleanup_artifacts.py`; add `data/` and `*.zip` to `.gitignore`; record the dataset MD5 in the docs.
2. **Mark invalid results.** Add a provenance/validity notice to `reports/experimental_results.md`, the documentation §7.4, the E1–E6 run directory, `AUDIT_REPORT.md` and `FINAL_VERIFICATION_REPORT.md`. Keep the files themselves.
3. **Fix the E1–E6 protocol** in a *new* script. Don't overwrite the old run: use mask-based loss, val-only selection and threshold, test-only metrics, and a full control grid (MLP-93, MLP-165, SparseGCN-93, SparseGCN-165, HybridGCN-165, DirectedHybridGCN-165, each with symmetric and directed adjacency), on the shared `baselines.py` code path.
4. **Production leakage tests:** check that perturbing val/test labels and future-timestep features or edges leaves `train_eval_hybrid_gcn`'s training trajectory and earlier-timestep predictions bit-identical. Add a runtime assertion that edges are intra-timestep, or apply per-timestep filtering explicitly.
5. **Experiment logging:** a config snapshot, git hash, dataset hash, seeds, per-epoch val curves, checkpoints, per-timestep test metrics, mean ± sample std over ≥5 seeds, and a paired significance test.
6. **Re-scope the 178-D path.** Retire the edge-as-transaction fallback. Either drop the "forensic extensions on Elliptic" claim, or derive *Elliptic-valid* structural indicators from the tx graph only (in/out degree, fan-in/fan-out, chain-shape on tx→tx edges), each with a causal definition.
7. **Separate Mode B outputs** (`output/mode_a/`, `output/mode_b/`) and make Mode B training non-circular (exclude the risk score and its constituent flags from the inputs, or frame it as rule distillation).
8. **Detector hardening:** structured evidence objects; positive, negative and FP tests for every detector; fix peeling (multi-hop, value carry-forward, minimum length); rename the double-spend function and mark it unavailable; fix or remove double-tagging; produce causal (prefix-only) variants of DSU, dust and peel for any ML use.
9. **Dimension and terminology consolidation:** a single source of truth (165 / 93 / 72 / 29 / 178), with `in_dim: 166` and the "Local (94)" labels corrected and the 179 reference retired.
10. **Documentation rewrite** to match the verified state, without overclaims ("court-admissible" etc.).

**Recommended next milestone: "M1, a Valid Mode A Baseline".** Steps 1–5: protect the data, flag invalid results, add production-level leakage tests, then run the corrected multi-seed comparison (MLP / SparseGCN / HybridGCN with feature-matched controls) on the real Elliptic data with full provenance logging. Until M1 exists, the thesis has no defensible quantitative result.
