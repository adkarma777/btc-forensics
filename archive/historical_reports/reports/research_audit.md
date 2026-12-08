# Research Audit Report: BTxC Forensix Hybrid GCN Pipeline

**Project:** BTxC Forensix — Hybrid Graph Machine Learning Framework for Bitcoin Forensics and AML  
**Date of Audit:** October 26, 2026  
**Auditor:** Senior ML Engineer & Blockchain Forensics Researcher  
**Scope:** Complete Codebase (`src/`, `data/`, `experiments/`, `output/`, root orchestrators, tests, and documentation)

---

## 1. Executive Summary & Research Hypothesis

The research project proposes a **Hybrid Graph Convolutional Network (Hybrid GCN)** for Bitcoin Anti-Money Laundering (AML) transaction classification.

### The Stated Research Hypothesis
> *Combining domain-specific Bitcoin forensic features with transaction-graph context can improve the detection of illicit transactions compared with appropriately evaluated tabular ML and pure graph-learning baselines.*

### Core Findings of this Initial Audit
1. **The Core Framework is Functional:** The project successfully implements modular components in `src/` for data loading, temporal splitting, 29-dimensional feature extraction, sparse normalized graph Laplacians, Sparse GCN message-passing, Focal Loss, and basic explainability.
2. **Critical Scientific Finding (Suspiciously High Benchmark Scores):** In the 1,605-sample Elliptic fixture (`data/elliptic/`), tabular baselines (Logistic Regression, Random Forest, MLP) achieved F1 scores of `0.978 - 1.000` because the sampled dataset exhibits a strong linear feature separation between licit and illicit classes. When GNNs were evaluated on this fixture, they achieved lower F1 scores (`0.805 - 0.830`), directly challenging the hypothesis that GCNs strictly outperform tabular models on this specific sample.
3. **Graph Construction Inaccuracies:**
   - In raw Bitcoin mode (`tangle_heuristic_mapper.py`), `_derive_btc_parents` arbitrarily capped the number of parents at `2` (inherited from IOTA tangle rules), truncating true Bitcoin multi-input UTXO ancestry.
   - In `src/graph_builder.py`, graph propagation was made strictly symmetric ($A + A^T$), discarding the fundamental directional nature of Bitcoin fund flows (causal flow from upstream inputs to downstream outputs).
4. **Data Leakage & Evaluation Boundary Risks:**
   - In Mode B (`train_hybrid_gnn.py` on NPZ), ground-truth labels for training were synthesized directly from `heuristic_risk_score > 0.15`, which is a function of the heuristic features themselves. This creates severe circular target leakage in Mode B if not clearly demarcated as a heuristic proxy.
   - In Mode A (`src/baselines.py`), temporal filtering of edges was applied, but directional operators ($A_{in}$, $A_{out}$) were not implemented to preserve directed temporal flow.
5. **No Existing Direction-Aware GCN:** The project lacked a directed graph message-passing operator to compare against the symmetric GCN.

---

## 2. Dataset Inventory & Schemas

| Dataset / File | Rows / Samples | Columns / Dim | Role & Pipeline Mode | Verified Schema / Integrity |
|---|---|---|---|---|
| `data/elliptic/elliptic_txs_features.csv` | 1,605 | 168 (txId, timestep, 166 features) | Mode A Benchmark | 0 NaNs, 0 Infs. Covers 49 timesteps (26-40 nodes/ts). |
| `data/elliptic/elliptic_txs_classes.csv` | 1,605 | 2 (`txId`, `class`) | Mode A Labels | 971 licit (class 2), 159 illicit (class 1), 475 unknown. 0 duplicates. |
| `data/elliptic/elliptic_txs_edgelist.csv` | 1,598 | 2 (`txId1`, `txId2`) | Mode A Edges | Directed transaction flow. All node IDs exist in features. |
| `btc_transactions_1000.csv` | 1,000 | 5 (`transaction_id`, `input_addresses`, `input_values`, `output_addresses`, `output_values`) | Mode B Raw UTXO | Raw Bitcoin mainnet transactions. Semicolon-delimited addresses & satoshis. |
| `btc_transactions.csv` | 200 | 5 (same as above) | Mode B Raw UTXO | 200-transaction test subset. |
| `output/hybrid_features.csv` | 200 / 981 | 29 | Mode B Extracted Features | 16 Raw + 13 Forensic features. |
| `output/hybrid_graph.npz` | 200 / 981 | Tensors | Mode B GNN Graph | `x_hybrid`, `x_raw`, `x_forensic`, `edge_index`, `risk_scores`. |

---

## 3. Audited Architecture & Pipeline Components

```
Mode A (Elliptic Benchmark):
  CSV Ingestion -> load_elliptic_dataset() -> create_temporal_splits() -> build_sparse_normalized_laplacian() -> SparseGCN / Baselines -> Focal Loss -> Threshold Tuning -> Evaluation

Mode B (Raw Bitcoin Forensics):
  CSV Ingestion -> load_transactions_csv() -> Heuristics (Alg 1-3) + DSU Clustering (Alg 4) -> Anomaly Engines (Sweep, Wash, Dust) -> extract_hybrid_dataset_from_raw() -> 29-D Tensor & NPZ -> GNN Training & D3.js Visualization
```

---

## 4. Feature Definitions & Audit (29-D Feature Space)

### Group A: Raw Topological & Statistical Attributes (16 Features)
* `in_degree`, `out_degree`: Count of input UTXOs and output destinations.
* `total_input_sat`, `total_output_sat`: Satoshi volume consumed and distributed.
* `fee_sat`, `fee_ratio`: Miner fee and proportion of input value.
* `mean_input_sat`, `std_input_sat`, `min_input_sat`, `max_input_sat`: Input distribution moments.
* `mean_output_sat`, `std_output_sat`, `min_output_sat`, `max_output_sat`: Output distribution moments.
* `output_discrepancy_ratio`: Normalized spread between dominant output and remaining outputs.
* `dag_parent_count`: Number of direct ancestor transactions.

### Group B: Domain-Specific Forensic Features (13 Features)
* `flag_excess_input`: Output < min(inputs) change indicator (Algorithm 1).
* `flag_large_value_examiner`: Dominant output > 85% change indicator with address reuse filter (Algorithm 2).
* `flag_first_time_recipient`: Brand-new network address change indicator (Algorithm 3).
* `flag_sweep`: Multi-input to single-output consolidation predicate.
* `flag_wash_trading`: Multi-output self-transfer within sender's DSU cluster.
* `flag_peeling_chain`: Sequential change forwarding predicate.
* `flag_dust_attack`: Sub-economic distribution indicator (Gaussian statistical model).
* `flag_dust_linkage`: Subsequent co-spending of dust output (victim unmasking).
* `has_change_detected`: Composite change detection indicator.
* `sender_cluster_size`: Disjoint Set Union (DSU) size of sender entity.
* `receiver_cluster_size_mean`: Average cluster size of recipient entities.
* `cluster_internal_ratio`: Proportion of outputs looping back into the sender's entity.
* `heuristic_risk_score`: Weighted composite heuristic score $[0, 1]$.

---

## 5. Comprehensive Audit Findings: Bugs, Risks & Scientific Limitations

### Category 1: Confirmed Bugs
1. **[CONFIRMED BUG] Arbitrary 2-Parent Cap in Bitcoin UTXO Ancestry:**
   - *File:* `tangle_heuristic_mapper.py` (lines 439-440).
   - *Issue:* `_derive_btc_parents` breaks loop after finding 2 parents (`if len(parents) >= 2: break`). This was copied from IOTA Tangle rules where transactions have exactly 2 parents. In Bitcoin, a transaction can have any number of inputs consuming prior transactions. Capping at 2 destroys graph topology for complex consolidations and sweeps.
   - *Remediation:* Remove the artificial cap or make it configurable (`max_parents=None`).
2. **[CONFIRMED BUG] Syntax Warnings from Unescaped LaTeX Backslashes in Docstrings:**
   - *Files:* `src/models.py` (lines 26, 143), `src/graph_builder.py` (line 33).
   - *Issue:* Invalid escape sequences `\h`, `\g`, triggering Python 3.12+ `SyntaxWarning`.
   - *Remediation:* Mark docstrings as raw strings (`r"""..."""`).
3. **[CONFIRMED BUG] Undefined Behavior in FocalLoss on Unlabeled Targets:**
   - *File:* `src/models.py`.
   - *Issue:* If targets contain `-1` (unknown), `F.cross_entropy` errors out or produces negative index calculations. While masking is performed in the training loop, `FocalLoss` should gracefully support `ignore_index=-1` for robustness.
   - *Remediation:* Add `ignore_index=-1` to `FocalLoss`.

### Category 2: Potential Bugs Requiring Verification
1. **[POTENTIAL BUG] Symmetric Adjacency Operator Distorts Directed Fund Flow:**
   - *File:* `src/graph_builder.py`.
   - *Issue:* Bitcoin transactions move value forward in time. When `symmetric_propagation=True`, the graph convolution treats edges as undirected, allowing downstream future nodes to back-propagate information upstream into past nodes within the same time window.
   - *Remediation:* Implement separate normalized incoming ($A_{in}$) and outgoing ($A_{out}$) operators, and build a `DirectedSparseGCN` architecture to benchmark against the symmetric GCN.
2. **[POTENTIAL BUG] Circular Target Leakage in Mode B Synthetic Training:**
   - *File:* `train_hybrid_gnn.py` (lines 115-116).
   - *Issue:* In raw Bitcoin mode, `labels = (risk_scores > 0.15).astype(np.int64)`. Because `risk_scores` is computed directly from the 13 forensic features, training a supervised GCN to predict `labels` from `x_forensic` is partially circular.
   - *Remediation:* Explicitly document this in Mode B, benchmark unsupervised anomaly scoring or label-free reconstruction, and separate the Elliptic benchmark (real ground truth) from Mode B (heuristic exploration).

### Category 3: Scientific Limitations
1. **[SCIENTIFIC LIMITATION] Elliptic Fixture Sample Linear Separability:**
   - *File:* `data/elliptic/elliptic_txs_features.csv`.
   - *Issue:* The 1,605-sample fixture in `data/elliptic/` has a massive artificial mean shift between illicit (class 1, mean ~ 1.5) and licit (class 2, mean ~ 0.0). Linear models like Logistic Regression achieve F1 = 1.000 on test timesteps 35-49. Consequently, graph neural networks (F1 ~ 0.830) appear worse than simple linear regression on this specific fixture.
   - *Scientific Impact:* The central research claim that Hybrid GCN outperforms tabular baselines is **NOT supported on this 1,605-node sample**. This must be reported transparently and analyzed rather than hidden.
2. **[SCIENTIFIC LIMITATION] Absence of Ground-Truth Labels in Mode B:**
   - Real raw Bitcoin transactions from the public blockchain do not come with ground-truth law enforcement labels. Calling heuristic flags "illicit transactions" is scientifically invalid; they must be termed "suspicious structural patterns" or "heuristic alerts".

### Category 4: Improvement Opportunities
1. **[IMPROVEMENT] Directed Message Passing GCN:**
   - Implement `DirectedSparseGCN` with dual message-passing channels:
     $$H^{(l+1)} = \text{ReLU}\left( \hat{A}_{\text{in}} H^{(l)} W_{\text{in}}^{(l)} + \hat{A}_{\text{out}} H^{(l)} W_{\text{out}}^{(l)} \right)$$
2. **[IMPROVEMENT] Empirical Explanation Verification:**
   - Augment gradient saliency in `src/explain.py` with feature perturbation/ablation testing to verify whether removing high-saliency features actually drops predicted risk scores.
3. **[IMPROVEMENT] Rigorous Multi-Seed Ablation Suite:**
   - Run complete multi-seed ablations across Tabular RF, Pure GCN, Forensic GCN, Symmetric Hybrid GCN, and Directed Hybrid GCN under identical evaluation conditions.

---

## 6. Prioritized Remediation Plan

* **Priority 1 (Graph Correctness & Direction):**
  1. Fix the arbitrary 2-parent cap in `tangle_heuristic_mapper.py` and `_derive_btc_parents`.
  2. Implement directed adjacency builders (`build_directed_sparse_laplacians`) in `src/graph_builder.py` providing normalized $A_{\text{in}}$ and $A_{\text{out}}$.
  3. Implement `DirectedSparseGCN` in `src/models.py`.
* **Priority 2 (Code Health & Loss Stability):**
  1. Fix LaTeX docstrings to raw strings in `src/models.py` and `src/graph_builder.py`.
  2. Add `ignore_index=-1` to `FocalLoss`.
* **Priority 3 (Unit Tests):**
  1. Add tests in `tests/test_pipeline.py` verifying parent-to-child direction, output-spend mapping, no unintended self-loops, directed Laplacian normalization, and `DirectedSparseGCN` forward/backward passes.
* **Priority 4 (Experiments & Benchmarking):**
  1. Execute comparative baselines with identical partitions, random seeds, and threshold tuning across Tabular RF, Pure GCN, Symmetric Hybrid GCN, and Directed Hybrid GCN.
  2. Document the exact findings in `reports/experimental_results.md`.
* **Priority 5 (Documentation & Audits):**
  1. Complete `reports/feature_audit.md`, `reports/leakage_audit.md`, and `reports/limitations_and_future_work.md`.
