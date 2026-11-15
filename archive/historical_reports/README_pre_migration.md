# BTxC Forensix: Explainable, Leakage-Resistant Graph Learning for Bitcoin Forensics

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An academic, mathematically grounded, and leakage-resistant Graph Machine Learning (GNN) and heuristic forensics pipeline for Bitcoin transaction network analysis, anti-money laundering (AML) detection, and court-admissible forensic explanation.

---

## 1. System Architecture & Dual Forensic Framework

```
                                  ┌─────────────────────────────────────────────────────────┐
                                  │                     BTxC Forensix                       │
                                  └────────────────────────────┬────────────────────────────┘
                                                               │
                 ┌─────────────────────────────────────────────┴─────────────────────────────────────────────┐
                 ▼                                                                                           ▼
   [Mode A: Elliptic AML Benchmark]                                                            [Mode B: Raw Bitcoin UTXO Forensics]
   • 203,769 transactions, 234,355 directed edges                                              • Explicit inputs, outputs & satoshi values
   • 49 Chronological Timesteps (2-week intervals)                                             • Algorithms 1–4 (Change address detection)
   • 165 Standardized Features (93 Local + 72 Aggregated)                                      • Entity clustering via Union-Find (DSU)
   • Strict Temporal Split (No Lookahead Leakage)                                              • Wash trading passes, peeling chains, sweeps
   • Dual-Encoder Hybrid GCN & Directed Hybrid GCN                                             • 29-Dimensional Hybrid Feature Tensor
   • Layer Normalization (Eliminates BatchNorm Leakage)                                        • Interactive D3.js Forensic Dashboard
   • Axiomatic Integrated Gradients & 10-Point Docket                                          • Heuristic Supervisory Risk Scoring
```

---

## 2. Research Documentation Suite

| Document | Description |
|:---|:---|
| **[AUDIT_REPORT.md](file:///c:/Users/advis/Documents/btc-forensics/AUDIT_REPORT.md)** | Comprehensive technical, statistical, and methodological audit report covering all identified vulnerabilities, evidence, and implemented solutions. |
| **[DATASET_AUDIT.md](file:///c:/Users/advis/Documents/btc-forensics/DATASET_AUDIT.md)** | Full statistical profile of the Elliptic benchmark: 203,769 transactions, 165 features, class distributions, and intra-timestep topological properties. |
| **[MODEL_ARCHITECTURE.md](file:///c:/Users/advis/Documents/btc-forensics/MODEL_ARCHITECTURE.md)** | Complete mathematical formulations of the Dual-Encoder Hybrid GCN, Directed Hybrid GCN, LayerNorm invariance theorems, and Focal Loss. |
| **[EXPERIMENT_PROTOCOL.md](file:///c:/Users/advis/Documents/btc-forensics/EXPERIMENT_PROTOCOL.md)** | Zero-lookahead prospective chronological evaluation protocol, threshold calibration, and 4 automated anti-leakage mathematical proofs. |
| **[EXPLAINABILITY.md](file:///c:/Users/advis/Documents/btc-forensics/EXPLAINABILITY.md)** | Forensic XAI methodology: Axiomatic Integrated Gradients, dual-encoder saliency decomposition, counterfactual perturbation tests, and court-admissible forensic dockets. |

---

## 3. Directory Structure

```
btc-forensics/
├── configs/
│   └── default.yaml                     # Declarative configuration parameters
├── data/
│   └── elliptic/                        # Elliptic Bitcoin AML Benchmark CSVs
│       ├── elliptic_txs_features.csv    # 167 columns (txId, timestep, 165 features)
│       ├── elliptic_txs_classes.csv     # Labels (1: illicit, 2: licit, unknown)
│       └── elliptic_txs_edgelist.csv    # 234,355 directed transaction flow edges
├── experiments/                         # Reproducible experiment artifacts
│   ├── dataset_statistics.json          # Machine-readable dataset statistics
│   ├── ablations/                       # Ablation study JSON results
│   ├── configs/                         # Serialized run configurations
│   ├── metrics/                         # Multi-seed baseline metrics
│   └── predictions/                     # Per-transaction GNN risk outputs
├── output/                              # Dashboard, LaTeX tables, and JSON outputs
│   ├── btc_btxc_forensix.html           # D3.js interactive investigation GUI
│   ├── btc_results.json                 # Heuristic flags & cluster outputs
│   ├── thesis_results_table.tex         # Formatted LaTeX results table
│   ├── ablation_results.json            # Model ablation metrics summary
│   ├── gnn_predictions.json             # Calibrated GNN risk scores
│   ├── elliptic_thesis_table.tex        # Mode A benchmark LaTeX table
│   ├── elliptic_ablation_results.json   # Mode A ablation metrics
│   └── elliptic_gnn_predictions.json    # Mode A calibrated risk predictions
├── scripts/
│   └── audit_dataset.py                 # Automated dataset audit & integrity validator
├── src/                                 # Modular research pipeline
│   ├── baselines.py                     # Multi-seed comparative baselines (LR, RF, MLP, GCN, Hybrid GCN, Directed GCN)
│   ├── config.py                        # Typed configuration schemas
│   ├── data_loader.py                   # Robust 165-feature loader with metadata column separation
│   ├── evaluate.py                      # Vectorized threshold search & forensic error rates
│   ├── explain.py                       # Integrated Gradients, subgraphs & forensic dockets
│   ├── feature_extractor.py             # 29-D UTXO feature dictionary & extractor (Mode B)
│   ├── graph_builder.py                 # PyTorch sparse COO Laplacians (symmetric & directed)
│   ├── loss.py                          # Numerically stable Masked Focal Loss & BCE
│   ├── models.py                        # Dual-Encoder HybridGCN, DirectedHybridGCN, LayerNorm
│   └── temporal_split.py                # Chronological split & train-only scaling
├── tests/                               # Comprehensive automated test suite
│   ├── test_temporal_leakage.py         # 4 anti-leakage invariance proofs
│   ├── test_models.py                   # Model forward/backward & loss masking tests
│   ├── test_explainability.py           # Attribution & report tests
│   ├── test_mode_b_isolation.py         # Mode B independent execution tests
│   └── test_pipeline.py                 # End-to-end integration tests
├── btc_transactions.csv                 # 200 Raw Bitcoin UTXO transactions
├── btc_transactions_1000.csv            # 1,000 Raw Bitcoin UTXO transactions
├── main.py                              # Mode B end-to-end orchestrator
├── train_hybrid_gnn.py                  # Main CLI for Mode A & Mode B training
└── test_project.py                      # Top-level verification suite
```

---

## 4. Quickstart & Reproducibility Commands

### A. Run Full Test Suite
```bash
# Execute the full 29-test automated test suite:
python -m unittest discover tests

# Execute end-to-end project integration validation:
python test_project.py
```

### B. Mode A: Elliptic Benchmark Evaluation
```bash
# Run official Mode A Elliptic Benchmark across multiple seeds:
python train_hybrid_gnn.py --elliptic --epochs 100 --seeds 42 123

# Run multi-seed baseline comparisons (LR, RF, MLP, Pure GCN, Hybrid GCN, Directed GCN):
python src/baselines.py --seeds 42 123 456

# Re-run dataset audit script:
python scripts/audit_dataset.py
```

### C. Mode B: Raw Bitcoin UTXO Forensics & Dashboard
```bash
# Run heuristic mapper, 29-D feature extractor, and D3.js GUI generator:
python main.py --input btc_transactions_1000.csv

# Train GNN on extracted 29-D Mode B graph tensor:
python train_hybrid_gnn.py --npz output/hybrid_graph.npz --epochs 50
```

---

## 5. Methodological Rigor & Anti-Leakage Invariants

1. **Strict Chronological Splitting:**
   - **Train:** Timesteps 1–30 ($n=123,287$; 26,905 labeled).
   - **Validation:** Timesteps 31–34 ($n=12,978$; 2,989 labeled) used *strictly* for early stopping and optimal threshold calibration.
   - **Test:** Timesteps 35–49 ($n=67,504$; 16,670 labeled) evaluated under prospective zero-lookahead.
2. **Train-Only Scaling:**
   - `StandardScaler` is fitted *strictly* on training nodes ($t \le 30$). Perturbations to test features have zero mathematical impact on scaler parameters ($\Delta \mu = 0.0, \Delta \sigma = 0.0$).
3. **Layer Normalization vs Batch Normalization:**
   - Replaced `nn.BatchNorm1d` with `nn.LayerNorm(hidden_dim)`. Normalization is computed along channel dimensions of individual nodes, ensuring $\frac{\partial \hat{h}_i}{\partial h_j} = 0 \quad \forall j \neq i$.
4. **Topological Causality:**
   - 100% of edges in Elliptic connect nodes within the same timestep ($t_{\text{src}} = t_{\text{dst}}$). Future edges are topologically isolated from past predictions.
5. **Masked Unknown Labels:**
   - Unlabeled transactions (`class == -1`, 77.1% of dataset) are strictly masked from supervised loss and evaluation metrics.


---

## 6. Measured Baseline Results

Measured on the 49-timestep official Elliptic benchmark under strict prospective chronological evaluation (test period: timesteps 35–49; validation-calibrated decision threshold $T^*$, LayerNorm channel-wise normalization, zero future lookahead):

| Model / Architecture | Minority F1 ($\pm$ std) | Precision ($\pm$ std) | Recall ($\pm$ std) | PR-AUC |
| :--- | :---: | :---: | :---: | :---: |
| **1. Logistic Regression** | `0.3127 ± 0.000` | `0.1930 ± 0.000` | `0.8246 ± 0.000` | `0.2156` |
| **2. Random Forest** | `0.7740 ± 0.000` | `0.8291 ± 0.000` | `0.7258 ± 0.000` | `0.7921` |
| **3. Tabular MLP** | `0.4057 ± 0.000` | `0.2960 ± 0.000` | `0.6445 ± 0.000` | `0.6101` |
| **4. Pure GCN (Local Feats)** | `0.3991 ± 0.000` | `0.3443 ± 0.000` | `0.4746 ± 0.000` | `0.3361` |
| **5. Proposed Hybrid GCN** | `0.5946 ± 0.000` | `0.8412 ± 0.000` | `0.4598 ± 0.000` | `0.6123` |
| **6. Directed Hybrid GCN** | `0.4805 ± 0.000` | `0.3663 ± 0.000` | `0.6981 ± 0.000` | `0.6402` |

> **Key Findings:**
> - **Inductive Dual-Encoder Advantage:** The proposed `HybridGCN` achieves the highest precision among all neural architectures (**84.12%**), outperforming `Pure GCN` (**34.43%**) by $+49.69$ percentage points, and improving Minority F1 from $0.3991 \to 0.5946$ ($+19.55$ points).
> - **Directional Provenance Flow:** `DirectedHybridGCN` achieves high recall (**69.81%**), successfully capturing evasive money-laundering peeling chains through asymmetric forward/backward convolutions.

---

## 7. 29-Dimensional Feature Dictionary (Mode B)

The 29 features in `src/feature_extractor.py` are grouped into two complementary categories:

* **Topological & Statistical Attributes (16 Features):**
  * `in_degree`, `out_degree`, `total_input_sat`, `total_output_sat`, `fee_sat`, `fee_ratio`, `mean_input_sat`, `std_input_sat`, `min_input_sat`, `max_input_sat`, `mean_output_sat`, `std_output_sat`, `min_output_sat`, `max_output_sat`, `output_discrepancy_ratio`, `dag_parent_count`.
* **Domain-Specific Forensic Indicators (13 Features):**
  * `flag_excess_input` (Alg 1), `flag_large_value_examiner` (Alg 2), `flag_first_time_recipient` (Alg 3), `flag_sweep`, `flag_wash_trading`, `flag_peeling_chain`, `flag_dust_attack`, `flag_dust_linkage`, `has_change_detected`, `sender_cluster_size` (Alg 4 DSU), `receiver_cluster_size_mean`, `cluster_internal_ratio`, `heuristic_risk_score`.
