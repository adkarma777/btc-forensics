# CLAUDE.md
**Project:** BTxC Forensix  
**Research Focus:** Explainable, Leakage-Resistant Graph Learning for Bitcoin Transaction Forensics  

---

## 1. System Overview

BTxC Forensix is a dual-subsystem Bitcoin transaction forensics and graph machine learning framework:

- **Mode A (Benchmark Graph ML):** Explores the canonical **Elliptic Bitcoin AML Benchmark** (203,769 transactions, 234,355 directed edges, 49 timesteps). Implements leakage-resistant temporal splitting, Inductive Dual-Encoder GNNs (`HybridGCN`), Directed GNNs (`DirectedHybridGCN`), Layer Normalization, Focal Loss, and axiomatic Integrated Gradients explainability.
- **Mode B (Raw Bitcoin UTXO Forensics):** Analyzes raw UTXO transactions (`btc_transactions.csv`), applying Algorithms 1–4 for change address detection, Disjoint-Set Union (DSU) entity clustering, wash trading passes, 29-D forensic feature extraction, and D3.js interactive graph rendering.

---

## 2. Core Commands & Workflows

### Running Test Suites
```bash
# Run full unit and anti-leakage test suite (29 tests)
python -m unittest discover tests

# Run end-to-end integration and artifact verification
python test_project.py
```

### Mode A: Elliptic Benchmark Graph ML
```bash
# Run official Mode A Elliptic Benchmark across multiple seeds:
python train_hybrid_gnn.py --elliptic --epochs 100 --seeds 42 123

# Run baseline comparisons:
python src/baselines.py --seeds 42 123 456

# Audit dataset integrity and generate statistics JSON:
python scripts/audit_dataset.py
```

### Mode B: Raw Bitcoin UTXO Heuristics & GUI
```bash
# Run UTXO heuristics, DSU clustering, and D3.js visualization:
python main.py --input btc_transactions.csv

# Train GNN on extracted 29-D Mode B graph tensor:
python train_hybrid_gnn.py --npz output/hybrid_graph.npz --epochs 50
```

---

## 3. Architecture & Key Modules

```
btc-forensics/
├── src/
│   ├── models.py           # Dual-Encoder HybridGCN, DirectedHybridGCN, SparseGCN, LayerNorm, FocalLoss
│   ├── temporal_split.py   # Strict chronological split (TS 1-30 train, 31-34 val, 35-49 test) & train-only scaling
│   ├── data_loader.py      # Robust 165-feature loader with metadata column separation and path fallback
│   ├── graph_builder.py    # PyTorch sparse COO Laplacians (symmetric & directed in/out flows)
│   ├── evaluate.py         # Vectorized threshold search on val set, forensic error rates (FPR, FNR, BACC)
│   ├── explain.py          # Axiomatic Integrated Gradients, subgraphs, perturbation tests, 10-point docket
│   ├── baselines.py        # Multi-seed comparative baselines (LR, RF, MLP, Pure GCN, Hybrid GCN, Directed GCN)
│   ├── config.py           # Typed application and training configuration schemas
│   └── feature_extractor.py # 29-D UTXO forensic and topological feature extractor (Mode B)
├── tests/
│   ├── test_temporal_leakage.py # Mathematical proofs for temporal mask, scaler, graph & LayerNorm isolation
│   ├── test_models.py           # Forward/backward gradient checks and masking invariants
│   ├── test_explainability.py   # Integrated Gradients, subgraphs, and court-admissible report validation
│   ├── test_mode_b_isolation.py # Mode B independent execution validation
│   └── test_pipeline.py         # End-to-end integration test suite
├── tangle_heuristic_mapper.py   # Algorithms 1-4, DSU clustering, wash trading pass (Mode B)
├── tangle_renderer.py           # Standalone D3.js interactive GUI renderer (Mode B)
├── train_hybrid_gnn.py          # Main CLI for Mode A & Mode B GNN training
└── test_project.py              # Verification suite covering all pipelines and output artifacts
```

---

## 4. Methodological Invariants (Do Not Violate)

1. **Strict Chronological Splitting:**
   - Train: Timesteps 1–30.
   - Validation: Timesteps 31–34 (Used *exclusively* for hyperparameter tuning & threshold calibration).
   - Test: Timesteps 35–49 (Zero lookahead; evaluated with fixed threshold $T^*$).
2. **Preprocessing Anti-Leakage:**
   - Feature scalers (`StandardScaler`) must be fitted *strictly* on training period nodes ($t \le 30$).
3. **Layer Normalization vs Batch Normalization:**
   - Do NOT use `nn.BatchNorm1d` on the full graph. Monolithic BatchNorm leaks future node statistics into past node representations. Always use `nn.LayerNorm(hidden_dim)`.
4. **165 Numerical Features:**
   - The feature CSV contains 167 columns: column 0 is `txId`, column 1 is `timestep`. Exactly 165 features (93 local, 72 aggregated) must be used as numerical inputs.
5. **Masking Unknown Nodes:**
   - Unknown transactions (`class == -1`) must never contribute to supervised cross-entropy or focal losses.
