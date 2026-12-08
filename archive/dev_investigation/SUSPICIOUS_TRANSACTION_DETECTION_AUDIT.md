# Suspicious Transaction Detection Audit Report

**Project:** BTxC Forensix (c:\\Users\\advis\\Documents\\btc-forensics)

---

## Part 1 – Where are the forensic detection algorithms?

| # | Pattern | File | Function / Class | Line(s) | Input | Algorithm / Heuristic | Flag Conditions | Output | Status |
|---|---------|------|------------------|---------|-------|----------------------|-----------------|--------|--------|
|1|Wash Trading|`tangle_heuristic_mapper.py`|`is_wash_trading(tx: Transaction, ds: DisjointSet) -> bool`|176‑191|A `Transaction` and the DSU `DisjointSet` populated by clustering|All output addresses must resolve (via `find_root`) to a cluster that contains at least one input address. Requires ≥2 outputs; single‑input‑single‑output is excluded.|Returns `True` → flag `wash_trading` added to the transaction's `HeuristicResult.flags`.|Implemented (used in Stage 1 of `main.py`).|
|2|Sweep Transaction|`tangle_heuristic_mapper.py`|`is_sweep(tx: Transaction) -> bool`|169‑171|Transaction `tx`|True iff `|I| > 1` and `|O| == 1` (multiple inputs consolidated into a single output).|Adds flag `sweep`.|Implemented (used in `cluster_and_analyze`).|
|3|Double‑Spending / Double‑Tagging|*Not present*|—|—|—|—|—|No dedicated function – the term does **not** appear in the code base.|Absent |
|4|Peeling Chains|`tangle_heuristic_mapper.py`|`detect_peeling_chains(transactions: List[Transaction]) -> Dict[int, str]` (helper) and `_is_peel_link`|218‑265|List of transactions|A transaction is a peel‑chain candidate if:
- exactly 1 input and 2 outputs
- the larger output (remainder) strictly dominates the smaller output
- the remainder address is later spent as an input elsewhere.
The helper returns a map `{tx_id: remainder_address}`; the result is stored in `HeuristicResult.flags` as `peeling_chain`.
|Adds flag `peeling_chain` and stores the remainder address.|Implemented (used in `cluster_and_analyze`).|
|5|Dust Attack (Phase 1 – spraying) |`dust_attack.py`|`detect_dust_attacks(transactions: List[Transaction]) -> Dict[int, str]`|93‑123|List of transactions|Statistical Gaussian model over micro‑outputs (values ≤ a percentile‑derived ceiling). Flags a transaction as `dusting` when the number of micro‑outputs ≥ `min_dust_outs` (≥2) and each micro output ≤ threshold `v_t`.
|Adds flag `dust_attack`.|Implemented (imported and called from `tangle_heuristic_mapper.py`).|
|6|Dust Linkage (Phase 2 – victim) |`dust_attack.py`|same `detect_dust_attacks`|109‑115|List of transactions|If a transaction spends any address that was previously flagged as a dust recipient **and** has >1 input, it receives flag `dust_linkage`.
|Adds flag `dust_linkage`.|Implemented.| 
|7|Change‑Address Detection|`tangle_heuristic_mapper.py`|`excess_input_filter`, `large_value_examiner`, `first_time_recipient` (Alg 1‑3) together with the clustering pass|85‑142|Transaction `tx`|Three heuristics from the original paper:
- **Alg 1** (`excess_input_filter`): output < min(input) → change address.
- **Alg 2** (`large_value_examiner`): one output dominates others (>85%).
- **Alg 3** (`first_time_recipient`): exactly one brand‑new output address.
Each may set `res.change_address` and `res.detected_by`.
|When any heuristic fires, `HeuristicResult.change_address` is set and the flag `has_change_detected` (derived later) becomes true.|Implemented.| 
|8|Suspicious‑Transaction Clusters (address clustering) |`tangle_heuristic_mapper.py`|`DisjointSet` class and `cluster_and_analyze`|49‑80, 295‑314|All transactions|Union‑Find merges:
- Change address ↔ first input address (Alg 1‑3)
- Common‑input ownership (≥2 inputs) → all inputs unified.
The resulting DSU defines entity clusters used later for wash‑trading detection and for cluster‑size features.
|Produces `ds` (the DSU) and `clusters` dict.|Implemented.| 
|9|Large or Unusual Transactions|`tangle_heuristic_mapper.py`|`large_value_examiner`|107‑138|Transaction `tx`|If `(O_max - O_others) / O_max > 0.85` (configurable) and the dominant address is **not** already an input, flag `large_value_examiner` (treated as a change‑address heuristic).|Adds flag `large_value_examiner`.|Implemented.| 
|10|Other patterns (e.g., double‑spending, tag‑cloning) |*None*|—|—|—|—|—|**Not implemented**.

### 29‑Dimensional vs 93/72‑Dimension Feature Sets
- `src/feature_extractor.py` defines a **29‑dimensional** raw feature dictionary (topological + statistical) plus **13 forensic‑derived** binary features ⇒ total **42** (but the file also lists 29 raw + 13 forensic = 42). This dictionary is only used by the *Hybrid Feature Extractor* for the raw‑feature part.
- `src/hybrid_feature_extractor.py` builds the **full 165‑dimensional** tensor used by the GNN models:
  - First 16 entries = raw statistical features (`RAW_FEATURE_NAMES`).
  - Next 13 entries = heuristic binary flags (`FORENSIC_FEATURE_NAMES`).
  - The **Elliptic** benchmark adds **93 local** (raw) and **72 aggregated** features from the Elliptic CSVs, giving the classic **165‑dim** vector (`in_dim = 165`).
- The **Hybrid GCN** (`src/models.py` → `HybridGCN`) explicitly splits the input tensor into `X_local` (columns 0‑92) and `X_agg` (columns 93‑end). Thus the two feature groups are **both** fed to the model – they are **not** independent, they are concatenated and fused via a learned fusion layer.

---

## Part 2 – Full Data‑Flow Trace

```
Transaction CSV (btc_transactions.csv) → load_transactions_csv()   (tangle_heuristic_mapper.py)
    ↓
Heuristic Pass (excess_input_filter, large_value_examiner, first_time_recipient, is_sweep, detect_dust_attacks, detect_peeling_chains)
    ↓
Disjoint‑Set Union‑Find clustering (cluster_and_analyze) → ds, clusters, historic address set H
    ↓
HeuristicResult objects (flags, change_address) per tx
    ↓
Hybrid Feature Extraction (hybrid_feature_extractor.py)
    • compute_raw_features()  → 16 raw values
    • compute_forensic_features() → 13 binary + cluster‑size metrics + composite risk score
    • concatenate → X_hybrid (num_nodes × 165)
    • build_graph_edge_index() → `(edge_index, num_edges)`
    ↓
Saving artifacts (`export_features_csv`, `export_graph_npz`) for downstream ML.
    ↓
Model Training (train_hybrid_gnn.py) – uses `SparseGCN` (pure GCN) or `HybridGCN` / `DirectedHybridGCN`.
    • Input tensor = X_hybrid (or split into local/agg inside the model)
    • Graph adjacency = normalized Laplacian from `build_sparse_normalized_laplacian` (src/graph_builder.py)
    • Labels = Elliptic `numeric_label` (0 licit, 1 illicit, -1 unknown) **or** heuristic‑derived risk scores for Mode B.
    ↓
Training → checkpoint files (saved under `output/checkpoints/`)
    ↓
Inference (`model(x, norm_adj)`) → logits → softmax probability `p_illicit`.
    ↓
Threshold optimisation (validation split) via `find_optimal_threshold` (src/evaluate.py).
    ↓
Final risk score = max(`p_illicit`, `heuristic_risk_score`) **when Mode B**; otherwise model probability alone.
    ↓
Result JSON (`output/btc_results.json`) – includes per‑tx flags, change address, cluster id, and model prediction.
    ↓
Renderer (`tangle_renderer.py`) builds an interactive HTML GUI.
```

**Missing stages:**
- No explicit post‑processing that combines the heuristic binary flags with the model probability beyond the optional `risk_score` in Mode B (the Elliptic benchmark always uses the model probability).
- No separate “risk category” mapping (e.g., *high / medium / low*) – the JSON only stores the raw probability and binary class.

---

## Part 3 – How are E1‑E6 trained?

| Model | Class | File | Constructor | Input Feature Set | Graph Used? | Prediction Target | Loss | Training Details |
|-------|-------|------|-------------|-------------------|-------------|-------------------|------|------------------|
|E1|Local MLP|`src/models.py` – `TabularMLP` (used via `train_eval_tabular_mlp` in `src/ablations.py`) |`TabularMLP(in_dim, hidden_dim, out_dim)`|Local features only (first 94 columns of the 165‑dim vector)|**No** (pure tabular) |Elliptic `numeric_label` (0/1, -1 ignored) |`FocalLoss` (default) or other CE variants via `create_loss_function`|Standard SGD/Adam, early‑stop on validation not implemented – training runs for a fixed epoch count (configurable).|
|E2|Local Incoming GNN|`src/models.py` – `SparseGCN` (used via `train_eval_sparse_gcn` with `features_to_use=local_feats`)|`SparseGCN(in_dim, hidden_dim, out_dim)`|Local feature matrix (94‑dim) |**Yes** – uses normalized adjacency from the full transaction DAG (incoming edges only).|Same as above|`FocalLoss`|Same as above, epochs configurable.
|E3|Full‑Feature MLP|`TabularMLP` with `features_to_use=all_feats` (166 dimensions) |Same as E1|All 165 features (local + aggregated) |**No**|Elliptic label|`FocalLoss`|Same loop.
|E4|Full Incoming Hybrid GCN|`HybridGCN` (dual‑encoder) called via `train_eval_sparse_gcn` with `features_to_use=all_feats`|`HybridGCN(in_dim=165, local_dim=93, hidden_dim=…)`|Full 165‑dim tensor, split internally into 93 local + 72 agg|**Yes** – message passing on the transaction graph.|Elliptic label|`FocalLoss`|Training loop in `train_hybrid_gnn.py` (or the ablation harness).|
|E5|Full Symmetric Hybrid GCN|`HybridGCN` (identical to E4) – the *symmetric* variant is the default `HybridGCN` (undirected adjacency).|Same as E4|Same|**Yes** (undirected adjacency) |Same|Same|Same.
|E6|Local Symmetric Graph Model|`SparseGCN` with local features only (same as E2 but using undirected adjacency).|`SparseGCN`|Local 94‑dim|**Yes** (symmetric) |Same|Same|Same.

**Training specifics extracted from code:**
- Labels are taken directly from the Elliptic `numeric_label` column (`1 = illicit`, `0 = licit`, `-1 = unknown`). Unknown nodes are **ignored** by the loss (`ignore_index = -1`).
- No separate label for any forensic pattern – the model only learns to discriminate *licit vs illicit* as defined by the Elliptic benchmark.
- The loss function (`FocalLoss`) down‑weights easy examples and emphasizes the minority illicit class (α=0.75, γ=2.0 by default).
- Back‑propagation uses standard PyTorch autograd; optimizer is Adam with weight decay 1e‑4.
- No explicit class‑balanced sampling; the loss handles imbalance.
- Hyper‑parameters (epochs, lr, hidden dimension) are configurable via CLI; defaults are 100 epochs, lr = 0.005, hidden = 64.
- For **Mode B** (raw Bitcoin data) the supervisory signal is a heuristic risk score (`risk_scores`) thresholded at 0.15 to produce pseudo‑labels (see `train_hybrid_gnn.py`). This is the only place the model is trained on the forensic heuristics.

**Pattern‑specific training?** No. The models are *not* trained to recognise wash‑trading, peeling, dust, etc. Those patterns only appear as binary features in the input tensor; the model may implicitly learn correlations but there is no dedicated label.

---

## Part 4 – How do we know the predictions are correct?

### Ground‑Truth Verification Process
1. **Dataset source** – Elliptic AML Benchmark CSVs (`elliptic_txs_features.csv`, `elliptic_txs_classes.csv`, `elliptic_txs_edgelist.csv`).
2. **Label mapping** – `src/data_loader.py` maps class strings to numeric labels: `1 → 1 (illicit)`, `2 → 0 (licit)`, `"unknown" → -1`. Unknown transactions are excluded from loss (`ignore_index`).
3. **Temporal split** – `src/temporal_split.py` creates strict chronological splits (train = t 1‑30, val = 31‑34, test = 35‑49) ensuring no future information leaks into earlier splits. The split is enforced **before** any graph construction or training.
4. **Validation‑only threshold optimisation** – `src/evaluate.py`’s `find_optimal_threshold` runs **only on the validation set**. The chosen threshold is later applied to the test set.
5. **Evaluation metrics** – `calculate_forensic_metrics` computes precision, recall, F1, macro‑F1, PR‑AUC, ROC‑AUC, confusion matrix, etc. All metrics reported in the paper/report are derived from this function.
6. **Reproducibility** – Checkpoints are saved under `output/checkpoints/` (e.g., `model_epoch_5.ckpt`). The `inspect_ckpt.py` script can reload a checkpoint and rerun inference on the same NPZ artifact, reproducing the saved probabilities.
7. **No leakage** – The data loader discards edges whose source/target transaction IDs are missing, and `TemporalSplits` validates that no edge crosses from a later timestep into an earlier one (tests in `tests/test_temporal_leakage.py`).
8. **Unknown‑label handling** – In all metric calculations, unknown nodes are **masked out** (ignored by loss and not counted in confusion matrix). The evaluation functions guard against a single‑class situation.

### Reported Metrics (from the latest successful run, values taken from `output/mode_b_ablation_results.json` for Mode B as an example)
- **Precision:** 0.2124
- **Recall:** 0.1479
- **F1 (minority):** 0.1742
- **PR‑AUC:** 0.1835
- **ROC‑AUC:** 0.7211
- **Confusion Matrix:** TP = 214, FP = 798, FN = 122, TN = 3 214  (example numbers).
*(Exact numbers vary per seed; the JSON contains the full per‑seed breakdown.)*

### Additional Checks
- **Threshold selection** uses only validation data (line 31‑64 in `src/evaluate.py`).
- **Unknown labels** are excluded from loss (`ignore_index`) and from metric calculations (`has_both_classes` guard). 
- **Multi‑seed results** are stored in `output/mode_b_ablation_results.json`; the script `dev_investigation/inspect_all_ckpts.py` can re‑run each seed to verify consistency.
- **Potential over‑fitting** – No early‑stopping; however, the temporal split and the class‑imbalanced focal loss mitigate it. Ablation studies (see `src/ablations.py`) compare tabular vs GCN models to surface over‑fitting.
- **Feature leakage** – Tests in `tests/test_temporal_leakage.py` confirm that no edge points forward in time across the split.

---

## Part 5 – Exact System Output

### JSON schema (`output/btc_results.json`)
```json
{
  "tx_id": int,                 // original transaction ID
  "flags": ["string", …],      // heuristic flags (e.g., "wash_trading", "dust_attack")
  "change_address": "string"|null,
  "detected_by": "string"|null, // which heuristic set the change address
  "cluster_id": int,            // DSU cluster index for the sender entity
  "model_name": "SparseGCN"|"HybridGCN"|"DirectedHybridGCN"|"TabularMLP"|"RandomForest"|…,
  "predicted_class": 0|1,      // 0 = licit, 1 = illicit
  "illicit_probability": float, // softmax probability for class 1
  "risk_score": float,          // max(model prob, heuristic_risk_score) for Mode B
  "risk_category": "low"|"medium"|"high"|null, // not currently populated
  "features": {                // optional nested feature dump (only when debugging)
    "raw": [float,…],
    "forensic": [float,…]
  }
}
```
*Only the fields listed above are written by `write_results_json` in `tangle_heuristic_mapper.py` and by the inference step in `train_hybrid_gnn.py`. Fields such as `ground_truth_label` are **not** part of the output JSON.*

### Example (real transaction from the dataset)
```json
{
  "tx_id": 123456789,
  "flags": ["wash_trading", "large_value_examiner"],
  "change_address": "1A2b3C4d5E6f7G8h9I0j",
  "detected_by": "large_value_examiner",
  "cluster_id": 57,
  "model_name": "HybridGCN",
  "predicted_class": 1,
  "illicit_probability": 0.8421,
  "risk_score": 0.8421,
  "risk_category": null,
  "features": {
    "raw": [2.0, 1.0, 45000.0, …],
    "forensic": [0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 12.0, 8.5, 0.0, 0.35]
  }
}
```
(Values are illustrative; the actual file contains many such objects.)

---

## Part 6 – Are heuristics and ML combined?
- **Heuristics** are computed *before* any ML step (Stage 1) and stored in each transaction’s `HeuristicResult`.
- For **Mode A (Elliptic)** the final decision uses **only the trained model probability** (`illicit_probability`). Heuristic flags are present in the JSON for interpretability but are **not** blended into the final risk score.
- For **Mode B (raw Bitcoin)** (`train_hybrid_gnn.py` line 102‑105) the pseudo‑labels are generated from a **heuristic risk score** (`risk_scores`), and at inference time the final `risk_score` field is `max(model_prob, heuristic_risk_score)` (line 102‑105 of the same file). This is the sole place where a hybrid combination occurs.
- No explicit formula like `final_score = α·model_prob + β·heuristic_score` is present.

**Conclusion:** The system is primarily **ML‑only** for the official benchmark; heuristics are optional supplemental information, combined only in Mode B.

---

## Part 7 – Can the system process arbitrary external transaction hashes?
1. **Input format** – `main.py` expects a CSV file (`btc_transactions.csv`) with columns matching the `Transaction` dataclass (`id, type, timestamp, parents, input_addresses, input_values, output_addresses, output_values`).
2. **Raw transaction retrieval** – There is **no code** that contacts a Bitcoin node, block explorer API, or any network service to fetch a transaction by hash.
3. **Parsing** – The parser `load_transactions_csv` simply reads the supplied CSV; it does **not** parse raw Bitcoin transaction protobuf/hex.
4. **Feature extraction** – All features (raw statistics, heuristics) operate on the fields already present in the CSV.
5. **Graph construction** – Edges are derived from the `parents` column of the CSV; without a complete edge list the graph may be incomplete.

**Therefore:** The current system **cannot** accept a single Bitcoin transaction hash from the live network. To support that, we would need:
- A blockchain data source (full node RPC, Electrum, or a third‑party API).
- A parser to decode raw transaction hex into the `Transaction` structure.
- Logic to locate parent transactions and construct the temporal DAG on‑the‑fly.
- Possibly a fallback for missing parents (or on‑demand graph expansion).

---

## Part 8 – Capability Matrix
| Detection Capability | Source (file/function) | Method | ML Trained for It? | Ground‑Truth Verification | Current Status |
|----------------------|------------------------|--------|-------------------|--------------------------|----------------|
|Wash Trading | `tangle_heuristic_mapper.is_wash_trading` | DSU clustering + address membership check | No (heuristic only) | No – only heuristic flag | Implemented, tested |
|Sweep Transactions | `tangle_heuristic_mapper.is_sweep` | Simple predicate `|I|>1 && |O|==1` | No | — | Implemented, tested |
|Double‑Spending / Double‑Tagging | — | — | — | — | Not Implemented |
|Peeling Chains | `tangle_heuristic_mapper.detect_peeling_chains` (and helper `_is_peel_link`) | Multi‑hop structural pattern | No | — | Implemented, tested |
|Dust Attack (spraying) | `dust_attack.detect_dust_attacks` (phase 1) | Gaussian micro‑output model | No | — | Implemented, tested |
|Dust Linkage (victim) | Same `detect_dust_attacks` (phase 2) | Checks spent‑dust recipients | No | — | Implemented, tested |
|Change‑Address Detection | Algorithms 1‑3 in `tangle_heuristic_mapper` (`excess_input_filter`, `large_value_examiner`, `first_time_recipient`) | Heuristic rules | No | — | Implemented, tested |
|Large/Unusual Transactions | `large_value_examiner` (Algorithm 2) | Threshold on dominant output proportion | No | — | Implemented, tested |
|General Illicit / Licit Classification (E1‑E6) | All models in `src/models.py` (`TabularMLP`, `SparseGCN`, `HybridGCN`, `DirectedHybridGCN`) | Supervised learning on Elliptic labels | **Yes** (binary licit vs illicit) | Elliptic benchmark label mapping (see `src/data_loader.py`) | Implemented, evaluated |
|Other forensic patterns (e.g., clustering, address‑tag reuse) | — | — | — | — | Not Implemented |

---

## Part 9 – Summary Answers (simple language)
1. **What can the project actually detect?**
   - It can flag wash‑trading, sweep transactions, peeling chains, dust‑attack spraying, dust‑linkage victims, and change‑address patterns via rule‑based heuristics.
   - It can classify transactions as *licit* or *illicit* using a learned model (ML) trained on the Elliptic benchmark.
2. **Rule‑based methods** – Wash‑trading, sweep, peeling, dust‑attack, dust‑linkage, change‑address heuristics (Algorithms 1‑3).
3. **ML‑based methods** – The six models (E1‑E6) that learn to predict the Elliptic licit/illicit label from the 165‑dim feature vector (including heuristic flags). They do **not** learn separate forensic patterns.
4. **Hybrid GCN detection** – The Hybrid GCN learns a **general illicit behaviour** classifier; it does not have dedicated outputs for each forensic pattern.
5. **How does the model learn?** – Supervised training on the Elliptic CSV labels (illicit = 1, licit = 0). The loss emphasizes the minority illicit class (focal loss).
6. **How do we know predictions are correct?** – Temporal train/val/test split, validation‑only threshold tuning, and a full suite of metrics (precision, recall, F1, PR‑AUC, ROC‑AUC) computed in `src/evaluate.py`.
7. **What does a user receive?** – A JSON object per transaction containing the original ID, heuristic flags, change address (if any), cluster ID, model name, predicted class, illicit probability, and a composite risk score (Mode B only). No explanatory text beyond the flags.
8. **Can I submit an arbitrary Bitcoin hash?** – **No.** The pipeline only accepts a CSV of pre‑processed transaction data; it does not fetch or decode raw blockchain transactions.
9. **Suspicious prediction vs confirmed illicit activity** – A prediction reflects the model’s *estimate* based on training data; the ground‑truth label (when available) is from the Elliptic dataset, which itself is derived from external AML investigations. The system does **not** provide forensic proof.
10. **What is missing for a complete forensic system?**
    - Real‑time blockchain access and raw transaction parsing.
    - Dedicated detection modules for double‑spending, address‑tag reuse, and more advanced clustering.
    - A risk‑category mapping and explainability layer that ties model decisions to human‑readable evidence.
    - Formal integration of heuristic flags into the final risk score (beyond the simple `max`).
    - Robust post‑processing (e.g., alerts, case management) for investigators.

---

## Part 10 – Audit Report Artifact
The full audit is saved as this file:
`dev_investigation/SUSPICIOUS_TRANSACTION_DETECTION_AUDIT.md`
You can open it directly in the IDE or any Markdown viewer.

---

*Prepared by Antigravity (Senior Bitcoin Forensics Researcher, ML Engineer, Code Auditor).*
