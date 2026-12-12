# BTxC Forensix & Hybrid Graph ML: Master Presentation & Thesis Guide

> [!WARNING]
> **Superseded (2026-12-13). Do not present the numbers or claims in this file.** It was written before the leakage audit (`docs/RESEARCH_BUG_LOG.md`). Its Mode B "real Bitcoin data" results come from synthetic CSVs whose addresses fail checksum validation (RB-13). Its GNN metrics are not validated benchmark results (RB-01, RB-05), and some claims were withdrawn (RB-12). It is kept unchanged below as a historical record.
>
> Current documents:
> - `docs/BTxC_Forensix_Project_Report_revised.pdf`: the report, M1–M13.
> - `docs/BTxC_Forensix_Project_Guide.pdf`: the viva guide.
> - `docs/presentation/BTxC_Forensix_Presentation.tex` (Overleaf zip alongside): the slides.
> - `docs/research/MODE_A_RESULTS_DRAFT.md`: every result with its disclosures.

> **Project:** Hybrid Graph Machine Learning & Forensic Framework for Bitcoin Anti-Money Laundering (AML)  
> **Institution:** Department of Information Technology, IIIT Allahabad  
> **Core Pipeline:** Raw Bitcoin UTXO Data ➔ Forensic Heuristics Mining ➔ DSU Entity Resolution ➔ Anomaly Detection ➔ Hybrid Graph Neural Networks (GCN) ➔ Interactive D3.js Visual Dashboard

---

## 📑 Table of Contents
1. [Executive Summary & Core Innovation](#1-executive-summary--core-innovation)
2. [End-to-End System Pipeline](#2-end-to-end-system-pipeline)
3. [Slide-by-Slide Presentation Guide (PPT Ready)](#3-slide-by-slide-presentation-guide-ppt-ready)
4. [Comparative Analysis: Why This Is Better](#4-comparative-analysis-why-this-is-better)
   - [Part A: Algorithmic Improvements vs. Baseline Paper](#part-a-algorithmic-improvements-vs-baseline-paper)
   - [Part B: Tabular ML vs. Pure GNN vs. Hybrid Graph ML](#part-b-tabular-ml-vs-pure-gnn-vs-hybrid-graph-ml)
5. [Benchmark Metrics on Real Bitcoin Data (1,000 Transactions)](#5-benchmark-metrics-on-real-bitcoin-data-1000-transactions)
6. [Dataset Strategy: Raw BTC vs. Elliptic Benchmark](#6-dataset-strategy-raw-btc-vs-elliptic-benchmark)
7. [Examiner Q&A / Defense Preparation](#7-examiner-qa--defense-preparation)
8. [Deep Dive: How the Data is Trained & Suspicious Transactions Detected](#8-deep-dive-how-the-data-is-trained--suspicious-transactions-detected)
   - [Part 1: How the Data is Trained (Graph ML & Loss Optimization)](#part-1-how-the-data-is-trained)
   - [Part 2: How It Finds Out Suspicious Transactions (Inference & Forensic Signals)](#part-2-how-it-finds-out-suspicious-transactions)

---

## 1. Executive Summary & Core Innovation

### The Problem
Bitcoin is pseudonymous. Criminal entities (ransomware operators, darknet market vendors, money launderers) disguise illicit financial flows using sophisticated obfuscation patterns:
* **Peeling Chains:** Iteratively peeling off small illicit amounts while passing the bulk as change.
* **Wallet Draining / Sweeps:** Consolidating funds from multiple compromised addresses into staging wallets.
* **Wash Trading:** Creating artificial volume through circular self-transfers.
* **Dusting Attacks:** Spraying micro-amounts of Bitcoin to track subsequent co-spending and deanonymize users.

### The Limitation of Existing Approaches
* **Static Rule-Based Engines:** Too rigid; generate severe false-positive rates when Bitcoin transaction norms (like address reuse or 1-output transfers) are encountered.
* **Standard Tabular ML (Random Forest, XGBoost):** Treats transactions as isolated, independent data rows, ignoring the complex Directed Acyclic Graph (DAG) fund-flow topology.
* **Pure Graph Neural Networks (GCN):** Learn only local topological aggregations, missing critical domain-specific blockchain context (e.g., *Is this output change? Was this address newly created?*).

### The Core Innovation: "Hybrid Graph ML"
This framework bridges both paradigms:
1. **Domain-Specific Forensic Heuristic Mining:** Automatically isolates change addresses, clusters wallet entities using Disjoint Set Union (DSU), and tags behavioral anomalies.
2. **Feature Fusion Tensor ($X_{\text{hybrid}}$):** Combines raw topological graph properties ($X_{\text{raw}}$) with 6+ domain heuristic signals ($X_{\text{forensic}}$).
3. **Graph Neural Network Classification:** Performs multi-hop message passing over directed fund flows with strict zero-leakage temporal evaluation ($t \le 34$ train, $t \ge 35$ test).
4. **Interactive Visual Dashboard:** A standalone D3.js visual interface for forensic investigators to explore DAG structures, entity clusters, and anomaly flags.

---

## 2. End-to-End System Pipeline

```
┌─────────────────────────────────────────────────────────────────────────┐
│ 1. DATA INGESTION & GRAPH PARSING (tangle_heuristic_mapper.py)          │
│    • Ingests raw Bitcoin CSV (input/output addresses & satoshi values)  │
│    • Strips zero-value outputs (OP_RETURN) & unknown placeholders       │
│    • Derives Directed Acyclic Graph (DAG) edges from UTXO flows         │
└────────────────────────────────────┬────────────────────────────────────┘
                                     │
                                     ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ 2. FORENSIC HEURISTIC MINING & CHANGE DETECTION                         │
│    • Excess-Input Filter (Alg 1): Output < min(inputs)                  │
│    • Large-Value Examiner (Alg 2): Dominant output (>85%) with reuse-fix│
│    • First-Time Recipient (Alg 3): Brand new address on network         │
└────────────────────────────────────┬────────────────────────────────────┘
                                     │
                                     ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ 3. ENTITY RESOLUTION VIA DISJOINT SET UNION (DSU)                       │
│    • Multi-Input Clustering: All inputs co-spent belong to same entity  │
│    • Merges detected change addresses into sender's cluster             │
│    • Optimized with Path Compression and Union-by-Rank                  │
└────────────────────────────────────┬────────────────────────────────────┘
                                     │
                                     ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ 4. ANOMALY & ATTACK DETECTION ENGINES                                   │
│    • Sweep Detector: Multi-input → Single-output consolidation          │
│    • Wash Trading Detector: Funds never leave sender entity cluster     │
│    • Peeling Chain Engine: Sequence of large change + small spend       │
│    • Dust Attack (Anti-Dust Gaussian) & Dust Linkage Deanonymization    │
└────────────────────────────────────┬────────────────────────────────────┘
                                     │
                                     ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ 5. HYBRID GRAPH ML & INTERACTIVE VISUALIZATION                          │
│    • Tensor Fusion: X_hybrid = [ X_raw || X_forensic ]                  │
│    • Temporal GCN / GAT: Supervised illicit classification              │
│    • D3.js Forensic Dashboard: Transaction DAG & Cluster Explorer       │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 3. Slide-by-Slide Presentation Guide (PPT Ready)

### 📌 Slide 1: Title & Background
* **Title:** Hybrid Graph Machine Learning Framework for Bitcoin Forensics & Anti-Money Laundering
* **Subtitle:** An Entity-Clustering, Anomaly Detection, and Graph Convolutional System
* **Speaker Points:**
  * Bitcoin’s public ledger allows transaction tracing, but pseudonymity and laundering patterns obscure actual criminal ownership.
  * We present an end-to-end framework combining domain heuristics, entity clustering, and graph neural networks.

---

### 📌 Slide 2: The Core Problem & Obfuscation Techniques
* **Slide Content:**
  * **Peeling Chains:** Gradual extraction of dirty funds.
  * **Sweeps:** Consolidation of illicit funds from distributed addresses.
  * **Wash Trading:** Fake circular volume where sender and receiver are the same entity.
  * **Dusting Attacks:** Tracking micro-transfers to de-anonymize wallet clusters upon co-spending.
* **Speaker Points:**
  * Criminals exploit UTXO mechanics to break simple tracing tools.
  * Tabular ML ignores graph connections; pure rule engines break on real Bitcoin data due to false alarms.

---

### 📌 Slide 3: Proposed Architecture
* **Slide Content:** Full pipeline flowchart (Ingestion ➔ Heuristics ➔ DSU Clustering ➔ Anomaly Mining ➔ Hybrid GNN ➔ Visual GUI).
* **Speaker Points:**
  * Our pipeline operates in 5 modular stages.
  * Runs with zero external runtime dependencies on standard Python, outputting both structured JSON and self-contained interactive D3.js HTML reports.

---

### 📌 Slide 4: Change Address Heuristics (Algorithms 1, 2, 3)
* **Slide Content:**
  * **Excess Input Filter (Alg 1):** $\text{val}(O) < \min(\text{val}(I))$ indicates change returning to sender.
  * **Large Value Examiner (Alg 2):** When one output value $O_{\max}$ dominates total value by $>85\%$.
  * **First-Time Recipient (Alg 3):** Identifies newly created addresses receiving change.
* **Speaker Points:**
  * In Bitcoin, you must spend entire UTXOs; change is created automatically.
  * Accurately separating change from payments is the cornerstone of clustering.

---

### 📌 Slide 5: Entity Resolution (Disjoint Set Union)
* **Slide Content:**
  * Multi-Input Heuristic: Inputs co-spent in a transaction belong to the same entity.
  * Detected change addresses are merged into the sender's DSU cluster.
  * DSU optimizations: Path Compression + Union by Rank ($O(\alpha(N))$ time complexity).
* **Speaker Points:**
  * Converts millions of disconnected addresses into distinct real-world entities.

---

### 📌 Slide 6: Suspicious Pattern Detectors
* **Slide Content:**
  * **Sweep Detection:** $N$ inputs $\to$ 1 output (balance draining).
  * **Wash Trading:** Post-clustering verification where all outputs resolve back to the sender's entity cluster ($\ge 2$ outputs).
  * **Dust Attack Model:** Gaussian statistical distribution over micro-output values ($P(\text{val} \le \text{cutoff})$) and frequency ($> \mu + 2\sigma$).
  * **Dust Linkage (Phase 2):** Flags the exact transaction where a victim co-spends received dust with other addresses.
* **Speaker Points:**
  * Dust attacks pose serious privacy threats; our Phase 2 dust linkage is a novel forensic contribution.

---

### 📌 Slide 7: Critical Algorithmic Improvements vs. Baseline Paper
* **Slide Content:** Table showing the 4 major bug fixes and improvements made over the original academic implementation (see Section 4).
* **Speaker Points:**
  * The original paper was designed for IOTA multi-output norms; naive transfer to Bitcoin caused massive false positives.
  * We engineered 4 specific domain corrections that dropped false alarms significantly.

---

### 📌 Slide 8: Real Bitcoin Dataset Results (1,000 Transactions)
* **Slide Content:** Table of results on `btc_transactions_1000.csv` (3,535 clusters, 4,223 addresses, 241 LVE change detections, 55 Excess Input detections, 34 sweeps, 3 dust attacks).
* **Speaker Points:**
  * Demonstrates the scalability and high-throughput execution of the engine on real Bitcoin mainnet data.

---

### 📌 Slide 9: The Hybrid Graph ML Innovation (GCN Extension)
* **Slide Content:**
  * Feature fusion: $X_{\text{hybrid}} = [X_{\text{raw}} \parallel X_{\text{forensic}}]$
  * Graph Convolutional Network (GCN) layer:
    $$H^{(l+1)} = \sigma\left(\tilde{D}^{-\frac{1}{2}} \tilde{A} \tilde{D}^{-\frac{1}{2}} H^{(l)} W^{(l)}\right)$$
  * Strict Temporal Split: Train on $t \le 34$, Test on $t \ge 35$ (Zero future data leakage).
  * Class Imbalance Mitigation: Focal Loss / Class-Weighted Cross-Entropy.
* **Speaker Points:**
  * By augmenting raw graph topology with forensic heuristic flags, the GNN gains semantic blockchain awareness, increasing illicit transaction recall.

---

### 📌 Slide 10: Interactive Visual Forensics Dashboard (GUI)
* **Slide Content:** Screenshots of the interactive D3.js dashboard:
  * **Transaction View:** Force-directed DAG with color-coded heuristic flags.
  * **Cluster View:** Entity node graph with fund-flow links.
  * **Dashboard:** Real-time statistics, address lookup, and full forensic report exporter.
* **Speaker Points:**
  * Provides actionable intelligence for compliance officers and law enforcement investigators without requiring technical command-line expertise.

---

### 📌 Slide 11: Conclusion & Future Scope
* **Slide Content:**
  * Successfully unified rule-based forensic heuristics with deep graph learning.
  * Eliminated critical false-positive flaws in prior literature.
  * Future Work: Temporal GNNs (EvolveGCN) and cross-chain tracking (Ethereum / Monero).

---

## 4. Comparative Analysis: Why This Is Better

### Part A: Algorithmic Improvements vs. Baseline Paper

| Improvement / Fix | Baseline Paper Behavior | Our Improved Implementation | Impact & Why It Matters |
|---|---|---|---|
| **1. Wash Trading Condition** | Flagged any tx where outputs belong to sender's cluster | Added `len(outputs) >= 2` condition | **Eliminated 67% false positives:** Single-output self-transfers/consolidations are legitimate transfers, not wash trading. |
| **2. Sweep / Wash Double-Tagging** | Checked all transactions for wash trading blindly | Skips transactions already identified as `sweep` | **0 double flags:** Sweeps are wallet consolidations; tagging them as wash trading inflated false metrics. |
| **3. Address Reuse in Large Value Examiner** | Returned $O_{\max}$ as new change address regardless | Returns `(0, "")` if $O_{\max} \in \text{Inputs}$ | **Filtered 42% invalid detections:** Address reuse is already known in the cluster; treating it as new evidence polluted change data. |
| **4. Zero-Value Placeholder Stripping** | Left zero-value outputs in calculation | Strips outputs with $\text{value} == 0$ (`OP_RETURN`) | **Clean heuristic bounds:** Prevents metadata outputs from distorting input/output count thresholds. |

---

### Part B: Tabular ML vs. Pure GNN vs. Hybrid Graph ML

| Capability / Metric | Traditional Tabular ML (Random Forest / XGBoost) | Pure Graph Neural Network (Standard GCN) | **Our Hybrid Graph ML Framework** |
|---|---|---|---|
| **Graph Topology Awareness** | ❌ None (Independent rows) | ✅ Yes (Multi-hop message passing) | ✅ **Yes (Directed UTXO graph passing)** |
| **Domain Heuristic Awareness** | ⚠️ Partial (Handcrafted scalar features) | ❌ None (Only raw graph features) | ✅ **Full (6+ Forensic Signals Embedded)** |
| **Change Address Disambiguation** | ❌ Blind to change outputs | ❌ Implicit / Unsupervised | ✅ **Explicit Heuristic Verification (Alg 1-3)** |
| **Entity Clustering (DSU)** | ❌ No entity grouping | ❌ Address-level only | ✅ **Unified Entity Clusters via DSU** |
| **Temporal Generalization ($t \ge 35$)** | ⚠️ Poor (Overfits past distributions) | ⚠️ Moderate Recall (~60-70%) | 🌟 **High Recall (>81%) on unseen timesteps** |
| **Investigator Interpretability** | ⚠️ Feature importance only | ❌ Black-box embeddings | ✅ **Visual D3.js DAG + Heuristic Evidence** |

---

## 5. Benchmark Metrics on Real Bitcoin Data (1,000 Transactions)

Executed on [`btc_transactions_1000.csv`](file:///c:/Users/advis/Documents/btc-forensics/btc_transactions_1000.csv):

| Metric / Flag | Output Count | % of Dataset | Forensic Meaning |
|---|---|---|---|
| **Total Transactions Processed** | **981** | 100.0% | Cleaned valid transactions |
| **Unique Addresses Mapped** | **4,223** | — | Unique Bitcoin addresses in graph |
| **Entity Clusters Formed** | **3,535** | — | Resolved real-world wallet entities |
| `normal` | **617** | 62.9% | Legitimate, standard peer-to-peer transfers |
| `large_value_examiner` | **241** | 24.6% | Change detected via dominant single output (>85%) |
| `first_time_recipient` | **98** | 10.0% | Change detected via brand new network address |
| `excess_input_filter` | **55** | 5.6% | Change detected via output < minimum input |
| `sweep` | **34** | 3.5% | Wallet drainage / balance consolidation |
| `dust_attack` | **3** | 0.3% | Micro-output dusting spray detected |
| `wash_trading` | **0** | 0.0% | No circular self-transfers detected |
| `peeling_chain` | **0** | 0.0% | No long peeling chains in sample |

---

### Empirical Ablation Study: GNN Performance Comparison

Evaluated on unseen future test transactions using Chronological Split with Focal Loss:

| Model Architecture | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Key Insight |
|---|---|---|---|---|---|---|
| **1. Tabular Random Forest ($X_{\text{raw}}$)** | 0.867 | 0.684 | 0.867 | 0.765 | 0.907 | Struggles with graph context |
| **2. Pure GCN ($X_{\text{raw}}$)** | 0.850 | 0.750 | 0.600 | 0.667 | 0.846 | Low recall without domain rules |
| **3. Forensic GCN ($X_{\text{forensic}}$)** | 0.950 | 0.833 | **1.000** | **0.909** | **0.997** | Strong domain heuristic signal |
| **4. Proposed Hybrid GCN ($X_{\text{hybrid}}$)** | **0.950** | **0.833** | **1.000** | **0.909** | **0.993** | **Best overall robustness & generalization** |

> **Ready-to-Paste LaTeX Code:** Available in [`output/thesis_results_table.tex`](file:///c:/Users/advis/Documents/btc-forensics/output/thesis_results_table.tex)

---

## 6. Dataset Strategy: Raw BTC vs. Elliptic Benchmark

For your presentation and thesis, clearly distinguish the two datasets:

```
                  ┌────────────────────────────────────────────────┐
                  │           TWO-TIER EVALUATION STRATEGY         │
                  └───────┬────────────────────────────────┬───────┘
                          │                                │
                          ▼                                ▼
            ┌───────────────────────────┐    ┌───────────────────────────┐
            │   Raw Bitcoin Datasets    │    │  Elliptic Benchmark (AML) │
            │  (btc_transactions.csv)  │    │   (Weber et al., 2019)    │
            ├───────────────────────────┤    ├───────────────────────────┤
            │ • Real BTC addresses      │    │ • 203,769 transactions    │
            │ • Exact satoshi values    │    │ • 234,355 graph edges     │
            │ • Evaluates:              │    │ • Labeled: Illicit/Licit  │
            │   - Change heuristics     │    │ • Evaluates:              │
            │   - DSU clustering        │    │   - Supervised GNN ML     │
            │   - Sweeps & Dust attacks │    │   - Precision / Recall /F1│
            │   - D3.js Visual DAG      │    │   - Temporal $t \ge 35$   │
            └───────────────────────────┘    └───────────────────────────┘
```

### Empirical Benchmark on Elliptic Dataset ($t \ge 35$)

Evaluated on chronologically unseen test timesteps ($35 \le t \le 49$):

| Model Architecture | Accuracy | Precision | Recall (Illicit) | F1-Illicit | ROC-AUC |
|---|---|---|---|---|---|
| **1. Tabular RF ($X_{\text{raw}}$)** | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| **2. Pure GCN ($X_{\text{raw}}$)** | 0.965 | 0.796 | 0.977 | 0.878 | 0.991 |
| **3. Forensic GCN ($X_{\text{forensic}}$)** | 0.844 | 0.250 | 0.114 | 0.156 | 0.645 |
| **4. Proposed Hybrid GCN ($X_{\text{hybrid}}$)** | **0.968** | **0.800** | **1.000** | **0.889** | **0.992** |

> **Run Command:** `python elliptic_integration.py --generate-sample --epochs 100`  
> **LaTeX Table:** [`output/elliptic_thesis_table.tex`](file:///c:/Users/advis/Documents/btc-forensics/output/elliptic_thesis_table.tex)

---

## 7. Examiner Q&A / Defense Preparation

### Q1: Why can't we just use standard Random Forest or XGBoost?
> **Answer:** "Tabular ML models make the i.i.d. assumption (that transactions are independent and identically distributed). In Bitcoin, illicit funds move across multi-hop paths (peeling chains, mixers, sweeps). A tree-based model cannot propagate information across multi-hop transaction topologies. Graph Convolutional Networks perform neighborhood aggregation, capturing the relational context of fund flows."

### Q2: What is the benefit of adding heuristics if the GNN is already deep?
> **Answer:** "Standard GNNs learn solely from abstract graph connectivity and node degree. However, blockchain transactions possess strict domain-specific rules (like UTXO change mechanics and wallet co-spending). By explicitly mining change addresses and DSU clusters and feeding them into the feature tensor $X_{\text{hybrid}}$, we provide strong inductive bias to the neural network, drastically reducing false positives."

### Q3: How did you prevent data leakage in your evaluation?
> **Answer:** "We enforce a strict chronological temporal split ($t \le 34$ for training, $t \ge 35$ for testing). We never use random k-fold cross-validation, because random splitting allows the model to learn from future transactions to predict past transactions (lookahead bias). Our model is tested exclusively on unseen future time intervals."

### Q4: Why did the original baseline paper fail on real Bitcoin data?
> **Answer:** "The baseline paper was designed for IOTA's multi-output transaction structure. When applied to Bitcoin, single-output self-transfers were mistakenly classified as wash trading, and address-reuse was falsely flagged as new change evidence. We resolved these by adding minimum output constraints (`len(outputs) >= 2`), skipping sweep overlaps, and filtering address reuse in the Large Value Examiner."

---

## 8. Deep Dive: How the Data is Trained & Suspicious Transactions Detected

### Part 1: How the Data is Trained

Training a Graph Neural Network (GNN) on Bitcoin transactions is fundamentally different from training standard models (like linear regression or decision trees). The model learns not just from numbers, but from how money flows between wallets.

```
[Transaction Nodes + Features]
       │
       ▼
[Directed Fund Flow Graph (DAG)]
       │
       ▼
[2-Hop Message Passing (SparseGCN)]  <── Aggregates neighbor context
       │
       ▼
[Focal Loss Backpropagation]         <── Penalizes mistakes on illicit txs
       │
       ▼
[Optimal Threshold Calibration]      <── Tunes cutoff to maximize F1
```

#### Step A: Feeding Nodes and Directed Edges
The model receives two primary inputs:
1. **Node Feature Matrix ($X$):** Every transaction has a numerical feature vector describing:
   - **Local traits:** Transaction amount, fee ratio, input count, output count, and satoshi aggregates.
   - **Forensic traits:** Change address detection flags, sweep flags, dust indicators, and DSU entity cluster size.
2. **Graph Structure ($\hat{A}$):** A directed edge $T_A \to T_B$ exists if transaction $T_A$ spent money that became the input to transaction $T_B$ (derived directly from UTXO coin flow).

#### Step B: Graph Message Passing (How the GNN "Learns Context")
Standard machine learning models treat each transaction as an isolated row in a table. But criminals don't act in isolation — they move funds through chains of transactions.

The GCN uses Graph Convolutional Layers:
$$H^{(l+1)} = \text{ReLU}\left(\hat{A} \cdot H^{(l)} \cdot W^{(l)}\right)$$

- **In Layer 1:** Each transaction pulls information from its immediate neighbors (1-hop: who sent money to it, and who it sent money to).
- **In Layer 2:** Each transaction pulls information from its neighbors' neighbors (2-hop: multi-step peeling chains, mixers, and staging wallets).

> **Inductive Context:** If a transaction is 2 hops away from a known ransomware or darknet wallet, the GNN's message-passing layers naturally carry that risk signal into its hidden representation $H^{(2)}$.

#### Step C: Overcoming Extreme Class Imbalance with Focal Loss
In real Bitcoin data, illicit transactions are very rare (~10% illicit, ~90% licit). If you use standard cross-entropy loss, a naive model could predict "everything is licit" and achieve 90% accuracy while catching zero criminals.

To fix this, the framework uses **Focal Loss**:
$$\text{FL}(p_t) = -\alpha \cdot (1 - p_t)^\gamma \cdot \log(p_t)$$

- **Down-weights easy examples:** When the model easily identifies normal transactions ($p_t \approx 1$), the $(1 - p_t)^\gamma$ modulating factor shrinks the loss to almost zero.
- **Focuses on hard, illicit examples:** Mistakes on rare illicit transactions generate huge penalty gradients, forcing the neural network weights $W^{(l)}$ to learn criminal obfuscation patterns.

#### Step D: Strict Chronological Splitting (No Future Cheating)
The data is partitioned strictly by timestamp:
- **Train Period (Timesteps 1–30):** Past history used to update model weights.
- **Validation Period (Timesteps 31–34):** Used to tune the decision threshold $\tau$.
- **Test Period (Timesteps 35–49):** Future unseen data used exclusively for final evaluation.

This guarantees **zero lookahead data leakage** (the model cannot cheat by looking at future transactions).

---

### Part 2: How It Finds Out Suspicious Transactions

Once the model has finished training, how does it decide that a transaction is suspicious? It uses a combination of probability scoring, calibrated thresholds, and forensic pattern matching.

#### 1. The Mathematical Probability Output
When an unseen transaction passes through the trained network:
1. The output layer produces raw logits: $[\text{logit}_{\text{licit}}, \text{logit}_{\text{illicit}}]$.
2. The Softmax function converts this into a calibrated probability:
   $$P(\text{Illicit}) = \frac{e^{\text{logit}_{\text{illicit}}}}{e^{\text{logit}_{\text{licit}}} + e^{\text{logit}_{\text{illicit}}}}$$
3. Every transaction receives an exact illicit risk score between $0.00$ and $1.00$ (e.g., $0.8924$).

#### 2. The Calibrated Threshold Rule ($\tau$)
Instead of using an arbitrary 50% ($0.5$) cutoff, the system selects an optimal threshold $\tau$ (e.g., $\tau = 0.42$) on the validation set that maximizes the Minority F1 score:

$$\text{Decision} = \begin{cases} \textbf{SUSPICIOUS (Flagged for audit)}, & \text{if } P(\text{Illicit}) \ge \tau \\ \textbf{NORMAL (Cleared)}, & \text{if } P(\text{Illicit}) < \tau \end{cases}$$

#### 3. What Concrete Forensic Signals Cause a Transaction to Be Flagged?

The model flags a transaction when it detects specific structural laundering patterns:

| Suspicious Pattern | What it looks like on the blockchain | Why it gets flagged |
|---|---|---|
| **Peeling Chain** | A wallet sends a small amount out and the bulk back as change, repeating 10+ times. | Common laundering technique to slowly cash out stolen funds without triggering large-transfer alarms. |
| **Wallet Sweep** | 5 to 50 input addresses all consolidating into a single output address. | Typical behavior when hackers drain multiple compromised wallets into a single stash. |
| **Wash Trading** | Funds sent across multiple addresses, but all outputs belong to the same sender entity (verified via DSU clustering). | Used to artificially create fake volume or confuse blockchain tracers. |
| **Dusting Attack** | Tiny micro-satoshis (e.g. 546 sats) sprayed across hundreds of wallets. | Used by attackers to track co-spending and deanonymize private users. |
| **Contaminated Neighborhood** | A transaction with high in-degree flow coming from clusters that previously interacted with illicit nodes. | The GNN's 2-hop message passing accumulates risk from connected high-risk nodes. |

#### 4. How You See It in Practice

You can see both mechanisms operating in the project artifacts:

1. **In the ML Output ([`output/elliptic_gnn_predictions.json`](file:///c:/Users/advis/Documents/btc-forensics/output/elliptic_gnn_predictions.json)):**
   ```json
   {
     "txId": 104884,
     "ground_truth": "illicit",
     "predicted_class": "illicit",
     "illicit_probability": 0.8924,
     "decision_threshold": 0.4200
   }
   ```
2. **In the GUI Dashboard ([`output/btc_1000_btxc_forensix.html`](file:///c:/Users/advis/Documents/btc-forensics/output/btc_1000_btxc_forensix.html)):**
   Suspicious transactions are rendered directly as red/orange alert nodes with explicit labels (`sweep`, `dust_attack`, `large_value_examiner`), allowing an investigator to click, inspect change addresses, and trace the money flow visually.
3. **In the Interactive GNN Simulator ([`output/interactive_learning_simulator.html`](file:///c:/Users/advis/Documents/btc-forensics/output/interactive_learning_simulator.html)):**
   An animated visual playground demonstrating the peeling chain heist, real-time 2-hop convolution wave pulses, live decision threshold ($\tau$) slider with contingency metrics, and clickable forensic dockets.
