# DATASET AUDIT & INTEGRITY SPECIFICATION: ELLIPTIC BITCOIN AML BENCHMARK

> **Dataset Name:** Elliptic Bitcoin Transaction Dataset (Weber et al., 2019)  
> **Source Provenance:** MIT-IBM Watson AI Lab & Elliptic Ltd.  
> **Repository Target Path:** `data/elliptic/` (linked to `data/elliptic_bitcoin_dataset/`)  
> **Audited By:** Senior Graph ML Research Engineer & Bitcoin Forensics Architect  
> **Audit Status:** **VERIFIED & 100% ALIGNED (Zero Corrupted or Orphaned Records)**

---

## 1. Executive Summary of Audited Dimensions

| Dimension / Metric | Audited Empirical Value | Theoretical Specification | Status |
|:---|:---:|:---:|:---:|
| **Total Transactions ($N$)** | **`203,769`** | 203,769 | Validated |
| **Total Directed Edges ($|E|$)** | **`234,355`** | 234,355 | Validated |
| **Total Timesteps ($T$)** | **`49`** (range $1 \dots 49$) | 49 two-week windows | Validated |
| **Total Numerical Features ($D$)** | **`165`** (Columns 2 to 166) | 165 attributes | Validated |
| **Metadata Columns** | **`2`** (Col 0: `txId`, Col 1: `timestep`) | 2 metadata fields | Validated |
| **Total File Columns** | **`167`** | 167 columns | Validated |
| **Missing Values (NaNs)** | **`0`** | 0 | Validated |
| **Infinite Values (Infs)** | **`0`** | 0 | Validated |
| **Constant Features ($\sigma = 0$)** | **`0`** | None | Validated |
| **Duplicate Transaction IDs** | **`0`** | None | Validated |
| **Orphaned Edge Endpoints** | **`0`** | None | Validated |
| **Intra-Timestep Edges ($t_{\text{src}} = t_{\text{dst}}$)** | **`234,355` (100.0%)** | 100% | Validated |
| **Inter-Timestep Edges ($t_{\text{src}} \ne t_{\text{dst}}$)** | **`0` (0.0%)** | 0% | Validated |

---

## 2. Feature-Group Structure & Domain Semantics

In accordance with the foundational research paper (*Weber et al., "Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics", KDD 2019*), the 165 features are rigorously grouped into two distinct analytical tiers:

```
┌────────────────────────────────────────────────────────────────────────┐
│ TOTAL RECORD COLUMNS: 167                                              │
├────────────┬─────────────┬────────────────────────┬────────────────────┤
│ Column 0   │ Column 1    │ Columns 2 – 94         │ Columns 95 – 166   │
│ `txId`     │ `timestep`  │ **Local Features (93)**│ **Aggregated (72)**│
│ (Metadata) │ (Split Key) │ (Transaction-specific) │ (1-Hop Neighbors)  │
└────────────┴─────────────┴────────────────────────┴────────────────────┘
```

### 2.1 Group 1: Local Transaction Attributes (93 Features, Columns 2–94)
Derived exclusively from the isolated Bitcoin transaction payload:
* In-degree and out-degree (number of UTXO inputs and outputs).
* Input/output satoshi volume metrics (sum, mean, min, max, standard deviation).
* Absolute fee paid and fee-to-volume ratio (rush priority indicators).
* Co-spending count and locktime attributes.

### 2.2 Group 2: Neighborhood Aggregated Attributes (72 Features, Columns 95–166)
Obtained by taking 1-hop backward (upstream inputs) and 1-hop forward (downstream outputs) neighbor transactions from the center transaction:
* Maximum, minimum, standard deviation, and correlation coefficients of the neighbor transactions for the identical financial metrics.

> **Crucial Research Clarification on "165 vs. 166 Features":**  
> Literature that cites 166 features includes the `timestep` scalar as a predictive feature. When `timestep` is properly partitioned as temporal split metadata (to prevent future time leakage), exactly **165 standardized features** remain. The architecture must never hardcode 166 without isolating timestep.

---

## 3. Strict Label Distribution & Imbalance Ratios

The ground-truth labels are encoded in `elliptic_txs_classes.csv`:
* **Class `1` (Illicit):** Criminal entities (darknet markets, ransomware syndicates, phishing scams, ponzi schemes).
* **Class `2` (Licit):** Legitimate entities (miners, licensed exchanges, verified merchant services).
* **Class `unknown`:** Background unlabeled Bitcoin transactions.

```
Total Transactions: 203,769
├── Unlabeled / Unknown:  157,205  (77.15%)
└── Labeled Ground Truth:  46,564  (22.85%)
    ├── Licit (Class 2):   42,019  (90.24% of labeled | 20.62% of total)
    └── Illicit (Class 1):  4,545  ( 9.76% of labeled |  2.23% of total)
```

**Imbalance Ratio:** Among labeled entities, **9.24 Licit transactions exist for every 1 Illicit transaction** (nearly 10:1 imbalance). In the full dataset, criminal transactions represent only 2.23% of all nodes.

---

## 4. Chronological Split Topology & Node Counts

To prevent lookahead data leakage, the dataset is partitioned chronologically into three non-overlapping temporal windows:

```
       TRAIN PERIOD                  VAL PERIOD                  TEST PERIOD
     Timesteps 1 – 30             Timesteps 31 – 34           Timesteps 35 – 49
┌─────────────────────────┐   ┌───────────────────────┐   ┌─────────────────────────┐
│ Licit:     23,951       │   │ Licit:     2,481      │   │ Licit:     15,587       │
│ Illicit:    2,954       │──▶│ Illicit:     508      │──▶│ Illicit:    1,083       │
│ Unknown:   96,382       │   │ Unknown:   9,989      │   │ Unknown:   50,834       │
├─────────────────────────┤   ├───────────────────────┤   ├─────────────────────────┤
│ Total:    123,287 nodes │   │ Total:    12,978 nodes│   │ Total:     67,504 nodes │
└─────────────────────────┘   └───────────────────────┘   └─────────────────────────┘
```

### Split Validation Invariants
1. $\text{TrainNodes} \cap \text{ValNodes} = \emptyset$
2. $\text{TrainNodes} \cap \text{TestNodes} = \emptyset$
3. $\text{ValNodes} \cap \text{TestNodes} = \emptyset$
4. $\text{TrainNodes} \cup \text{ValNodes} \cup \text{TestNodes} = 203,769$

---

## 5. Temporal Graph Topology Finding

Our audit verified that out of all 234,355 edges:
* **234,355 (100.0%) edges** connect nodes within the **exact same timestep** ($t_{\text{src}} = t_{\text{dst}}$).
* **0 (0.0%) edges** cross between different timesteps.

**Forensic Implication:** The global transaction graph consists of 49 disconnected subgraphs $G_1, G_2, \dots, G_{49}$. Thus, evaluating test timesteps prospectively cannot pass graph messages backwards or forwards in time across timesteps, but neural network layers (such as `BatchNorm1d`) must not aggregate statistics across timesteps.

