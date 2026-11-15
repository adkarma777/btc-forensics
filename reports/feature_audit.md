# Feature Audit Report: 29-Dimensional Feature Tensor

**Project:** BTxC Forensix — Hybrid Graph Machine Learning Framework for Bitcoin Forensics and AML  
**Date of Audit:** October 26, 2026  
**Auditor:** Senior ML Engineer & Blockchain Forensics Researcher  
**Scope:** `src/feature_extractor.py`, `tangle_heuristic_mapper.py`, `dust_attack.py`

---

## 1. Feature Space Overview

The proposed feature space comprises 29 hand-engineered features structured into two complementary groups:
- **Group A (Indices 0–15):** 16 Raw Topological & Statistical Attributes ($X_{\text{raw}}$).
- **Group B (Indices 16–28):** 13 Domain-Specific Forensic Indicators & Entity Cluster Metrics ($X_{\text{forensic}}$).

All features are concatenated into:
$$X_{\text{hybrid}} = \Big[ X_{\text{raw}} \;\|\; X_{\text{forensic}} \Big] \in \mathbb{R}^{N \times 29}$$

---

## 2. Complete 29-Feature Audit Table

| Idx | Feature Name | Source | Exact Formula / Decision Rule | Uses Future Txs? | Target Leakage? | Unseen Tx Available? | Audit Status |
|:---:|:---|:---|:---|:---:|:---:|:---:|:---:|
| 0 | `in_degree` | UTXO Inputs | $\text{len}(tx.I)$ | No | No | Yes | **PASS** |
| 1 | `out_degree` | UTXO Outputs | $\text{len}(tx.O)$ | No | No | Yes | **PASS** |
| 2 | `total_input_sat` | UTXO Inputs | $\sum_{i} VI_i$ | No | No | Yes | **PASS** |
| 3 | `total_output_sat` | UTXO Outputs | $\sum_{j} VO_j$ | No | No | Yes | **PASS** |
| 4 | `fee_sat` | UTXO Balance | $\max(0, \sum VI - \sum VO)$ | No | No | Yes | **PASS** |
| 5 | `fee_ratio` | Calculated | $\text{fee} / \sum VI$ if $\sum VI > 0$ else 0.0 | No | No | Yes | **PASS** |
| 6 | `mean_input_sat` | UTXO Inputs | $\text{mean}(VI)$ | No | No | Yes | **PASS** |
| 7 | `std_input_sat` | UTXO Inputs | $\text{stdev}(VI)$ if $\text{len}(VI) > 1$ else 0.0 | No | No | Yes | **PASS** |
| 8 | `min_input_sat` | UTXO Inputs | $\min(VI)$ | No | No | Yes | **PASS** |
| 9 | `max_input_sat` | UTXO Inputs | $\max(VI)$ | No | No | Yes | **PASS** |
| 10 | `mean_output_sat` | UTXO Outputs | $\text{mean}(VO)$ | No | No | Yes | **PASS** |
| 11 | `std_output_sat` | UTXO Outputs | $\text{stdev}(VO)$ if $\text{len}(VO) > 1$ else 0.0 | No | No | Yes | **PASS** |
| 12 | `min_output_sat` | UTXO Outputs | $\min(VO)$ | No | No | Yes | **PASS** |
| 13 | `max_output_sat` | UTXO Outputs | $\max(VO)$ | No | No | Yes | **PASS** |
| 14 | `output_discrepancy_ratio` | UTXO Outputs | $(VO_{\max} - \sum VO_{\text{others}}) / VO_{\max}$ if $\ge 2$ outs | No | No | Yes | **PASS** |
| 15 | `dag_parent_count` | UTXO Flow | $\text{len}(tx.parents)$ (Uncapped) | No | No | Yes | **PASS (Fixed)** |
| 16 | `flag_excess_input` | Algorithm 1 | $1.0$ if $\exists j: VO_j < \min(VI)$ and $n>1, m=2$ | No | No | Yes | **PASS** |
| 17 | `flag_large_value_examiner` | Algorithm 2 | $1.0$ if disc $> 0.85$ and $AO_{\max} \notin I$ | No | No | Yes | **PASS** |
| 18 | `flag_first_time_recipient` | Algorithm 3 | $1.0$ if exactly 1 output $o' \notin H$ and all others $\in H$ | Strict ($H$ up to $t$) | No | Yes | **PASS (Conditional)** |
| 19 | `flag_sweep` | Heuristic II-E | $1.0$ if $\text{len}(I) > 1$ and $\text{len}(O) == 1$ | No | No | Yes | **PASS** |
| 20 | `flag_wash_trading` | Heuristic II-F | $1.0$ if all $O \in \text{DSU}(I)$ and $\text{len}(O) \ge 2$ | DSU state up to $t$ | No | Yes | **PASS (Conditional)** |
| 21 | `flag_peeling_chain` | Peeling Engine | $1.0$ if peel hop and remainder spent in dataset | Dataset walk | No | Retrospective only | **PASS (Documented)** |
| 22 | `flag_dust_attack` | Dust Module | $1.0$ if output count $> \mu + 2\sigma$ and $val \le cutoff$ | Global distribution | No | Retrospective only | **PASS (Documented)** |
| 23 | `flag_dust_linkage` | Dust Module | $1.0$ if input co-spends dust output | Historical linkage | No | Yes | **PASS** |
| 24 | `has_change_detected` | Heuristics 1–3 | $1.0$ if $\text{change\_address}$ resolved else 0.0 | No | No | Yes | **PASS** |
| 25 | `sender_cluster_size` | DSU (Alg 4) | Size of sender's resolved entity cluster | DSU state up to $t$ | No | Yes | **PASS (Conditional)** |
| 26 | `receiver_cluster_size_mean` | DSU (Alg 4) | Mean size of recipient clusters | DSU state up to $t$ | No | Yes | **PASS (Conditional)** |
| 27 | `cluster_internal_ratio` | DSU (Alg 4) | Fraction of outputs resolving to sender cluster | DSU state up to $t$ | No | Yes | **PASS (Conditional)** |
| 28 | `heuristic_risk_score` | Composite rule | Weighted sum of heuristic flags $[0.0, 1.0]$ | Heuristic flags only | **No ground truth** | Yes | **PASS (Proxy alert)** |

---

## 3. Deep Dive into Forensic Indicators

### 1. Algorithm 1: Excess-Input Filter (`flag_excess_input`)
* **Underlying Logic:** When a transaction has multiple inputs and 2 outputs, if one output is smaller than the smallest input, that output could not have been created without being change returning to the spender.
* **Forensic Reality:** Highly reliable for standard Bitcoin Core change behavior. Does not imply criminality; it simply unmasks the change address.

### 2. Algorithm 2: Large-Value Examiner (`flag_large_value_examiner`)
* **Underlying Logic:** If one output accounts for $>85\%$ of the total value, it is likely the change returning to a high-balance wallet while the smaller output is the merchant payment.
* **Crucial Domain Guardrail:** If the dominant output address is already present in the inputs, it is an address-reuse self-send, not a newly generated change address. The implementation explicitly returns `(0, "")` in that case, preventing cluster pollution.

### 3. Algorithm 3: First-Time Recipient (`flag_first_time_recipient`)
* **Underlying Logic:** If exactly one output address has never been seen on the network before, and all other outputs are known historical addresses, the new address is likely a newly generated change address.
* **Leakage Safeguard:** Historical set $H$ must be updated **strictly after** evaluating the current transaction. This prevents lookahead leakage.

### 4. Sweep Predicate (`flag_sweep`)
* **Underlying Logic:** $N$ inputs $\to$ 1 output.
* **Forensic Reality:** A sweep is often used to consolidate wallet balances, but it is also standard exchange cold-storage sweep behavior. **A sweep is a structural pattern, not proof of money laundering.**

### 5. Wash Trading Predicate (`flag_wash_trading`)
* **Underlying Logic:** Funds never leave the sender's entity cluster as resolved by the Disjoint Set Union (DSU).
* **Fix Applied:** Requires `len(outputs) >= 2` and excludes sweeps to avoid double-counting and 1-output self-transfers.

### 6. Peeling Chain Engine (`flag_peeling_chain`)
* **Underlying Logic:** 1 input, 2 outputs, with the dominant change output subsequently spent in a subsequent transaction.
* **Retrospective Limitation:** Detecting whether the remainder address is later spent requires observing the subsequent transaction. In a prospective real-time setting, this feature can only flag the candidate hop until the spend is confirmed.

### 7. Dust Attack & Dust Linkage (`flag_dust_attack`, `flag_dust_linkage`)
* **Underlying Logic:**
  - `dust_attack`: Identifies anomalous mass-distribution of micro-satoshis ($P(val \le cutoff)$ with frequency $> \mu + 2\sigma$).
  - `dust_linkage`: Identifies the transaction where a victim unwittingly co-spends received dust with their existing UTXOs, enabling wallet cluster unmasking.

### 8. Composite Risk Score (`heuristic_risk_score`)
* **Underlying Formula:**
  $$\text{score} = \min(1.0, 0.35 \cdot \text{wash} + 0.25 \cdot \text{peel} + 0.20 \cdot \text{dust\_link} + 0.10 \cdot \text{sweep} + 0.10 \cdot \text{dust\_att} + 0.10 \cdot \text{internal\_ratio})$$
* **Target Leakage Verification:** The score is computed strictly from rule-based heuristic predicates. It **does NOT use external ground-truth labels** and does not leak class identities.
* **Important Precaution:** In Mode B (`train_hybrid_gnn.py`), thresholding this score (`score > 0.15`) was used as a synthetic supervisory label. This is valid only as a heuristic proxy experiment and must not be conflated with real-world illicit ground truth.
