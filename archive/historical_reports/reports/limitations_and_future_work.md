# Research Limitations & Future Work Report

**Project:** BTxC Forensix — Hybrid Graph Machine Learning Framework for Bitcoin Forensics and AML  
**Date of Report:** October 26, 2026  
**Auditor & Lead Researcher:** Senior ML Engineer & Blockchain Forensics Researcher  

---

## 1. Scientific & Methodological Limitations

### 1. Benchmark Sample Constraints (Mode A)
* **Dataset Scope:** The local benchmark dataset in `data/elliptic/` consists of a 1,605-node stratified fixture covering 49 timesteps. While computationally efficient and fully aligned with official schemas, it exhibits strong linear separability between classes.
* **Full-Scale Validation:** Testing against the full 203,769-node Elliptic dataset is recommended for future large-scale cluster deployments.

### 2. Lack of Ground-Truth Labels in Raw Mainnet Data (Mode B)
* **Pseudonymity vs. Criminal Reality:** Real Bitcoin mainnet transactions (e.g. `btc_transactions_1000.csv`) do not carry verified law enforcement conviction labels.
* **Heuristic Risk as a Proxy:** In Mode B, the `heuristic_risk_score` is derived from rule-based domain predicates (Algorithms 1–4, sweeps, wash trading, peeling chains). While useful as an exploratory triage tool, **a high heuristic score is a structural anomaly alert, not legal proof of money laundering**.

### 3. Retrospective Graph Traversal vs. Prospective Real-Time Streaming
* **Peeling Chain Continuation:** Confirming that a remainder output is part of an active peeling chain requires observing the subsequent transaction spending that output. In real-time prospective analysis at block creation, this remains an unconfirmed candidate until spent.
* **Statistical Dust Distribution:** Fitting Gaussian distributions over micro-satoshi outputs relies on windowed historical baselines. Sudden fee-market spikes (e.g., Ordinals/BRC-20 activity) can alter statistical dust cutoffs.

### 4. Saliency vs. Physical Causation (Explainable AI)
* **Attribution Scope:** Gradient $\times$ Input saliency and feature perturbation in `src/explain.py` explain why the **neural network** made a prediction given its learned weights. Saliency does not prove physical intent or legal culpability.

---

## 2. Recommended Future Work & Research Roadmap

### 1. Temporal Dynamic Graph Networks (EvolveGCN / TGN)
* **Limitation of Static Snapshots:** The current framework runs 2-hop Sparse GCN across discrete timesteps.
* **Proposed Extension:** Incorporate EvolveGCN or Temporal Graph Networks (TGN) with LSTM/GRU-based weight evolution across timesteps $t_1 \to t_{49}$ to dynamically model shifting money laundering topologies.

### 2. Full 203k Elliptic Dataset Streaming Evaluation
* Deploy the validated `DirectedSparseGCN` pipeline across the complete 203,769 transactions and 234,355 edges using memory-mapped sparse tensors.

### 3. Cross-Chain & Account-Model Expansion
* **Ethereum / EVM Chains:** Adapt the heuristic engine to account-based state models (smart contract mixers, Tornado Cash pools, flash loans).
* **Privacy Coins:** Investigate linkability bounds on zero-knowledge protocols and RingCT (Monero).

### 4. Interactive Human-in-the-Loop Forensics
* Integrate real-time investigator feedback where compliance officers can accept or reject heuristic change addresses, dynamically updating the DSU cluster graph.
