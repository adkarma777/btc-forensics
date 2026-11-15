# Prospective Evaluation Protocol and Anti-Leakage Verification
**Project:** BTxC Forensix  
**Focus:** Zero-Lookahead Chronological Evaluation Protocol for Bitcoin AML Benchmark  
**Author:** Senior Graph Machine Learning Research Engineer & Bitcoin Forensics Architect  
**Date:** November 2026

---

## 1. Prospective Evaluation vs. Randomized Cross-Validation

In academic machine learning, standard $k$-fold randomized cross-validation or randomized train/test splits are frequently misapplied to graph-structured financial datasets. In Bitcoin transaction networks, transactions occur sequentially along a real-time chronological timeline. 

### Why Randomized Splitting Causes Catastrophic Leakage:
1. **Temporal Lookahead:** A model trained on a transaction from timestep 40 to predict a transaction at timestep 15 violates causality. The future cannot cause the past.
2. **Graph Information Diffusion:** Graph convolutions propagate information across edges. In a randomized split, test nodes are interspersed among training nodes within the same graph component, allowing the GNN to perform transductive label propagation from future neighbors into past training nodes.
3. **Distribution Shift Blindness:** Real-world darknet market seizures, ransomware campaigns, and mixing service updates alter illicit transaction topologies over time. Randomized splits inflate performance metrics by training and testing on the identical temporal distribution.

**The Prospective Mandate:** All evaluations in Mode A must strictly adhere to a **prospective chronological split**, mirroring an operational deployment where a forensic engine trained on historical data is deployed to detect illicit transactions in unseen future timesteps.

---

## 2. Chronological Splitting Protocol

The Elliptic Bitcoin dataset spans 49 distinct timesteps sampled at approximately 2-week intervals. The dataset is partitioned chronologically into three disjoint temporal sets:

| Partition | Timestep Range | Total Nodes ($N$) | Labeled Nodes ($N_{\text{labeled}}$) | Illicit Nodes ($Y=1$) | Licit Nodes ($Y=0$) | Unknown Nodes ($Y=-1$) |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **Training** | $t \in [1, 30]$ | 123,287 | 26,905 | 2,954 (11.0%) | 23,951 (89.0%) | 96,382 (78.2%) |
| **Validation** | $t \in [31, 34]$ | 12,978 | 2,989 | 508 (17.0%) | 2,481 (83.0%) | 9,989 (77.0%) |
| **Testing** | $t \in [35, 49]$ | 67,504 | 16,670 | 1,083 (6.5%) | 15,587 (93.5%) | 50,834 (75.3%) |
| **Total** | $t \in [1, 49]$ | **203,769** | **46,564** | **4,545** (9.8%) | **42,019** (90.2%) | **157,205** (77.1%) |

### Protocol Rules:
1. **Supervised Loss Mask:** Loss functions are computed *strictly* over labeled nodes ($Y_i \in \{0, 1\}$). Unknown nodes ($Y_i = -1$) are masked out with zero loss contribution ($\mathcal{L}_i = 0$).
2. **Graph Context Usage:** Historical and concurrent unlabeled transactions serve as structural graph context for message passing, but never contribute to supervised gradient updates.
3. **Threshold Calibration:** The decision threshold $T^*$ is tuned *exclusively* on the validation period ($t \in [31, 34]$). The test period ($t \in [35, 49]$) is never queried during hyperparameter or threshold selection.

---

## 3. Four Mathematical Anti-Leakage Proofs & Tests

To ensure scientific integrity, the codebase enforces four anti-leakage invariants verified by automated unit tests in `tests/test_temporal_leakage.py`:

### Proof 1: Node Set Disjointness
$$\mathcal{V}_{\text{train}} \cap \mathcal{V}_{\text{val}} = \emptyset, \quad \mathcal{V}_{\text{train}} \cap \mathcal{V}_{\text{test}} = \emptyset, \quad \mathcal{V}_{\text{val}} \cap \mathcal{V}_{\text{test}} = \emptyset$$
*Verification:* Tested by `test_temporal_masks_disjoint`. Node mask bitwise AND operations evaluate to zero.

### Proof 2: Retrospective Preprocessing Invariance
Let $\mathcal{S}_{\text{train}} = (\mu_{\text{train}}, \sigma_{\text{train}})$ be the mean and standard deviation estimated by `StandardScaler`. For any arbitrary perturbation $\Delta X_{\text{future}}$ applied to validation or test nodes:
$$\frac{\partial \mu_{\text{train}}}{\partial X_{\text{val}}} = 0, \quad \frac{\partial \mu_{\text{train}}}{\partial X_{\text{test}}} = 0, \quad \frac{\partial \sigma_{\text{train}}}{\partial X_{\text{val}}} = 0, \quad \frac{\partial \sigma_{\text{train}}}{\partial X_{\text{test}}} = 0$$
*Verification:* Tested by `test_scaler_temporal_invariance`. Validation and test feature values were injected with massive noise ($+10^6$); the fitted training scaler parameters remained identically unchanged ($\Delta \mu = 0.0, \Delta \sigma = 0.0$).

### Proof 3: Strict Graph Causality
For any directed or undirected edge $(u, v) \in E$, let $t(u)$ and $t(v)$ be the respective timesteps:
$$\forall (u, v) \in E, \quad t(u) = t(v)$$
Empirical dataset audit confirmed that 100% of the 234,355 edges in the Elliptic dataset connect transactions occurring within the exact same timestep. When causal graph masking is applied, message passing from future timesteps is topologically impossible.  
*Verification:* Tested by `test_past_predictions_invariant_to_future_edges`. Injecting synthetic future edges into the graph produces zero change in predictions on past nodes.

### Proof 4: Layer Normalization Channel-Wise Independence
Let $H \in \mathbb{R}^{N \times C}$ be the intermediate node embedding matrix. For any layer normalized embedding $\hat{H}_i$:
$$\hat{H}_{i, c} = \frac{H_{i, c} - \mu_i}{\sqrt{\sigma_i^2 + \epsilon}}, \quad \mu_i = \frac{1}{C}\sum_{k=1}^C H_{i, k}$$
$$\frac{\partial \hat{H}_i}{\partial H_j} = \mathbf{0}_{C \times C} \quad \forall j \neq i$$
*Verification:* Tested by `test_layernorm_node_independence`. Changing the features of node $B$ produces exactly $0.0$ change in the hidden embedding of node $A$ ($\Delta H_A = 0.0$).

---

## 4. Evaluation Metrics for Bitcoin Forensics

In financial intelligence, overall classification accuracy is an irrelevant metric due to severe class imbalance (licit transactions account for $90.2\%$ of labeled nodes). The evaluation suite in `src/evaluate.py` measures the following comprehensive forensic metrics:

### 4.1 Primary Forensic Metrics (Illicit Class)
- **Illicit Precision:** $\text{Prec} = \frac{\text{TP}}{\text{TP} + \text{FP}}$ (proves law enforcement resources are not wasted investigating false leads).
- **Illicit Recall:** $\text{Rec} = \frac{\text{TP}}{\text{TP} + \text{FN}}$ (measures the proportion of actual money laundering rings caught).
- **Illicit F1-Score:** $F_1 = \frac{2 \cdot \text{Prec} \cdot \text{Rec}}{\text{Prec} + \text{Rec}}$ (harmonic mean balancing precision and recall).

### 4.2 Error Rates and Invariant Metrics
- **False Positive Rate (FPR):** $\text{FPR} = \frac{\text{FP}}{\text{FP} + \text{TN}}$ (fraction of legitimate transactions wrongly flagged).
- **False Negative Rate (FNR):** $\text{FNR} = \frac{\text{FN}}{\text{FN} + \text{TP}}$ (fraction of illicit transactions that evade detection).
- **Specificity (True Negative Rate):** $\text{Spec} = \frac{\text{TN}}{\text{TN} + \text{FP}} = 1 - \text{FPR}$.
- **Balanced Accuracy:** $\text{BACC} = \frac{\text{Recall} + \text{Specificity}}{2}$.
- **Macro-Averaged F1:** $\text{Macro } F_1 = \frac{F_1^{(\text{illicit})} + F_1^{(\text{licit})}}{2}$.
- **Micro-Averaged F1:** Overall sample-weighted F1 across both classes.
- **PR-AUC:** Area under the Precision-Recall curve computed via trapz rule on validation probabilities.

---

## 5. Multi-Seed Replication Protocol

Neural network training is subject to stochastic initialization variance. To ensure scientific reproducibility:
1. Experiments are evaluated across multiple random seeds (e.g., Seed 42, Seed 123, Seed 456).
2. For each model, all metric values are reported as:
   $$\bar{M} \pm \sigma_M = \frac{1}{S} \sum_{s=1}^S M_s \pm \sqrt{\frac{1}{S-1} \sum_{s=1}^S (M_s - \bar{M})^2}$$
3. All baseline models (Logistic Regression, Random Forest, Tabular MLP, Pure GCN, Proposed Hybrid GCN, Proposed Directed Hybrid GCN) are trained on identical training sets and evaluated on identical test splits.

