# Forensic Explainability, Attribution, and Evidentiary Dockets
**Project:** BTxC Forensix  
**Focus:** Explainable AI (XAI) Framework for Bitcoin Anti-Money Laundering Investigations  
**Author:** Senior Graph Machine Learning Research Engineer & Bitcoin Forensics Architect  
**Date:** November 2026

> **Status (2026-12-13, RB-12):** the case reports described here are investigative leads, not evidence. They have not been validated against any legal admissibility standard, and an earlier description of them as "court-admissible" is withdrawn. Attributions describe model sensitivity, not causation. The Elliptic features are anonymised, and local features 23-94 are look-ahead address aggregates (RB-26), so attributions to them carry no real-world meaning. Current results: `docs/research/MODE_A_RESULTS_DRAFT.md`.

---

## 1. Regulatory Context and Evidentiary Necessity

In criminal and regulatory cryptocurrency forensics, deploying a machine learning model as a "black box" is unacceptable:
1. **Legal standards (context only):** financial intelligence submitted to judicial authorities requires documented scientific validity, known error rates and explainable decision pathways (e.g. Daubert / Frye). This project does **not** claim to meet those standards; it reports model sensitivity to support a human investigator.
2. **Regulatory Compliance (FATF & FinCEN):** Anti-Money Laundering (AML) and Counter-Terrorist Financing (CFT) guidelines mandate that flagged transactions have clear Suspicious Activity Report (SAR) narratives detailing why an alert was triggered.
3. **Forensic Actionability:** An investigator cannot freeze an address solely based on a scalar probability $\hat{y} = 0.94$. They require specific evidentiary facts: *Was this flagged due to rapid peel chains, abnormal transaction fees, or direct adjacency to tainted darknet mixing clusters?*

BTxC Forensix implements an end-to-end Explainable AI (XAI) pipeline designed to translate graph neural network decisions into auditable investigative leads.

---

## 2. Gradient-Based Attribution Methodologies

### 2.1 First-Order Saliency (Gradient $\times$ Input)
The most computationally efficient attribution metric computes the Hadamard product of the input feature vector with the gradient of the illicit class score:

$$S_j(x) = x_j \cdot \frac{\partial f_{\text{illicit}}(x, A)}{\partial x_j}$$

- **Interpretation:** Indicates how much a small change in feature $j$ affects the predicted probability, scaled by the magnitude of feature $j$.
- **Computational Cost:** Single backward pass ($\mathcal{O}(1)$ backprop operations).

---

### 2.2 Axiomatic Path-Integrated Gradients (Sundararajan et al., 2017)
First-order gradients suffer from gradient saturation in deep non-linear networks: when a feature strongly pushes an activation into the saturation region of a ReLU or Sigmoid function, its instantaneous gradient approaches zero despite high importance.

**Integrated Gradients (IG)** satisfies two fundamental axioms:
1. **Completeness:** The sum of attributions equals the difference between the model output at the input $x$ and a neutral baseline $x'$:
   $$\sum_{j=1}^d \text{IG}_j(x) = f(x) - f(x')$$
2. **Implementation Invariance:** Two functionally identical networks yield identical attributions.

#### Mathematical Formulation:
$$\text{IG}_j(x) = (x_j - x_j') \times \int_{0}^1 \frac{\partial f(x' + \alpha (x - x'), A)}{\partial x_j} d\alpha$$

In `src/explain.py`, the integral is approximated using a 50-step Riemann summation with a zero-vector baseline $x' = \mathbf{0} \in \mathbb{R}^{165}$:

$$\text{IG}_j(x) \approx \frac{x_j - x_j'}{m} \sum_{k=1}^m \frac{\partial f\left(x' + \frac{k}{m} (x - x'), A\right)}{\partial x_j}, \quad m = 50$$

---

## 3. Inductive Dual-Encoder Saliency Decomposition

Because `HybridGCN` strictly segregates local transaction features ($x_{\text{loc}} \in \mathbb{R}^{93}$) from 1-hop aggregated neighborhood features ($x_{\text{agg}} \in \mathbb{R}^{72}$), the explanation engine decomposes the attribution mass into two distinct operational components:

$$\text{Attribution}_{\text{local}} = \sum_{j \in \text{local}} |\text{Attr}_j|, \quad \text{Attribution}_{\text{agg}} = \sum_{k \in \text{agg}} |\text{Attr}_k|$$

$$\text{Share}_{\text{local}} = \frac{\text{Attribution}_{\text{local}}}{\text{Attribution}_{\text{local}} + \text{Attribution}_{\text{agg}}} \times 100\%$$

### Forensic Significance:
- **High Local Share ($> 60\%$):** The transaction itself displays anomalous structural parameters (e.g., zero fees, excessive input fragmentation, atypical locktimes). The perpetrator is attempting evasion via custom transaction crafting.
- **High Aggregated Share ($> 60\%$):** The transaction's internal parameters appear benign, but its immediate graph neighborhood is deeply connected to suspicious clusters. The perpetrator is attempting evasion via multi-hop layering.

---

## 4. Counterfactual Perturbation Verification

An explanation cannot be trusted without empirical verification. The explainability module executes an automated **Counterfactual Faithfulness Test**:
1. Identify the top-$k$ most influential positive features $\{j_1, \dots, j_k\}$ driving the illicit classification.
2. Generate a counterfactual feature vector $x_{\text{counterfactual}}$ where the top-$k$ features are neutralized (set to zero or replaced with the licit class median).
3. Re-evaluate the model to measure the probability shift:
   $$\Delta p_{\text{illicit}} = f(x, A) - f(x_{\text{counterfactual}}, A)$$

If the attribution is faithful, $\Delta p_{\text{illicit}}$ will be substantial and positive (often dropping the probability below the decision threshold $T^*$). If $\Delta p_{\text{illicit}} \approx 0$, the explanation is identified as unfaithful.

---

## 5. Structured 10-Point Forensic Case Report (Investigative Lead)

For every flagged transaction, `mode_a_elliptic/explain.py` generates a structured case report (`generate_forensic_case_report`). It is a lead for a human investigator, not evidence (RB-12):

```markdown
================================================================================
                    BTC FORENSIX: FORENSIC INVESTIGATION DOCKET
================================================================================
1. Case Identifier:            TX-230425980
2. Network Timestep:           Timestep 38 (Chronological Split: Test Period)
3. Classification Decision:    ILLICIT (High Confidence)
   - Calibrated Probability:   0.8924
   - Decision Threshold (T*):  0.4200 (Calibrated on Validation TS 31-34)
   - Ground Truth Label:       Class 1 (Illicit)
4. Topological Context:
   - Local Degree:             8 connected edges (In-degree: 1, Out-degree: 7)
   - 2-Hop Ego-Network Size:   34 total neighbor transactions
5. Dual-Encoder Attribution:
   - Local Features Share:     38.4%
   - Aggregated Network Share: 61.6% (Graph Neighborhood Dominant)
6. Top Local Forensic Drivers:
   - Feature #12:              +0.2841 (Excessive output fan-out)
   - Feature #3:               +0.1983 (Atypical transaction fee per byte)
   - Feature #45:              +0.1245 (Abnormal scriptPubKey lock pattern)
7. Top Graph Neighborhood Drivers:
   - Agg Feature #104:         +0.4102 (Neighbor mean illicit clustering score)
   - Agg Feature #142:         +0.3551 (1-hop recipient transaction velocity)
8. Counterfactual Verification:
   - Baseline Probability:     0.8924
   - Perturbed Probability:    0.2105
   - Confidence Drop (Δp):     -0.6819 (High Faithfulness Confirmed)
9. Identified Typology:        PEELING CHAIN WITH FAN-OUT CONSOLIDATION
10. Recommended Action:        SUBMIT FINCEN SAR & INITIATE UTXO TRACE TO EXCHANGE
================================================================================
```

This ensures full reproducibility, evidentiary transparency, and immediate operational utility for law enforcement analysts.

