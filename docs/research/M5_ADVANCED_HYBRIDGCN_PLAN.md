# M5 Plan: Advanced HybridGCN

**Status:** COMPLETE (2026-11-17). Pre-registration `982fe4c`, lock `9ce78b8`, final test run once. Result in section 6 below; full write-up in `docs/research/MODE_A_RESULTS_DRAFT.md` section 9b. This plan text is kept as it was approved.

**Goal:** make the dual-encoder HybridGCN genuinely stronger, through components whose individual contribution is measured, and find out whether it can beat RF-165 (test PR-AUC 0.791, F1 0.773) under the same leakage-free protocol.

**Not a goal:** replacing HybridGCN with an unrelated architecture, or claiming success from one seed or from validation scores.

---

## 0. Honest framing (read first)

- **M5 is post hoc.** It is motivated by the M2 result (RF-165 > HybridGCN-165), and the Elliptic test period (ts 35–49) has already been looked at in M1–M4. Every architectural choice in M5 is therefore made on **validation only**. The test period is used **once**, after a pre-registration and a lock file are committed, as in M2. The thesis must state this origin.
- **Validation is a weak guide here.** In M2, validation PR-AUC (0.94–0.99) did not predict the test ranking, and every model collapses after ts 43. A variant can win on validation and still lose on test. That outcome will be reported as it is.
- **Realistic expectation.**
  - MLP-93 reaches 0.737 test PR-AUC, so an architecture that can fall back to "use the node's own features" (multi-scale, gating) has a reasonable chance of closing most of the 0.12 gap to RF.
  - *Beating* RF-165 is uncertain. RF is also the most stable model (seed SD 0.002).
  - Both outcomes are valid results.

## 1. Audit of the current implementation

Code: `mode_a_elliptic/models.py` (`HybridGCN`), `shared/models.py` (`SparseGCNLayer`), `shared/graph_builder.py`, `mode_a_elliptic/baselines.py` (`train_eval_hybrid_gcn`, `_train_graph_model`).

### 1.1 Current architecture

```
x (165, scaled on train nodes)
 ├─ x_local (93) ─ Linear→LN→ReLU→Dropout ─────────── h_local (d)
 └─ x_agg   (72) ─ Linear→LN→ReLU→Dropout ─────────── h_agg   (d)
                       concat [h_local ‖ h_agg] (2d)
                       Linear→LN→ReLU→Dropout  + h_local ── h0      (fusion, residual from LOCAL only)
 GCN-1:  Â·h0·W1 → LN → ReLU → Dropout   + h0  ─────────── h1
 GCN-2:  Â·h1·W2 → LN → ReLU → Dropout   (NO residual) ─── h2
 head:   Linear(h2) → logits (2)
 Â = D^-1/2 (A + I) D^-1/2, symmetric, self-loops; one adjacency per period (≤30, ≤34, ≤49)
```

Training: full batch (one gradient step per epoch), Adam, focal loss (unknown labels ignored), maximum 100 epochs, early stopping on **validation F1**, threshold = F1-max on validation.

### 1.2 Weaknesses found (each is a testable hypothesis)

| # | Weakness | Why it may hurt | Evidence so far |
|---|---|---|---|
| W1 | **The classifier sees only h2.** Layer 2 has no residual, so the head only gets features that were averaged with neighbours twice. | The most predictive signal on Elliptic is the node's own features: MLP-93 beats every GNN. The model cannot fall back to "ignore the graph" for nodes where neighbours are uninformative. | MLP-93 (0.737) > HybridGCN (0.668) |
| W2 | **Self and neighbour information share one weight** (Â with self-loops). A node's own representation gets weight 1/(deg+1). | High-degree nodes have their own signal diluted; this is over-smoothing in one step. | — |
| W3 | **Fusion is fixed concatenation**, and the residual comes from the local stream only. | The model cannot down-weight the aggregated stream when it is unhelpful. | MLP-165 (0.360) ≪ MLP-93 (0.737): the 72 aggregated features *hurt* a plain MLP under the temporal shift |
| W4 | **Mean-type aggregation only.** A GCN layer computes a weighted mean of neighbours. | Elliptic's aggregated features use neighbour max, min, SD and correlation (Elliptic paper), so a mean cannot reproduce or extend them. | Probe (§1.3): mean aggregation rebuilds only ~19% of their variance |
| W5 | **Shallow encoders, same width for both streams.** | 93 and 72 heterogeneous, heavy-tailed features go through one linear layer each. | — |
| W6 | **Training recipe.** At most 100 full-batch steps; early stopping on validation F1 (threshold-dependent and noisy) while selection uses PR-AUC; the selected lr is high (0.029). | Unstable training: best epoch 3–65, PR-AUC across seeds 0.51–0.71 vs RF 0.789–0.794. | M2 per-seed results |

### 1.3 Redundancy investigation (§5 of the brief): first result

"Is the GCN just relearning the 72 aggregated features?" was tested, not assumed. Label-free ridge regression, fitted on train-period nodes and scored on validation-period nodes:

| Inputs used to predict the 72 aggregated features | R² (validation, variance-weighted) | Features with R² > 0.8 |
|---|---|---|
| 93 local only (no graph) | −0.04 | 0 / 72 |
| local + 1-hop neighbour mean (what one GCN layer sees) | 0.19 | 1 / 72 |
| local + 1-hop + 2-hop means | 0.20 | 1 / 72 |

**Interpretation:**

- Linear mean aggregation reproduces only a small part of the aggregated features. The literal claim "the GCN recomputes the same features" is therefore **not supported**.
- The earlier wording ("the graph signal is already in Elliptic's features") should be read as "the *predictive* signal that graph models extract is already available to tabular models". M3 and M4 support that weaker claim.
- Design consequence: richer aggregators (max, SD) are a genuinely complementary direction (component C2).

The investigation continues in M5 with two trained controls: a no-graph dual encoder (V1) and the multi-aggregator variant (V6). Their difference measures what message passing adds beyond the features.

## 2. Proposed Advanced HybridGCN

```
x_local (93) ─ Enhanced encoder A ── h_l (d_l)    x_agg (72) ─ Enhanced encoder A ── h_a (d_a)
                                  └──────── Gated fusion B ────────┘
                                                h0 (d)
          ┌──────── adaptive propagation C (self ≠ neighbour, gated residual, optional in/out, optional max/SD) ────────┐
          h0 ──────────────► h1 ──────────────► h2
          └────────────── multi-scale combination D: h* = Σ_k a_k · h_k  (k = 0, 1, 2) ──────────────────────────┘
                                                h*
                              classifier E: LN → Linear → ReLU → Dropout → Linear → logits (2)
```

Every component is a switch on one class (`AdvancedHybridGCN`), so each can be turned on alone. The original `HybridGCN` class is **not modified**.

### Component A: Enhanced dual encoder

*Beginner:* each stream gets a slightly deeper "feature translator" with a shortcut, so it can learn more complex patterns without becoming harder to train. The two streams may have different sizes, because local features carry more signal.

*Technical:* a residual MLP block per stream, with d_l = d and d_a = d/2:

```
z  = ReLU(LN(W_in · x))
h  = z + Dropout(W_2 · ReLU(LN(W_1 · z)))
```

### Component B: Adaptive (gated) fusion

*Beginner:* instead of always mixing the two streams in a fixed way, the model learns a "volume knob" deciding how much to trust the aggregated features, separately for each transaction. If the aggregated features are misleading for a transaction (as MLP-165 suggests can happen), the knob turns them down.

*Technical:* with P_a = W_p · h_a projecting to d:

- scalar gate: g = σ(β), β ∈ ℝ;
- channel gate: g = σ(β), β ∈ ℝ^d;
- node gate (primary): g_i = σ(W_g · [h_l,i ‖ P_a h_a,i] + b) ∈ (0,1)^d.

Then `h0_i = LN(g_i ⊙ h_l,i + (1 − g_i) ⊙ P_a h_a,i) + h_l,i`.

The node gate is the M5 variant; scalar and channel gates are compared in a small validation-only side ablation.

### Component C: Adaptive message passing

*Beginner:* the current layer blends a transaction with its neighbours using fixed weights, so a busy transaction "drowns" in its neighbours. The new layer keeps "what I am" and "what my neighbours look like" separate, learns how much of each to use, and adds the update only as far as it helps (a learned gate on the shortcut). Optionally it treats money coming in differently from money going out.

*Technical:* with Ā = row-normalised adjacency **without** self-loops, built per period as now (no future edges):

```
m_i       = Σ_j Ā_ij · h_j · W_nbr                              (neighbour message)
          [directed option: Ā_in · h · W_in + Ā_out · h · W_out]
α_i       = σ(w_αᵀ · [h_i ‖ m_i])                               (node-wise self vs neighbour weight)
u_i       = LN(α_i · h_i W_self + (1 − α_i) · m_i)
h_i^(k+1) = h_i^(k) + σ(ρ_k) · Dropout(ReLU(u_i))               (learnable residual gate, ρ_k scalar)
```

**C2, multi-aggregator (motivated by §1.3):** m_i = [mean_j ‖ max_j ‖ SD_j] of the neighbours' (h_j W_nbr), followed by a linear map back to d. These statistics are of the same kind Elliptic used to build its aggregated features, computed here on *learned* representations and over 2 hops. All operations are sparse (scatter-max / scatter-mean over 234,355 edges).

*Attention-based message passing* (GAT-style edge weights) is **deferred**. Direction already gave no benefit in M2, and attention adds cost and variance. It is added as a follow-up only if component C improves validation PR-AUC.

### Component D: Multi-scale representation

*Beginner:* the model looks at three views of each transaction: itself (0 hops), its direct neighbourhood (1 hop) and its wider neighbourhood (2 hops). It learns how much each view matters. If the graph does not help, it can put all the weight on "itself", which is exactly what the MLP does well. This directly fixes W1.

*Technical (jumping knowledge with learned scale weights):*

```
a   = softmax(γ),  γ ∈ ℝ³        (global)
      [node option: a_i = softmax(W_s · [h0 ‖ h1 ‖ h2]_i)]
h*_i = Σ_{k=0..2} a_k · h_i^(k)
```

### Component E: Classifier head

A 2-layer head, `logits = W_o · Dropout(ReLU(W_h · LN(h*)))`. Binary objective unchanged: focal loss over labeled training nodes, unknown nodes ignored.

## 3. Experiment plan (M5)

### 3.1 Configurations

| ID | Name | Components |
|---|---|---|
| V0 | OriginalHybridGCN-M5 | current architecture, trained with the M5 recipe (fair ablation baseline) |
| V1 | HybridNoGraph (control) | dual encoder + head, **no message passing**: what the graph adds |
| V2 | HybridGCN_EnhancedEncoder | V0 + A |
| V3 | HybridGCN_GatedFusion | V0 + B (node gate) |
| V4 | HybridGCN_AdaptivePropagation | V0 + C (self/neighbour gate, gated residual, in/out) |
| V5 | HybridGCN_MultiScale | V0 + D |
| V6 | HybridGCN_MultiAggregator | V0 + C2 (mean/max/SD) |
| V7 | HybridGCN_AdvancedFull | V0 + every component that passes the inclusion rule (3.3), + E |

Historical references (not re-run): RF-165, MLP-93, HybridGCN-165 and DirectedHybridGCN-165 from M2. The M2 HybridGCN result stays untouched; V0 is a new run.

### 3.2 Training recipe (identical for V0–V7)

- Protocol unchanged:
  - split 1–30 / 31–34 / 35–49;
  - scaler fitted on train nodes;
  - LayerNorm only (no BatchNorm);
  - unknown labels masked;
  - per-period adjacency;
  - threshold = F1-max on validation;
  - exactly the 165 Elliptic features.
- Maximum 200 epochs. Early stopping on **validation PR-AUC**, aligned with the selection metric (W6). Patience is in the search space.
- Tuning:
  - 12 random-search trials per configuration, identical trial list for all eight (shared stream, as in M2);
  - trial 0 = the M2-selected HybridGCN hyperparameters;
  - 2 tuning seeds (1001, 1002), selection by mean validation PR-AUC;
  - **test labels masked during all tuning**.
- Search space = the M2 neural space, plus patience {15, 25, 40}.

### 3.3 Staged workflow

1. **Implementation + unit tests**, on branch `milestone/m5-advanced-hybridgcn`.
2. **Tune V0–V6** (validation only).
3. **Inclusion rule for V7, fixed now:** a component enters AdvancedFull if its variant's selected mean validation PR-AUC ≥ V0's + 0.005. If no component qualifies, V7 = V0 + D (the W1 fix) and this is reported.
4. **Tune V7** (validation only).
5. **Side ablations, validation only:** scalar vs channel vs node gate; global vs node-wise scale weights.
6. **Pre-registration + lock file committed** (selected hyperparameters for V0–V7), before any M5 test metric.
7. **Final locked test:** V0–V7 × 10 seeds (the M2 final seeds). Checkpoints, predictions and provenance saved; reproducibility check (reload + retrain of one seed).
8. **Statistics.**
   - Primary comparisons, Holm over 3, per metric:
     - V7 − RF-165;
     - V7 − V0;
     - V7 − V1.
   - Exact Wilcoxon over seeds, plus the hierarchical bootstrap.
   - Secondary (exploratory): each Vk − V0 (ablation table); V6 − V1 (redundancy question); early vs late windows.

### 3.4 Decision rules (fixed now)

- "AdvancedFull **beats Random Forest**" only if V7 − RF-165 is positive with Holm p < 0.05, on that metric.
- "The new components **improve HybridGCN**" only if V7 − V0 is positive and significant.
- "The **graph part contributes**" only if V7 − V1 is positive and significant.
- Otherwise: "no significant difference", whichever direction the means point.

### 3.5 Compute estimate (CPU)

- Tuning: 8 configurations × 12 trials × 2 seeds = 192 runs, about 10–14 h.
- Final: 80 runs, about 4–6 h.
- Total: roughly 1 day of unattended compute.

## 4. Files

| File | Change |
|---|---|
| `mode_a_elliptic/models_advanced.py` | **new**: `AdvancedHybridGCN` with component switches; gated fusion, adaptive and multi-aggregator propagation, multi-scale, head |
| `mode_a_elliptic/m5/{__init__,common,tune,final,stats}.py` | **new**: M5 runner (validation-only tuning, lock check, final evaluation, statistics), reusing the M2 infrastructure |
| `mode_a_elliptic/configs/m5_preregistration.yaml` | **new**: committed before tuning |
| `mode_a_elliptic/configs/m5_selected_configs.json` | **new**: lock file, committed before the final test |
| `mode_a_elliptic/tests/test_models_advanced.py` | **new**: unit tests (below) |
| `app/main.py` | register `m5` |
| `docs/research/MODE_A_RESULTS_DRAFT.md`, project guide PDF | M5 section after the results exist |

**Not touched:** `models.py` (`HybridGCN`), `baselines.py`, the M1–M4 runners and all historical results.

Unit tests:

- output shapes;
- every gate in (0, 1);
- no `BatchNorm` anywhere;
- **V1 output invariant to the adjacency** (proves "no graph");
- **temporal causality:** changing features or edges of a later timestep leaves earlier nodes' outputs unchanged;
- scatter-max and scatter-SD match a dense reference on a toy graph;
- determinism under a fixed seed;
- switches off ⇒ same forward structure as the original.

## 5. Viva notes

- **Why not just tune RF away or drop it?** RF is the standard Elliptic baseline. M5 tries to beat it fairly; it does not avoid it.
- **Why ablations?** Without them, an improvement cannot be attributed to any component. "AdvancedFull is better" alone would not show *which idea* worked.
- **Why validation-only development?** Because the test set has already been looked at. Using it again for choices would make any M5 "win" untrustworthy.
- **What if M5 still loses to RF?** Then the thesis gains a stronger, better-understood HybridGCN, an ablation showing which design ideas matter for graph fraud detection, and a well-tested answer to "can architecture close the gap on Elliptic?".

## 6. Result (added after the final test)

Source: `outputs/mode_a/runs/m5_stats_20261116/stats.{json,md}` (80 runs, 10 seeds per variant).

- **V7 − RF-165:** PR-AUC −0.096, F1 −0.100, 0/10 seeds, Holm p = 0.006. AdvancedFull does **not** beat the random forest; it is significantly worse.
- **V7 − V0:** PR-AUC −0.030, F1 −0.018, Holm p = 0.23. The components do **not** improve HybridGCN (no significant difference).
- **V7 − V1:** PR-AUC +0.026 (Holm p = 0.21), F1 +0.051 (Holm p = 0.020, 9/10 seeds; bootstrap CI [−0.010, +0.130]). The graph part contributes on F1 only, and fragilely.
- **Best variant on test:** V5 multi-scale, PR-AUC 0.739, F1 0.715. Exploratory only: it equals MLP-93 and stays below RF-165.
- **Targets** (PR-AUC > 0.791, F1 > 0.773): not met by any variant.
- **Validation vs test:** Spearman ρ = −0.40 across V0–V7. V4, V6 and V7 were best on validation (0.983) and among the weakest on test. As section 0 anticipated, validation was a weak guide; this is reported as a finding.
- **Compute:**
  - V0 and V1 ran on the laptop; V2–V7 on Kaggle CPU, from the same commit with SHA-256-checked data and pinned libraries.
  - Cross-machine agreement is about 1e-4.
  - Same-machine retrain of seed 42 is bit-identical for all 8 variants.
