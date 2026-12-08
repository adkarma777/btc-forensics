# Model Architecture and Mathematical Specifications
**Project:** BTxC Forensix  
**Focus:** Dual-Encoder Hybrid Graph Neural Networks for Bitcoin AML Forensics  
**Author:** Senior Graph Machine Learning Research Engineer & Bitcoin Forensics Architect  
**Date:** November 2026

---

## 1. Overview and Problem Formulation

In Bitcoin transaction network analysis, transactions are represented as nodes $V$ in a directed graph $G = (V, E)$, where directed edges $e = (u, v) \in E$ indicate that an output of transaction $u$ was spent as an input to transaction $v$. 

Let:
- $N = |V| = 203,769$ be the total number of transactions across 49 discrete timesteps.
- $X \in \mathbb{R}^{N \times 165}$ be the standardized numerical feature matrix.
- $Y \in \{0, 1, -1\}^N$ be the transaction labels, where $1$ denotes **illicit**, $0$ denotes **licit**, and $-1$ denotes **unknown**.

The objective is to learn a mapping $f_\theta: (X, A) \to [0, 1]^N$ estimating the posterior probability $P(Y_i = 1 \mid X, A)$ of transaction $i$ being illicit, evaluated under strict prospective temporal evaluation.

---

## 2. Feature Group Taxonomy & Inductive Dual-Encoder

The Elliptic benchmark features are fundamentally bipartite:
1. **Local Features ($X_{\text{loc}} \in \mathbb{R}^{N \times d_{\text{loc}}}$ where $d_{\text{loc}} = 93$):**  
   Transaction-intrinsic properties such as fee, transaction size, input/output counts, and locktime metadata.
2. **Aggregated Features ($X_{\text{agg}} \in \mathbb{R}^{N \times d_{\text{agg}}}$ where $d_{\text{agg}} = 72$):**  
   Heuristic aggregations (mean, standard deviation, minimum, maximum) of local features computed over 1-hop backward/forward transactions.

### 2.1 The Inductive Bias Mismatch
Standard Graph Convolutional Networks (GCNs) concatenate these features into a flat vector $X = [X_{\text{loc}} \,\|\, X_{\text{agg}}] \in \mathbb{R}^{N \times 165}$ and apply graph message passing directly. This is suboptimal because:
- $X_{\text{loc}}$ represents raw, unaggregated state.
- $X_{\text{agg}}$ represents already-aggregated neighborhood statistics from external graph heuristics.
- Forcing a single linear projection $W \in \mathbb{R}^{165 \times d}$ to project both domains ignores their structural heterogeneity.

### 2.2 Dual-Encoder Formulation
To respect this heterogeneity, the proposed `HybridGCN` employs independent non-linear encoder projections:

$$\mathbf{z}_{i, \text{loc}}^{(0)} = \sigma \Big( \text{LayerNorm} \big( X_{i, \text{loc}} W_{\text{loc}} + \mathbf{b}_{\text{loc}} \big) \Big) \in \mathbb{R}^{d_{\text{hidden}}}$$

$$\mathbf{z}_{i, \text{agg}}^{(0)} = \sigma \Big( \text{LayerNorm} \big( X_{i, \text{agg}} W_{\text{agg}} + \mathbf{b}_{\text{agg}} \big) \Big) \in \mathbb{R}^{d_{\text{hidden}}}$$

where:
- $W_{\text{loc}} \in \mathbb{R}^{93 \times d_{\text{hidden}}}$, $W_{\text{agg}} \in \mathbb{R}^{72 \times d_{\text{hidden}}}$
- $\sigma(\cdot) = \text{ReLU}(\cdot)$
- $d_{\text{hidden}} = 64$ by default.

### 2.3 Fusion Layer with Residual Skip Connection
The local and aggregated latent representations are concatenated and projected through a fusion layer with an identity residual skip connection from the local representation:

$$\mathbf{h}_i^{(0)} = \sigma \Big( \text{LayerNorm} \big( [\mathbf{z}_{i, \text{loc}}^{(0)} \,\|\, \mathbf{z}_{i, \text{agg}}^{(0)}] W_{\text{fuse}} + \mathbf{b}_{\text{fuse}} \big) \Big) + \mathbf{z}_{i, \text{loc}}^{(0)}$$

where $W_{\text{fuse}} \in \mathbb{R}^{2 d_{\text{hidden}} \times d_{\text{hidden}}}$. The residual connection ensures that transaction-intrinsic features are never overwhelmed by neighborhood representations.

---

## 3. Graph Message Passing Architectures

### 3.1 Model 1: Symmetric Dual-Encoder Hybrid GCN (`HybridGCN`)
For undirected or symmetrized message passing, let $\tilde{A} = A + I_N$ denote the adjacency matrix with added self-loops, and $\tilde{D}_{ii} = \sum_j \tilde{A}_{ij}$ be the corresponding degree matrix. The symmetric normalized adjacency is:

$$\hat{A}_{\text{sym}} = \tilde{D}^{-1/2} \tilde{A} \tilde{D}^{-1/2}$$

For layer $l \in \{0, \dots, L-1\}$:

$$Z^{(l+1)} = \hat{A}_{\text{sym}} H^{(l)} W_{\text{gcn}}^{(l)}$$

$$H^{(l+1)} = \sigma \Big( \text{LayerNorm} \big( Z^{(l+1)} \big) \Big)$$

$$\tilde{H}^{(l+1)} = \text{Dropout} \big( H^{(l+1)}, p \big)$$

The final illicit probability prediction is produced by a linear classification head:

$$\hat{y}_i = \text{Sigmoid} \big( H_i^{(L)} W_{\text{out}} + b_{\text{out}} \big) \in [0, 1]$$

where $W_{\text{out}} \in \mathbb{R}^{d_{\text{hidden}} \times 1}$.

---

### 3.2 Model 2: Directed Hybrid GCN (`DirectedHybridGCN`)
Bitcoin transactions form a strict directed acyclic provenance graph (UTXO inputs flow into transactions, which output new UTXOs). Symmetric message passing treats inflows (parent transactions) and outflows (spending child transactions) identically, discarding provenance flow.

`DirectedHybridGCN` incorporates dual asymmetric normalized graph operators:

1. **Inflow Adjacency ($\hat{A}_{\text{in}}$):** Tracks where funds originated (predecessors).
   $$\tilde{A}_{\text{in}} = A + I_N, \quad \tilde{D}_{\text{in}, ii} = \sum_j \tilde{A}_{\text{in}, ij}$$
   $$\hat{A}_{\text{in}} = \tilde{D}_{\text{in}}^{-1} \tilde{A}_{\text{in}}$$

2. **Outflow Adjacency ($\hat{A}_{\text{out}}$):** Tracks where funds departed (successors).
   $$\tilde{A}_{\text{out}} = A^T + I_N, \quad \tilde{D}_{\text{out}, ii} = \sum_j \tilde{A}_{\text{out}, ij}$$
   $$\hat{A}_{\text{out}} = \tilde{D}_{\text{out}}^{-1} \tilde{A}_{\text{out}}$$

#### Directed Convolutional Layer:
At layer $l$, representations are updated by convolving simultaneously along incoming edges, outgoing edges, and self-loops with distinct learnable weight matrices:

$$Z_{\text{in}}^{(l+1)} = \hat{A}_{\text{in}} H^{(l)} W_{\text{in}}^{(l)}$$

$$Z_{\text{out}}^{(l+1)} = \hat{A}_{\text{out}} H^{(l)} W_{\text{out}}^{(l)}$$

$$Z_{\text{self}}^{(l+1)} = H^{(l)} W_{\text{self}}^{(l)}$$

$$H^{(l+1)} = \sigma \Big( \text{LayerNorm} \big( Z_{\text{in}}^{(l+1)} + Z_{\text{out}}^{(l+1)} + Z_{\text{self}}^{(l+1)} \big) \Big)$$

This directional disentanglement allows the network to distinguish laundering fan-out patterns (e.g. peeling chains, mixing distribution) from aggregation fan-in patterns (e.g. consolidation sweeps).

---

## 4. Elimination of Trans-Temporal Leakage via Layer Normalization

### 4.1 The BatchNorm Vulnerability
In transductive and semi-supervised GNN literature, `nn.BatchNorm1d` is widely used. However, under full-graph computation:

$$\hat{h}_{i, c} = \frac{h_{i, c} - \mu_c}{\sqrt{\sigma_c^2 + \epsilon}}, \quad \text{where} \quad \mu_c = \frac{1}{|V|} \sum_{k \in V} h_{k, c}$$

If $V = V_{\text{train}} \cup V_{\text{val}} \cup V_{\text{test}}$, the mean $\mu_c$ is computed over both past and future nodes. Consequently:

$$\frac{\partial \hat{h}_{i}}{\partial h_j} \neq 0 \quad \text{for} \quad i \in V_{\text{train}}, \; j \in V_{\text{test}}$$

During backpropagation, training representations are directly influenced by the distribution of unobserved test nodes. This violates the fundamental requirement of prospective evaluation.

### 4.2 The LayerNorm Mathematical Guarantee
`nn.LayerNorm(C)` normalizes strictly across the channel/hidden dimension of an individual node $i$:

$$\hat{h}_{i, c} = \frac{h_{i, c} - \mu_i}{\sqrt{\sigma_i^2 + \epsilon}}, \quad \text{where} \quad \mu_i = \frac{1}{C} \sum_{c=1}^C h_{i, c}, \quad \sigma_i^2 = \frac{1}{C} \sum_{c=1}^C (h_{i, c} - \mu_i)^2$$

Because $\mu_i$ and $\sigma_i$ are functions solely of the feature vector $\mathbf{h}_i$:

$$\frac{\partial \hat{h}_{i}}{\partial \mathbf{h}_j} = \mathbf{0} \quad \forall j \neq i$$

**Theorem (Temporal Representation Invariance):**  
Let $G = (V, E)$ be a temporal graph partitioned into training nodes $V_{\le t}$ and future nodes $V_{> t}$. If the message passing operator satisfies $\hat{A}_{ij} = 0$ for all $j \in V_{> t}, i \in V_{\le t}$, and all normalization layers are $\text{LayerNorm}$, then for every training node $i \in V_{\le t}$:

$$\frac{\partial \hat{y}_i}{\partial X_j} = \mathbf{0} \quad \forall j \in V_{> t}$$

---

## 5. Loss Functions and Class Imbalance Handling

In the Elliptic dataset, labeled illicit transactions constitute only $\approx 9.7\%$ of all labeled transactions ($\approx 2.2\%$ of all nodes). Unweighted cross-entropy leads to trivial licit-biased classifiers.

### 5.1 Masked Class-Weighted Binary Cross-Entropy
Let $\mathcal{M}_{\text{train}} = \{i \in V_{\text{train}} \mid Y_i \in \{0, 1\}\}$ be the set of labeled training transactions. Unknown nodes ($Y_i = -1$) are strictly masked out:

$$\mathcal{L}_{\text{BCE}} = -\frac{1}{|\mathcal{M}_{\text{train}}|} \sum_{i \in \mathcal{M}_{\text{train}}} \Big[ w \cdot Y_i \log(\hat{y}_i + \epsilon) + (1 - Y_i) \log(1 - \hat{y}_i + \epsilon) \Big]$$

where $w = \frac{|V_{\text{licit}}|}{|V_{\text{illicit}}|} \approx \frac{23,951}{2,954} \approx 8.1$ balances the gradient magnitude.

### 5.2 Numerically Stable Masked Focal Loss
To dynamically focus gradient updates on hard, ambiguous boundary transactions:

$$p_{t, i} = \begin{cases} \hat{y}_i & \text{if } Y_i = 1 \\ 1 - \hat{y}_i & \text{if } Y_i = 0 \end{cases}$$

$$\alpha_{t, i} = \begin{cases} \alpha & \text{if } Y_i = 1 \\ 1 - \alpha & \text{if } Y_i = 0 \end{cases}$$

$$\mathcal{L}_{\text{Focal}} = -\frac{1}{|\mathcal{M}_{\text{train}}|} \sum_{i \in \mathcal{M}_{\text{train}}} \alpha_{t, i} (1 - p_{t, i})^\gamma \log(p_{t, i} + \epsilon)$$

Default hyperparameters: focusing parameter $\gamma = 2.0$, balancing factor $\alpha = 0.25$, numerical clamp $\epsilon = 10^{-7}$.

---

## 6. Optimal Decision Threshold Calibration

Because illicit transactions are rare, standard fixed thresholding ($T = 0.5$) yields suboptimal recall for money laundering detection.

### 6.1 Calibration Protocol
The decision threshold $T^*$ is calibrated **exclusively** on the validation period ($t \in [31, 34]$):

$$T^* = \arg\max_{T \in (0, 1)} F_1^{(\text{val})}(T; \hat{\mathbf{y}}_{\text{val}}, \mathbf{y}_{\text{val}})$$

where:
$$F_1^{(\text{val})}(T) = \frac{2 \cdot \text{Precision}(T) \cdot \text{Recall}(T)}{\text{Precision}(T) + \text{Recall}(T)}$$

### 6.2 Zero-Lookahead Inference
Once $T^*$ is selected from validation performance, it is applied directly and immutably to evaluate test period transactions ($t \in [35, 49]$):

$$\hat{C}_i = \mathbb{I}(\hat{y}_i \ge T^*) \quad \forall i \in V_{\text{test}}$$

No test labels are ever accessed or observed during threshold selection.

/