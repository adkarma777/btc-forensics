r"""
src/models.py
-------------
Graph Convolutional Networks (GCNs), Dual-Encoder Hybrid Graph Architectures,
Multilayer Perceptrons (MLPs), and Imbalance Loss Functions for Bitcoin Transaction Forensics.

Key Anti-Leakage & Architectural Invariants:
  1. LayerNorm replaces BatchNorm1d to eliminate trans-temporal cross-node normalization leakage.
  2. Scientifically defined Hybrid GCNs isolate Local (93) and Aggregated (72) feature encoders
     before fusing them through an explicit fusion layer with residual connections into GCN message passing.
  3. Sparse COO matrix operations prevent dense O(N^2) memory footprint.
"""

from __future__ import annotations

import logging
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


# ── Sparse Graph Convolution Layer ───────────────────────────────────────────

class SparseGCNLayer(nn.Module):
    r"""
    Sparse Graph Convolutional Layer:
      H^(l+1) = \hat{A} * H^(l) * W + b
    where \hat{A} is a PyTorch Sparse COO Tensor.
    """
    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(in_features, out_features))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x: torch.Tensor, norm_adj_sparse: torch.Tensor) -> torch.Tensor:
        # 1. Feature transformation: support = X * W  [N, out_features]
        support = torch.matmul(x, self.weight)
        # 2. Sparse message passing: output = \hat{A} * support  [N, out_features]
        output = torch.sparse.mm(norm_adj_sparse, support)
        if self.bias is not None:
            output = output + self.bias
        return output


# ── Directed Sparse Graph Convolution Layer ───────────────────────────────────

class DirectedSparseGCNLayer(nn.Module):
    r"""
    Directed Graph Convolutional Layer with separate incoming and outgoing message passing:
      H^(l+1) = \hat{A}_in * H^(l) * W_in + \hat{A}_out * H^(l) * W_out + H^(l) * W_self + b
    where \hat{A}_in propagates fund-flow forward (parent to child) and \hat{A}_out propagates origin backward.
    """
    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight_in = nn.Parameter(torch.empty(in_features, out_features))
        self.weight_out = nn.Parameter(torch.empty(in_features, out_features))
        self.weight_self = nn.Parameter(torch.empty(in_features, out_features))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.weight_in)
        nn.init.xavier_uniform_(self.weight_out)
        nn.init.xavier_uniform_(self.weight_self)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x: torch.Tensor, adj_in: torch.Tensor, adj_out: torch.Tensor) -> torch.Tensor:
        h_in = torch.sparse.mm(adj_in, torch.matmul(x, self.weight_in))
        h_out = torch.sparse.mm(adj_out, torch.matmul(x, self.weight_out))
        h_self = torch.matmul(x, self.weight_self)
        output = h_in + h_out + h_self
        if self.bias is not None:
            output = output + self.bias
        return output


# ── Sparse GCN (Baseline with LayerNorm Anti-Leakage) ──────────────────────────

class SparseGCN(nn.Module):
    """
    Sparse Graph Convolutional Network.
    Uses LayerNorm (instead of BatchNorm1d) to strictly avoid trans-temporal leakage across nodes.
    """
    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 64,
        out_dim: int = 2,
        num_layers: int = 2,
        dropout: float = 0.2,
        use_layernorm: bool = True,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.out_dim = out_dim
        self.num_layers = num_layers
        self.dropout = dropout
        self.use_layernorm = use_layernorm

        self.layers = nn.ModuleList()
        self.layer_norms = nn.ModuleList()

        # First layer
        self.layers.append(SparseGCNLayer(in_dim, hidden_dim))
        if use_layernorm:
            self.layer_norms.append(nn.LayerNorm(hidden_dim))

        # Intermediate hidden layers
        for _ in range(num_layers - 2):
            self.layers.append(SparseGCNLayer(hidden_dim, hidden_dim))
            if use_layernorm:
                self.layer_norms.append(nn.LayerNorm(hidden_dim))

        # Output classification layer
        self.out_layer = SparseGCNLayer(hidden_dim if num_layers > 1 else in_dim, out_dim)

    def forward(self, x: torch.Tensor, norm_adj_sparse: torch.Tensor) -> torch.Tensor:
        h = x
        for idx, layer in enumerate(self.layers):
            h = layer(h, norm_adj_sparse)
            if self.use_layernorm:
                h = self.layer_norms[idx](h)
            h = F.relu(h)
            h = F.dropout(h, p=self.dropout, training=self.training)

        logits = self.out_layer(h, norm_adj_sparse)
        return logits


class DirectedSparseGCN(nn.Module):
    """
    2-Layer Directed Sparse Graph Convolutional Network.
    Separately learns from incoming (parent-to-child) and outgoing (child-to-parent) flows.
    Uses LayerNorm for leak-free channel normalization.
    """
    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 64,
        out_dim: int = 2,
        dropout: float = 0.2,
        use_layernorm: bool = True,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.out_dim = out_dim
        self.dropout = dropout
        self.use_layernorm = use_layernorm

        self.layer1 = DirectedSparseGCNLayer(in_dim, hidden_dim)
        self.ln1 = nn.LayerNorm(hidden_dim) if use_layernorm else nn.Identity()
        self.layer2 = DirectedSparseGCNLayer(hidden_dim, out_dim)

    def forward(self, x: torch.Tensor, adj_in: torch.Tensor, adj_out: torch.Tensor) -> torch.Tensor:
        h = self.layer1(x, adj_in, adj_out)
        h = self.ln1(h)
        h = F.relu(h)
        h = F.dropout(h, p=self.dropout, training=self.training)
        logits = self.layer2(h, adj_in, adj_out)
        return logits


# ── Proposed Scientifically Defined Hybrid GCN ────────────────────────────────

class HybridGCN(nn.Module):
    r"""
    Proposed Dual-Encoder Hybrid Graph Convolutional Network.
    Separates Local Features (X_local, cols 0..92) and Aggregated Features (X_agg, cols 93..end),
    projects both into latent space, fuses them with residual gating, and performs
    sparse graph convolutional message passing.

    Architecture:
      1. LocalFeatureEncoder(X_local)       -> h_local  [N, hidden_dim]
      2. AggregatedFeatureEncoder(X_agg)    -> h_agg    [N, hidden_dim]
      3. FeatureFusionLayer([h_local || h_agg]) -> h_fused  [N, hidden_dim] (with h_local residual)
      4. SparseGCNMessagePassing(h_fused, A)    -> h_graph  [N, hidden_dim] (with h_fused residual)
      5. ClassificationHead(h_graph)            -> Logits   [N, 2]
    """
    def __init__(
        self,
        in_dim: int = 165,
        local_dim: int = 93,
        hidden_dim: int = 64,
        out_dim: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.local_dim = min(local_dim, in_dim)
        self.agg_dim = in_dim - self.local_dim
        self.hidden_dim = hidden_dim
        self.out_dim = out_dim
        self.dropout = dropout

        # 1. Local feature encoder
        self.local_encoder = nn.Sequential(
            nn.Linear(self.local_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # 2. Aggregated feature encoder (or identity if agg_dim is 0)
        if self.agg_dim > 0:
            self.agg_encoder = nn.Sequential(
                nn.Linear(self.agg_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            )
            fusion_in = hidden_dim * 2
        else:
            self.agg_encoder = None
            fusion_in = hidden_dim

        # 3. Fusion layer
        self.fusion = nn.Sequential(
            nn.Linear(fusion_in, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # 4. Graph message-passing layers
        self.gcn1 = SparseGCNLayer(hidden_dim, hidden_dim)
        self.ln_gcn1 = nn.LayerNorm(hidden_dim)
        self.gcn2 = SparseGCNLayer(hidden_dim, hidden_dim)
        self.ln_gcn2 = nn.LayerNorm(hidden_dim)

        # 5. Classification head
        self.head = nn.Linear(hidden_dim, out_dim)

    def forward(self, x: torch.Tensor, norm_adj_sparse: torch.Tensor) -> torch.Tensor:
        x_local = x[:, :self.local_dim]
        h_local = self.local_encoder(x_local)

        if self.agg_encoder is not None:
            x_agg = x[:, self.local_dim:]
            h_agg = self.agg_encoder(x_agg)
            fused_input = torch.cat([h_local, h_agg], dim=-1)
        else:
            fused_input = h_local

        h_fused = self.fusion(fused_input) + h_local  # residual skip connection

        # Graph Convolution Layer 1 with residual connection
        h_graph1 = self.gcn1(h_fused, norm_adj_sparse)
        h_graph1 = self.ln_gcn1(h_graph1)
        h_graph1 = F.relu(h_graph1)
        h_graph1 = F.dropout(h_graph1, p=self.dropout, training=self.training)
        h_graph1 = h_graph1 + h_fused  # skip connection

        # Graph Convolution Layer 2
        h_graph2 = self.gcn2(h_graph1, norm_adj_sparse)
        h_graph2 = self.ln_gcn2(h_graph2)
        h_graph2 = F.relu(h_graph2)
        h_graph2 = F.dropout(h_graph2, p=self.dropout, training=self.training)

        logits = self.head(h_graph2)
        return logits


class DirectedHybridGCN(nn.Module):
    r"""
    Proposed Directed Dual-Encoder Hybrid Graph Convolutional Network.
    Combines dual-encoder feature fusion with asymmetric incoming and outgoing
    directed graph message-passing operators (\hat{A}_in, \hat{A}_out).
    """
    def __init__(
        self,
        in_dim: int = 165,
        local_dim: int = 93,
        hidden_dim: int = 64,
        out_dim: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.local_dim = min(local_dim, in_dim)
        self.agg_dim = in_dim - self.local_dim
        self.hidden_dim = hidden_dim
        self.out_dim = out_dim
        self.dropout = dropout

        self.local_encoder = nn.Sequential(
            nn.Linear(self.local_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        if self.agg_dim > 0:
            self.agg_encoder = nn.Sequential(
                nn.Linear(self.agg_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            )
            fusion_in = hidden_dim * 2
        else:
            self.agg_encoder = None
            fusion_in = hidden_dim

        self.fusion = nn.Sequential(
            nn.Linear(fusion_in, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        self.dir_gcn1 = DirectedSparseGCNLayer(hidden_dim, hidden_dim)
        self.ln_gcn1 = nn.LayerNorm(hidden_dim)
        self.dir_gcn2 = DirectedSparseGCNLayer(hidden_dim, hidden_dim)
        self.ln_gcn2 = nn.LayerNorm(hidden_dim)

        self.head = nn.Linear(hidden_dim, out_dim)

    def forward(self, x: torch.Tensor, adj_in: torch.Tensor, adj_out: torch.Tensor) -> torch.Tensor:
        x_local = x[:, :self.local_dim]
        h_local = self.local_encoder(x_local)

        if self.agg_encoder is not None:
            x_agg = x[:, self.local_dim:]
            h_agg = self.agg_encoder(x_agg)
            fused_input = torch.cat([h_local, h_agg], dim=-1)
        else:
            fused_input = h_local

        h_fused = self.fusion(fused_input) + h_local

        # Directed Message Passing Layer 1
        h_dir1 = self.dir_gcn1(h_fused, adj_in, adj_out)
        h_dir1 = self.ln_gcn1(h_dir1)
        h_dir1 = F.relu(h_dir1)
        h_dir1 = F.dropout(h_dir1, p=self.dropout, training=self.training)
        h_dir1 = h_dir1 + h_fused  # residual skip

        # Directed Message Passing Layer 2
        h_dir2 = self.dir_gcn2(h_dir1, adj_in, adj_out)
        h_dir2 = self.ln_gcn2(h_dir2)
        h_dir2 = F.relu(h_dir2)
        h_dir2 = F.dropout(h_dir2, p=self.dropout, training=self.training)

        logits = self.head(h_dir2)
        return logits


# ── Tabular MLP Baseline (No Message Passing) ─────────────────────────────────

class TabularMLP(nn.Module):
    """
    Multilayer Perceptron for node features only (without graph propagation).
    Uses LayerNorm to prevent cross-node temporal leakage.
    """
    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 64,
        out_dim: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.ln2 = nn.LayerNorm(hidden_dim // 2)
        self.out = nn.Linear(hidden_dim // 2, out_dim)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, *args) -> torch.Tensor:
        h = F.relu(self.ln1(self.fc1(x)))
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = F.relu(self.ln2(self.fc2(h)))
        h = F.dropout(h, p=self.dropout, training=self.training)
        logits = self.out(h)
        return logits


# ── Imbalance Loss Functions ──────────────────────────────────────────────────

class FocalLoss(nn.Module):
    r"""
    Focal Loss for Extreme Class Imbalance:
      FL(p_t) = -\alpha_t * (1 - p_t)^\gamma * \log(p_t)
    Down-weights easy well-classified transactions and forces gradient updates on rare illicit entities.
    """
    def __init__(
        self,
        alpha: float = 0.75,
        gamma: float = 2.0,
        ignore_index: int = -1,
        reduction: str = "mean",
    ):
        super().__init__()
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.ignore_index = ignore_index
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if self.ignore_index is not None:
            valid_mask = (targets != self.ignore_index)
            if not valid_mask.any():
                return torch.tensor(0.0, device=logits.device, requires_grad=True)
            logits = logits[valid_mask]
            targets = targets[valid_mask]

        ce_loss = F.cross_entropy(logits, targets, reduction="none")
        pt = torch.exp(-ce_loss).clamp(min=1e-7, max=1.0 - 1e-7)
        alpha_tensor = torch.tensor(self.alpha, device=targets.device)
        alpha_t = torch.where(targets == 1, alpha_tensor, 1.0 - alpha_tensor)
        focal_loss = alpha_t * ((1.0 - pt) ** self.gamma) * ce_loss

        if self.reduction == "mean":
            return focal_loss.mean()
        elif self.reduction == "sum":
            return focal_loss.sum()
        return focal_loss


def create_loss_function(
    loss_type: str = "focal",
    alpha: float = 0.75,
    gamma: float = 2.0,
    pos_weight: float = 5.0,
    ignore_index: int = -1,
) -> nn.Module:
    """Factory for selecting appropriate class-imbalance loss."""
    if loss_type == "focal":
        return FocalLoss(alpha=alpha, gamma=gamma, ignore_index=ignore_index)
    elif loss_type == "weighted_ce":
        weights = torch.tensor([1.0, pos_weight], dtype=torch.float32)
        return nn.CrossEntropyLoss(weight=weights, ignore_index=ignore_index)
    elif loss_type == "ce":
        return nn.CrossEntropyLoss(ignore_index=ignore_index)
    else:
        raise ValueError(f"Unsupported loss type: {loss_type}")
