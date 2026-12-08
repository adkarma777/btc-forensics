r"""
mode_a_elliptic/models.py
-------------------------
Mode A (Elliptic) model architectures: the proposed dual-encoder HybridGCN and
DirectedHybridGCN (93 local + 72 aggregated feature encoders).

Moved verbatim from src/models.py in migration Phase 2. The generic building blocks
(SparseGCNLayer, DirectedSparseGCNLayer, SparseGCN, DirectedSparseGCN, TabularMLP,
FocalLoss, create_loss_function) live in shared/models.py.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from shared.models import DirectedSparseGCNLayer, SparseGCNLayer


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


class FusionHybridGCN(nn.Module):
    r"""
    Milestone M9: tri-encoder HybridGCN (Mode A model + Mode B address heuristics).
    Identical to HybridGCN except for a third encoder. Column layout of x:
      [0, local_dim)                        transaction-intrinsic block       -> local encoder
      [local_dim, local_dim + agg_dim)      neighbourhood (predecessor) block -> aggregated encoder
      [local_dim + agg_dim, in_dim)         causal address heuristics         -> address encoder
    Fusion: Linear(3d -> d) + LayerNorm + ReLU + Dropout, plus the h_local residual; then the same two
    sparse GCN layers (skip after layer 1) and linear head as HybridGCN. LayerNorm only.
    """
    def __init__(self, in_dim: int, local_dim: int, agg_dim: int, hidden_dim: int = 64, out_dim: int = 2,
                 dropout: float = 0.2):
        super().__init__()
        assert 0 < local_dim and 0 < agg_dim and local_dim + agg_dim < in_dim
        self.in_dim, self.local_dim, self.agg_dim = in_dim, local_dim, agg_dim
        self.addr_dim = in_dim - local_dim - agg_dim
        self.hidden_dim, self.out_dim, self.dropout = hidden_dim, out_dim, dropout

        def enc(d_in: int) -> nn.Sequential:
            return nn.Sequential(nn.Linear(d_in, hidden_dim), nn.LayerNorm(hidden_dim), nn.ReLU(), nn.Dropout(dropout))

        self.local_encoder = enc(local_dim)
        self.agg_encoder = enc(agg_dim)
        self.addr_encoder = enc(self.addr_dim)
        self.fusion = nn.Sequential(nn.Linear(3 * hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.ReLU(),
                                    nn.Dropout(dropout))
        self.gcn1 = SparseGCNLayer(hidden_dim, hidden_dim)
        self.ln_gcn1 = nn.LayerNorm(hidden_dim)
        self.gcn2 = SparseGCNLayer(hidden_dim, hidden_dim)
        self.ln_gcn2 = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, out_dim)

    def forward(self, x: torch.Tensor, norm_adj_sparse: torch.Tensor) -> torch.Tensor:
        l, a = self.local_dim, self.local_dim + self.agg_dim
        h_local = self.local_encoder(x[:, :l])
        h_agg = self.agg_encoder(x[:, l:a])
        h_addr = self.addr_encoder(x[:, a:])
        h_fused = self.fusion(torch.cat([h_local, h_agg, h_addr], dim=-1)) + h_local
        h1 = F.dropout(F.relu(self.ln_gcn1(self.gcn1(h_fused, norm_adj_sparse))), p=self.dropout,
                       training=self.training) + h_fused
        h2 = F.dropout(F.relu(self.ln_gcn2(self.gcn2(h1, norm_adj_sparse))), p=self.dropout, training=self.training)
        return self.head(h2)
