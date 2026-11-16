r"""
mode_a_elliptic/models_advanced.py
----------------------------------
Milestone M5: AdvancedHybridGCN, the dual-encoder HybridGCN extended with switchable components so
that each one's contribution can be measured (docs/research/M5_ADVANCED_HYBRIDGCN_PLAN.md).

The original HybridGCN (mode_a_elliptic/models.py) is NOT modified. With every switch at its default
value ("basic" encoder, "concat" fusion, "gcn" propagation, no multi-scale, "linear" head) this class
has exactly the same modules, parameter names and forward computation as HybridGCN, so a HybridGCN
state_dict loads into it unchanged (tested).

Components
  A  encoder      "basic" | "resmlp"           residual MLP encoders; aggregated stream gets d/2
  B  fusion       "concat" | "scalar" | "channel" | "node"   learnable gate between the two streams
  C  propagation  "gcn" | "adaptive" | "multiagg" | "adaptive_multiagg" | "none"
                  adaptive: separate self / neighbour weights, node-wise gate, learnable residual gate
                  multiagg: neighbour mean + max + SD of learned messages (GraphSAGE-style)
     directed     bool, separate incoming / outgoing neighbour weights (adaptive variants only)
  D  multiscale   "off" | "global" | "node"     learned combination of the 0-, 1- and 2-hop representations
  E  head         "linear" | "mlp"

Graph input: a GraphBundle built for one period (only edges among nodes up to that period), so no
component can read a later period. LayerNorm only; no BatchNorm (CLAUDE.md invariant 3).
"""

from __future__ import annotations

import dataclasses
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from shared.models import SparseGCNLayer


# ── Graph bundle ─────────────────────────────────────────────────────────────

@dataclasses.dataclass
class GraphBundle:
    """All graph operators of one period. Edges must already be filtered to that period."""
    a_hat: torch.Tensor          # D^-1/2 (A+I) D^-1/2, symmetric (the original GCN operator)
    a_row: torch.Tensor          # row-normalised undirected adjacency, no self-loops
    a_in: torch.Tensor           # row-normalised: row v averages v's parents (src -> v)
    a_out: torch.Tensor          # row-normalised: row v averages v's children (v -> dst)
    und: torch.Tensor            # [2, E2] (target, source) pairs, both directions, no self-loops
    inn: torch.Tensor            # [2, E]  (target=dst, source=src)
    out: torch.Tensor            # [2, E]  (target=src, source=dst)
    num_nodes: int


def _row_norm(tgt: np.ndarray, src: np.ndarray, n: int) -> torch.Tensor:
    deg = np.bincount(tgt, minlength=n).astype(np.float32)
    w = np.where(deg[tgt] > 0, 1.0 / np.maximum(deg[tgt], 1), 0).astype(np.float32)
    i = torch.tensor(np.vstack([tgt, src]), dtype=torch.int64)
    return torch.sparse_coo_tensor(i, torch.tensor(w), (n, n)).coalesce()


def build_graph_bundle(edge_index: np.ndarray, num_nodes: int) -> GraphBundle:
    from shared.graph_builder import build_sparse_normalized_laplacian
    e = np.asarray(edge_index, dtype=np.int64)
    keep = e[0] != e[1]
    src, dst = e[0][keep], e[1][keep]
    pairs = np.unique(np.vstack([src, dst]), axis=1) if src.size else np.zeros((2, 0), dtype=np.int64)
    src, dst = pairs[0], pairs[1]
    und = np.unique(np.hstack([np.vstack([dst, src]), np.vstack([src, dst])]), axis=1) if src.size else pairs
    return GraphBundle(
        a_hat=build_sparse_normalized_laplacian(e, num_nodes),
        a_row=_row_norm(und[0], und[1], num_nodes),
        a_in=_row_norm(dst, src, num_nodes),
        a_out=_row_norm(src, dst, num_nodes),
        und=torch.tensor(und, dtype=torch.int64),
        inn=torch.tensor(np.vstack([dst, src]), dtype=torch.int64),
        out=torch.tensor(np.vstack([src, dst]), dtype=torch.int64),
        num_nodes=num_nodes)


# ── Building blocks ──────────────────────────────────────────────────────────

def scatter_max(z: torch.Tensor, pairs: torch.Tensor, n: int) -> torch.Tensor:
    """Per target node: elementwise max of z[source] over its neighbours; 0 for nodes with none."""
    out = torch.zeros(n, z.shape[1], dtype=z.dtype)
    if pairs.shape[1] == 0:
        return out
    tgt, src = pairs[0], pairs[1]
    out = out.scatter_reduce(0, tgt.unsqueeze(1).expand(-1, z.shape[1]), z[src], reduce="amax", include_self=False)
    return out


def neighbour_stats(z: torch.Tensor, a_norm: torch.Tensor, pairs: torch.Tensor) -> torch.Tensor:
    """[mean || max || SD] of neighbour messages (row-normalised a_norm gives the mean)."""
    mean = torch.sparse.mm(a_norm, z)
    sq = torch.sparse.mm(a_norm, z * z)
    sd = torch.sqrt(torch.clamp(sq - mean * mean, min=0.0) + 1e-6)
    has = (torch.sparse.sum(a_norm, dim=1).to_dense() > 0).float().unsqueeze(1)
    return torch.cat([mean, scatter_max(z, pairs, z.shape[0]), sd * has], dim=-1)


class ResMLPEncoder(nn.Module):
    """z = ReLU(LN(W_in x)); h = z + Dropout(W_2 ReLU(LN(W_1 z)))."""

    def __init__(self, in_dim: int, dim: int, dropout: float):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(in_dim, dim), nn.LayerNorm(dim), nn.ReLU())
        self.block = nn.Sequential(nn.Linear(dim, dim), nn.LayerNorm(dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(dim, dim))
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        z = self.inp(x)
        return self.drop(z + self.block(z))


class AdaptiveLayer(nn.Module):
    r"""Message passing with separate self and neighbour transforms.
      m   = neighbour message: mean (Ā h W_nbr) or [mean||max||SD] mapped back to d; directed => in + out
      gated: a = sigmoid(w^T [h || m]);  u = LN(a * h W_self + (1 - a) * m);  h' = h + sigmoid(rho) * Drop(ReLU(u))
      plain: u = LN(h W_self + m);  returns Drop(ReLU(u)) (the model adds the original residual pattern)"""

    def __init__(self, dim: int, dropout: float, gated: bool, aggregator: str, directed: bool):
        super().__init__()
        self.gated, self.aggregator, self.directed, self.dropout = gated, aggregator, directed, dropout
        self.w_self = nn.Linear(dim, dim, bias=False)
        streams = 2 if directed else 1
        self.w_nbr = nn.ModuleList([nn.Linear(dim, dim, bias=False) for _ in range(streams)])
        if aggregator == "multi":
            self.agg_proj = nn.ModuleList([nn.Linear(3 * dim, dim) for _ in range(streams)])
        self.ln = nn.LayerNorm(dim)
        if gated:
            self.alpha = nn.Linear(2 * dim, 1)
            self.rho = nn.Parameter(torch.zeros(1))

    def message(self, h: torch.Tensor, g: GraphBundle) -> torch.Tensor:
        ops = [(g.a_in, g.inn), (g.a_out, g.out)] if self.directed else [(g.a_row, g.und)]
        m = 0
        for k, (a, pairs) in enumerate(ops):
            z = self.w_nbr[k](h)
            if self.aggregator == "multi":
                m = m + self.agg_proj[k](neighbour_stats(z, a, pairs))
            else:
                m = m + torch.sparse.mm(a, z)
        return m

    def forward(self, h: torch.Tensor, g: GraphBundle) -> torch.Tensor:
        m = self.message(h, g)
        if self.gated:
            a = torch.sigmoid(self.alpha(torch.cat([h, m], dim=-1)))
            u = self.ln(a * self.w_self(h) + (1 - a) * m)
            return h + torch.sigmoid(self.rho) * F.dropout(F.relu(u), p=self.dropout, training=self.training)
        u = self.ln(self.w_self(h) + m)
        return F.dropout(F.relu(u), p=self.dropout, training=self.training)


# ── Model ────────────────────────────────────────────────────────────────────

class AdvancedHybridGCN(nn.Module):
    ENCODERS = ("basic", "resmlp")
    FUSIONS = ("concat", "scalar", "channel", "node")
    PROPAGATIONS = ("gcn", "adaptive", "multiagg", "adaptive_multiagg", "none")
    MULTISCALES = ("off", "global", "node")
    HEADS = ("linear", "mlp")

    def __init__(self, in_dim: int = 165, local_dim: int = 93, hidden_dim: int = 64, out_dim: int = 2,
                 dropout: float = 0.2, encoder: str = "basic", fusion: str = "concat", propagation: str = "gcn",
                 directed: bool = False, multiscale: str = "off", head: str = "linear"):
        super().__init__()
        assert encoder in self.ENCODERS and fusion in self.FUSIONS and propagation in self.PROPAGATIONS
        assert multiscale in self.MULTISCALES and head in self.HEADS
        assert not (directed and propagation in ("gcn", "none")), "directed applies to adaptive/multiagg propagation"
        self.in_dim, self.local_dim, self.agg_dim = in_dim, local_dim, in_dim - local_dim
        self.hidden_dim, self.dropout = hidden_dim, dropout
        self.encoder, self.fusion_kind, self.propagation, self.directed = encoder, fusion, propagation, directed
        self.multiscale, self.head_kind = multiscale, head
        d = hidden_dim
        d_agg = d if encoder == "basic" else max(d // 2, 8)

        # A. encoders (basic = identical to HybridGCN)
        if encoder == "basic":
            self.local_encoder = nn.Sequential(nn.Linear(local_dim, d), nn.LayerNorm(d), nn.ReLU(), nn.Dropout(dropout))
            self.agg_encoder = nn.Sequential(nn.Linear(self.agg_dim, d_agg), nn.LayerNorm(d_agg), nn.ReLU(), nn.Dropout(dropout))
        else:
            self.local_encoder = ResMLPEncoder(local_dim, d, dropout)
            self.agg_encoder = ResMLPEncoder(self.agg_dim, d_agg, dropout)

        # B. fusion (concat = identical to HybridGCN)
        if fusion == "concat":
            self.fusion = nn.Sequential(nn.Linear(d + d_agg, d), nn.LayerNorm(d), nn.ReLU(), nn.Dropout(dropout))
        else:
            self.agg_proj = nn.Linear(d_agg, d)
            self.fusion_ln = nn.LayerNorm(d)
            if fusion == "scalar":
                self.gate_param = nn.Parameter(torch.zeros(1))
            elif fusion == "channel":
                self.gate_param = nn.Parameter(torch.zeros(d))
            else:
                self.gate = nn.Linear(2 * d, d)

        # C. propagation (gcn = identical to HybridGCN)
        if propagation == "gcn":
            self.gcn1 = SparseGCNLayer(d, d)
            self.ln_gcn1 = nn.LayerNorm(d)
            self.gcn2 = SparseGCNLayer(d, d)
            self.ln_gcn2 = nn.LayerNorm(d)
        elif propagation != "none":
            gated = propagation in ("adaptive", "adaptive_multiagg")
            agg = "multi" if propagation in ("multiagg", "adaptive_multiagg") else "mean"
            self.prop1 = AdaptiveLayer(d, dropout, gated, agg, directed)
            self.prop2 = AdaptiveLayer(d, dropout, gated, agg, directed)

        # D. multi-scale
        n_scales = 1 if propagation == "none" else 3
        if multiscale == "global":
            self.scale_logits = nn.Parameter(torch.zeros(n_scales))
        elif multiscale == "node":
            self.scale_net = nn.Linear(n_scales * d, n_scales)

        # E. head (linear = identical to HybridGCN)
        if head == "linear":
            self.head = nn.Linear(d, out_dim)
        else:
            self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d, out_dim))

    # -- pieces, exposed for tests and explanations --
    def fusion_gate(self, h_l: torch.Tensor, p_a: torch.Tensor) -> Optional[torch.Tensor]:
        if self.fusion_kind == "scalar" or self.fusion_kind == "channel":
            return torch.sigmoid(self.gate_param).expand_as(h_l)
        if self.fusion_kind == "node":
            return torch.sigmoid(self.gate(torch.cat([h_l, p_a], dim=-1)))
        return None

    def scale_weights(self, hs) -> Optional[torch.Tensor]:
        if self.multiscale == "global":
            return torch.softmax(self.scale_logits, dim=0).expand(hs[0].shape[0], -1)
        if self.multiscale == "node":
            return torch.softmax(self.scale_net(torch.cat(hs, dim=-1)), dim=-1)
        return None

    def forward(self, x: torch.Tensor, g) -> torch.Tensor:
        h_l = self.local_encoder(x[:, :self.local_dim])
        h_a = self.agg_encoder(x[:, self.local_dim:])
        if self.fusion_kind == "concat":
            h0 = self.fusion(torch.cat([h_l, h_a], dim=-1)) + h_l
        else:
            p_a = self.agg_proj(h_a)
            gate = self.fusion_gate(h_l, p_a)
            h0 = self.fusion_ln(gate * h_l + (1 - gate) * p_a) + h_l

        if self.propagation == "none":
            hs = [h0]
        elif self.propagation == "gcn":
            a = g.a_hat if isinstance(g, GraphBundle) else g
            h1 = F.dropout(F.relu(self.ln_gcn1(self.gcn1(h0, a))), p=self.dropout, training=self.training) + h0
            h2 = F.dropout(F.relu(self.ln_gcn2(self.gcn2(h1, a))), p=self.dropout, training=self.training)
            hs = [h0, h1, h2]
        elif self.prop1.gated:                     # gated layers carry their own residual
            h1 = self.prop1(h0, g)
            h2 = self.prop2(h1, g)
            hs = [h0, h1, h2]
        else:                                      # plain layers: the original residual pattern
            h1 = self.prop1(h0, g) + h0
            h2 = self.prop2(h1, g)
            hs = [h0, h1, h2]

        w = self.scale_weights(hs)
        if w is None:
            h_star = hs[-1]
        else:
            h_star = sum(w[:, k:k + 1] * hs[k] for k in range(len(hs)))
        return self.head(h_star)
