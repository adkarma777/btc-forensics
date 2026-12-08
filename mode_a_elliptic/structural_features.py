"""
mode_a_elliptic/structural_features.py
--------------------------------------
Milestone M3: 8 structural pattern features per Elliptic transaction, computed from the directed
edge list ONLY (never from labels or from the 165 anonymised features).

They are shape-based *proxies* for forensic patterns. Elliptic has no addresses and no BTC amounts,
so they do not detect sweeps, peeling chains or wash trading; they describe graph shapes that
resemble them. They replace the invalid 13-column "forensic bridge" (RB-03), which treated Elliptic
edges as UTXO address transactions, misaligned rows and was mostly constant.

Edge convention (Elliptic): txId1 -> txId2 = funds flow from transaction 1 to transaction 2.
"Parents" of v = transactions paying into v; "children" = transactions v pays into.

Temporal rule: a node's features use only edges whose endpoints both lie in the node's own
timestep, so no feature can depend on a later period. On Elliptic every edge is intra-timestep
(verified), so no edge is dropped; cross-timestep edges, if any, are dropped and counted.

Columns (fixed before any M3 run; thresholds chosen a priori, not tuned):
  0 log_in_degree        log1p(number of parents)
  1 log_out_degree       log1p(number of children)
  2 fan_in               1 if in_degree >= 3 and out_degree <= 1   (consolidation / sweep-like)
  3 fan_out              1 if out_degree >= 3 and in_degree <= 1   (distribution-like)
  4 chain_hop            1 if in_degree == 1 and out_degree == 1   (peeling-chain-like hop)
  5 log_chain_length     log1p(size of the run of connected chain hops containing v), 0 if not a hop
  6 split_rejoin         1 if some transaction reaches v along >= 2 distinct 2-step paths
                         (A->B->v and A->C->v: funds split and re-merge; a wash-like proxy)
  7 log_two_hop_sources  log1p(number of distinct transactions exactly 2 steps upstream)
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

STRUCTURAL_FEATURE_NAMES: List[str] = [
    "log_in_degree", "log_out_degree", "fan_in", "fan_out", "chain_hop",
    "log_chain_length", "split_rejoin", "log_two_hop_sources",
]
FAN_THRESHOLD = 3


def compute_structural_features(edge_index: np.ndarray, timesteps: np.ndarray,
                                num_nodes: int) -> Tuple[np.ndarray, Dict[str, int]]:
    """Return (features [num_nodes, 8] float32, info). Row i belongs to node index i, the same
    indexing as EllipticDataset.features / labels / timesteps."""
    edge_index = np.asarray(edge_index, dtype=np.int64)
    timesteps = np.asarray(timesteps)
    assert timesteps.shape == (num_nodes,)
    src, dst = edge_index[0], edge_index[1]
    keep = (timesteps[src] == timesteps[dst]) & (src != dst)
    src, dst = src[keep], dst[keep]
    info = {"edges_total": int(edge_index.shape[1]), "edges_used": int(keep.sum()),
            "edges_dropped_cross_timestep_or_self": int((~keep).sum())}

    A = sp.csr_matrix((np.ones(src.size, dtype=np.float64), (src, dst)), shape=(num_nodes, num_nodes))
    A.data[:] = 1.0                                   # collapse duplicate edges
    A.sum_duplicates()
    A.data[:] = 1.0
    indeg = np.asarray(A.sum(axis=0)).ravel()
    outdeg = np.asarray(A.sum(axis=1)).ravel()

    fan_in = (indeg >= FAN_THRESHOLD) & (outdeg <= 1)
    fan_out = (outdeg >= FAN_THRESHOLD) & (indeg <= 1)
    hop = (indeg == 1) & (outdeg == 1)

    # runs of consecutive chain hops: connected components of the subgraph induced by hop nodes
    chain_len = np.zeros(num_nodes)
    hop_idx = np.where(hop)[0]
    if hop_idx.size:
        H = A[hop_idx][:, hop_idx]
        _, comp = connected_components(H, directed=True, connection="weak")
        sizes = np.bincount(comp)
        chain_len[hop_idx] = sizes[comp]

    A2 = (A @ A).tocsc()                              # A2[u, v] = number of 2-step paths u -> . -> v
    two_hop = np.diff(A2.indptr)                      # distinct u per column v
    max_paths = np.zeros(num_nodes)
    if A2.nnz:
        nz_cols = np.repeat(np.arange(num_nodes), np.diff(A2.indptr))
        np.maximum.at(max_paths, nz_cols, A2.data)
    split_rejoin = max_paths >= 2

    X = np.column_stack([np.log1p(indeg), np.log1p(outdeg), fan_in, fan_out, hop,
                         np.log1p(chain_len), split_rejoin, np.log1p(two_hop)]).astype(np.float32)
    assert X.shape == (num_nodes, len(STRUCTURAL_FEATURE_NAMES))
    assert np.isfinite(X).all()
    info.update({f"count_{n}": int(X[:, i].sum()) for i, n in enumerate(STRUCTURAL_FEATURE_NAMES)
                 if n in ("fan_in", "fan_out", "chain_hop", "split_rejoin")})
    return X, info
