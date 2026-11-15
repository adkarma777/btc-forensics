r"""
src/graph_builder.py
--------------------
Memory-efficient Sparse Graph Builder for Graph Convolutional Networks.

Constructs:
  1. Sparse PyTorch / SciPy COO edge tensors (no dense O(N^2) memory footprint).
  2. Symmetric Normalized Graph Laplacian:
       \hat{A} = \tilde{D}^{-1/2} (A + I) \tilde{D}^{-1/2}
  3. Temporally restricted subgraphs to prevent lookahead graph leakage.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import scipy.sparse as sp
import torch

logger = logging.getLogger(__name__)


def build_sparse_normalized_laplacian(
    edge_index: np.ndarray,
    num_nodes: int,
    add_self_loops: bool = True,
    symmetric_propagation: bool = True,
) -> torch.Tensor:
    r"""
    Computes the sparse symmetric normalized Laplacian:
      \hat{A} = \tilde{D}^{-1/2} \tilde{A} \tilde{D}^{-1/2}
    where \tilde{A} = A + I (if add_self_loops=True).

    Returns a PyTorch sparse COO tensor of shape [num_nodes, num_nodes].
    Zero dense O(N^2) matrix allocation — safely processes hundreds of thousands of nodes.
    """
    if edge_index.shape[1] == 0:
        # Isolated graph with self-loops
        indices = np.vstack([np.arange(num_nodes), np.arange(num_nodes)])
        values = np.ones(num_nodes, dtype=np.float32)
        i = torch.tensor(indices, dtype=torch.int64)
        v = torch.tensor(values, dtype=torch.float32)
        return torch.sparse_coo_tensor(i, v, torch.Size([num_nodes, num_nodes])).coalesce()

    src = edge_index[0]
    dst = edge_index[1]

    if symmetric_propagation:
        # In standard GCN, treating fund-flow as undirected message passing allows nodes to receive
        # structural context from both upstream sources and downstream destinations.
        all_src = np.concatenate([src, dst])
        all_dst = np.concatenate([dst, src])
    else:
        all_src = src
        all_dst = dst

    # Remove duplicate edges
    edges_tuple = np.vstack([all_src, all_dst]).T
    unique_edges = np.unique(edges_tuple, axis=0)
    all_src = unique_edges[:, 0]
    all_dst = unique_edges[:, 1]

    if add_self_loops:
        self_src = np.arange(num_nodes)
        self_dst = np.arange(num_nodes)
        all_src = np.concatenate([all_src, self_src])
        all_dst = np.concatenate([all_dst, self_dst])

    # Weights for initial adjacency
    weights = np.ones(len(all_src), dtype=np.float32)

    # Build scipy CSR matrix for fast degree computation
    adj_coo = sp.coo_matrix((weights, (all_src, all_dst)), shape=(num_nodes, num_nodes), dtype=np.float32)
    adj_csr = adj_coo.tocsr()

    # Degree vector: row sums
    rowsum = np.array(adj_csr.sum(axis=1)).flatten()
    # D^(-1/2)
    d_inv_sqrt = np.zeros_like(rowsum, dtype=np.float32)
    pos_mask = rowsum > 0
    d_inv_sqrt[pos_mask] = 1.0 / np.sqrt(rowsum[pos_mask])

    # Diagonal matrices for left and right normalization
    d_mat_inv_sqrt = sp.diags(d_inv_sqrt)
    norm_adj_csr = d_mat_inv_sqrt.dot(adj_csr).dot(d_mat_inv_sqrt).tocoo()

    # Convert to PyTorch Sparse COO Tensor
    indices = np.vstack([norm_adj_csr.row, norm_adj_csr.col])
    i = torch.tensor(indices, dtype=torch.int64)
    v = torch.tensor(norm_adj_csr.data, dtype=torch.float32)

    sparse_tensor = torch.sparse_coo_tensor(i, v, torch.Size([num_nodes, num_nodes])).coalesce()
    return sparse_tensor


def _normalize_sparse_adjacency(
    row: np.ndarray,
    col: np.ndarray,
    num_nodes: int,
    add_self_loops: bool = True,
) -> torch.Tensor:
    r"""
    Helper to normalize a sparse directed adjacency operator:
      \hat{A} = \tilde{D}^{-1/2} (A + I) \tilde{D}^{-1/2}
    """
    if len(row) == 0:
        indices = np.vstack([np.arange(num_nodes), np.arange(num_nodes)])
        values = np.ones(num_nodes, dtype=np.float32)
        i = torch.tensor(indices, dtype=torch.int64)
        v = torch.tensor(values, dtype=torch.float32)
        return torch.sparse_coo_tensor(i, v, torch.Size([num_nodes, num_nodes])).coalesce()

    # Deduplicate edges
    edges_tuple = np.vstack([row, col]).T
    unique_edges = np.unique(edges_tuple, axis=0)
    all_row = unique_edges[:, 0]
    all_col = unique_edges[:, 1]

    if add_self_loops:
        self_idx = np.arange(num_nodes)
        all_row = np.concatenate([all_row, self_idx])
        all_col = np.concatenate([all_col, self_idx])

    weights = np.ones(len(all_row), dtype=np.float32)
    adj_coo = sp.coo_matrix((weights, (all_row, all_col)), shape=(num_nodes, num_nodes), dtype=np.float32)
    adj_csr = adj_coo.tocsr()

    rowsum = np.array(adj_csr.sum(axis=1)).flatten()
    d_inv_sqrt = np.zeros_like(rowsum, dtype=np.float32)
    pos_mask = rowsum > 0
    d_inv_sqrt[pos_mask] = 1.0 / np.sqrt(rowsum[pos_mask])

    d_mat = sp.diags(d_inv_sqrt)
    norm_csr = d_mat.dot(adj_csr).dot(d_mat).tocoo()

    indices = np.vstack([norm_csr.row, norm_csr.col])
    i = torch.tensor(indices, dtype=torch.int64)
    v = torch.tensor(norm_csr.data, dtype=torch.float32)
    return torch.sparse_coo_tensor(i, v, torch.Size([num_nodes, num_nodes])).coalesce()


def build_directed_sparse_laplacians(
    edge_index: np.ndarray,
    num_nodes: int,
    add_self_loops: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    r"""
    Computes separate incoming and outgoing directed normalized adjacency operators:
      - A_in:  Transfers information from upstream parents to downstream children (fund-flow direction).
      - A_out: Transfers information from downstream children to upstream parents (tracing origin).

    Each operator is normalized as:
      \hat{A} = \tilde{D}^{-1/2} (A + I) \tilde{D}^{-1/2}

    Returns:
        (adj_in_sparse, adj_out_sparse)
    """
    if edge_index.shape[1] == 0:
        empty_adj = _normalize_sparse_adjacency(np.array([]), np.array([]), num_nodes, add_self_loops=True)
        return empty_adj, empty_adj

    src = edge_index[0]  # parent / source
    dst = edge_index[1]  # child / recipient

    # Incoming message passing (downstream node dst aggregates from upstream src):
    # (A_in * X)[dst] = \sum_src A[dst, src] * X[src] -> row = dst, col = src
    adj_in = _normalize_sparse_adjacency(row=dst, col=src, num_nodes=num_nodes, add_self_loops=add_self_loops)

    # Outgoing message passing (upstream node src aggregates from downstream dst):
    # (A_out * X)[src] = \sum_dst A[src, dst] * X[dst] -> row = src, col = dst
    adj_out = _normalize_sparse_adjacency(row=src, col=dst, num_nodes=num_nodes, add_self_loops=add_self_loops)

    return adj_in, adj_out


def filter_temporal_edges(
    edge_index: np.ndarray,
    timesteps: np.ndarray,
    max_timestep: int,
) -> np.ndarray:
    """
    Constructs a temporally restricted edge index where both source and destination
    nodes must have timestep <= max_timestep.
    Enforces strict temporal boundary: eliminates graph lookahead leakage.
    """
    src_nodes = edge_index[0]
    dst_nodes = edge_index[1]

    src_ts = timesteps[src_nodes]
    dst_ts = timesteps[dst_nodes]

    # Valid edges only within the observable temporal window
    valid_mask = (src_ts <= max_timestep) & (dst_ts <= max_timestep)
    filtered_edge_index = edge_index[:, valid_mask]

    return filtered_edge_index
