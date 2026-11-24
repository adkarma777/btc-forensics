"""
mode_a_elliptic/neighbour_features.py
-------------------------------------
Milestone M10: label-free, within-timestep neighbour aggregates that let a tabular model use the
transaction graph.

  neighbour_aggregates(M, edge_index, n)
      [in-degree, out-degree, mean and max of M over predecessors, mean and max over successors].
      Edge src -> dst means dst spends an output of src. Duplicate edges count once. Nodes without
      neighbours get 0.

  with_neighbours(M, edge_index)
      [M | neighbour_aggregates(M)]: the M10 "+N" feature sets.

  ADDRESS_FLAGS
      Indices of the 5 binary M9 address columns (self_change, one_fresh_output, out_to_input_cluster,
      sweep, peel_like). Unlike the other 11 address columns (prior counts, ages, cluster sizes) they
      are not running totals, so their scale does not grow with the length of the observed history.

Causality: all Elliptic edges are intra-timestep, so the aggregates of a transaction at timestep t are
a function of the rows of timestep t only (the information a GCN layer already uses). With M built from
the screened Elliptic columns and the M9 address module (activity of timesteps <= t), every column
satisfies the M9 rule. Unit-tested in mode_a_elliptic/tests/test_neighbour_features.py by perturbing
and truncating other timesteps. No function takes labels.
"""

from __future__ import annotations

from typing import List

import numpy as np
import scipy.sparse as sp

__all__ = ["neighbour_aggregates", "with_neighbours", "neighbour_feature_names", "ADDRESS_FLAGS"]

ADDRESS_FLAGS: List[int] = [8, 9, 10, 14, 15]


def _adjacency(edge_index: np.ndarray, n: int):
    src, dst = np.asarray(edge_index[0]), np.asarray(edge_index[1])
    a_pred = sp.csr_matrix((np.ones(len(src), dtype=np.float64), (dst, src)), shape=(n, n))
    a_pred.data[:] = 1.0                       # duplicate edges count once
    return a_pred, a_pred.T.tocsr()            # row v: predecessors of v / successors of v


def _mean(a: sp.csr_matrix, M: np.ndarray) -> np.ndarray:
    d = np.asarray(a.sum(1)).ravel()
    d[d == 0] = 1.0
    return (a @ M) / d[:, None]


def _max(a: sp.csr_matrix, M: np.ndarray) -> np.ndarray:
    out = np.zeros(M.shape, dtype=np.float64)
    for v in np.flatnonzero(np.diff(a.indptr) > 0):
        out[v] = M[a.indices[a.indptr[v]:a.indptr[v + 1]]].max(0)
    return out


def neighbour_aggregates(M: np.ndarray, edge_index: np.ndarray, n: int) -> np.ndarray:
    M = np.asarray(M, dtype=np.float64)
    a_pred, a_succ = _adjacency(edge_index, n)
    deg = np.stack([np.diff(a_pred.indptr), np.diff(a_succ.indptr)], 1).astype(np.float64)
    out = np.hstack([deg, _mean(a_pred, M), _max(a_pred, M), _mean(a_succ, M), _max(a_succ, M)])
    return out.astype(np.float32)


def with_neighbours(M: np.ndarray, edge_index: np.ndarray) -> np.ndarray:
    M = np.asarray(M, dtype=np.float32)
    return np.hstack([M, neighbour_aggregates(M, edge_index, len(M))]).astype(np.float32)


def neighbour_feature_names(base: List[str]) -> List[str]:
    return list(base) + ["in_degree", "out_degree"] + [f"{k}_{b}" for k in ("pred_mean", "pred_max", "succ_mean", "succ_max")
                                                       for b in base]
