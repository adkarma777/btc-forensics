"""
mode_a_elliptic/motif_features.py
---------------------------------
Milestone M8: forensic motif features per Elliptic transaction, computed from the directed edge list
ONLY (never from labels or from the 165 anonymised features). They extend the 8 M3 structural
features (structural_features.py) with patterns M3 does not describe: position along peel-like
chains, the motif mix of a transaction's neighbours, multi-hop reach, and proximity to hubs.

Like M3, they are shape-based *proxies*. Elliptic has no addresses and no BTC amounts, so a "peel
node" is a transaction with a peeling-like shape, not a confirmed peeling step.

Edge convention (Elliptic): txId1 -> txId2 = funds flow from transaction 1 to transaction 2.
Temporal rule (as M3): only edges whose endpoints both lie in the same timestep are used, so no
feature can depend on another period. Self-loops and duplicate edges are dropped.

Definitions (fixed before any M8 run; thresholds chosen a priori, not tuned):
  peel node     in_degree == 1 and out_degree in {1, 2}  (one input, one or two spent outputs:
                payment + change; generalises M3's 1-in/1-out chain hop)
  fan-in        in_degree >= 3 and out_degree <= 1        (as M3)
  dist. hub     out_degree >= HUB_THRESHOLD
  consol. hub   in_degree  >= HUB_THRESHOLD

Columns:
  0 peel_node               1 if v is a peel node
  1 log_peel_run_up         log1p(longest run of consecutive peel nodes ending at a parent of v)
  2 log_peel_run_down       log1p(longest run of consecutive peel nodes starting at a child of v)
  3 frac_parents_fan_out    share of v's parents with out_degree >= 3 (0 if no parent)
  4 frac_parents_peel       share of v's parents that are peel nodes
  5 frac_children_fan_in    share of v's children that are fan-in nodes (0 if no child)
  6 frac_children_peel      share of v's children that are peel nodes
  7 log_reach_up3           log1p(distinct ancestors within 3 steps)
  8 log_reach_down3         log1p(distinct descendants within 3 steps)
  9 dist_hub_proximity      1/d, d = directed distance FROM the nearest distribution hub to v
                            (1 <= d <= HUB_MAX_DIST), else 0
 10 consol_hub_proximity    1/d, d = directed distance from v TO the nearest consolidation hub, else 0
Run lengths are capped at RUN_CAP (cycles cannot make them diverge).
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import scipy.sparse as sp

MOTIF_FEATURE_NAMES: List[str] = [
    "peel_node", "log_peel_run_up", "log_peel_run_down",
    "frac_parents_fan_out", "frac_parents_peel", "frac_children_fan_in", "frac_children_peel",
    "log_reach_up3", "log_reach_down3", "dist_hub_proximity", "consol_hub_proximity",
]
FAN_THRESHOLD = 3       # as M3
HUB_THRESHOLD = 10
HUB_MAX_DIST = 4
REACH_DEPTH = 3
RUN_CAP = 100


def _adjacency(edge_index: np.ndarray, timesteps: np.ndarray, num_nodes: int):
    edge_index = np.asarray(edge_index, dtype=np.int64)
    src, dst = edge_index[0], edge_index[1]
    keep = (timesteps[src] == timesteps[dst]) & (src != dst)
    src, dst = src[keep], dst[keep]
    A = sp.csr_matrix((np.ones(src.size), (src, dst)), shape=(num_nodes, num_nodes))
    A.sum_duplicates()
    A.data[:] = 1.0
    info = {"edges_total": int(edge_index.shape[1]), "edges_used": int(keep.sum()),
            "edges_dropped_cross_timestep_or_self": int((~keep).sum()), "unique_edges": int(A.nnz)}
    return A, info


def _max_over_neighbours(M: sp.csr_matrix, values: np.ndarray) -> np.ndarray:
    """out[i] = max over j with M[i, j] != 0 of values[j]; 0 if row i is empty (values >= 0)."""
    out = np.zeros(M.shape[0])
    rows = np.repeat(np.arange(M.shape[0]), np.diff(M.indptr))
    if rows.size:
        np.maximum.at(out, rows, values[M.indices])
    return out


def _peel_runs(M: sp.csr_matrix, peel: np.ndarray) -> np.ndarray:
    """run[v] = max over neighbours u (rows of M) of peel[u] * (1 + run[u]), i.e. the longest chain of
    consecutive peel nodes starting at a neighbour, following M. Fixed-point iteration, capped."""
    run = np.zeros(M.shape[0])
    for _ in range(RUN_CAP):
        new = np.minimum(_max_over_neighbours(M, peel * (1.0 + run)), RUN_CAP)
        if np.array_equal(new, run):
            break
        run = new
    return run


def _reach(M: sp.csr_matrix, depth: int) -> np.ndarray:
    """Number of distinct nodes reachable within `depth` steps along M (excluding the node itself)."""
    n = M.shape[0]
    M = M.astype(bool).tocsr()
    R = M.copy()
    frontier = M.copy()
    for _ in range(depth - 1):
        frontier = (frontier @ M).astype(bool)
        R = (R + frontier).astype(bool)
    R = R.tolil()
    R.setdiag(False)
    R = R.tocsr()
    R.eliminate_zeros()
    return np.diff(R.indptr).astype(np.float64)


def _hub_proximity(M: sp.csr_matrix, hubs: np.ndarray, max_dist: int) -> np.ndarray:
    """1/d with d = steps from v to the nearest hub following M (1 <= d <= max_dist), else 0.
    BFS from the hub set backwards: dist 1 = nodes with an M-edge into a hub."""
    n = M.shape[0]
    dist = np.full(n, np.inf)
    MT = M.T.tocsr()                       # MT[h, v] != 0  <=>  M[v, h] != 0
    frontier = hubs.astype(bool)
    reached = np.zeros(n, dtype=bool)
    for d in range(1, max_dist + 1):
        nxt = np.asarray(MT[np.where(frontier)[0]].sum(axis=0)).ravel() > 0 if frontier.any() else np.zeros(n, bool)
        new = nxt & ~reached
        dist[new] = d
        reached |= new
        frontier = new
    return np.where(np.isfinite(dist), 1.0 / dist, 0.0)


def compute_motif_features(edge_index: np.ndarray, timesteps: np.ndarray,
                           num_nodes: int) -> Tuple[np.ndarray, Dict[str, int]]:
    """Return (features [num_nodes, 11] float32, info). Row i belongs to node index i, the same
    indexing as EllipticDataset.features / labels / timesteps."""
    timesteps = np.asarray(timesteps)
    assert timesteps.shape == (num_nodes,)
    A, info = _adjacency(edge_index, timesteps, num_nodes)   # A[u, v] = 1: u pays into v
    AT = A.T.tocsr()                                          # rows = parents
    indeg = np.asarray(A.sum(axis=0)).ravel()
    outdeg = np.asarray(A.sum(axis=1)).ravel()

    peel = ((indeg == 1) & (outdeg >= 1) & (outdeg <= 2)).astype(np.float64)
    fan_in = ((indeg >= FAN_THRESHOLD) & (outdeg <= 1)).astype(np.float64)
    fan_out_any = (outdeg >= FAN_THRESHOLD).astype(np.float64)

    run_up = _peel_runs(AT, peel)       # along parents
    run_down = _peel_runs(A, peel)      # along children

    def frac(M, flag, deg):
        cnt = M @ flag
        return np.divide(cnt, deg, out=np.zeros(num_nodes), where=deg > 0)

    X = np.column_stack([
        peel, np.log1p(run_up), np.log1p(run_down),
        frac(AT, fan_out_any, indeg), frac(AT, peel, indeg),
        frac(A, fan_in, outdeg), frac(A, peel, outdeg),
        np.log1p(_reach(AT, REACH_DEPTH)), np.log1p(_reach(A, REACH_DEPTH)),
        _hub_proximity(AT, outdeg >= HUB_THRESHOLD, HUB_MAX_DIST),   # from a distribution hub down to v
        _hub_proximity(A, indeg >= HUB_THRESHOLD, HUB_MAX_DIST),     # from v down to a consolidation hub
    ]).astype(np.float32)
    assert X.shape == (num_nodes, len(MOTIF_FEATURE_NAMES))
    assert np.isfinite(X).all()
    info.update({"count_peel_node": int(peel.sum()), "count_dist_hubs": int((outdeg >= HUB_THRESHOLD).sum()),
                 "count_consol_hubs": int((indeg >= HUB_THRESHOLD).sum()),
                 "max_peel_run_up": int(run_up.max()) if num_nodes else 0,
                 "max_peel_run_down": int(run_down.max()) if num_nodes else 0})
    return X, info
