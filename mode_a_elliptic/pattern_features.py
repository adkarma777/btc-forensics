r"""
mode_a_elliptic/pattern_features.py
-----------------------------------
Milestone M12: causal, label-free MULTI-HOP transaction patterns on the real Elliptic transactions,
computed from the Elliptic++ address-transaction edge lists (the same two SHA-256-pinned files as M9:
data/ellipticpp/AddrTx_edgelist.csv and TxAddr_edgelist.csv). Only address strings and Elliptic txIds
are read; never a label, an Elliptic++ wallet feature or an Elliptic++ transaction feature. Amounts are
not in these files, so no amount-based pattern (dust, round values, equal-output CoinJoin) is included.

M9 (`address_features.py`) describes the shape of ONE transaction. M12 follows money ACROSS
transactions: tx P is a *predecessor* of tx X when some input address of X is an output address of P,
P != X and ts(P) <= ts(X). Elliptic timesteps are ~2-week windows without an internal order, so
predecessors in the same timestep are allowed (the end-of-timestep convention of M9 and of the
Elliptic graph itself); predecessor cycles can then only occur inside one timestep and are collapsed
into strongly connected components (SCCs) before any chain is measured.

Conventions shared with M9:
  * an address is *fresh* for a transaction at timestep t if it has no incidence in any timestep < t;
  * clusters = multi-input (common-input-ownership) DSU over all transactions of timesteps <= t
    ("end of t"); "earlier clusters" = the DSU state at the end of t - 1.
No column of a transaction at timestep t depends on any transaction with timestep > t (unit-tested by
truncation in tests/test_pattern_features.py).

Columns (PATTERN_FEATURE_NAMES, 14). Shape: n_in / n_out = number of distinct input / output addresses.
Group F, forwarding (illicit shape in ts 1-22: 75% of illicit txs are 1 -> 1, see m12_preregistration.yaml):
  F1 fwd_1to1              1 if n_in == 1 and n_out == 1
  F2 fwd_chain_len         log1p(min(L - 1, 50)), L = number of 1->1 transactions on the longest predecessor
                           chain of 1->1 transactions ending at this one (an SCC counts its size), i.e. the
                           number of 1->1 hops BEFORE this one (so the column is not a copy of F1); 0 if not 1->1
  F3 fwd_chain_member      1 if 1->1 and at least one predecessor is 1->1
  F4 fwd_chain_from_fresh  1 if 1->1 and some ROOT of its 1->1 chain spent an address that was fresh at the
                           root's timestep (funded and forwarded inside one window); roots = SCCs of the
                           1->1 predecessor graph without a 1->1 predecessor
  F5 fwd_root_split        1 if 1->1 and some root of its 1->1 chain was funded by a transaction with >= 2
                           output addresses (split, then forward)
  F6 both_outputs_fresh    1 if n_out >= 2 and every output address is fresh
  F7 pass_through_in       share of input addresses that another transaction of the SAME timestep paid
  F8 pass_through_out      1 if another transaction of the SAME timestep spends one of the output addresses
Group L, licit / service indicators:
  L1 peel_chain_len        as F2 on peel-like transactions (1 <= n_in <= 2, n_out == 2, exactly one fresh output;
                           the M9 `peel_like` definition): number of peel hops before this one
  L2 fan_out               1 if 1 <= n_in <= 2 and n_out >= 5
  L3 cluster_merge_count   log1p(number of distinct earlier clusters among the input addresses seen before t)
  L4 coinjoin_like         1 if n_in >= 5, n_out >= 5 and the inputs join >= 3 distinct earlier clusters
  L5 round_trip_2          1 if an output address is in the (end-of-t) input cluster of a predecessor 1 or 2
                           hops back (money returning to the entity it came from). For tractability each hop
                           keeps the 16 most recent predecessors, ordered by (timestep, txId)
  L6 cluster_sweep_share   share of the input cluster's earlier (timestep < t) transactions that were sweeps
                           (n_in >= 3, n_out == 1); 0 if the cluster has none
Transactions without any address edge get 0 in every column (counted in `info`).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from mode_a_elliptic.address_features import _DSU, _encode, load_address_edges, DEFAULT_DIR

PATTERN_FEATURE_NAMES: List[str] = [
    "fwd_1to1", "fwd_chain_len", "fwd_chain_member", "fwd_chain_from_fresh", "fwd_root_split",
    "both_outputs_fresh", "pass_through_in", "pass_through_out",
    "peel_chain_len", "fan_out", "cluster_merge_count", "coinjoin_like", "round_trip_2", "cluster_sweep_share",
]
FORWARDING_COLUMNS: List[str] = PATTERN_FEATURE_NAMES[:8]
LICIT_COLUMNS: List[str] = PATTERN_FEATURE_NAMES[8:]
BINARY_PATTERN_COLUMNS: List[str] = [
    "fwd_1to1", "fwd_chain_member", "fwd_chain_from_fresh", "fwd_root_split", "both_outputs_fresh",
    "pass_through_out", "fan_out", "coinjoin_like", "round_trip_2",
]

# Thresholds fixed before any M12 label was viewed beyond ts 22 (m12_preregistration.yaml).
CHAIN_CAP = 50
FAN_OUT_MIN_OUT = 5
COINJOIN_MIN_IN = 5
COINJOIN_MIN_OUT = 5
COINJOIN_MIN_CLUSTERS = 3
ROUND_TRIP_HOP_CAP = 16

__all__ = ["PATTERN_FEATURE_NAMES", "FORWARDING_COLUMNS", "LICIT_COLUMNS", "BINARY_PATTERN_COLUMNS",
           "compute_pattern_features", "load_and_compute"]


class _CountingDSU(_DSU):
    """DSU that also carries, per cluster, the number of earlier transactions and of earlier sweeps."""

    def __init__(self, n: int):
        super().__init__(n)
        self.txc = np.zeros(n, dtype=np.int64)
        self.swc = np.zeros(n, dtype=np.int64)

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.p[rb] = ra
        self.size[ra] += self.size[rb]
        self.first[ra] = min(self.first[ra], self.first[rb])
        self.txc[ra] += self.txc[rb]
        self.swc[ra] += self.swc[rb]


def _csr(nodes: np.ndarray, vals: np.ndarray, n: int, sort_key: Optional[np.ndarray] = None):
    """Group `vals` by `nodes` (0..n-1); inside a group order by sort_key (stable), else by value."""
    key = vals if sort_key is None else sort_key
    order = np.lexsort((key, nodes))
    ptr = np.zeros(n + 1, dtype=np.int64)
    np.add.at(ptr, nodes + 1, 1)
    return np.cumsum(ptr), vals[order]


def _chain_dp(mask: np.ndarray, a_in: np.ndarray, n_in: np.ndarray, a_out: np.ndarray, n_out: np.ndarray,
              ts: np.ndarray, root_flags: Optional[List[np.ndarray]] = None):
    """Longest predecessor chain inside the transactions selected by `mask`.

    Returns (L, has_pred, flags): L[v] = number of masked transactions on the longest chain ending at v
    (SCC sizes counted, 0 outside the mask), has_pred[v] = v has a masked predecessor != v, and for each
    root flag r (bool per node) the OR of r over the root SCCs that are ancestors of v (or v's own SCC).
    """
    N = len(mask)
    ii = mask[n_in]
    oo = mask[n_out]
    e = pd.DataFrame({"a": a_in[ii], "x": n_in[ii]}).merge(pd.DataFrame({"a": a_out[oo], "p": n_out[oo]}), on="a")
    e = e[(e["p"] != e["x"]) & (ts[e["p"].to_numpy()] <= ts[e["x"].to_numpy()])][["p", "x"]].drop_duplicates()
    P, X = e["p"].to_numpy(np.int64), e["x"].to_numpy(np.int64)
    has_pred = np.zeros(N, dtype=bool)
    has_pred[X] = True

    nodes = np.where(mask)[0]
    pos = np.full(N, -1, dtype=np.int64)
    pos[nodes] = np.arange(len(nodes))
    m = len(nodes)
    L = np.zeros(N, dtype=np.int64)
    flags_out = [np.zeros(N, dtype=bool) for _ in (root_flags or [])]
    if m == 0:
        return L, has_pred, flags_out
    g = csr_matrix((np.ones(len(P), dtype=np.int8), (pos[P], pos[X])), shape=(m, m))
    n_c, comp = connected_components(g, directed=True, connection="strong")
    size = np.bincount(comp, minlength=n_c)
    cp, cx = comp[pos[P]], comp[pos[X]]
    keep = cp != cx
    ce = np.unique(np.stack([cp[keep], cx[keep]], axis=1), axis=0) if keep.any() else np.zeros((0, 2), np.int64)
    indeg = np.bincount(ce[:, 1], minlength=n_c) if len(ce) else np.zeros(n_c, np.int64)
    succ_ptr, succ = _csr(ce[:, 0], ce[:, 1], n_c) if len(ce) else (np.zeros(n_c + 1, np.int64), np.zeros(0, np.int64))

    best = size.astype(np.int64).copy()                 # chain length ending at the component
    root = indeg == 0
    cflags = []
    for r in (root_flags or []):
        own = np.zeros(n_c, dtype=bool)
        np.logical_or.at(own, comp, r[nodes])
        cflags.append(own & root)
    deg = indeg.copy()
    stack = list(np.where(deg == 0)[0])
    while stack:                                        # Kahn topological DP over the condensation DAG
        c = stack.pop()
        for d in succ[succ_ptr[c]:succ_ptr[c + 1]]:
            if best[c] + size[d] > best[d]:
                best[d] = best[c] + size[d]
            for f in cflags:
                if f[c]:
                    f[d] = True
            deg[d] -= 1
            if deg[d] == 0:
                stack.append(d)
    L[nodes] = best[comp]
    for f_out, f in zip(flags_out, cflags):
        f_out[nodes] = f[comp]
    return L, has_pred, flags_out


def compute_pattern_features(node_ids: np.ndarray, timesteps: np.ndarray, ins: pd.DataFrame,
                             outs: pd.DataFrame) -> Tuple[np.ndarray, Dict[str, Any]]:
    """[N, 14] float32 matrix (rows aligned with node_ids) and an info dict. Label-free."""
    a_in, n_in, a_out, n_out, n_addr, dropped = _encode(ins, outs, node_ids, timesteps)
    N = len(node_ids)
    ts = timesteps.astype(np.int64)
    ids = np.asarray(node_ids, dtype=np.int64)

    # distinct (node, address) incidences
    def dedup(n, a):
        k = np.unique(np.stack([n, a], axis=1), axis=0) if len(n) else np.zeros((0, 2), np.int64)
        return k[:, 0].astype(np.int64), k[:, 1].astype(np.int64)
    n_in, a_in = dedup(n_in, a_in)
    n_out, a_out = dedup(n_out, a_out)

    X = np.zeros((N, len(PATTERN_FEATURE_NAMES)), dtype=np.float64)
    col = {n: i for i, n in enumerate(PATTERN_FEATURE_NAMES)}
    cin = np.bincount(n_in, minlength=N)
    cout = np.bincount(n_out, minlength=N)

    # first timestep of every address (any incidence): "fresh at t" <=> first_ts >= t
    first_ts = np.full(n_addr, np.iinfo(np.int64).max, dtype=np.int64)
    np.minimum.at(first_ts, a_in, ts[n_in])
    np.minimum.at(first_ts, a_out, ts[n_out])
    out_fresh = first_ts[a_out] >= ts[n_out]
    n_fresh_out = np.bincount(n_out, weights=out_fresh, minlength=N).astype(np.int64)
    in_fresh = first_ts[a_in] >= ts[n_in]

    one_to_one = (cin == 1) & (cout == 1)
    peel = (cin >= 1) & (cin <= 2) & (cout == 2) & (n_fresh_out == 1)
    sweep = (cin >= 3) & (cout == 1)
    X[:, col["fwd_1to1"]] = one_to_one
    X[:, col["both_outputs_fresh"]] = (cout >= 2) & (n_fresh_out == cout)
    X[:, col["fan_out"]] = (cin >= 1) & (cin <= 2) & (cout >= FAN_OUT_MIN_OUT)

    # same-timestep pass-through: counts of payers / spenders per (address, timestep)
    def per_at(a, n):
        return pd.Series(1, index=pd.MultiIndex.from_arrays([a, ts[n]])).groupby(level=[0, 1]).sum()
    pay_at, spend_at = per_at(a_out, n_out), per_at(a_in, n_in)
    out_key = pd.MultiIndex.from_arrays([a_out, ts[n_out]])
    in_key = pd.MultiIndex.from_arrays([a_in, ts[n_in]])
    self_pay = pd.Series(1, index=pd.MultiIndex.from_arrays([n_out, a_out]))
    self_flag_in = self_pay.reindex(pd.MultiIndex.from_arrays([n_in, a_in])).fillna(0).to_numpy()
    others_pay = pay_at.reindex(in_key).fillna(0).to_numpy() - self_flag_in
    X[:, col["pass_through_in"]] = np.where(cin > 0, np.bincount(n_in, weights=others_pay > 0, minlength=N)
                                            / np.maximum(cin, 1), 0.0)
    self_spend = pd.Series(1, index=pd.MultiIndex.from_arrays([n_in, a_in]))
    self_flag_out = self_spend.reindex(pd.MultiIndex.from_arrays([n_out, a_out])).fillna(0).to_numpy()
    others_spend = spend_at.reindex(out_key).fillna(0).to_numpy() - self_flag_out
    X[:, col["pass_through_out"]] = np.bincount(n_out, weights=others_spend > 0, minlength=N) > 0

    # forwarding chains (1 -> 1) with root flags
    pin, ain = _csr(n_in, a_in, N)
    pout, aout = _csr(n_out, a_out, N)
    # payers of each address, ordered by (timestep, txId)
    order = np.lexsort((ids[n_out], ts[n_out], a_out))
    payers = n_out[order]
    pay_ptr = np.cumsum(np.concatenate([[0], np.bincount(a_out, minlength=n_addr)]))
    pay_ts = ts[payers]

    root_fresh = np.zeros(N, dtype=bool)
    root_fresh[n_in[in_fresh]] = True                    # spent an address fresh at its own timestep
    split_payer = cout >= 2
    funded_by_split = np.zeros(N, dtype=bool)
    for v in np.where(one_to_one)[0]:
        a = ain[pin[v]]
        lo, hi = pay_ptr[a], pay_ptr[a + 1]
        P = payers[lo:hi][pay_ts[lo:hi] <= ts[v]]
        P = P[P != v]
        funded_by_split[v] = bool(split_payer[P].any()) if len(P) else False
    Lf, hpf, (ff, fs) = _chain_dp(one_to_one, a_in, n_in, a_out, n_out, ts,
                                  root_flags=[root_fresh & one_to_one, funded_by_split])
    X[:, col["fwd_chain_len"]] = np.log1p(np.minimum(np.maximum(Lf - 1, 0), CHAIN_CAP))
    X[:, col["fwd_chain_member"]] = one_to_one & hpf
    X[:, col["fwd_chain_from_fresh"]] = one_to_one & ff
    X[:, col["fwd_root_split"]] = one_to_one & fs
    Lp, _, _ = _chain_dp(peel, a_in, n_in, a_out, n_out, ts)
    X[:, col["peel_chain_len"]] = np.log1p(np.minimum(np.maximum(Lp - 1, 0), CHAIN_CAP))

    # cluster-based columns: timestep loop with a counting DSU
    def recent_preds(v: int, t_max: int) -> np.ndarray:
        """The ROUND_TRIP_HOP_CAP most recent predecessors of v with timestep <= t_max."""
        cand = []
        for a in ain[pin[v]:pin[v + 1]]:
            lo, hi = pay_ptr[a], pay_ptr[a + 1]
            k = lo + int(np.searchsorted(pay_ts[lo:hi], t_max, side="right"))
            seg = payers[max(lo, k - ROUND_TRIP_HOP_CAP - 1):k]
            cand.append(seg[seg != v])
        if not cand:
            return np.zeros(0, np.int64)
        c = np.unique(np.concatenate(cand))
        if len(c) > ROUND_TRIP_HOP_CAP:
            c = c[np.lexsort((ids[c], ts[c]))][-ROUND_TRIP_HOP_CAP:]
        return c

    dsu = _CountingDSU(n_addr)
    for t in range(int(ts.min()), int(ts.max()) + 1) if N else []:
        nodes_t = np.where(ts == t)[0]
        # (1) earlier clusters (state at end of t - 1)
        for v in nodes_t:
            A = ain[pin[v]:pin[v + 1]]
            seen = A[first_ts[A] < t]
            k = len({dsu.find(int(a)) for a in seen})
            X[v, col["cluster_merge_count"]] = np.log1p(k)
            X[v, col["coinjoin_like"]] = float(cin[v] >= COINJOIN_MIN_IN and cout[v] >= COINJOIN_MIN_OUT
                                               and k >= COINJOIN_MIN_CLUSTERS)
        # (2) multi-input clustering with every transaction of t (end-of-t state)
        for v in nodes_t:
            A = ain[pin[v]:pin[v + 1]]
            for a in A[1:]:
                dsu.union(int(A[0]), int(a))
        # (3) features from end-of-t clusters and counters of timesteps < t
        for v in nodes_t:
            A = ain[pin[v]:pin[v + 1]]
            if len(A) == 0:
                continue
            r = dsu.find(int(A[0]))
            if dsu.txc[r] > 0:
                X[v, col["cluster_sweep_share"]] = dsu.swc[r] / dsu.txc[r]
            O = aout[pout[v]:pout[v + 1]]
            if len(O):
                p1 = recent_preds(v, t)
                if len(p1):
                    hop = [p1] + [recent_preds(int(p), int(ts[p])) for p in p1]
                    P = np.unique(np.concatenate(hop))
                    P = P[(P != v) & (cin[P] > 0)]
                    if len(P):
                        src = {dsu.find(int(ain[pin[p]])) for p in P}
                        X[v, col["round_trip_2"]] = float(any(dsu.find(int(o)) in src for o in O))
        # (4) only now do the transactions of t count as "earlier" for their cluster
        for v in nodes_t:
            if cin[v]:
                r = dsu.find(int(ain[pin[v]]))
                dsu.txc[r] += 1
                dsu.swc[r] += int(sweep[v])

    has_any = (cin + cout) > 0
    info = {"n_addresses": int(n_addr), "edges_with_unknown_txid": int(dropped),
            "tx_without_address_edges": int((~has_any).sum()), "n_columns": len(PATTERN_FEATURE_NAMES),
            "n_one_to_one": int(one_to_one.sum()), "n_peel_like": int(peel.sum()),
            "max_fwd_chain": int(Lf.max()) if N else 0, "max_peel_chain": int(Lp.max()) if N else 0}
    return X.astype(np.float32), info


def load_and_compute(node_ids: np.ndarray, timesteps: np.ndarray,
                     data_dir: Optional[str] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
    ins, outs = load_address_edges(data_dir or DEFAULT_DIR)
    return compute_pattern_features(node_ids, timesteps, ins, outs)
