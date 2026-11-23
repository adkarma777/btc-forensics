r"""
mode_a_elliptic/address_features.py
-----------------------------------
Milestone M9: causal, label-free address heuristics (Mode B ideas) computed on the REAL Elliptic
transactions, from the Elliptic++ address-transaction edge lists (Elmougy & Liu, KDD 2023):

  data/ellipticpp/AddrTx_edgelist.csv   input_address, txId    (address spent in tx)
  data/ellipticpp/TxAddr_edgelist.csv   txId, output_address   (address paid by tx)

Only the address strings and Elliptic txIds are used. Elliptic++ labels, wallet features and
transaction features are NEVER read (address labels are derived from transaction labels; wallet
features are lifetime summaries, i.e. future information).

Causality convention (pre-registered in m9_preregistration.yaml):
  * "prior" statistics of an address, for a transaction at timestep t, use only incidences in
    timesteps < t (strictly earlier time windows);
  * the multi-input clustering (common-input-ownership heuristic, Mode B Algorithm 4) is built from
    all transactions with timestep <= t, i.e. at the END of the transaction's own timestep. This is
    the same end-of-timestep convention as the Elliptic graph itself (all edges are intra-timestep).
No column of a transaction at timestep t depends on any transaction with timestep > t; this is
unit-tested by truncation (tests/test_address_features.py).

Address activity is observed only inside the Elliptic transactions (a sample of the chain), so the
"prior" counts are lower bounds of the true on-chain history. Amount-based heuristics (dust, large
value change detection) are not computable from these files and are not included.

Columns (ADDRESS_FEATURE_NAMES, 16; counts log1p-transformed, fractions in [0, 1], ages in timesteps):
  in_reused_frac          share of input addresses seen in an earlier timestep
  out_fresh_frac          share of output addresses never seen before (first-time recipients)
  log_in_prior_mean       mean over inputs of log1p(prior incidences)
  log_in_prior_max        max  over inputs of log1p(prior incidences)
  log_out_prior_mean      mean over outputs of log1p(prior incidences)
  log_out_prior_max       max  over outputs of log1p(prior incidences)
  in_age_mean             mean over inputs of (t - first timestep seen), 0 if new
  out_age_mean            mean over outputs of (t - first timestep seen), 0 if new
  self_change             1 if an output address is also an input address
  one_fresh_output        1 if >= 2 outputs and exactly one of them is new (fresh-change heuristic)
  out_to_input_cluster    1 if an output address belongs to the inputs' cluster (change to same entity)
  log_in_cluster_size     log1p(size of the inputs' multi-input cluster at end of t)
  in_cluster_age          t - first timestep of any address of the inputs' cluster
  log_out_cluster_max     log1p(largest cluster among the output addresses at end of t)
  sweep                   1 if >= 3 input addresses and exactly 1 output address (consolidation)
  peel_like               1 if <= 2 input addresses, 2 outputs and exactly one new output
Transactions without any address edge get 0 in every column (and are counted in `info`).
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

DEFAULT_DIR = "data/ellipticpp"
ADDR_TX_FILE, TX_ADDR_FILE = "AddrTx_edgelist.csv", "TxAddr_edgelist.csv"

ADDRESS_FEATURE_NAMES: List[str] = [
    "in_reused_frac", "out_fresh_frac", "log_in_prior_mean", "log_in_prior_max", "log_out_prior_mean",
    "log_out_prior_max", "in_age_mean", "out_age_mean", "self_change", "one_fresh_output",
    "out_to_input_cluster", "log_in_cluster_size", "in_cluster_age", "log_out_cluster_max", "sweep", "peel_like",
]


# ── loading ──────────────────────────────────────────────────────────────────

def load_address_edges(data_dir: str = DEFAULT_DIR) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """(inputs, outputs) as DataFrames with columns [address, txId], duplicates removed."""
    ins = pd.read_csv(os.path.join(data_dir, ADDR_TX_FILE), dtype={"input_address": str, "txId": np.int64})
    outs = pd.read_csv(os.path.join(data_dir, TX_ADDR_FILE), dtype={"txId": np.int64, "output_address": str})
    ins = ins.rename(columns={"input_address": "address"})[["address", "txId"]].drop_duplicates()
    outs = outs.rename(columns={"output_address": "address"})[["address", "txId"]].drop_duplicates()
    return ins.reset_index(drop=True), outs.reset_index(drop=True)


def _encode(ins: pd.DataFrame, outs: pd.DataFrame, node_ids: np.ndarray, timesteps: np.ndarray):
    """Integer-encode addresses and map txIds to node indices; drops edges to unknown txIds."""
    id_to_idx = pd.Series(np.arange(len(node_ids)), index=node_ids)
    codes, uniques = pd.factorize(pd.concat([ins["address"], outs["address"]], ignore_index=True))
    a_in, a_out = codes[: len(ins)], codes[len(ins):]
    n_in = id_to_idx.reindex(ins["txId"].to_numpy()).to_numpy()
    n_out = id_to_idx.reindex(outs["txId"].to_numpy()).to_numpy()
    ki, ko = ~np.isnan(n_in), ~np.isnan(n_out)
    return (a_in[ki].astype(np.int64), n_in[ki].astype(np.int64), a_out[ko].astype(np.int64),
            n_out[ko].astype(np.int64), len(uniques), int((~ki).sum() + (~ko).sum()))


# ── linkage verification (Phase 1 gate; label-free) ─────────────────────────

_B58 = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"


def base58check_valid(addr: str) -> bool:
    """Base58Check checksum of a legacy (1.../3...) address."""
    import hashlib
    n = 0
    for ch in addr:
        i = _B58.find(ch)
        if i < 0:
            return False
        n = n * 58 + i
    raw = n.to_bytes(25, "big") if n.bit_length() <= 200 else None
    if raw is None:
        return False
    return hashlib.sha256(hashlib.sha256(raw[:-4]).digest()).digest()[:4] == raw[-4:]


def verify_linkage(node_ids: np.ndarray, timesteps: np.ndarray, features: np.ndarray, edge_index: np.ndarray,
                   ins: pd.DataFrame, outs: pd.DataFrame, n_checksum: int = 20000, seed: int = 0) -> Dict[str, Any]:
    """Label-free consistency checks of the Elliptic++ address edges against the Elliptic data.

    * txId coverage;
    * Elliptic local feature 7 (column index 5) = number of unique input addresses and feature 15
      (index 13) = number of unique output addresses (Safar et al. 2026). Elliptic features are
      z-scored, so the edge counts must be an exact affine function of them: R^2 of a linear fit;
    * address realism: Base58Check validity of a sample of legacy addresses;
    * payment-flow consistency: for a tx-tx edge u -> v, some output address of u should be an input
      address of v.
    """
    a_in, n_in, a_out, n_out, n_addr, dropped = _encode(ins, outs, node_ids, timesteps)
    N = len(node_ids)
    cnt_in = np.bincount(n_in, minlength=N)
    cnt_out = np.bincount(n_out, minlength=N)
    res: Dict[str, Any] = {"n_transactions": int(N), "n_addresses": int(n_addr), "n_input_edges": int(len(a_in)),
                           "n_output_edges": int(len(a_out)), "edges_with_unknown_txid": dropped,
                           "tx_with_input_address": float((cnt_in > 0).mean()),
                           "tx_with_output_address": float((cnt_out > 0).mean())}

    def affine_r2(count: np.ndarray, col: np.ndarray, mask: np.ndarray) -> Dict[str, float]:
        x, y = col[mask].astype(np.float64), count[mask].astype(np.float64)
        A = np.vstack([x, np.ones_like(x)]).T
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        pred = A @ coef
        r2 = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        exact = float((np.abs(np.rint(pred) - y) < 0.5).mean())
        return {"r2": float(r2), "share_exact_after_rounding": exact, "n": int(mask.sum())}

    res["unique_input_addresses_vs_feature7"] = affine_r2(cnt_in, features[:, 5], cnt_in > 0)
    res["unique_output_addresses_vs_feature15"] = affine_r2(cnt_out, features[:, 13], cnt_out > 0)

    rng = np.random.default_rng(seed)
    addrs = pd.concat([ins["address"], outs["address"]]).drop_duplicates().to_numpy()
    legacy = np.array([a for a in addrs[rng.permutation(len(addrs))[: n_checksum * 2]] if a[:1] in ("1", "3")][:n_checksum])
    ok = np.array([base58check_valid(a) for a in legacy]) if len(legacy) else np.array([])
    res["legacy_address_checksum"] = {"n_checked": int(len(legacy)), "valid_share": float(ok.mean()) if len(ok) else None,
                                      "non_legacy_share_of_all": float(np.mean([a[:1] not in ("1", "3") for a in addrs]))}

    out_sets = pd.DataFrame({"n": n_out, "a": a_out})
    in_sets = pd.DataFrame({"n": n_in, "a": a_in})
    e = pd.DataFrame({"u": edge_index[0], "v": edge_index[1]})
    has = e["u"].isin(out_sets["n"]) & e["v"].isin(in_sets["n"])
    m = e[has].merge(out_sets, left_on="u", right_on="n").merge(in_sets, left_on=["v", "a"], right_on=["n", "a"])
    linked = m[["u", "v"]].drop_duplicates()
    res["tx_edges"] = {"n": int(len(e)), "both_ends_have_addresses": int(has.sum()),
                       "share_with_shared_address_out_to_in": float(len(linked) / max(int(has.sum()), 1))}
    return res


# ── causal features ──────────────────────────────────────────────────────────

class _DSU:
    def __init__(self, n: int):
        self.p = np.arange(n, dtype=np.int64)
        self.size = np.ones(n, dtype=np.int64)
        self.first = np.full(n, np.iinfo(np.int32).max, dtype=np.int64)   # earliest timestep in the cluster

    def find(self, x: int) -> int:
        p = self.p
        r = x
        while p[r] != r:
            r = p[r]
        while p[x] != r:
            p[x], x = r, p[x]
        return r

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.p[rb] = ra
        self.size[ra] += self.size[rb]
        self.first[ra] = min(self.first[ra], self.first[rb])


def compute_address_features(node_ids: np.ndarray, timesteps: np.ndarray, ins: pd.DataFrame,
                             outs: pd.DataFrame) -> Tuple[np.ndarray, Dict[str, Any]]:
    """[N, 16] float32 matrix (rows aligned with node_ids) and an info dict. Label-free."""
    a_in, n_in, a_out, n_out, n_addr, dropped = _encode(ins, outs, node_ids, timesteps)
    N = len(node_ids)
    ts = timesteps.astype(np.int64)
    X = np.zeros((N, len(ADDRESS_FEATURE_NAMES)), dtype=np.float64)
    col = {n: i for i, n in enumerate(ADDRESS_FEATURE_NAMES)}

    # per-tx address lists (CSR by node)
    def csr(nodes, addrs):
        order = np.argsort(nodes, kind="stable")
        ptr = np.zeros(N + 1, dtype=np.int64)
        np.add.at(ptr, nodes + 1, 1)
        return np.cumsum(ptr), addrs[order]
    pin, ain = csr(n_in, a_in)
    pout, aout = csr(n_out, a_out)

    prior = np.zeros(n_addr, dtype=np.int64)                          # incidences in timesteps < t
    first = np.full(n_addr, -1, dtype=np.int64)                       # first timestep seen
    dsu = _DSU(n_addr)
    for t in range(int(ts.min()), int(ts.max()) + 1):
        nodes_t = np.where(ts == t)[0]
        # (1) multi-input clustering with every tx of timestep t (end-of-timestep state)
        for v in nodes_t:
            A = ain[pin[v]:pin[v + 1]]
            for a in A:
                if dsu.first[a] > t:
                    dsu.first[a] = t
            for a in aout[pout[v]:pout[v + 1]]:
                if dsu.first[a] > t:
                    dsu.first[a] = t
            for a in A[1:]:
                dsu.union(int(A[0]), int(a))
        # (2) features from prior (< t) counters and the end-of-t clusters
        for v in nodes_t:
            A = ain[pin[v]:pin[v + 1]]
            O = aout[pout[v]:pout[v + 1]]
            if len(A):
                pa = prior[A]
                fa = first[A]
                X[v, col["in_reused_frac"]] = float((pa > 0).mean())
                lp = np.log1p(pa)
                X[v, col["log_in_prior_mean"]] = lp.mean()
                X[v, col["log_in_prior_max"]] = lp.max()
                X[v, col["in_age_mean"]] = float(np.where(fa >= 0, t - fa, 0).mean())
                r = dsu.find(int(A[0]))
                X[v, col["log_in_cluster_size"]] = np.log1p(dsu.size[r])
                X[v, col["in_cluster_age"]] = t - dsu.first[r]
            if len(O):
                po = prior[O]
                fo = first[O]
                fresh = po == 0
                X[v, col["out_fresh_frac"]] = float(fresh.mean())
                lp = np.log1p(po)
                X[v, col["log_out_prior_mean"]] = lp.mean()
                X[v, col["log_out_prior_max"]] = lp.max()
                X[v, col["out_age_mean"]] = float(np.where(fo >= 0, t - fo, 0).mean())
                roots = np.array([dsu.find(int(a)) for a in O])
                X[v, col["log_out_cluster_max"]] = np.log1p(dsu.size[roots].max())
                one_fresh = len(O) >= 2 and int(fresh.sum()) == 1
                X[v, col["one_fresh_output"]] = float(one_fresh)
                if len(A):
                    X[v, col["self_change"]] = float(np.intersect1d(A, O).size > 0)
                    X[v, col["out_to_input_cluster"]] = float((roots == dsu.find(int(A[0]))).any())
                X[v, col["sweep"]] = float(len(A) >= 3 and len(O) == 1)
                X[v, col["peel_like"]] = float(1 <= len(A) <= 2 and len(O) == 2 and one_fresh)
        # (3) only now do incidences of timestep t become "prior" for later timesteps
        for v in nodes_t:
            for a in np.concatenate([ain[pin[v]:pin[v + 1]], aout[pout[v]:pout[v + 1]]]):
                if first[a] < 0:
                    first[a] = t
                prior[a] += 1

    has_any = (np.diff(pin) + np.diff(pout)) > 0
    info = {"n_addresses": int(n_addr), "edges_with_unknown_txid": int(dropped),
            "tx_without_address_edges": int((~has_any).sum()), "n_columns": len(ADDRESS_FEATURE_NAMES)}
    return X.astype(np.float32), info


def load_and_compute(node_ids: np.ndarray, timesteps: np.ndarray,
                     data_dir: Optional[str] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
    ins, outs = load_address_edges(data_dir or DEFAULT_DIR)
    return compute_address_features(node_ids, timesteps, ins, outs)
