r"""
mode_a_elliptic/taint_features.py
---------------------------------
Milestone M11: causal address-taint features. Addresses link transactions ACROSS timesteps (the
Elliptic tx-tx edges never do), so a transaction can be related to earlier, already-labelled
transactions through the addresses it spends from or pays to. This is the information a compliance
blacklist provides: "this address was involved in a known-illicit transaction before".

These columns are LABEL-DERIVED (CLAUDE.md invariant 4, exception 2, stacking-type rule). The label
rule, pre-registered in m11_preregistration.yaml:

  For a transaction v at timestep t and a label horizon H, only labels of transactions with timestep
  s <= min(t - 1, H) are used.
    * never the labels of v's own timestep (so never v's own label);
    * never a label after H. H is the last timestep whose labels the model may know in the current
      phase: H = 30 for training and threshold calibration (ts 31-34), H = 34 for the test period
      (ts 35-49, test labels never), H = start of the scoring window - 1 in each tuning window.
  Unknown transactions (label -1) never taint or clear an address.

The multi-input clusters (common-input-ownership, Mode B Algorithm 4) are the M9 end-of-timestep
clusters (all transactions with timestep <= t); they carry no label. A cluster is "illicit-linked" for v
if one of its addresses took part in a known-illicit transaction at a timestep <= min(t - 1, H).

All columns are binary or fractions (no running totals, which drifted with history length in M10).

Columns (TAINT_FEATURE_NAMES, 10):
  in_illicit_any        1 if an input address took part (as input or output) in a known-illicit tx
  in_illicit_frac       share of input addresses with known-illicit history
  out_illicit_any       1 if an output address has known-illicit history
  out_illicit_frac      share of output addresses with known-illicit history
  in_licit_frac         share of input addresses with known-licit history
  out_licit_frac        share of output addresses with known-licit history
  in_cluster_illicit    1 if the inputs' cluster contains an address with known-illicit history
  in_cluster_licit      1 if the inputs' cluster contains an address with known-licit history
  out_cluster_illicit   1 if any output address's cluster contains an address with known-illicit history
  out_cluster_licit     1 if any output address's cluster contains an address with known-licit history
Transactions without address edges get 0 everywhere.

Unit-tested in mode_a_elliptic/tests/test_taint_features.py: hand-computed values; rows unchanged when
labels of the own timestep, of later timesteps or after H are perturbed, and when later timesteps are
removed (truncation).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from mode_a_elliptic.address_features import _encode, load_address_edges

__all__ = ["TAINT_FEATURE_NAMES", "compute_taint_features", "shuffle_labels_within_timestep",
           "permute_labels", "load_and_compute"]

TAINT_FEATURE_NAMES: List[str] = [
    "in_illicit_any", "in_illicit_frac", "out_illicit_any", "out_illicit_frac", "in_licit_frac", "out_licit_frac",
    "in_cluster_illicit", "in_cluster_licit", "out_cluster_illicit", "out_cluster_licit",
]
_NEVER = np.iinfo(np.int64).max // 2


class _MinDSU:
    """Union-find that keeps, per cluster, the earliest known-illicit and known-licit timestep."""

    def __init__(self, first_ill: np.ndarray, first_lic: np.ndarray):
        n = len(first_ill)
        self.p = np.arange(n, dtype=np.int64)
        self.size = np.ones(n, dtype=np.int64)
        self.ill = first_ill.copy()
        self.lic = first_lic.copy()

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
        self.ill[ra] = min(self.ill[ra], self.ill[rb])
        self.lic[ra] = min(self.lic[ra], self.lic[rb])


def _first_labelled(addr: np.ndarray, node: np.ndarray, ts: np.ndarray, usable: np.ndarray, n_addr: int) -> np.ndarray:
    """Earliest timestep at which each address took part in a transaction selected by `usable`."""
    first = np.full(n_addr, _NEVER, dtype=np.int64)
    sel = usable[node]
    np.minimum.at(first, addr[sel], ts[node[sel]])
    return first


def compute_taint_features(node_ids: np.ndarray, timesteps: np.ndarray, labels: np.ndarray, horizon: int,
                           ins: pd.DataFrame, outs: pd.DataFrame) -> Tuple[np.ndarray, Dict[str, Any]]:
    """[N, 10] float32 matrix aligned with node_ids, and an info dict.

    `labels`: 1 illicit, 0 licit, -1 unknown. Only labels with timestep <= `horizon` are read, and a row
    at timestep t uses only those with timestep <= t - 1.
    """
    a_in, n_in, a_out, n_out, n_addr, dropped = _encode(ins, outs, node_ids, timesteps)
    N = len(node_ids)
    ts = timesteps.astype(np.int64)
    lab = np.where(ts <= int(horizon), labels.astype(np.int64), -1)       # labels after H are never read
    a_all = np.concatenate([a_in, a_out])
    n_all = np.concatenate([n_in, n_out])
    first_ill = _first_labelled(a_all, n_all, ts, lab == 1, n_addr)
    first_lic = _first_labelled(a_all, n_all, ts, lab == 0, n_addr)

    X = np.zeros((N, len(TAINT_FEATURE_NAMES)), dtype=np.float64)
    col = {n: i for i, n in enumerate(TAINT_FEATURE_NAMES)}

    # address-level history: first_* <= t - 1 (labels of strictly earlier timesteps, all <= H)
    for side, a, n in (("in", a_in, n_in), ("out", a_out, n_out)):
        cnt = np.bincount(n, minlength=N).astype(np.float64)
        has = cnt > 0
        ill = np.bincount(n, weights=(first_ill[a] <= ts[n] - 1).astype(np.float64), minlength=N)
        lic = np.bincount(n, weights=(first_lic[a] <= ts[n] - 1).astype(np.float64), minlength=N)
        X[has, col[f"{side}_illicit_frac"]] = ill[has] / cnt[has]
        X[:, col[f"{side}_licit_frac"]] = np.where(has, lic / np.maximum(cnt, 1), 0.0)
        X[:, col[f"{side}_illicit_any"]] = (ill > 0).astype(np.float64)

    # cluster-level history with the M9 end-of-timestep multi-input clusters
    def csr(nodes, addrs):
        order = np.argsort(nodes, kind="stable")
        ptr = np.zeros(N + 1, dtype=np.int64)
        np.add.at(ptr, nodes + 1, 1)
        return np.cumsum(ptr), addrs[order]
    pin, ain = csr(n_in, a_in)
    pout, aout = csr(n_out, a_out)
    dsu = _MinDSU(first_ill, first_lic)
    for t in np.unique(ts):
        nodes_t = np.where(ts == t)[0]
        for v in nodes_t:
            A = ain[pin[v]:pin[v + 1]]
            for a in A[1:]:
                dsu.union(int(A[0]), int(a))
        lim = int(t) - 1
        for v in nodes_t:
            A = ain[pin[v]:pin[v + 1]]
            O = aout[pout[v]:pout[v + 1]]
            if len(A):
                r = dsu.find(int(A[0]))
                X[v, col["in_cluster_illicit"]] = float(dsu.ill[r] <= lim)
                X[v, col["in_cluster_licit"]] = float(dsu.lic[r] <= lim)
            if len(O):
                roots = np.array([dsu.find(int(a)) for a in O])
                X[v, col["out_cluster_illicit"]] = float((dsu.ill[roots] <= lim).any())
                X[v, col["out_cluster_licit"]] = float((dsu.lic[roots] <= lim).any())

    labelled = lab >= 0
    info = {"horizon": int(horizon), "n_addresses": int(n_addr), "edges_with_unknown_txid": int(dropped),
            "labelled_tx_used_max_timestep": int(ts[labelled].max()) if labelled.any() else None,
            "addresses_with_illicit_history": int((first_ill < _NEVER).sum()),
            "addresses_with_licit_history": int((first_lic < _NEVER).sum()),
            "n_columns": len(TAINT_FEATURE_NAMES)}
    return X.astype(np.float32), info


# ── label controls (pre-registered) ──────────────────────────────────────────

def shuffle_labels_within_timestep(labels: np.ndarray, timesteps: np.ndarray, seed: int, upto: int) -> np.ndarray:
    """Permute the known labels among the labelled transactions of each timestep <= upto. Keeps which
    transactions are labelled (label presence) and the per-timestep illicit count; destroys which ones
    are illicit. Unknown and later labels are unchanged."""
    out = labels.copy()
    rng = np.random.default_rng(seed)
    for t in np.unique(timesteps[timesteps <= upto]):
        idx = np.where((timesteps == t) & (labels >= 0))[0]
        out[idx] = labels[idx][rng.permutation(len(idx))]
    return out


def permute_labels(labels: np.ndarray, timesteps: np.ndarray, seed: int, upto: int) -> np.ndarray:
    """Leakage gate: one global permutation of the known labels of all timesteps <= upto."""
    out = labels.copy()
    idx = np.where((timesteps <= upto) & (labels >= 0))[0]
    out[idx] = labels[idx][np.random.default_rng(seed).permutation(len(idx))]
    return out


def load_and_compute(node_ids: np.ndarray, timesteps: np.ndarray, labels: np.ndarray, horizon: int,
                     data_dir: Optional[str] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
    from mode_a_elliptic.address_features import DEFAULT_DIR
    ins, outs = load_address_edges(data_dir or DEFAULT_DIR)
    return compute_taint_features(node_ids, timesteps, labels, horizon, ins, outs)
