"""
mode_a_elliptic/tests/test_address_features.py
----------------------------------------------
M9 causal address heuristics (mode_a_elliptic/address_features.py):

  * hand-computed values on a tiny 4-transaction example (prior counts, fresh outputs, clustering,
    change, sweep, peel);
  * CAUSALITY by truncation: removing every transaction of timestep > t leaves every column of every
    transaction with timestep <= t unchanged (random synthetic graph, every cut-off t);
  * label-free: the function has no label argument and row order follows node_ids;
  * Base58Check validator against the genesis address and a one-character mutation;
  * FusionHybridGCN: output shape, encoder split, LayerNorm only (no BatchNorm).
"""

from __future__ import annotations

import inspect
import os
import sys
import unittest

import numpy as np
import pandas as pd
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from mode_a_elliptic.address_features import (ADDRESS_FEATURE_NAMES, base58check_valid,  # noqa: E402
                                              compute_address_features)
from mode_a_elliptic.models import FusionHybridGCN  # noqa: E402

COL = {n: i for i, n in enumerate(ADDRESS_FEATURE_NAMES)}


def _frames(rows_in, rows_out):
    return (pd.DataFrame(rows_in, columns=["address", "txId"]), pd.DataFrame(rows_out, columns=["address", "txId"]))


class TestHandExample(unittest.TestCase):
    """tx 10 (t=1): a,b -> c ; tx 11 (t=1): c -> d,e ; tx 12 (t=2): d,f -> g ; tx 13 (t=3): g -> h,g"""

    def setUp(self):
        self.ids = np.array([10, 11, 12, 13])
        self.ts = np.array([1, 1, 2, 3])
        ins, outs = _frames([("a", 10), ("b", 10), ("c", 11), ("d", 12), ("f", 12), ("g", 13)],
                            [("c", 10), ("d", 11), ("e", 11), ("g", 12), ("h", 13), ("g", 13)])
        self.X, self.info = compute_address_features(self.ids, self.ts, ins, outs)

    def test_values(self):
        X = self.X
        # tx 10 at t=1: nothing prior; 2 inputs -> cluster {a,b} size 2; single output -> fresh
        self.assertEqual(X[0, COL["in_reused_frac"]], 0.0)
        self.assertEqual(X[0, COL["out_fresh_frac"]], 1.0)
        self.assertAlmostEqual(X[0, COL["log_in_cluster_size"]], np.log1p(2), places=6)
        self.assertEqual(X[0, COL["sweep"]], 0.0)          # only 2 inputs
        # tx 11 at t=1: c seen in the SAME timestep only -> not prior; 2 fresh outputs -> not one_fresh
        self.assertEqual(X[1, COL["in_reused_frac"]], 0.0)
        self.assertEqual(X[1, COL["one_fresh_output"]], 0.0)
        # tx 12 at t=2: d seen at t=1 (prior), f new -> reused 0.5; inputs cluster {d,f}
        self.assertAlmostEqual(X[2, COL["in_reused_frac"]], 0.5, places=6)
        self.assertAlmostEqual(X[2, COL["in_age_mean"]], 0.5, places=6)        # d: 2-1=1, f: 0
        self.assertAlmostEqual(X[2, COL["in_cluster_age"]], 1.0, places=6)     # cluster first seen t=1
        self.assertEqual(X[2, COL["sweep"]], 0.0)
        # tx 13 at t=3: g -> h (new), g (prior, self-change); one fresh output of 2; peel-like
        self.assertEqual(X[3, COL["self_change"]], 1.0)
        self.assertEqual(X[3, COL["one_fresh_output"]], 1.0)
        self.assertEqual(X[3, COL["peel_like"]], 1.0)
        self.assertEqual(X[3, COL["out_to_input_cluster"]], 1.0)
        self.assertEqual(X[3, COL["in_reused_frac"]], 1.0)

    def test_shape_and_info(self):
        self.assertEqual(self.X.shape, (4, len(ADDRESS_FEATURE_NAMES)))
        self.assertEqual(self.info["tx_without_address_edges"], 0)


def _random_case(seed: int, n_tx: int = 400, n_ts: int = 8, n_addr: int = 300):
    rng = np.random.default_rng(seed)
    ids = np.arange(1000, 1000 + n_tx)
    ts = np.sort(rng.integers(1, n_ts + 1, n_tx))
    rows_in, rows_out = [], []
    for i, t in zip(ids, ts):
        if rng.random() < 0.05:
            continue                                          # some txs without addresses
        for a in rng.choice(n_addr, rng.integers(1, 5), replace=False):
            rows_in.append((f"A{a}", i))
        for a in rng.choice(n_addr, rng.integers(1, 4), replace=False):
            rows_out.append((f"A{a}", i))
    ins, outs = _frames(rows_in, rows_out)
    return ids, ts, ins, outs


class TestCausality(unittest.TestCase):

    def test_truncation_invariance(self):
        for seed in (0, 1, 2):
            ids, ts, ins, outs = _random_case(seed)
            X_full, _ = compute_address_features(ids, ts, ins, outs)
            for cut in range(1, int(ts.max())):
                keep = ts <= cut
                kid = set(ids[keep].tolist())
                Xc, _ = compute_address_features(ids[keep], ts[keep], ins[ins["txId"].isin(kid)], outs[outs["txId"].isin(kid)])
                np.testing.assert_array_equal(Xc, X_full[keep], err_msg=f"seed {seed}, cut {cut}: future leaked")

    def test_row_order_follows_node_ids(self):
        ids, ts, ins, outs = _random_case(3)
        X, _ = compute_address_features(ids, ts, ins, outs)
        perm = np.random.default_rng(0).permutation(len(ids))
        Xp, _ = compute_address_features(ids[perm], ts[perm], ins, outs)
        np.testing.assert_array_equal(Xp, X[perm])

    def test_label_free_signature(self):
        params = set(inspect.signature(compute_address_features).parameters)
        self.assertEqual(params, {"node_ids", "timesteps", "ins", "outs"})


class TestChecksum(unittest.TestCase):

    def test_genesis_and_mutation(self):
        self.assertTrue(base58check_valid("1A1zP1eP5QGefi2DMPTfTL5SLmv7DivfNa"))
        self.assertFalse(base58check_valid("1A1zP1eP5QGefi2DMPTfTL5SLmv7DivfNb"))


class TestFusionModel(unittest.TestCase):

    def test_forward(self):
        torch.manual_seed(0)
        n, in_dim = 30, 21 + 30 + 16
        m = FusionHybridGCN(in_dim=in_dim, local_dim=21, agg_dim=30, hidden_dim=8)
        adj = torch.eye(n).to_sparse()
        out = m(torch.randn(n, in_dim), adj)
        self.assertEqual(tuple(out.shape), (n, 2))
        self.assertEqual(m.addr_dim, 16)
        self.assertFalse(any(isinstance(x, torch.nn.BatchNorm1d) for x in m.modules()))

    def test_address_block_reaches_output(self):
        torch.manual_seed(0)
        m = FusionHybridGCN(in_dim=21 + 30 + 16, local_dim=21, agg_dim=30, hidden_dim=8).eval()
        adj = torch.eye(5).to_sparse()
        x = torch.randn(5, 67)
        x2 = x.clone()
        x2[:, 51:] += 1.0
        self.assertFalse(torch.allclose(m(x, adj), m(x2, adj)))


if __name__ == "__main__":
    unittest.main()
