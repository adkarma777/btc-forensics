"""
mode_a_elliptic/tests/test_pattern_features.py
----------------------------------------------
M12 causal multi-hop patterns (mode_a_elliptic/pattern_features.py):

  * hand-computed values: forwarding chain with fresh root and split root, pass-through, both outputs
    fresh, round trip, cluster merge and sweep share, peel chain across and inside timesteps, fan-out,
    CoinJoin-like, and a same-timestep predecessor cycle (SCC);
  * CAUSALITY by truncation: removing every transaction of timestep > t leaves every column of every
    transaction with timestep <= t unchanged (random synthetic graphs, every cut-off t);
  * row order follows node_ids and address names do not matter;
  * label-free: no label argument, and the module never names a label or Elliptic++ feature file.
"""

from __future__ import annotations

import inspect
import os
import sys
import unittest

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import mode_a_elliptic.pattern_features as pf  # noqa: E402
from mode_a_elliptic.pattern_features import PATTERN_FEATURE_NAMES, compute_pattern_features  # noqa: E402

COL = {n: i for i, n in enumerate(PATTERN_FEATURE_NAMES)}


def _run(txs):
    """txs: list of (txId, timestep, [input addresses], [output addresses])."""
    ids = np.array([t[0] for t in txs])
    ts = np.array([t[1] for t in txs])
    ins = pd.DataFrame([(a, t[0]) for t in txs for a in t[2]], columns=["address", "txId"])
    outs = pd.DataFrame([(a, t[0]) for t in txs for a in t[3]], columns=["address", "txId"])
    X, info = compute_pattern_features(ids, ts, ins, outs)
    return {int(i): X[k] for k, i in enumerate(ids)}, info


class TestForwardingAndClusters(unittest.TestCase):
    """
    t=1: tx0 p,q,r -> s (sweep) ; tx1 a,b -> c ; tx2 c -> d (1->1, c paid in the same timestep)
    t=2: tx3 d -> e (1->1, predecessor tx2) ; tx4 e -> f,g (both fresh, e paid in the same timestep)
    t=3: tx5 f -> h (1->1 root funded by the 2-output tx4) ; tx6 g,a,p -> e (joins 3 earlier clusters,
         pays e back: e is the input cluster of its predecessor tx4)
    """

    def setUp(self):
        self.X, self.info = _run([
            (0, 1, ["p", "q", "r"], ["s"]), (1, 1, ["a", "b"], ["c"]), (2, 1, ["c"], ["d"]),
            (3, 2, ["d"], ["e"]), (4, 2, ["e"], ["f", "g"]),
            (5, 3, ["f"], ["h"]), (6, 3, ["g", "a", "p"], ["e"]),
        ])

    def test_forwarding_chain(self):
        X = self.X
        self.assertEqual(X[2][COL["fwd_1to1"]], 1.0)
        self.assertEqual(X[2][COL["fwd_chain_len"]], 0.0)                 # chain root: no 1->1 hop before
        self.assertEqual(X[2][COL["fwd_chain_member"]], 0.0)             # predecessor tx1 is 2->1
        self.assertEqual(X[2][COL["fwd_chain_from_fresh"]], 1.0)         # c first seen at t=1 = its own root
        self.assertEqual(X[2][COL["fwd_root_split"]], 0.0)               # funded by the 1-output tx1
        self.assertAlmostEqual(X[3][COL["fwd_chain_len"]], np.log1p(1), places=6)
        self.assertEqual(X[3][COL["fwd_chain_member"]], 1.0)
        self.assertEqual(X[3][COL["fwd_chain_from_fresh"]], 1.0)         # inherited from root tx2
        self.assertEqual(X[5][COL["fwd_chain_member"]], 0.0)
        self.assertEqual(X[5][COL["fwd_chain_from_fresh"]], 0.0)         # f first seen at t=2 < 3
        self.assertEqual(X[5][COL["fwd_root_split"]], 1.0)               # funded by tx4 (2 outputs)
        for v in (0, 1, 4, 6):
            self.assertEqual(X[v][COL["fwd_1to1"]], 0.0)
            self.assertEqual(X[v][COL["fwd_chain_len"]], 0.0)

    def test_pass_through_and_fresh(self):
        X = self.X
        self.assertEqual(X[2][COL["pass_through_in"]], 1.0)              # c paid by tx1 at t=1
        self.assertEqual(X[1][COL["pass_through_out"]], 1.0)             # c spent by tx2 at t=1
        self.assertEqual(X[3][COL["pass_through_in"]], 0.0)              # d paid at t=1, spent at t=2
        self.assertEqual(X[2][COL["pass_through_out"]], 0.0)
        self.assertEqual(X[4][COL["pass_through_in"]], 1.0)
        self.assertEqual(X[4][COL["both_outputs_fresh"]], 1.0)
        self.assertEqual(X[6][COL["both_outputs_fresh"]], 0.0)           # single output

    def test_cluster_columns(self):
        X = self.X
        self.assertAlmostEqual(X[6][COL["cluster_merge_count"]], np.log1p(3), places=6)   # {g},{a,b},{p,q,r}
        self.assertEqual(X[6][COL["coinjoin_like"]], 0.0)
        self.assertAlmostEqual(X[6][COL["cluster_sweep_share"]], 0.5, places=6)           # tx0 sweep, tx1 not
        self.assertEqual(X[6][COL["round_trip_2"]], 1.0)
        self.assertEqual(X[5][COL["round_trip_2"]], 0.0)
        self.assertAlmostEqual(X[1][COL["cluster_merge_count"]], 0.0, places=6)           # nothing earlier
        self.assertEqual(X[0][COL["cluster_sweep_share"]], 0.0)


class TestPeelFanCoinjoinCycle(unittest.TestCase):

    def test_peel_chain(self):
        X, info = _run([
            (9, 1, ["y"], ["z"]),
            (10, 2, ["x0"], ["x1", "y"]),          # x1 fresh, y seen at t=1 -> peel
            (11, 3, ["x1"], ["x2", "y"]),          # peel after peel
            (12, 3, ["x2"], ["x3", "y"]),          # same-timestep predecessor tx11
        ])
        self.assertEqual(X[10][COL["peel_chain_len"]], 0.0)
        self.assertAlmostEqual(X[11][COL["peel_chain_len"]], np.log1p(1), places=6)
        self.assertAlmostEqual(X[12][COL["peel_chain_len"]], np.log1p(2), places=6)
        self.assertEqual(X[9][COL["peel_chain_len"]], 0.0)
        self.assertEqual(info["max_peel_chain"], 3)

    def test_fan_out_and_coinjoin(self):
        X, _ = _run([
            (20, 1, ["u1"], [f"o{i}" for i in range(5)]),
            (21, 1, ["k1", "k2"], ["m1"]), (22, 1, ["k3"], ["m2"]), (23, 1, ["k4"], ["m3"]),
            (24, 2, ["k1", "k2", "k3", "k4", "k5"], [f"w{i}" for i in range(5)]),
            (25, 2, ["k1", "k2", "k3", "k5", "k6"], [f"v{i}" for i in range(5)]),
        ])
        self.assertEqual(X[20][COL["fan_out"]], 1.0)
        self.assertEqual(X[24][COL["fan_out"]], 0.0)
        self.assertEqual(X[24][COL["coinjoin_like"]], 1.0)               # {k1,k2},{k3},{k4}
        self.assertAlmostEqual(X[24][COL["cluster_merge_count"]], np.log1p(3), places=6)
        self.assertEqual(X[25][COL["coinjoin_like"]], 0.0)               # only {k1,k2},{k3}: end-of-t1 state

    def test_same_timestep_cycle(self):
        X, info = _run([(30, 1, ["c1"], ["c2"]), (31, 1, ["c2"], ["c1"])])
        for v in (30, 31):
            self.assertAlmostEqual(X[v][COL["fwd_chain_len"]], np.log1p(1), places=6)   # SCC of size 2 -> L = 2
            self.assertEqual(X[v][COL["fwd_chain_member"]], 1.0)
            self.assertEqual(X[v][COL["fwd_chain_from_fresh"]], 1.0)

    def test_chain_cap(self):
        n = pf.CHAIN_CAP + 10
        X, info = _run([(100 + i, 1 + i // 20, [f"h{i}"], [f"h{i + 1}"]) for i in range(n)])
        self.assertAlmostEqual(X[100 + n - 1][COL["fwd_chain_len"]], np.log1p(pf.CHAIN_CAP), places=6)
        self.assertEqual(info["max_fwd_chain"], n)


def _random_case(seed: int, n_tx: int = 400, n_ts: int = 8, n_addr: int = 250):
    rng = np.random.default_rng(seed)
    ids = np.arange(5000, 5000 + n_tx)
    rng.shuffle(ids)                                   # txId order unrelated to row order
    ts = np.sort(rng.integers(1, n_ts + 1, n_tx))
    rows_in, rows_out = [], []
    for i, t in zip(ids, ts):
        if rng.random() < 0.04:
            continue
        k_in = int(rng.choice([1, 1, 1, 2, 3, 5, 6]))
        k_out = int(rng.choice([1, 1, 2, 2, 5]))
        for a in rng.choice(n_addr, k_in, replace=False):
            rows_in.append((f"A{a}", i))
        for a in rng.choice(n_addr, k_out, replace=False):
            rows_out.append((f"A{a}", i))
    return ids, ts, pd.DataFrame(rows_in, columns=["address", "txId"]), pd.DataFrame(rows_out, columns=["address", "txId"])


class TestCausalityAndInvariance(unittest.TestCase):

    def test_random_case_is_not_trivial(self):
        ids, ts, ins, outs = _random_case(0)
        X, _ = compute_pattern_features(ids, ts, ins, outs)
        for name in PATTERN_FEATURE_NAMES:
            self.assertGreater(np.count_nonzero(X[:, COL[name]]), 0, f"{name} is all zero in the random case")

    def test_truncation_invariance(self):
        for seed in (0, 1, 2):
            ids, ts, ins, outs = _random_case(seed)
            X_full, _ = compute_pattern_features(ids, ts, ins, outs)
            for cut in range(1, int(ts.max())):
                keep = ts <= cut
                kid = set(ids[keep].tolist())
                Xc, _ = compute_pattern_features(ids[keep], ts[keep], ins[ins["txId"].isin(kid)],
                                                 outs[outs["txId"].isin(kid)])
                np.testing.assert_array_equal(Xc, X_full[keep], err_msg=f"seed {seed}, cut {cut}: future leaked")

    def test_row_order_follows_node_ids(self):
        ids, ts, ins, outs = _random_case(3)
        X, _ = compute_pattern_features(ids, ts, ins, outs)
        perm = np.random.default_rng(0).permutation(len(ids))
        Xp, _ = compute_pattern_features(ids[perm], ts[perm], ins.sample(frac=1, random_state=1),
                                         outs.sample(frac=1, random_state=2))
        np.testing.assert_array_equal(Xp, X[perm])

    def test_address_names_do_not_matter(self):
        ids, ts, ins, outs = _random_case(4)
        X, _ = compute_pattern_features(ids, ts, ins, outs)
        ren = {f"A{i}": f"Z{(i * 7919) % 100003}" for i in range(250)}
        X2, _ = compute_pattern_features(ids, ts, ins.assign(address=ins["address"].map(ren)),
                                         outs.assign(address=outs["address"].map(ren)))
        np.testing.assert_array_equal(X2, X)

    def test_label_free(self):
        self.assertEqual(set(inspect.signature(compute_pattern_features).parameters),
                         {"node_ids", "timesteps", "ins", "outs"})
        src = inspect.getsource(pf).lower()
        for forbidden in ("txs_classes", "elliptic_txs_classes", "wallets_", "txs_features"):
            self.assertNotIn(forbidden, src)


if __name__ == "__main__":
    unittest.main()
