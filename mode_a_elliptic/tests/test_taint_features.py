"""
mode_a_elliptic/tests/test_taint_features.py
--------------------------------------------
M11 causal address-taint features (mode_a_elliptic/taint_features.py):

  * hand-computed values on a 6-transaction example (same-timestep labels ignored, address and
    cluster history, unknown labels never taint);
  * LABEL RULE: on random synthetic data, for every cut-off t, perturbing every label of timestep >= t
    leaves every row of timestep <= t unchanged (own-timestep and future labels are never read);
  * HORIZON: perturbing labels after H changes no row at all;
  * CAUSALITY by truncation: removing every transaction of timestep > t leaves rows <= t unchanged;
  * row order follows node_ids;
  * the label controls keep label presence (shuffle) / leave later labels untouched (permute).
"""

from __future__ import annotations

import os
import sys
import unittest

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from mode_a_elliptic.taint_features import (TAINT_FEATURE_NAMES, compute_taint_features,  # noqa: E402
                                            permute_labels, shuffle_labels_within_timestep)

COL = {n: i for i, n in enumerate(TAINT_FEATURE_NAMES)}


def _frames(rows_in, rows_out):
    return pd.DataFrame(rows_in, columns=["address", "txId"]), pd.DataFrame(rows_out, columns=["address", "txId"])


class TestHandExample(unittest.TestCase):
    """tx10 t1 illicit: a,b -> c | tx11 t1 licit: c -> d,e | tx12 t2 unknown: d,f -> g
       tx13 t3 licit: g -> h     | tx14 t3 unknown: b -> x | tx15 t4 unknown: f -> y"""

    def setUp(self):
        self.ids = np.array([10, 11, 12, 13, 14, 15])
        self.ts = np.array([1, 1, 2, 3, 3, 4])
        self.y = np.array([1, 0, -1, 0, -1, -1])
        self.ins, self.outs = _frames([("a", 10), ("b", 10), ("c", 11), ("d", 12), ("f", 12), ("g", 13), ("b", 14), ("f", 15)],
                                      [("c", 10), ("d", 11), ("e", 11), ("g", 12), ("h", 13), ("x", 14), ("y", 15)])

    def test_values(self):
        X, info = compute_taint_features(self.ids, self.ts, self.y, 10, self.ins, self.outs)
        np.testing.assert_array_equal(X[0], 0)                       # nothing before t=1
        np.testing.assert_array_equal(X[1], 0)                       # c is illicit-linked only in the SAME timestep
        self.assertEqual(X[2, COL["in_licit_frac"]], 0.5)            # d (licit tx11, t=1), f none
        self.assertEqual(X[2, COL["in_illicit_any"]], 0.0)
        self.assertEqual(X[2, COL["in_cluster_licit"]], 1.0)         # cluster {d, f}
        np.testing.assert_array_equal(X[3], 0)                       # g only in unknown tx12 and its own tx13
        self.assertEqual(X[4, COL["in_illicit_any"]], 1.0)           # b was spent by illicit tx10 at t=1
        self.assertEqual(X[4, COL["in_illicit_frac"]], 1.0)
        self.assertEqual(X[4, COL["in_cluster_illicit"]], 1.0)
        self.assertEqual(X[4, COL["out_illicit_any"]], 0.0)
        self.assertEqual(X[5, COL["in_licit_frac"]], 0.0)            # f itself: only unknown txs
        self.assertEqual(X[5, COL["in_cluster_licit"]], 1.0)         # but clustered with licit-linked d
        self.assertEqual(X[5, COL["in_cluster_illicit"]], 0.0)
        self.assertEqual(info["addresses_with_illicit_history"], 3)  # a, b, c

    def test_horizon_zero_reads_no_label(self):
        X, info = compute_taint_features(self.ids, self.ts, self.y, 0, self.ins, self.outs)
        np.testing.assert_array_equal(X, 0)
        self.assertIsNone(info["labelled_tx_used_max_timestep"])

    def test_row_order(self):
        perm = np.array([3, 0, 5, 1, 4, 2])
        X, _ = compute_taint_features(self.ids, self.ts, self.y, 10, self.ins, self.outs)
        Xp, _ = compute_taint_features(self.ids[perm], self.ts[perm], self.y[perm], 10, self.ins, self.outs)
        np.testing.assert_array_equal(Xp, X[perm])


def _random(seed=0, n=600, T=8, n_addr=150):
    rng = np.random.default_rng(seed)
    ids = np.arange(1000, 1000 + n)
    ts = np.sort(rng.integers(1, T + 1, n))
    y = rng.choice([-1, 0, 1], n, p=[0.6, 0.3, 0.1])
    ins, outs = [], []
    for i in ids:
        for a in rng.choice(n_addr, rng.integers(1, 4), replace=False):
            ins.append((f"A{a}", i))
        for a in rng.choice(n_addr, rng.integers(1, 4), replace=False):
            outs.append((f"A{a}", i))
    i_df, o_df = _frames(ins, outs)
    return ids, ts, y, i_df, o_df


class TestCausality(unittest.TestCase):

    def setUp(self):
        self.ids, self.ts, self.y, self.ins, self.outs = _random()

    def test_own_and_future_labels_never_read(self):
        X, _ = compute_taint_features(self.ids, self.ts, self.y, 99, self.ins, self.outs)
        self.assertGreater(float(X.sum()), 0)
        rng = np.random.default_rng(1)
        for t in range(1, 9):
            y2 = self.y.copy()
            later = self.ts >= t
            y2[later] = rng.choice([-1, 0, 1], int(later.sum()))
            X2, _ = compute_taint_features(self.ids, self.ts, y2, 99, self.ins, self.outs)
            keep = self.ts <= t
            np.testing.assert_array_equal(X2[keep], X[keep], err_msg=f"labels of ts >= {t} changed rows of ts <= {t}")

    def test_labels_after_horizon_never_read(self):
        for H in (2, 5):
            X, info = compute_taint_features(self.ids, self.ts, self.y, H, self.ins, self.outs)
            self.assertLessEqual(info["labelled_tx_used_max_timestep"], H)
            y2 = self.y.copy()
            y2[self.ts > H] = 1 - np.abs(y2[self.ts > H])            # flip / reveal every later label
            X2, _ = compute_taint_features(self.ids, self.ts, y2, H, self.ins, self.outs)
            np.testing.assert_array_equal(X2, X)

    def test_truncation(self):
        X, _ = compute_taint_features(self.ids, self.ts, self.y, 99, self.ins, self.outs)
        for t in range(1, 8):
            k = self.ts <= t
            keep_ids = set(self.ids[k])
            Xt, _ = compute_taint_features(self.ids[k], self.ts[k], self.y[k], 99,
                                           self.ins[self.ins.txId.isin(keep_ids)], self.outs[self.outs.txId.isin(keep_ids)])
            np.testing.assert_array_equal(Xt, X[k], err_msg=f"cut-off {t}")

    def test_horizon_monotone_in_information(self):
        """A larger horizon can only add history (columns are 'known before' indicators/fractions)."""
        X2, _ = compute_taint_features(self.ids, self.ts, self.y, 2, self.ins, self.outs)
        X6, _ = compute_taint_features(self.ids, self.ts, self.y, 6, self.ins, self.outs)
        self.assertTrue(bool(np.all(X6 >= X2)))
        np.testing.assert_array_equal(X6[self.ts <= 3], X2[self.ts <= 3])   # rows <= H+1 see the same labels


class TestLabelControls(unittest.TestCase):

    def test_shuffle_keeps_presence_and_counts(self):
        _, ts, y, _, _ = _random()
        s = shuffle_labels_within_timestep(y, ts, seed=3, upto=5)
        np.testing.assert_array_equal(s >= 0, y >= 0)
        for t in range(1, 9):
            m = ts == t
            self.assertEqual(int((s[m] == 1).sum()), int((y[m] == 1).sum()))
        np.testing.assert_array_equal(s[ts > 5], y[ts > 5])
        self.assertFalse(np.array_equal(s, y))

    def test_permute_leaves_later_labels(self):
        _, ts, y, _, _ = _random()
        p = permute_labels(y, ts, seed=3, upto=5)
        np.testing.assert_array_equal(p[ts > 5], y[ts > 5])
        np.testing.assert_array_equal(p >= 0, y >= 0)
        self.assertEqual(int((p == 1).sum()), int((y == 1).sum()))


if __name__ == "__main__":
    unittest.main()
