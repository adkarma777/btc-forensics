"""
mode_a_elliptic/tests/test_neighbour_features.py
------------------------------------------------
M10 within-timestep transforms (mode_a_elliptic/neighbour_features.py):

  * hand-computed neighbour degrees and mean/max on a tiny graph;
  * CAUSALITY: changing every feature value of all other timesteps, or deleting those timesteps,
    leaves the rows of timestep t unchanged (random synthetic graph with intra-timestep edges);
  * label-free: no function takes a label argument.
"""

from __future__ import annotations

import inspect
import os
import sys
import unittest

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from mode_a_elliptic import neighbour_features as NF  # noqa: E402


def _graph(rng, n=300, T=6, e=600):
    ts = np.sort(rng.integers(1, T + 1, n))
    src, dst = [], []
    for _ in range(e):
        t = rng.integers(1, T + 1)
        idx = np.flatnonzero(ts == t)
        if len(idx) >= 2:
            a, b = rng.choice(idx, 2, replace=False)
            src.append(a); dst.append(b)
    return ts, np.array([src, dst])


class TestHand(unittest.TestCase):
    def test_aggregates(self):
        M = np.array([[3.0], [1.0], [2.0], [5.0], [5.0]])
        # edges 0 -> 2, 1 -> 2, 2 -> 0 (same timestep)
        E = np.array([[0, 1, 2, 1], [2, 2, 0, 2]])            # duplicate 1 -> 2 counts once
        G = NF.neighbour_aggregates(M, E, 5)
        # columns: in_deg, out_deg, pred_mean, pred_max, succ_mean, succ_max
        np.testing.assert_allclose(G[2], [2, 1, 2.0, 3.0, 3.0, 3.0])
        np.testing.assert_allclose(G[0], [1, 1, 2.0, 2.0, 2.0, 2.0])
        np.testing.assert_allclose(G[3], [0, 0, 0, 0, 0, 0])


class TestCausality(unittest.TestCase):
    def test_other_timesteps_do_not_matter(self):
        rng = np.random.default_rng(0)
        ts, E = _graph(rng)
        n = len(ts)
        C, A = rng.normal(size=(n, 4)), rng.exponential(size=(n, 3))
        X = NF.with_neighbours(np.hstack([C, A]), E)
        for t in np.unique(ts):
            other = ts != t
            C2, A2 = C.copy(), A.copy()
            C2[other] = rng.normal(size=(other.sum(), 4)) * 10
            A2[other] = rng.exponential(size=(other.sum(), 3)) * 10
            X2 = NF.with_neighbours(np.hstack([C2, A2]), E)
            np.testing.assert_array_equal(X[ts == t], X2[ts == t])

    def test_truncation(self):
        rng = np.random.default_rng(1)
        ts, E = _graph(rng)
        n = len(ts)
        C, A = rng.normal(size=(n, 4)), rng.exponential(size=(n, 3))
        X = NF.with_neighbours(np.hstack([C, A]), E)
        for cut in np.unique(ts):
            keep = np.flatnonzero(ts <= cut)
            remap = -np.ones(n, dtype=int); remap[keep] = np.arange(len(keep))
            m = (remap[E[0]] >= 0) & (remap[E[1]] >= 0)
            Xt = NF.with_neighbours(np.hstack([C[keep], A[keep]]), remap[E[:, m]])
            np.testing.assert_allclose(X[keep], Xt, rtol=0, atol=1e-6)

    def test_label_free(self):
        for f in (NF.neighbour_aggregates, NF.with_neighbours):
            self.assertNotIn("label", " ".join(inspect.signature(f).parameters))

    def test_shape_and_names(self):
        rng = np.random.default_rng(2)
        ts, E = _graph(rng, n=50)
        X = NF.with_neighbours(rng.normal(size=(50, 7)), E)
        names = NF.neighbour_feature_names([f"c{i}" for i in range(7)])
        self.assertEqual(X.shape, (50, 7 + 2 + 4 * 7))
        self.assertEqual(len(names), X.shape[1])


if __name__ == "__main__":
    unittest.main()
