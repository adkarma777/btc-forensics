"""
mode_a_elliptic/tests/test_production_leakage.py
------------------------------------------------
Production-level temporal-leakage tests (Milestone M1, RB-10).

They run the ACTUAL benchmark runners in mode_a_elliptic/baselines.py (not helper functions) on
the 1,605-node synthetic fixture, then perturb information that must be invisible to the model
and to the threshold:

  T1  test labels                   -> threshold, weights and every predicted probability unchanged
  T2  features of test-period nodes -> threshold and train/val-period predictions unchanged
  T3  extra edges touching the test period (incl. test->train/val) -> threshold and
                                       train/val-period predictions unchanged
  T4  (real data, if present) every Elliptic edge connects nodes of the same timestep

The fixture deliberately contains 647 edges that cross timesteps (dt = +1), so it is a stronger
adversarial testbed than Elliptic itself, whose edges are all intra-timestep. Training is
deterministic on CPU, so equality is exact.
"""

from __future__ import annotations

import copy
import dataclasses
import os
import sys
import unittest

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from mode_a_elliptic import baselines as B  # noqa: E402
from mode_a_elliptic.data_loader import load_elliptic_dataset  # noqa: E402
from mode_a_elliptic.temporal_split import create_temporal_splits  # noqa: E402

FIX = os.path.join(ROOT, "data", "mode_a", "fixtures", "elliptic_synthetic_1605")
EPOCHS = 12
SEED = 42


def _load():
    return load_elliptic_dataset(os.path.join(FIX, "elliptic_txs_features.csv"),
                                 os.path.join(FIX, "elliptic_txs_classes.csv"),
                                 os.path.join(FIX, "elliptic_txs_edgelist.csv"))


def _splits(ds):
    return create_temporal_splits(ds.timesteps, ds.labels, ds.features)


def _run_all(ds):
    """Run every production runner once; return thresholds and (where exported) probabilities."""
    sp = _splits(ds)
    out = {}
    out["LR"] = (B.train_eval_logistic_regression(sp, ds.labels, seed=SEED)["threshold"], None)
    out["RF"] = (B.train_eval_random_forest(sp, ds.labels, seed=SEED, n_estimators=25)["threshold"], None)
    out["MLP"] = (B.train_eval_tabular_mlp(sp, ds.labels, seed=SEED, epochs=EPOCHS)["threshold"], None)
    out["GCN"] = (B.train_eval_sparse_gcn(ds, sp, features_to_use=sp.x_scaled[:, :93], seed=SEED, epochs=EPOCHS)["threshold"], None)
    _, p, th = B.train_eval_hybrid_gcn(ds, sp, seed=SEED, epochs=EPOCHS)
    out["HybridGCN"] = (th, p)
    _, p, th = B.train_eval_directed_hybrid_gcn(ds, sp, seed=SEED, epochs=EPOCHS)
    out["DirectedHybridGCN"] = (th, p)
    return out, sp


class TestProductionLeakage(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.ds = _load()
        cls.base, cls.sp = _run_all(cls.ds)
        cls.past = cls.sp.train_node_mask | cls.sp.val_node_mask

    def _assert_invariant(self, perturbed, check_past_probs: bool, what: str):
        got, _ = _run_all(perturbed)
        for name, (th0, p0) in self.base.items():
            th1, p1 = got[name]
            self.assertEqual(th0, th1, f"{what}: {name} decision threshold changed")
            if p0 is not None:
                if check_past_probs:
                    np.testing.assert_array_equal(p0[self.past], p1[self.past],
                                                  err_msg=f"{what}: {name} train/val-period predictions changed")
                else:
                    np.testing.assert_array_equal(p0, p1, err_msg=f"{what}: {name} predictions changed")

    def test_t1_test_labels_are_invisible(self):
        ds = copy.deepcopy(self.ds)
        m = self.sp.test_mask
        ds.labels = ds.labels.copy()
        ds.labels[m] = 1 - ds.labels[m]  # flip every labeled test node; unknowns stay -1
        self._assert_invariant(ds, check_past_probs=False, what="T1 test-label flip")

    def test_t2_future_features_are_invisible_to_the_past(self):
        ds = copy.deepcopy(self.ds)
        rng = np.random.default_rng(0)
        fut = self.sp.test_node_mask
        ds.features = ds.features.copy()
        ds.features[fut] = ds.features[fut] + rng.normal(0, 5.0, size=ds.features[fut].shape).astype(np.float32)
        self._assert_invariant(ds, check_past_probs=True, what="T2 test-period feature noise")

    def test_t3_future_edges_are_invisible_to_the_past(self):
        ds = copy.deepcopy(self.ds)
        rng = np.random.default_rng(1)
        test_nodes = np.where(self.sp.test_node_mask)[0]
        past_nodes = np.where(self.past)[0]
        k = 200
        new = np.vstack([np.concatenate([rng.choice(test_nodes, k), rng.choice(test_nodes, k)]),
                         np.concatenate([rng.choice(past_nodes, k), rng.choice(test_nodes, k)])])
        ds.edge_index = np.hstack([ds.edge_index, new.astype(np.int64)])
        ds = dataclasses.replace(ds, num_edges=ds.edge_index.shape[1])
        self._assert_invariant(ds, check_past_probs=True, what="T3 added future edges")


class TestRealDataGraphProperty(unittest.TestCase):

    def test_t4_elliptic_edges_are_intra_timestep(self):
        d = os.path.join(ROOT, "data", "elliptic_bitcoin_dataset")
        if not os.path.exists(os.path.join(d, "elliptic_txs_features.csv")):
            self.skipTest("Elliptic dataset not present (gitignored)")
        import pandas as pd
        f = pd.read_csv(os.path.join(d, "elliptic_txs_features.csv"), header=None, usecols=[0, 1])
        ts = dict(zip(f[0].astype(np.int64), f[1].astype(np.int64)))
        e = pd.read_csv(os.path.join(d, "elliptic_txs_edgelist.csv"))
        dt = e.iloc[:, 1].map(ts) - e.iloc[:, 0].map(ts)
        self.assertEqual(int(dt.isna().sum()), 0)
        self.assertEqual(int((dt != 0).sum()), 0, "an Elliptic edge crosses timesteps")


if __name__ == "__main__":
    unittest.main()
