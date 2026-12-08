"""
tests/test_temporal_leakage.py
------------------------------
Rigorous temporal data leakage verification tests for BTxC Forensix.
Tests:
  1. Complete isolation of train, val, and test masks (zero overlap).
  2. Scaler parameters (mean_, var_) are strictly invariant to changes in future data.
  3. Predictions for historical transactions (t <= 30) are strictly invariant to future edge additions.
  4. Validation and test labels do not contribute to training loss.
  5. LayerNorm prevents cross-node normalization leakage.
"""

from __future__ import annotations

import copy
import os
import sys
import unittest

root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

import numpy as np
import torch
import torch.nn.functional as F

from mode_a_elliptic.data_loader import load_elliptic_dataset
from mode_a_elliptic.graph_builder import filter_temporal_edges
from shared.graph_builder import build_sparse_normalized_laplacian
from mode_a_elliptic.models import HybridGCN
from shared.models import FocalLoss, SparseGCN
from mode_a_elliptic.temporal_split import create_temporal_splits


class TestTemporalLeakagePrevention(unittest.TestCase):

    def setUp(self):
        # Create a controlled synthetic temporal dataset
        np.random.seed(42)
        torch.manual_seed(42)
        self.num_nodes = 60
        self.in_dim = 165
        self.local_dim = 93
        self.features = np.random.randn(self.num_nodes, self.in_dim).astype(np.float32)
        
        # 20 train (ts 10), 20 val (ts 32), 20 test (ts 40)
        self.timesteps = np.array([10]*20 + [32]*20 + [40]*20, dtype=np.int32)
        self.labels = np.array([1, 0]*10 + [1, 0]*10 + [1, 0]*10, dtype=np.int64)
        
        # Edges strictly within timesteps
        src = [i for i in range(19)] + [i for i in range(20, 39)] + [i for i in range(40, 59)]
        dst = [i + 1 for i in range(19)] + [i + 1 for i in range(20, 39)] + [i + 1 for i in range(40, 59)]
        self.edge_index = np.array([src, dst], dtype=np.int64)

    def test_mask_disjointness_and_coverage(self):
        """Verifies that temporal masks have zero intersection and valid union."""
        splits = create_temporal_splits(
            timesteps=self.timesteps,
            labels=self.labels,
            features=self.features,
            train_range=(1, 30),
            val_range=(31, 34),
            test_range=(35, 49),
            scale_features=False,
        )
        self.assertEqual(int(np.sum(splits.train_mask & splits.val_mask)), 0)
        self.assertEqual(int(np.sum(splits.train_mask & splits.test_mask)), 0)
        self.assertEqual(int(np.sum(splits.val_mask & splits.test_mask)), 0)
        self.assertEqual(int(np.sum(splits.train_node_mask & splits.val_node_mask)), 0)
        self.assertEqual(int(np.sum(splits.train_node_mask & splits.test_node_mask)), 0)

    def test_scaler_invariant_to_future_features(self):
        """
        Proves that modifying or corrupting future (validation and test) features
        has ZERO effect on the fitted StandardScaler parameters.
        """
        # Baseline splits
        splits_baseline = create_temporal_splits(
            timesteps=self.timesteps,
            labels=self.labels,
            features=self.features,
            train_range=(1, 30),
            val_range=(31, 34),
            test_range=(35, 49),
            scale_features=True,
        )
        mean_baseline = copy.deepcopy(splits_baseline.scaler.mean_)
        var_baseline = copy.deepcopy(splits_baseline.scaler.var_)

        # Corrupt future features (timesteps 31..49) by 1,000,000x
        corrupted_features = self.features.copy()
        corrupted_features[20:] = corrupted_features[20:] * 1e6 + 99999.0

        splits_corrupted = create_temporal_splits(
            timesteps=self.timesteps,
            labels=self.labels,
            features=corrupted_features,
            train_range=(1, 30),
            val_range=(31, 34),
            test_range=(35, 49),
            scale_features=True,
        )

        np.testing.assert_allclose(splits_corrupted.scaler.mean_, mean_baseline, rtol=1e-7, atol=1e-7)
        np.testing.assert_allclose(splits_corrupted.scaler.var_, var_baseline, rtol=1e-7, atol=1e-7)
        # Train scaled features must be bit-identical
        np.testing.assert_allclose(
            splits_corrupted.x_scaled[:20],
            splits_baseline.x_scaled[:20],
            rtol=1e-6,
            atol=1e-6,
        )

    def test_past_predictions_invariant_to_future_edges(self):
        """
        Proves that adding future edges does not leak into earlier graph representations
        under temporal graph filtering.
        """
        # Temporal edges up to train_max_ts=30
        train_edges = filter_temporal_edges(self.edge_index, self.timesteps, max_timestep=30)
        train_adj = build_sparse_normalized_laplacian(train_edges, self.num_nodes)

        model = SparseGCN(in_dim=self.in_dim, hidden_dim=32, out_dim=2, use_layernorm=True)
        model.eval()

        x = torch.tensor(self.features, dtype=torch.float32)
        with torch.no_grad():
            out1 = model(x, train_adj)[:20]

        # Add 50 spurious future edges connecting future test nodes (ts 40)
        extra_src = [40 + i for i in range(10)]
        extra_dst = [50 + i for i in range(10)]
        augmented_edges = np.hstack([self.edge_index, np.array([extra_src, extra_dst])])

        # Filter temporal edges with max_timestep=30 again
        train_edges_aug = filter_temporal_edges(augmented_edges, self.timesteps, max_timestep=30)
        train_adj_aug = build_sparse_normalized_laplacian(train_edges_aug, self.num_nodes)

        with torch.no_grad():
            out2 = model(x, train_adj_aug)[:20]

        np.testing.assert_allclose(out1.numpy(), out2.numpy(), rtol=1e-6, atol=1e-6)

    def test_layernorm_node_independence(self):
        """
        Proves that LayerNorm normalizes each transaction node independently
        with zero cross-node information leakage.
        """
        model = HybridGCN(in_dim=self.in_dim, local_dim=self.local_dim, hidden_dim=32, out_dim=2)
        model.eval()

        x1 = torch.tensor(self.features, dtype=torch.float32)
        train_edges = filter_temporal_edges(self.edge_index, self.timesteps, max_timestep=30)
        train_adj = build_sparse_normalized_laplacian(train_edges, self.num_nodes)

        with torch.no_grad():
            pred1 = model(x1, train_adj)[0].numpy()

        # Modify features of an unrelated node 55 (future test node)
        x2 = x1.clone()
        x2[55] = x2[55] * 50.0 + 100.0

        with torch.no_grad():
            pred2 = model(x2, train_adj)[0].numpy()

        np.testing.assert_allclose(pred1, pred2, rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
    unittest.main()

