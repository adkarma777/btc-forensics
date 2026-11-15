"""
tests/test_pipeline.py
----------------------
Comprehensive Automated Test Suite for BTxC Forensix.
Tests:
  1. Dataset loading & integrity (Mode A & Mode B)
  2. Sparse Graph Laplacian & Temporal Filtering
  3. 29-D Hybrid Feature Extraction & Feature Dictionary
  4. Sparse GCN & Tabular MLP forward/backward passes
  5. Focal Loss & Class-Imbalance Handlers
  6. Forensic Heuristics with Synthetic Unit Tests (Algorithms 1-4, Sweeps, Peeling, Wash Trading)
  7. Explainable AI (Gradient Saliency & Subgraph Extraction)
  8. Dashboard Artifact Generation
"""

from __future__ import annotations

import os
import sys
import unittest

# Ensure project root is in sys.path
root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

import numpy as np
import torch
import torch.nn.functional as F

from mode_a_elliptic.config import AppConfig
from mode_a_elliptic.data_loader import load_elliptic_dataset
from shared.evaluate import calculate_forensic_metrics, compute_precision_at_k, find_optimal_threshold
from mode_a_elliptic.explain import explain_transaction_features, explain_transaction_subgraph, verify_explanation_by_perturbation
from mode_a_elliptic.graph_builder import filter_temporal_edges
from shared.graph_builder import build_directed_sparse_laplacians, build_sparse_normalized_laplacian
from shared.models import DirectedSparseGCN, FocalLoss, SparseGCN, TabularMLP
from mode_a_elliptic.temporal_split import create_temporal_splits
# NOTE (migration Phase 2): the Mode B imports (feature_extractor, tangle_heuristic_mapper)
# moved with their tests to mode_b_bitcoin/tests/test_heuristics.py.


class TestBTxCDataPipeline(unittest.TestCase):

    def test_elliptic_dataset_loading_and_alignment(self):
        """Validates that Elliptic dataset loads, aligns, and has zero NaNs."""
        dataset = load_elliptic_dataset(
            features_path="data/elliptic_bitcoin_dataset/elliptic_txs_features.csv",
            classes_path="data/elliptic_bitcoin_dataset/elliptic_txs_classes.csv",
            edgelist_path="data/elliptic_bitcoin_dataset/elliptic_txs_edgelist.csv",
        )
        self.assertGreater(dataset.num_nodes, 0)
        self.assertGreater(dataset.num_edges, 0)
        self.assertEqual(len(dataset.node_ids), dataset.num_nodes)
        self.assertEqual(len(dataset.labels), dataset.num_nodes)
        self.assertEqual(len(dataset.timesteps), dataset.num_nodes)
        self.assertEqual(dataset.features.shape[0], dataset.num_nodes)
        self.assertFalse(np.isnan(dataset.features).any())
        self.assertFalse(np.isinf(dataset.features).any())

    def test_temporal_splits_and_anti_leakage(self):
        """Verifies chronological split boundaries and zero lookahead leakage."""
        dataset = load_elliptic_dataset()
        splits = create_temporal_splits(
            timesteps=dataset.timesteps,
            labels=dataset.labels,
            features=dataset.features,
            train_range=(1, 30),
            val_range=(31, 34),
            test_range=(35, 49),
        )
        # Verify no overlap in masks
        self.assertEqual((splits.train_mask & splits.val_mask).sum(), 0)
        self.assertEqual((splits.train_mask & splits.test_mask).sum(), 0)
        self.assertEqual((splits.val_mask & splits.test_mask).sum(), 0)

        # Verify unknown labels are masked from evaluation
        self.assertTrue((dataset.labels[splits.train_mask] != -1).all())
        self.assertTrue((dataset.labels[splits.val_mask] != -1).all())
        self.assertTrue((dataset.labels[splits.test_mask] != -1).all())

    def test_sparse_laplacian_and_temporal_graph_filtering(self):
        """Verifies sparse Laplacian construction and temporal edge filtering."""
        edges = np.array([[0, 1, 2, 3], [1, 2, 3, 0]], dtype=np.int64)
        timesteps = np.array([1, 2, 35, 40], dtype=np.int32)
        
        # Filter at ts <= 30
        filtered_edges = filter_temporal_edges(edges, timesteps, max_timestep=30)
        self.assertEqual(filtered_edges.shape[1], 1)  # only edge 0 -> 1 is within ts 1-2

        sparse_adj = build_sparse_normalized_laplacian(filtered_edges, num_nodes=4)
        self.assertTrue(sparse_adj.is_sparse)
        self.assertEqual(sparse_adj.shape, (4, 4))


class TestModelsAndExplainability(unittest.TestCase):

    def test_sparse_gcn_forward_backward(self):
        """Verifies Sparse GCN forward pass and gradient flow."""
        in_dim = 16
        num_nodes = 20
        x = torch.randn(num_nodes, in_dim)
        edges = np.array([[i for i in range(num_nodes - 1)], [i + 1 for i in range(num_nodes - 1)]], dtype=np.int64)
        sparse_adj = build_sparse_normalized_laplacian(edges, num_nodes)

        model = SparseGCN(in_dim=in_dim, hidden_dim=16, out_dim=2)
        logits = model(x, sparse_adj)
        self.assertEqual(logits.shape, (num_nodes, 2))

        criterion = FocalLoss(alpha=0.75, gamma=2.0)
        targets = torch.randint(0, 2, (num_nodes,))
        loss = criterion(logits, targets)
        loss.backward()
        self.assertGreater(loss.item(), 0.0)

    def test_explainable_ai_saliency_and_subgraph(self):
        """Verifies feature attribution saliency and subgraph extraction."""
        in_dim = 8
        num_nodes = 10
        x = torch.randn(num_nodes, in_dim)
        edges = np.array([[0, 1, 2, 3], [1, 2, 0, 4]], dtype=np.int64)
        sparse_adj = build_sparse_normalized_laplacian(edges, num_nodes)
        model = SparseGCN(in_dim=in_dim, hidden_dim=16, out_dim=2)

        feat_exp = explain_transaction_features(model, x, sparse_adj, target_node_idx=0, top_k=3)
        self.assertEqual(len(feat_exp["top_contributing_features"]), 3)
        self.assertIn("illicit_probability", feat_exp)

        node_ids = np.arange(100, 110)
        id_to_idx = {int(node_ids[i]): i for i in range(num_nodes)}
        subgraph_exp = explain_transaction_subgraph(edges, node_ids, target_tx_id=100, id_to_idx=id_to_idx)
        self.assertGreater(subgraph_exp["subgraph_node_count"], 0)

        # Test perturbation consistency
        pert_exp = verify_explanation_by_perturbation(model, x, sparse_adj, target_node_idx=0, top_feature_indices=[0, 1])
        self.assertIn("baseline_illicit_prob", pert_exp)
        self.assertIn("perturbed_illicit_prob", pert_exp)
        self.assertIn("prob_shift_delta", pert_exp)


class TestDirectedGraphAndLossValidation(unittest.TestCase):

    def test_directed_sparse_laplacians_directionality(self):
        """Validates that A_in and A_out separate incoming and outgoing edges correctly."""
        # Edge 0 -> 1 (node 0 sends funds to node 1)
        edges = np.array([[0], [1]], dtype=np.int64)
        adj_in, adj_out = build_directed_sparse_laplacians(edges, num_nodes=2, add_self_loops=True)

        self.assertTrue(adj_in.is_sparse)
        self.assertTrue(adj_out.is_sparse)
        self.assertEqual(adj_in.shape, (2, 2))
        self.assertEqual(adj_out.shape, (2, 2))

        # Test message passing
        # x has 1.0 at node 0, 0.0 at node 1
        x = torch.tensor([[1.0], [0.0]], dtype=torch.float32)
        
        # In A_in (parent-to-child), node 1 receives signal from node 0
        h_in = torch.sparse.mm(adj_in, x)
        self.assertGreater(h_in[1, 0].item(), 0.0)

        # In A_out (child-to-parent), node 0 does NOT receive signal from node 1
        h_out = torch.sparse.mm(adj_out, x)
        self.assertEqual(h_out[1, 0].item(), 0.0)

    def test_directed_sparse_gcn_forward_backward(self):
        """Verifies forward and backward gradients for DirectedSparseGCN."""
        in_dim = 16
        num_nodes = 15
        x = torch.randn(num_nodes, in_dim)
        edges = np.array([[i for i in range(num_nodes - 1)], [i + 1 for i in range(num_nodes - 1)]], dtype=np.int64)
        adj_in, adj_out = build_directed_sparse_laplacians(edges, num_nodes)

        model = DirectedSparseGCN(in_dim=in_dim, hidden_dim=16, out_dim=2)
        logits = model(x, adj_in, adj_out)
        self.assertEqual(logits.shape, (num_nodes, 2))

        criterion = FocalLoss(alpha=0.75, gamma=2.0, ignore_index=-1)
        targets = torch.randint(0, 2, (num_nodes,))
        # Set some targets to unknown (-1)
        targets[0] = -1
        targets[1] = -1

        loss = criterion(logits, targets)
        loss.backward()
        self.assertGreater(loss.item(), 0.0)

    def test_focal_loss_ignore_index_behavior(self):
        """Verifies that unknown labels (-1) are strictly ignored in FocalLoss calculation."""
        criterion = FocalLoss(alpha=0.75, gamma=2.0, ignore_index=-1)
        logits = torch.randn(10, 2, requires_grad=True)
        # All unknown
        targets_all_unknown = torch.full((10,), -1, dtype=torch.long)
        loss = criterion(logits, targets_all_unknown)
        self.assertEqual(loss.item(), 0.0)

        # Mixed labels
        targets_mixed = torch.tensor([1, 0, -1, 1, 0, -1, 1, 0, -1, 0], dtype=torch.long)
        loss_mixed = criterion(logits, targets_mixed)
        self.assertGreater(loss_mixed.item(), 0.0)


if __name__ == "__main__":
    unittest.main()
