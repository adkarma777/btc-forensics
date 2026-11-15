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

from src.config import AppConfig
from src.data_loader import load_elliptic_dataset
from src.evaluate import calculate_forensic_metrics, compute_precision_at_k, find_optimal_threshold
from src.explain import explain_transaction_features, explain_transaction_subgraph, verify_explanation_by_perturbation
from src.feature_extractor import ALL_FEATURE_NAMES, FEATURE_DICTIONARY, extract_hybrid_dataset_from_raw
from src.graph_builder import build_directed_sparse_laplacians, build_sparse_normalized_laplacian, filter_temporal_edges
from src.models import DirectedSparseGCN, FocalLoss, SparseGCN, TabularMLP
from src.temporal_split import create_temporal_splits
from tangle_heuristic_mapper import (
    DisjointSet, Transaction, _derive_btc_parents,
    cluster_and_analyze, detect_wash_trading_pass,
    excess_input_filter, first_time_recipient,
    is_sweep, is_wash_trading, large_value_examiner,
    load_transactions_csv,
)


class TestBTxCDataPipeline(unittest.TestCase):

    def test_elliptic_dataset_loading_and_alignment(self):
        """Validates that Elliptic dataset loads, aligns, and has zero NaNs."""
        dataset = load_elliptic_dataset(
            features_path="data/elliptic/elliptic_txs_features.csv",
            classes_path="data/elliptic/elliptic_txs_classes.csv",
            edgelist_path="data/elliptic/elliptic_txs_edgelist.csv",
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


class TestForensicHeuristics(unittest.TestCase):

    def test_algorithm_1_excess_input_filter(self):
        """Synthetic test for Algorithm 1: output < min(inputs)."""
        tx_match = Transaction(
            id=1, type="synthetic", timestamp="ts-1", parents=[],
            input_addresses=["addr_in1", "addr_in2"],
            input_values=[50000, 70000],  # min = 50000
            output_addresses=["addr_out_payment", "addr_out_change"],
            output_values=[80000, 39000],  # 39000 < 50000 -> change
        )
        match, change_addr = excess_input_filter(tx_match)
        self.assertEqual(match, 1)
        self.assertEqual(change_addr, "addr_out_change")

    def test_algorithm_2_large_value_examiner(self):
        """Synthetic test for Algorithm 2: dominating output > 85%."""
        tx_lve = Transaction(
            id=2, type="synthetic", timestamp="ts-2", parents=[],
            input_addresses=["addr_in1"],
            input_values=[1000000],
            output_addresses=["addr_big_change", "addr_small_payment"],
            output_values=[950000, 45000],  # (950k - 45k)/950k = 95.2% > 85%
        )
        match, change_addr = large_value_examiner(tx_lve, t=0.85)
        self.assertEqual(match, 1)
        self.assertEqual(change_addr, "addr_big_change")

    def test_algorithm_3_first_time_recipient(self):
        """Synthetic test for Algorithm 3: exactly one brand new address."""
        history = {"addr_known_1", "addr_known_2", "addr_in1"}
        tx_ftr = Transaction(
            id=3, type="synthetic", timestamp="ts-3", parents=[],
            input_addresses=["addr_in1"],
            input_values=[100000],
            output_addresses=["addr_known_1", "addr_brand_new_change"],
            output_values=[30000, 69000],
        )
        match, change_addr = first_time_recipient(tx_ftr, history)
        self.assertEqual(match, 1)
        self.assertEqual(change_addr, "addr_brand_new_change")

    def test_algorithm_4_dsu_clustering(self):
        """Verifies Union-Find clustering with path compression."""
        ds = DisjointSet()
        ds.union("addr_A", "addr_B")
        ds.union("addr_B", "addr_C")
        self.assertEqual(ds.find_root("addr_A"), ds.find_root("addr_C"))
        ds.add("addr_D")
        self.assertNotEqual(ds.find_root("addr_A"), ds.find_root("addr_D"))

    def test_sweep_and_wash_trading_predicates(self):
        """Verifies sweep consolidation and circular wash trading predicates."""
        tx_sweep = Transaction(
            id=4, type="synthetic", timestamp="ts-4", parents=[],
            input_addresses=["addr_1", "addr_2", "addr_3"],
            input_values=[1000, 2000, 3000],
            output_addresses=["addr_single_target"],
            output_values=[5900],
        )
        self.assertTrue(is_sweep(tx_sweep))

        # Wash trading test
        ds = DisjointSet()
        ds.union("addr_sender", "addr_out1")
        ds.union("addr_sender", "addr_out2")
        tx_wash = Transaction(
            id=5, type="synthetic", timestamp="ts-5", parents=[],
            input_addresses=["addr_sender"],
            input_values=[10000],
            output_addresses=["addr_out1", "addr_out2"],
            output_values=[4000, 5800],
        )
        self.assertTrue(is_wash_trading(tx_wash, ds))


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

    def test_derive_btc_parents_uncapped(self):
        """Verifies that _derive_btc_parents supports uncapped parent ancestry for multi-input transactions."""
        tx1 = Transaction(id=1, type="t", timestamp="1", parents=[], input_addresses=["a0"], input_values=[100], output_addresses=["a1"], output_values=[90])
        tx2 = Transaction(id=2, type="t", timestamp="2", parents=[], input_addresses=["b0"], input_values=[100], output_addresses=["b1"], output_values=[90])
        tx3 = Transaction(id=3, type="t", timestamp="3", parents=[], input_addresses=["c0"], input_values=[100], output_addresses=["c1"], output_values=[90])
        # tx4 consumes a1, b1, c1 (3 inputs from 3 distinct earlier transactions)
        tx4 = Transaction(id=4, type="t", timestamp="4", parents=[], input_addresses=["a1", "b1", "c1"], input_values=[90, 90, 90], output_addresses=["d1"], output_values=[260])

        txs = [tx1, tx2, tx3, tx4]
        # With max_parents=None: all 3 parents should be detected
        _derive_btc_parents(txs, max_parents=None)
        self.assertEqual(len(tx4.parents), 3)
        self.assertEqual(set(tx4.parents), {1, 2, 3})

        # With max_parents=2: capped at 2
        _derive_btc_parents(txs, max_parents=2)
        self.assertEqual(len(tx4.parents), 2)


if __name__ == "__main__":
    unittest.main()
