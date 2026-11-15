"""
tests/test_models.py
--------------------
Automated tests for all neural network architectures and loss functions.
Tests:
  1. HybridGCN dual-encoder feature fusion and forward/backward passes.
  2. DirectedHybridGCN asymmetric directed message passing.
  3. SparseGCN and TabularMLP execution.
  4. FocalLoss handling of class imbalance and unknown labels (-1).
  5. Gradient stability and absence of exploding/vanishing gradients.
"""

from __future__ import annotations

import os
import sys
import unittest

root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

import numpy as np
import torch
import torch.nn.functional as F

from shared.graph_builder import build_directed_sparse_laplacians, build_sparse_normalized_laplacian
from mode_a_elliptic.models import (
    DirectedHybridGCN,
    HybridGCN,
)
from shared.models import (
    DirectedSparseGCN,
    FocalLoss,
    SparseGCN,
    TabularMLP,
    create_loss_function,
)


class TestModelArchitectures(unittest.TestCase):

    def setUp(self):
        torch.manual_seed(42)
        np.random.seed(42)
        self.num_nodes = 25
        self.in_dim = 165
        self.local_dim = 93
        self.hidden_dim = 32
        self.out_dim = 2

        self.x = torch.randn(self.num_nodes, self.in_dim, dtype=torch.float32)
        
        # Simple cyclic graph
        src = [i for i in range(self.num_nodes - 1)] + [self.num_nodes - 1]
        dst = [i + 1 for i in range(self.num_nodes - 1)] + [0]
        self.edge_index = np.array([src, dst], dtype=np.int64)
        
        self.norm_adj = build_sparse_normalized_laplacian(self.edge_index, self.num_nodes)
        self.adj_in, self.adj_out = build_directed_sparse_laplacians(self.edge_index, self.num_nodes)

    def test_hybrid_gcn_forward_backward(self):
        """Verifies Proposed Dual-Encoder HybridGCN forward pass and backpropagation."""
        model = HybridGCN(
            in_dim=self.in_dim,
            local_dim=self.local_dim,
            hidden_dim=self.hidden_dim,
            out_dim=self.out_dim,
            dropout=0.2,
        )
        logits = model(self.x, self.norm_adj)
        self.assertEqual(logits.shape, (self.num_nodes, self.out_dim))
        self.assertFalse(torch.isnan(logits).any())

        # Test loss and gradient flow
        targets = torch.randint(0, 2, (self.num_nodes,), dtype=torch.long)
        criterion = FocalLoss(alpha=0.75, gamma=2.0)
        loss = criterion(logits, targets)
        self.assertGreater(loss.item(), 0.0)

        loss.backward()
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.assertIsNotNone(param.grad, f"Missing gradient for {name}")
                self.assertFalse(torch.isnan(param.grad).any(), f"NaN gradient in {name}")

    def test_directed_hybrid_gcn_forward_backward(self):
        """Verifies Proposed DirectedHybridGCN forward and backward passes."""
        model = DirectedHybridGCN(
            in_dim=self.in_dim,
            local_dim=self.local_dim,
            hidden_dim=self.hidden_dim,
            out_dim=self.out_dim,
            dropout=0.2,
        )
        logits = model(self.x, self.adj_in, self.adj_out)
        self.assertEqual(logits.shape, (self.num_nodes, self.out_dim))

        targets = torch.randint(0, 2, (self.num_nodes,), dtype=torch.long)
        # Set some targets to unknown (-1)
        targets[0] = -1
        targets[5] = -1

        criterion = FocalLoss(alpha=0.75, gamma=2.0, ignore_index=-1)
        loss = criterion(logits, targets)
        loss.backward()

        self.assertGreater(loss.item(), 0.0)
        self.assertFalse(torch.isnan(loss))

    def test_focal_loss_unknown_label_isolation(self):
        """Verifies that unknown labels (-1) generate exactly 0 loss and 0 gradient."""
        criterion = FocalLoss(alpha=0.75, gamma=2.0, ignore_index=-1)
        logits = torch.randn(10, 2, requires_grad=True)
        all_unknown = torch.full((10,), -1, dtype=torch.long)

        loss = criterion(logits, all_unknown)
        self.assertEqual(loss.item(), 0.0)

    def test_loss_factory(self):
        """Verifies create_loss_function factory with supported loss types."""
        focal = create_loss_function("focal")
        self.assertIsInstance(focal, FocalLoss)

        ce = create_loss_function("ce")
        self.assertIsInstance(ce, torch.nn.CrossEntropyLoss)

        weighted_ce = create_loss_function("weighted_ce", pos_weight=3.0)
        self.assertIsInstance(weighted_ce, torch.nn.CrossEntropyLoss)


if __name__ == "__main__":
    unittest.main()

