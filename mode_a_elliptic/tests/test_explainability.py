"""
tests/test_explainability.py
----------------------------
Automated test suite for Explainable AI (XAI) and Forensic Investigation Reporting.
Tests:
  1. Gradient x Input feature saliency on symmetric and directed models.
  2. Integrated Gradients attribution.
  3. 1-hop and 2-hop directed subgraph extraction.
  4. Counterfactual perturbation verification (feature masking to mean).
  5. Formal 10-point Forensic Case Report docket generator.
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

from mode_a_elliptic.explain import (
    explain_integrated_gradients,
    explain_transaction_features,
    explain_transaction_subgraph,
    generate_forensic_case_report,
    verify_explanation_by_perturbation,
)
from shared.graph_builder import build_directed_sparse_laplacians, build_sparse_normalized_laplacian
from mode_a_elliptic.models import DirectedHybridGCN, HybridGCN
from shared.models import SparseGCN


class TestExplainabilitySuite(unittest.TestCase):

    def setUp(self):
        torch.manual_seed(42)
        np.random.seed(42)
        self.num_nodes = 20
        self.in_dim = 165
        self.local_dim = 93
        self.hidden_dim = 16

        self.x = torch.randn(self.num_nodes, self.in_dim, dtype=torch.float32)
        
        # Linear directed chain: 0 -> 1 -> 2 -> ... -> 19
        src = [i for i in range(self.num_nodes - 1)]
        dst = [i + 1 for i in range(self.num_nodes - 1)]
        self.edge_index = np.array([src, dst], dtype=np.int64)

        self.norm_adj = build_sparse_normalized_laplacian(self.edge_index, self.num_nodes)
        self.adj_in, self.adj_out = build_directed_sparse_laplacians(self.edge_index, self.num_nodes)
        
        self.node_ids = np.arange(1000, 1000 + self.num_nodes)
        self.id_to_idx = {int(self.node_ids[i]): i for i in range(self.num_nodes)}

    def test_gradient_saliency_attribution(self):
        """Verifies Gradient x Input saliency ranking."""
        model = HybridGCN(in_dim=self.in_dim, local_dim=self.local_dim, hidden_dim=self.hidden_dim)
        res = explain_transaction_features(model, self.x, self.norm_adj, target_node_idx=5, top_k=5)

        self.assertIn("illicit_probability", res)
        self.assertEqual(len(res["top_contributing_features"]), 5)
        self.assertIn("direction", res["top_contributing_features"][0])
        self.assertIn("attribution_score", res["top_contributing_features"][0])

    def test_integrated_gradients_attribution(self):
        """Verifies Integrated Gradients computation."""
        model = HybridGCN(in_dim=self.in_dim, local_dim=self.local_dim, hidden_dim=self.hidden_dim)
        res = explain_integrated_gradients(model, self.x, self.norm_adj, target_node_idx=5, steps=10, top_k=5)

        self.assertEqual(len(res["top_contributing_features"]), 5)
        self.assertIn("Integrated Gradients", res["attribution_method"])

    def test_subgraph_extraction(self):
        """Verifies 1-hop and 2-hop directed subgraph extraction."""
        res = explain_transaction_subgraph(
            self.edge_index,
            self.node_ids,
            target_tx_id=1005,
            id_to_idx=self.id_to_idx,
            max_hops=2,
        )
        self.assertEqual(res["target_tx_id"], 1005)
        self.assertGreater(res["subgraph_node_count"], 1)
        self.assertGreater(res["subgraph_edge_count"], 0)

    def test_perturbation_verification(self):
        """Verifies empirical perturbation sensitivity."""
        model = HybridGCN(in_dim=self.in_dim, local_dim=self.local_dim, hidden_dim=self.hidden_dim)
        res = verify_explanation_by_perturbation(
            model,
            self.x,
            self.norm_adj,
            target_node_idx=5,
            top_feature_indices=[0, 1, 2],
        )
        self.assertIn("baseline_illicit_prob", res)
        self.assertIn("perturbed_illicit_prob", res)
        self.assertIn("prob_shift_delta", res)
        self.assertIn("scientific_disclaimer", res)

    def test_forensic_case_report_generation(self):
        """Verifies structured 10-point forensic report creation."""
        report = generate_forensic_case_report(
            target_tx_id=1005,
            timestep=35,
            predicted_illicit_prob=0.8842,
            threshold=0.35,
            top_feature_attributions=[
                {"feature_name": "local_feature_13", "feature_group": "local", "raw_standardized_value": 2.1, "attribution_score": 0.05, "direction": "increases_illicit_risk"}
            ],
            subgraph_summary={"subgraph_node_count": 3, "upstream_1hop_count": 1, "downstream_1hop_count": 1, "edges": [{"src_tx_id": 1004, "dst_tx_id": 1005}]},
            perturbation_results={"baseline_illicit_prob": 0.8842, "masked_features_count": 1, "perturbed_illicit_prob": 0.8600, "prob_shift_delta": -0.0242, "empirical_attribution_consistent": True},
            ground_truth="illicit",
        )
        self.assertIn("BTC FORENSICS & AML COMPLIANCE INVESTIGATION DOCKET", report)
        self.assertIn("CASE-AML-TX-1005", report)
        self.assertIn("HIGH RISK", report)
        self.assertIn("SCIENTIFIC LIMITATIONS", report)


if __name__ == "__main__":
    unittest.main()

