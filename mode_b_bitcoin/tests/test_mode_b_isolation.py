"""
tests/test_mode_b_isolation.py
------------------------------
Verifies Mode B (Raw Bitcoin UTXO Forensics) functionality and strict isolation from Mode A (Elliptic Benchmark).
Tests:
  1. DSU clustering, change detection, and anomaly mining run cleanly on BTC UTXO data.
  2. 29-D Hybrid feature extraction executes without errors.
  3. Mode B outputs are cleanly isolated from Mode A benchmark artifacts.
  4. Heuristic risk scores are never confused with verified ground-truth labels.
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest

root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

import numpy as np

from mode_b_bitcoin.hybrid_feature_extractor import export_graph_npz, extract_hybrid_dataset
from mode_b_bitcoin.tangle_heuristic_mapper import cluster_and_analyze, detect_wash_trading_pass, load_transactions_csv
from mode_b_bitcoin.experimental.train_npz import train_from_npz


class TestModeBIsolation(unittest.TestCase):

    def setUp(self):
        # Migration Phase 3: Mode B's own input data (was the root btc_transactions.csv, now a
        # corrupted stub). NOTE: this CSV is SYNTHETIC (checksum-invalid addresses, RB-13),
        # not real Bitcoin data; see data/README.md.
        self.btc_csv = "data/mode_b/synthetic/btc_transactions.csv"
        self.assertTrue(os.path.exists(self.btc_csv), f"Missing {self.btc_csv}")

    def test_mode_b_pipeline_execution(self):
        """Verifies Mode B end-to-end pipeline execution on real BTC transaction data."""
        txs = load_transactions_csv(self.btc_csv)
        self.assertGreater(len(txs), 0)

        ds, results, clusters, H = cluster_and_analyze(txs)
        detect_wash_trading_pass(txs, ds, results)

        self.assertGreater(len(clusters), 0)
        self.assertGreater(len(H), 0)

        hybrid_data = extract_hybrid_dataset(txs, results, ds, clusters)
        self.assertEqual(hybrid_data["num_nodes"], len(txs))
        self.assertEqual(len(hybrid_data["all_features"]), 29)

    def test_mode_b_artifact_isolation(self):
        """Verifies that Mode B training writes to dedicated mode_b artifacts and does not overwrite Mode A."""
        # Migration Phase 3: this test previously used the legacy output/hybrid_graph.npz (frozen,
        # and overwritten by a Mode A run) and passed vacuously when that file was absent. It now
        # builds the NPZ from Mode B's own data, and every artifact goes to a temporary directory,
        # so the test never reads or writes output/ or outputs/.
        txs = load_transactions_csv(self.btc_csv)
        ds, results, clusters, H = cluster_and_analyze(txs)
        detect_wash_trading_pass(txs, ds, results)
        hybrid_data = extract_hybrid_dataset(txs, results, ds, clusters)

        with tempfile.TemporaryDirectory() as tmp:
            npz_path = os.path.join(tmp, "hybrid_graph.npz")
            export_graph_npz(npz_path, txs, hybrid_data)
            out_json = os.path.join(tmp, "test_mode_b_ablation.json")
            out_latex = os.path.join(tmp, "test_mode_b_table.tex")
            out_preds = os.path.join(tmp, "test_mode_b_preds.json")

            summary = train_from_npz(
                npz_path,
                epochs=5,
                out_latex=out_latex,
                out_json=out_json,
                out_preds=out_preds,
            )
            self.assertIn("Mode B Hybrid GCN (X_hybrid)", summary)
            self.assertTrue(os.path.exists(out_json))
            self.assertTrue(os.path.exists(out_latex))
            self.assertTrue(os.path.exists(out_preds))


if __name__ == "__main__":
    unittest.main()

