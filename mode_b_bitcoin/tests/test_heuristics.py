"""
mode_b_bitcoin/tests/test_heuristics.py
---------------------------------------
Mode B forensic-heuristic unit tests (Algorithms 1-4, sweep/wash predicates, BTC parent derivation).
Moved verbatim from tests/test_pipeline.py (class TestForensicHeuristics and method
TestDirectedGraphAndLossValidation.test_derive_btc_parents_uncapped) in migration Phase 2.
"""

from __future__ import annotations

import os
import sys
import unittest

# Ensure project root is in sys.path
root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

# Imported (unused) exactly as in the original test module, which thereby checked that the
# Mode B feature dictionary imports cleanly.
from mode_b_bitcoin.feature_extractor import ALL_FEATURE_NAMES, FEATURE_DICTIONARY, extract_hybrid_dataset_from_raw  # noqa: F401
from mode_b_bitcoin.tangle_heuristic_mapper import (
    DisjointSet, Transaction, _derive_btc_parents,
    cluster_and_analyze, detect_wash_trading_pass,
    excess_input_filter, first_time_recipient,
    is_sweep, is_wash_trading, large_value_examiner,
    load_transactions_csv,
)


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
