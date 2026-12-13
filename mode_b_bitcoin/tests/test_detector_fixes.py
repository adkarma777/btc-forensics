"""
Regression tests for the Mode B research-bug fixes of 2026-12-13:
  RB-07  peeling chains are value-linked multi-hop runs of >= PEELING_CHAIN_MIN_LEN hops; the
         "double spending" check is renamed to what it detects (repeated input address); double
         tagging honours its time window and never fires without parseable timestamps.
  RB-15  cluster IDs do not depend on PYTHONHASHSEED.
  RB-17  importing the presentation-dataset generator writes nothing; its output is deterministic.
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from mode_b_bitcoin.tangle_heuristic_mapper import (  # noqa: E402
    PEELING_CHAIN_MIN_LEN, HeuristicResult, Transaction, cluster_and_analyze, detect_double_spending,
    detect_double_tagging, detect_peeling_chains, detect_repeated_input_address,
)

SYNTH_CSV = os.path.join(ROOT, "data", "mode_b", "synthetic", "btc_transactions.csv")


def tx(i, ins, in_vals, outs, out_vals, ts=None):
    return Transaction(id=i, type="t", timestamp=ts if ts is not None else f"btc-row-{i:05d}", parents=[],
                       input_addresses=ins, input_values=in_vals, output_addresses=outs, output_values=out_vals)


def peel_chain(n_hops, start_id=1, reuse=False):
    """n_hops value-linked peel hops: each spends the previous remainder (same address, same value)."""
    txs, addr, val = [], "c0", 1_000_000
    for k in range(n_hops):
        rem_addr = addr if reuse else f"c{k + 1}"
        rem_val = val - 50_000 - 1_000
        txs.append(tx(start_id + k, [addr], [val], [rem_addr, f"pay{k}"], [rem_val, 50_000]))
        addr, val = rem_addr, rem_val
    return txs


class TestPeelingChains(unittest.TestCase):

    def test_min_len_constant(self):
        self.assertEqual(PEELING_CHAIN_MIN_LEN, 3)

    def test_long_chain_flagged_with_remainder(self):
        txs = peel_chain(4)
        got = detect_peeling_chains(txs)
        self.assertEqual(sorted(got), [1, 2, 3, 4])
        self.assertEqual(got[1], "c1")

    def test_short_chain_not_flagged(self):
        self.assertEqual(detect_peeling_chains(peel_chain(2)), {})

    def test_address_reuse_chain_flagged(self):
        """Real chains often reuse one address; the link is by value, so reuse is allowed."""
        self.assertEqual(sorted(detect_peeling_chains(peel_chain(3, reuse=True))), [1, 2, 3])

    def test_value_mismatch_breaks_the_link(self):
        txs = peel_chain(3)
        txs[2].input_values = [txs[2].input_values[0] + 1]  # spends the address, but not the remainder value
        self.assertEqual(detect_peeling_chains(txs), {})

    def test_earlier_spend_does_not_count(self):
        """The old check accepted a remainder address that appeared as an input anywhere, even earlier."""
        lone = tx(10, ["x"], [500_000], ["r", "p"], [400_000, 90_000])
        earlier = tx(5, ["r"], [400_000], ["r2", "p2"], [300_000, 90_000])
        self.assertEqual(detect_peeling_chains([earlier, lone]), {})

    def test_ordinary_spend_with_change_not_flagged(self):
        a = tx(1, ["x"], [500_000], ["r", "p"], [400_000, 90_000])
        b = tx(2, ["r"], [400_000], ["y"], [399_000])  # remainder spent, but not a peel hop
        self.assertEqual(detect_peeling_chains([a, b]), {})


class TestRepeatedInputAddress(unittest.TestCase):

    def test_flag_and_name(self):
        self.assertEqual(detect_repeated_input_address(tx(1, ["a", "a"], [1, 2], ["b"], [3]))[0], 1)
        self.assertEqual(detect_repeated_input_address(tx(1, ["a", "b"], [1, 2], ["c"], [3]))[0], 0)
        self.assertIs(detect_double_spending, detect_repeated_input_address)  # deprecated alias
        _, results, _, _ = cluster_and_analyze([tx(1, ["a", "a"], [1, 2], ["b"], [3])])
        self.assertIn("repeated_input_address", results[1].flags)
        self.assertNotIn("double_spending", results[1].flags)


class TestDoubleTagging(unittest.TestCase):

    def _run(self, ts1, ts2):
        txs = [tx(1, ["a"], [10], ["dst"], [9], ts=ts1), tx(2, ["b"], [10], ["dst"], [9], ts=ts2)]
        results = {t.id: HeuristicResult(tx_id=t.id, flags=["normal"]) for t in txs}
        detect_double_tagging(txs, results, time_window_sec=3600)
        return results

    def test_within_window_iso(self):
        r = self._run("2026-01-01T00:00:00Z", "2026-01-01T00:30:00Z")
        self.assertEqual(r[1].flags, ["double_tagging"])  # replaces "normal"
        self.assertEqual(r[2].flags, ["double_tagging"])

    def test_within_window_epoch(self):
        self.assertIn("double_tagging", self._run("1700000000", "1700000100")[1].flags)

    def test_outside_window(self):
        self.assertEqual(self._run("2026-01-01T00:00:00", "2026-01-01T02:00:00")[1].flags, ["normal"])

    def test_unparseable_timestamps_never_flag(self):
        """Bitcoin-CSV rows carry 'btc-row-NNNNN'; these used to parse as 0 and match each other."""
        self.assertEqual(self._run("btc-row-00001", "btc-row-00002")[1].flags, ["normal"])


def _run_py(code, hashseed, cwd=ROOT):
    env = dict(os.environ, PYTHONHASHSEED=str(hashseed), PYTHONPATH=ROOT)
    return subprocess.run([sys.executable, "-c", code], cwd=cwd, env=env, capture_output=True, text=True,
                          check=True).stdout


class TestDeterminism(unittest.TestCase):

    def test_cluster_ids_independent_of_hash_seed(self):
        code = ("import json\nfrom mode_b_bitcoin.tangle_heuristic_mapper import load_transactions_csv, cluster_and_analyze\n"
                f"_, _, c, _ = cluster_and_analyze(load_transactions_csv({SYNTH_CSV!r}))\n"
                "print(json.dumps({k: sorted(v) for k, v in sorted(c.items())}))")
        self.assertEqual(_run_py(code, 0), _run_py(code, 12345))

    def test_generator_import_has_no_side_effect_and_is_deterministic(self):
        with tempfile.TemporaryDirectory() as tmp:
            _run_py("import mode_b_bitcoin.generate_presentation_dataset", 0, cwd=tmp)
            self.assertEqual(os.listdir(tmp), [])
        code = ("import json\nfrom mode_b_bitcoin.generate_presentation_dataset import build_rows\n"
                "print(json.dumps(build_rows()))")
        self.assertEqual(_run_py(code, 0), _run_py(code, 999))


if __name__ == "__main__":
    unittest.main()
