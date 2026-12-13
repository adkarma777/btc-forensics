"""RB-16 / RB-08: the ablation runner imports, runs every ablation on the synthetic fixture with the
right model and feature dimension, and writes only to the requested directory."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from mode_a_elliptic import ablations  # noqa: E402  (RB-16: this import used to fail)

FIX = os.path.join(ROOT, "data", "mode_a", "fixtures", "elliptic_synthetic_1605")


class TestAblations(unittest.TestCase):

    def test_runs_all_ablations_on_fixture(self):
        with tempfile.TemporaryDirectory() as tmp:
            res = ablations.main(["--data-dir", FIX, "--seeds", "1", "--epochs", "2", "--out-dir", tmp,
                                  "--config", os.path.join(tmp, "missing.yaml")])
            self.assertEqual(list(res), [a[0] for a in ablations.ABLATIONS])
            payload = json.load(open(os.path.join(tmp, "ablation_study_results.json"), encoding="utf-8"))
            self.assertIn("not a benchmark", payload["status"])
            total = res["C. All features (165), MLP (no graph)"]["runs"][0]["feature_dim"]
            dims = {name: s["runs"][0]["feature_dim"] for name, s in res.items()}
            self.assertEqual(dims["A. Local features (93), RF"], 93)
            self.assertEqual(dims["B. Aggregated features (72), RF"], total - 93)
            self.assertEqual(dims["D. Local features (93) + SparseGCN"], 93)
            self.assertEqual(dims["F. HybridGCN (165, symmetric graph)"], total)
            # F and G must run the hybrid models, not SparseGCN (the old runner mislabelled F)
            self.assertEqual(res["F. HybridGCN (165, symmetric graph)"]["runs"][0]["model"], "Proposed Hybrid GCN")
            self.assertEqual(res["G. DirectedHybridGCN (165, directed graph)"]["runs"][0]["model"],
                             "Directed Hybrid GCN")
            for s in res.values():
                self.assertIsNotNone(s["f1_mean"])


if __name__ == "__main__":
    unittest.main()
