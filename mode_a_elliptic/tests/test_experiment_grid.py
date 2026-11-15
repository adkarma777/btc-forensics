"""Smoke test for the Milestone M1 experiment grid on the synthetic fixture (tiny epochs, temp dir)."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from mode_a_elliptic import experiment_grid  # noqa: E402

FIX = os.path.join(ROOT, "data", "mode_a", "fixtures", "elliptic_synthetic_1605")


class TestExperimentGrid(unittest.TestCase):

    def test_grid_runs_and_records_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = experiment_grid.main(["--data-dir", FIX, "--seeds", "1", "2", "--epochs", "2",
                                        "--out-root", tmp, "--run-id", "t", "--n-boot", "20"])
            for f in ("provenance.json", "runs.json", "summary.json", "summary.md", "per_timestep.json",
                      "predictions_seed1.npz", "predictions_seed2.npz"):
                self.assertTrue(os.path.isfile(os.path.join(out, f)), f)
            runs = json.load(open(os.path.join(out, "runs.json"), encoding="utf-8"))
            self.assertEqual(len(runs), 2 * 8)
            prov = json.load(open(os.path.join(out, "provenance.json"), encoding="utf-8"))
            for k in ("git_commit", "dataset_sha256", "versions", "seeds", "split_sizes"):
                self.assertIn(k, prov)
            summ = json.load(open(os.path.join(out, "summary.json"), encoding="utf-8"))["summary"]
            self.assertEqual(set(summ), {"LR-165", "RF-165", "MLP-93", "MLP-165", "SparseGCN-93", "SparseGCN-165",
                                         "HybridGCN-165", "DirectedHybridGCN-165"})
            with self.assertRaises(SystemExit):  # never overwrites a run directory
                experiment_grid.main(["--data-dir", FIX, "--seeds", "1", "--epochs", "1", "--out-root", tmp, "--run-id", "t"])


if __name__ == "__main__":
    unittest.main()
