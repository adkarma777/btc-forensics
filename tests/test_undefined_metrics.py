"""RB-21 (Milestone M2): undefined metrics are None plus a flag, never placeholder numbers."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shared.evaluate import calculate_forensic_metrics, evaluate_temporal_breakdown  # noqa: E402


class TestUndefinedMetrics(unittest.TestCase):

    def test_single_class_licit_only(self):
        m = calculate_forensic_metrics(np.array([0, 0, 0]), np.array([0.1, 0.9, 0.2]), threshold=0.5)
        self.assertIsNone(m["pr_auc"])
        self.assertIsNone(m["roc_auc"])
        self.assertFalse(m["auc_defined"])
        self.assertIsNone(m["recall"])
        self.assertFalse(m["recall_defined"])
        self.assertEqual(m["f1"], 0.0)          # 2TP/(2TP+FP+FN) = 0/1: defined
        self.assertTrue(m["f1_defined"])

    def test_no_positives_no_predictions(self):
        m = calculate_forensic_metrics(np.array([0, 0]), np.array([0.1, 0.2]), threshold=0.5)
        self.assertIsNone(m["f1"])
        self.assertFalse(m["f1_defined"])

    def test_single_class_illicit_only(self):
        m = calculate_forensic_metrics(np.array([1, 1]), np.array([0.9, 0.2]), threshold=0.5)
        self.assertIsNone(m["pr_auc"])
        self.assertIsNone(m["roc_auc"])
        self.assertEqual(m["recall"], 0.5)
        self.assertIsNone(m["fpr"])

    def test_defined_case_unchanged(self):
        from sklearn.metrics import average_precision_score, roc_auc_score
        y, p = np.array([0, 1, 0, 1, 0]), np.array([0.1, 0.8, 0.4, 0.3, 0.2])
        m = calculate_forensic_metrics(y, p, threshold=0.35)
        self.assertEqual(m["pr_auc"], float(average_precision_score(y, p)))
        self.assertEqual(m["roc_auc"], float(roc_auc_score(y, p)))
        self.assertTrue(m["auc_defined"] and m["f1_defined"] and m["recall_defined"])

    def test_breakdown_flags(self):
        y = np.array([0, 0, 1, 0])
        p = np.array([0.1, 0.2, 0.9, 0.3])
        ts = np.array([40, 40, 41, 41])
        b = evaluate_temporal_breakdown(y, p, ts, threshold=0.5)
        self.assertIsNone(b[40]["pr_auc"])
        self.assertFalse(b[40]["auc_defined"])
        self.assertIsNotNone(b[41]["pr_auc"])


if __name__ == "__main__":
    unittest.main()
