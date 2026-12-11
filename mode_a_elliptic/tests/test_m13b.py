"""
mode_a_elliptic/tests/test_m13b.py
----------------------------------
M13b (variant B leakage gate + label-delay curve) on the 1,605-node synthetic fixture:

  * pre-registration: pinned M13 pre-registration and runner hashes, jobs, gate;
  * the M13b variant B code equals M13's (`refit(..., also_full=True)`) for true labels;
  * label rule: a variant B refit (true or permuted) is bit-identical when every label of ts > H changes, and the
    permuted refit differs from the true one;
  * full pipeline on top of a fast M13 run: final -> verify -> verify --against-m13 -> stats (gate computed, checks pass).
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np
import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from mode_a_elliptic.m2 import common as C  # noqa: E402
from mode_a_elliptic.m11 import run as M11  # noqa: E402
from mode_a_elliptic.m13 import addendum as B  # noqa: E402
from mode_a_elliptic.m13 import run as R  # noqa: E402
from mode_a_elliptic.tests.test_m9 import FIX, _address_dir  # noqa: E402
from mode_a_elliptic.tests.test_m13 import FAST_HP, _fast_prereg as _fast_m13  # noqa: E402

PREREG = os.path.join(ROOT, B.DEFAULT_PREREG)


class TestPrereg(unittest.TestCase):

    def test_consistency(self):
        pre, _ = B.load_prereg(PREREG)
        self.assertEqual(pre["m13"]["preregistration_sha256_lf"], R.sha256_lf(os.path.join(ROOT, pre["m13"]["preregistration"])))
        self.assertEqual(pre["m13"]["runner_sha256_lf"], R.sha256_lf(os.path.join(ROOT, pre["m13"]["runner"])))
        self.assertEqual(B.horizons(pre, "FullPerm"), list(range(34, 49)))
        self.assertEqual(B.horizons(pre, "Full"), list(range(27, 34)))
        self.assertEqual(pre["jobs"]["FullPerm"]["labels"], "permuted_all")
        self.assertEqual(pre["gate"]["margin"], 0.05)
        self.assertEqual(pre["seeds"], [42, 123, 456, 789, 2026, 17, 271, 828, 1729, 31415])
        self.assertIn(pre["m13"]["final_run"], pre["frozen_runs"])


class TestRefitB(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.addr = _address_dir(os.path.join(cls.tmp, "addr"))
        m2pre, _ = C.load_prereg(os.path.join(ROOT, "mode_a_elliptic/configs/m2_preregistration.yaml"))
        cls.d, _ = M11.load(m2pre, FIX, cls.addr, mask_test_labels=False)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def _b(self, y, H, labels):
        self.d.cache = {}
        return B.refit_b(self.d, y, H, FAST_HP, "C51AbT+N", labels, 42)

    def test_equals_m13_variant_b(self):
        y = self.d.ds.labels
        for H in (34, 41):
            thr, _, full_p, _ = self._b(y, H, "true")
            self.d.cache = {}
            _, _, thr13, _, info = R.refit(self.d, y, H, "hgb", FAST_HP, "C51AbT+N", "true", 42, None, True)
            np.testing.assert_array_equal(full_p, info["full_test_probs"])
            self.assertEqual(thr, thr13)

    def test_label_rule(self):
        ts, y = self.d.ds.timesteps, self.d.ds.labels
        rng = np.random.default_rng(5)
        for H in (30, 41):
            for labels in ("true", "permuted_all"):
                y2 = y.copy()
                y2[ts > H] = rng.choice([-1, 0, 1], int((ts > H).sum()))
                a, b = self._b(y, H, labels), self._b(y2, H, labels)
                np.testing.assert_array_equal(a[2], b[2], err_msg=f"H={H} {labels}")
                self.assertEqual(a[0], b[0])
        self.assertFalse(np.array_equal(self._b(y, 41, "true")[2], self._b(y, 41, "permuted_all")[2]))


class TestPipeline(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.addr = _address_dir(os.path.join(cls.tmp, "addr"))
        cls.out = os.path.join(cls.tmp, "runs")
        cls.m13pre = _fast_m13(cls.tmp)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_pipeline(self):
        common = ["--data-dir", FIX, "--address-dir", self.addr, "--out-root", self.out, "--allow-uncommitted"]
        m13dir = R.main(["final", "--run-id", "m13fin", "--prereg", self.m13pre, *common])
        with open(PREREG, encoding="utf-8") as f:
            pre = yaml.safe_load(f)
        pre["m13"].update(preregistration=self.m13pre, preregistration_sha256_lf=R.sha256_lf(self.m13pre),
                          runner_sha256_lf=R.sha256_lf(os.path.join(ROOT, pre["m13"]["runner"])), final_run=m13dir)
        pre["seeds"] = [42, 123]
        pre["frozen_runs"] = [m13dir]
        pre["descriptive"]["bootstrap"]["n_boot"] = 50
        bpre = os.path.join(self.tmp, "m13b_fast.yaml")
        with open(bpre, "w", encoding="utf-8") as f:
            yaml.safe_dump(pre, f)
        c = ["--prereg", bpre, *common]
        bdir = B.main(["final", "--run-id", "bfin", "--lane", "a", *c])
        self.assertEqual(len(os.listdir(os.path.join(bdir, "predictions"))), 1 + 2 * (15 + 7))
        B.main(["verify", "--final", bdir, "--seed", "42", *c])
        B.main(["verify", "--against-m13", "--run-id", "m13b_verify_m13_x", "--seed", "42", *c])
        sdir = B.main(["stats", "--final", bdir, "--run-id", "bst", *c])
        with open(os.path.join(sdir, "stats.json"), encoding="utf-8") as f:
            res = json.load(f)
        ch = res["checks"]
        self.assertTrue(ch["d1_equals_m13"])
        self.assertTrue(ch["perm_thresholds_equal_m13"])
        self.assertTrue(ch["full_job_standard_refit_equals_m13"])
        self.assertTrue(ch["m13b_code_reproduces_m13_TN_Full_H34"]["all_identical"])
        self.assertIn("passed", res["gate"])
        self.assertEqual(sorted(res["summary"]), sorted(["FIX-TN", "ROLL-TN-d1-Full", "ROLL-TN-d2-Full", "ROLL-TN-d4-Full",
                                                         "ROLL-TN-d8-Full", "ROLL-TN-d1-Full-PermAll"]))


if __name__ == "__main__":
    unittest.main()
