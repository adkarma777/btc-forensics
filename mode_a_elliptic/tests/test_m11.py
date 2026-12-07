"""
mode_a_elliptic/tests/test_m11.py
---------------------------------
Milestone M11 runner on the 1,605-node synthetic fixture with synthetic address edge lists:

  * pre-registration consistency (comparison configurations exist, module checksums, seeds, horizons,
    rolling windows contiguous and inside ts 1-34, label controls never tuned);
  * tuning never reads test labels: flipping every test-period label leaves all tuning rows identical;
  * PRODUCTION LEAKAGE: flipping every test-period label leaves every final validation and test
    probability of every configuration bit-identical (taint reads labels <= 34 only);
  * the label controls change the taint input (shuffled / permuted runs differ from the true-label run);
  * full pipeline: verify-data -> tune -> lock -> final in two lanes -> bit-identical verify;
  * precision@k on a hand example.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from mode_a_elliptic.m2 import common as C  # noqa: E402
from mode_a_elliptic.m11 import run as R  # noqa: E402
from mode_a_elliptic.tests.test_m9 import FIX, _address_dir, _flipped_fixture  # noqa: E402

import yaml  # noqa: E402

PREREG = os.path.join(ROOT, R.DEFAULT_PREREG)


def _fast_prereg(dst):
    with open(PREREG, encoding="utf-8") as f:
        pre = yaml.safe_load(f)
    hgb = pre["search_space"]["hgb"]
    hgb["default"]["max_iter"] = 10
    hgb["params"]["max_iter"] = {"choices": [10, 20]}
    # sklearn 1.9 HGB with class_weight costs ~80 ms per feature per fit (weighted binning); unweighted for test speed
    hgb["default"]["class_weight"] = None
    hgb["params"]["class_weight"] = {"choices": [None]}
    with open(dst, "w", encoding="utf-8") as f:
        yaml.safe_dump(pre, f)
    return dst


def _strip(rows):
    return [{k: v for k, v in r.items() if k != "seconds"} for r in rows]


class TestPrereg(unittest.TestCase):

    def test_consistency(self):
        pre, _ = R.load_prereg(PREREG)
        st = pre["statistics"]
        known = set(pre["configs"]) | {c for e in pre["external_counterparts"] for c in e["configs"]}
        for a, b in st["primary_comparisons"] + st["secondary_comparisons"]:
            self.assertIn(a, known)
            self.assertIn(b, known)
        self.assertIn(st["leakage_gate"]["config"], pre["configs"])
        self.assertEqual(pre["configs"][st["leakage_gate"]["config"]]["labels"], "permuted_all")
        self.assertEqual(pre["seeds"], [42, 123, 456, 789, 2026, 17, 271, 828, 1729, 31415])
        self.assertEqual(pre["m2"]["preregistration_sha256"], C._sha256(pre["m2"]["preregistration"]))
        for k, p in R.FEATURE_MODULES.items():
            self.assertEqual(pre["feature_modules_sha256"][k], C._sha256(os.path.join(ROOT, p)), k)
        for w in pre["tuning"]["windows"]:
            self.assertLessEqual(w["score"][1], 34)
            self.assertEqual(w["score"][0], w["train"][1] + 1)
        self.assertLess(pre["protocol"]["taint_horizons"]["test"], 35)
        own_external = set(pre["configs"]) & {c for e in pre["external_counterparts"] for c in e["configs"]}
        self.assertEqual(own_external, set(), "own and external configuration names must not collide")

    def test_trial_stream_equals_m10(self):
        pre, _ = R.load_prereg(PREREG)
        with open(os.path.join(ROOT, "mode_a_elliptic/configs/m10_preregistration.yaml"), encoding="utf-8") as f:
            m10 = yaml.safe_load(f)
        self.assertEqual(pre["search_space"], m10["search_space"])
        a = R.sample_trials(pre["search_space"]["hgb"], 20, pre["tuning"]["sampler_seed"])
        self.assertEqual(a[0], pre["search_space"]["hgb"]["default"])


class TestSamplerTolerance(unittest.TestCase):
    """Lock check: floats may differ by 1 ulp across maths libraries; nothing else may differ."""

    def test_tolerance(self):
        w = {"learning_rate": 0.08788746650716664, "max_iter": 300, "max_depth": None, "class_weight": "balanced"}
        self.assertTrue(R.same_hyperparameters(dict(w, learning_rate=0.08788746650716665), w))   # observed Kaggle vs laptop
        self.assertFalse(R.same_hyperparameters(dict(w, learning_rate=0.0879), w))
        self.assertFalse(R.same_hyperparameters(dict(w, max_iter=301), w))
        self.assertFalse(R.same_hyperparameters(dict(w, max_depth=4), w))
        self.assertFalse(R.same_hyperparameters(dict(w, class_weight=None), w))
        self.assertFalse(R.same_hyperparameters({k: v for k, v in w.items() if k != "max_iter"}, w))


class TestPrecisionAtK(unittest.TestCase):

    def test_hand(self):
        y = np.array([1, 0, 1, 0, 0])
        p = np.array([0.9, 0.8, 0.7, 0.1, 0.2])
        self.assertEqual(R.precision_at_k(y, p, 1), 1.0)
        self.assertEqual(R.precision_at_k(y, p, 2), 0.5)
        self.assertAlmostEqual(R.precision_at_k(y, p, 3), 2 / 3)


class TestRunner(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.addr = _address_dir(os.path.join(cls.tmp, "addr"))
        cls.flip = os.path.join(cls.tmp, "flip")
        _flipped_fixture(cls.flip)
        cls.out = os.path.join(cls.tmp, "runs")
        cls.prereg = _fast_prereg(os.path.join(cls.tmp, "m11_fast.yaml"))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def _common(self, data_dir):
        return ["--data-dir", data_dir, "--address-dir", self.addr, "--out-root", self.out, "--prereg", self.prereg,
                "--allow-uncommitted"]

    def test_pipeline(self):
        vd = R.main(["verify-data", "--run-id", "vd", *self._common(FIX)])
        with open(os.path.join(vd, "verify_data.json"), encoding="utf-8") as f:
            self.assertTrue(json.load(f)["passed"])

        cfgs = ["HGB-C51AbN-R", "HGB-C51AbTN"]
        t1 = R.main(["tune", "--run-id", "t1", "--configs", *cfgs, "--n-trials", "2", *self._common(FIX)])
        t2 = R.main(["tune", "--run-id", "t2", "--configs", *cfgs, "--n-trials", "2", *self._common(self.flip)])
        for c in cfgs:
            a = _strip(C.read_jsonl(os.path.join(t1, f"trials_{c}.jsonl")))
            b = _strip(C.read_jsonl(os.path.join(t2, f"trials_{c}.jsonl")))
            self.assertEqual(a, b, f"{c}: tuning depends on test labels")

        tdir = R.main(["tune", "--run-id", "tall", "--n-trials", "2", *self._common(FIX)])
        lock = os.path.join(self.tmp, "lock.json")
        R.main(["lock", "--tune", tdir, "--lock", lock, "--n-trials", "2", "--prereg", self.prereg])
        pre, _ = R.load_prereg(self.prereg)
        with open(lock, encoding="utf-8") as f:
            self.assertEqual(sorted(json.load(f)["configs"]), sorted(c for c, s in pre["configs"].items() if s.get("tuned")))

        fin = ["final", "--lock", lock, "--seeds", "42", "123"]
        R.main(fin + ["--run-id", "fin", "--configs", "HGB-C51AbN-R", "HGB-C51AbT", "--lane", "a", *self._common(FIX)])
        fdir = R.main(fin + ["--run-id", "fin", "--configs", "HGB-C51AbTN", "HGB-C51AbTN-ShufT", "HGB-C51AbTN-PermAll",
                             "--lane", "b", *self._common(FIX)])
        self.assertEqual(len(R._read_runs(fdir)), 10)
        flipdir = R.main(fin + ["--run-id", "finflip", *self._common(self.flip)])
        for name in pre["configs"]:
            for s in (42, 123):
                a = np.load(os.path.join(fdir, "predictions", f"{name}_seed{s}.npz"))
                b = np.load(os.path.join(flipdir, "predictions", f"{name}_seed{s}.npz"))
                np.testing.assert_array_equal(a["test_probs"], b["test_probs"], err_msg=f"{name}: test probs depend on test labels")
                np.testing.assert_array_equal(a["val_probs"], b["val_probs"], err_msg=f"{name}: val probs depend on test labels")

        # the label controls must change the taint input (the separable fixture may leave predictions unchanged)
        m2pre, _ = C.load_prereg(pre["m2"]["preregistration"])
        d, _ = R.load(m2pre, FIX, self.addr, mask_test_labels=False)
        y, ts = d.ds.labels, d.ds.timesteps
        T_true = d.T(y, 34, "true")
        for variant in ("shuffled_taint", "permuted_all"):
            _, y_taint, key = R.label_variant(variant, y, ts, 42, 34)
            self.assertFalse(np.array_equal(T_true, d.T(y_taint, 34, key)), f"{variant} did not change the taint input")

        R.main(["verify", "--final", fdir, "--lock", lock, "--seed", "42", *self._common(FIX)])
        with open(os.path.join(fdir, "verify_retrain_main.json"), encoding="utf-8") as f:
            self.assertTrue(json.load(f)["all_identical"])


if __name__ == "__main__":
    unittest.main()
