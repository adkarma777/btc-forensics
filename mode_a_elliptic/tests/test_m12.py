"""
mode_a_elliptic/tests/test_m12.py
---------------------------------
Milestone M12 runner on the 1,605-node synthetic fixture with synthetic address edge lists:

  * pre-registration consistency (comparison configurations exist, module checksums, seeds, horizons, rolling
    windows identical to M11, search space and trial stream identical to M11, retained pattern columns and the
    forwarding group consistent with pattern_features.py, documented column counts);
  * the shuffled-pattern control keeps every timestep's multiset of pattern rows and changes the row link;
  * tuning never reads test labels: flipping every test-period label leaves all tuning rows identical;
  * PRODUCTION LEAKAGE: flipping every test-period label leaves every final validation and test probability of
    every configuration bit-identical;
  * full pipeline: verify-data -> tune -> lock -> final in two lanes -> bit-identical verify.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from mode_a_elliptic.m2 import common as C  # noqa: E402
from mode_a_elliptic.m12 import run as R  # noqa: E402
from mode_a_elliptic.pattern_features import FORWARDING_COLUMNS, PATTERN_FEATURE_NAMES  # noqa: E402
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
        own_external = set(pre["configs"]) & {c for e in pre["external_counterparts"] for c in e["configs"]}
        self.assertEqual(own_external, set(), "own and external configuration names must not collide")

    def test_same_protocol_as_m11(self):
        pre, _ = R.load_prereg(PREREG)
        with open(os.path.join(ROOT, R.M11_PREREG), encoding="utf-8") as f:
            m11 = yaml.safe_load(f)
        self.assertEqual(pre["search_space"], m11["search_space"])
        self.assertEqual(pre["tuning"]["windows"], m11["tuning"]["windows"])
        self.assertEqual(pre["tuning"]["seeds"], m11["tuning"]["seeds"])
        self.assertEqual(pre["tuning"]["sampler_seed"], m11["tuning"]["sampler_seed"])
        self.assertEqual(pre["protocol"]["taint_horizons"], m11["protocol"]["taint_horizons"])
        self.assertLessEqual(R.EXPLORE_LABEL_MAX_TS, pre["tuning"]["windows"][0]["train"][1],
                             "Phase 2 labels must stay inside the first tuning window's training range")

    def test_pattern_columns_and_counts(self):
        pre, _ = R.load_prereg(PREREG)
        pr = pre["protocol"]
        ret = pr["pattern_columns"]
        self.assertEqual(ret, [c for c in PATTERN_FEATURE_NAMES if c in ret], "keep module order")
        self.assertEqual(pr["forwarding_group"], [c for c in ret if c in FORWARDING_COLUMNS])
        self.assertEqual(R.pattern_indices("F", ret), [PATTERN_FEATURE_NAMES.index(c) for c in pr["forwarding_group"]])
        rng = np.random.default_rng(0)
        n = 50
        X165, A = rng.normal(size=(n, 165)), rng.normal(size=(n, 16))
        T, P14 = rng.normal(size=(n, 10)), rng.normal(size=(n, 14))
        ei = np.array([[0, 1, 2], [1, 2, 3]])
        for name, text in pr["feature_sets"].items():
            want = int(re.search(r"\((\d+) columns", text).group(1))
            P = P14[:, R.pattern_indices(R.pattern_part(name), ret)] if R.pattern_part(name) else None
            self.assertEqual(R.feature_matrix(name, X165, A, T if R.uses_taint(name) else None, P, ei).shape[1], want, name)

    def test_trial_zero_is_default(self):
        pre, _ = R.load_prereg(PREREG)
        a = R.sample_trials(pre["search_space"]["hgb"], 20, pre["tuning"]["sampler_seed"])
        self.assertEqual(a[0], pre["search_space"]["hgb"]["default"])


class TestShuffleControl(unittest.TestCase):

    def test_within_timestep(self):
        ts = np.repeat(np.arange(1, 6), 40)
        idx = R.shuffle_rows_within_timestep(ts, 42)
        np.testing.assert_array_equal(ts[idx], ts)                       # rows only move inside their timestep
        self.assertEqual(sorted(idx.tolist()), list(range(len(ts))))     # a permutation
        self.assertGreater(int((idx != np.arange(len(ts))).sum()), 150)
        np.testing.assert_array_equal(idx, R.shuffle_rows_within_timestep(ts, 42))
        self.assertFalse(np.array_equal(idx, R.shuffle_rows_within_timestep(ts, 43)))


class TestRunner(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.addr = _address_dir(os.path.join(cls.tmp, "addr"))
        cls.flip = os.path.join(cls.tmp, "flip")
        _flipped_fixture(cls.flip)
        cls.out = os.path.join(cls.tmp, "runs")
        cls.prereg = _fast_prereg(os.path.join(cls.tmp, "m12_fast.yaml"))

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

        cfgs = ["HGB-C51AbTN-R", "HGB-C51AbTNP"]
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
        R.main(fin + ["--run-id", "fin", "--configs", "HGB-C51AbTN-R", "HGB-C51AbTNF", "HGB-C51AbNP", "--lane", "a",
                      *self._common(FIX)])
        fdir = R.main(fin + ["--run-id", "fin", "--configs", "HGB-C51AbTNP", "HGB-C51AbTNP-ShufP", "HGB-C51AbTNP-PermAll",
                             "--lane", "b", *self._common(FIX)])
        self.assertEqual(len(R._read_runs(fdir)), 12)
        flipdir = R.main(fin + ["--run-id", "finflip", *self._common(self.flip)])
        for name in pre["configs"]:
            for s in (42, 123):
                a = np.load(os.path.join(fdir, "predictions", f"{name}_seed{s}.npz"))
                b = np.load(os.path.join(flipdir, "predictions", f"{name}_seed{s}.npz"))
                np.testing.assert_array_equal(a["test_probs"], b["test_probs"], err_msg=f"{name}: test probs depend on test labels")
                np.testing.assert_array_equal(a["val_probs"], b["val_probs"], err_msg=f"{name}: val probs depend on test labels")

        # the shuffled-pattern control changes the pattern block and nothing else
        m2pre, _ = C.load_prereg(pre["m2"]["preregistration"])
        d, _ = R.load(m2pre, FIX, self.addr, False, pre["protocol"]["pattern_columns"])
        y = d.ds.labels
        X_true = d.X("C51AbTP+N", 34, y)
        _, _, tkey, pkey = R.label_variant("shuffled_patterns", y, d.ds.timesteps, 42, 34)
        X_shuf = d.X("C51AbTP+N", 34, y, tkey, pkey)
        n_base = 51 + 5 + 10
        np.testing.assert_array_equal(X_true[:, :n_base], X_shuf[:, :n_base])
        self.assertFalse(np.array_equal(X_true[:, n_base:n_base + 11], X_shuf[:, n_base:n_base + 11]))

        R.main(["verify", "--final", fdir, "--lock", lock, "--seed", "42", *self._common(FIX)])
        with open(os.path.join(fdir, "verify_retrain_main.json"), encoding="utf-8") as f:
            self.assertTrue(json.load(f)["all_identical"])


if __name__ == "__main__":
    unittest.main()
