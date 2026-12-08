"""
mode_a_elliptic/tests/test_m10.py
---------------------------------
Milestone M10 runner on the 1,605-node synthetic fixture with synthetic address edge lists:

  * pre-registration consistency (comparison configurations exist, module checksums, seeds);
  * tuning never reads test labels: flipping every test-period label leaves all tuning rows identical;
  * the trial stream is reproducible and trial 0 is the pre-registered default;
  * full pipeline: tune -> lock -> final in two lanes -> bit-identical verify.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from mode_a_elliptic.m2 import common as C  # noqa: E402
from mode_a_elliptic.m10 import run as R  # noqa: E402
from mode_a_elliptic.tests.test_m9 import FIX, _address_dir, _flipped_fixture  # noqa: E402

import yaml  # noqa: E402

PREREG = os.path.join(ROOT, R.DEFAULT_PREREG)


def _fast_prereg(dst):
    """The real pre-registration with tiny boosting/forest sizes (test speed only)."""
    with open(PREREG, encoding="utf-8") as f:
        pre = yaml.safe_load(f)
    hgb = pre["search_space"]["hgb"]
    hgb["default"]["max_iter"] = 10
    hgb["params"]["max_iter"] = {"choices": [10, 20]}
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
        self.assertEqual(pre["seeds"], [42, 123, 456, 789, 2026, 17, 271, 828, 1729, 31415])
        self.assertEqual(pre["m2"]["preregistration_sha256"], C._sha256(pre["m2"]["preregistration"]))
        for k, p in R.FEATURE_MODULES.items():
            self.assertEqual(pre["feature_modules_sha256"][k], C._sha256(os.path.join(ROOT, p)), k)
        for w in pre["tuning"]["windows"]:
            self.assertLessEqual(w["score"][1], 34)

    def test_trial_stream(self):
        pre, _ = R.load_prereg(PREREG)
        sp = pre["search_space"]["hgb"]
        a = R.sample_trials(sp, 20, pre["tuning"]["sampler_seed"])
        self.assertEqual(a, R.sample_trials(sp, 20, pre["tuning"]["sampler_seed"]))
        self.assertEqual(a[0], sp["default"])
        self.assertEqual(len({json.dumps(t, sort_keys=True) for t in a}), 20)


class TestRunner(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.addr = _address_dir(os.path.join(cls.tmp, "addr"))
        cls.flip = os.path.join(cls.tmp, "flip")
        _flipped_fixture(cls.flip)
        cls.out = os.path.join(cls.tmp, "runs")
        cls.prereg = _fast_prereg(os.path.join(cls.tmp, "m10_fast.yaml"))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def _common(self, data_dir):
        return ["--data-dir", data_dir, "--address-dir", self.addr, "--out-root", self.out, "--prereg", self.prereg,
                "--allow-uncommitted"]

    def test_pipeline(self):
        cfgs = ["HGB-C51", "HGB-C51AbN"]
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
        fin = ["final", "--run-id", "fin", "--lock", lock, "--seeds", "42", "123", *self._common(FIX)]
        R.main(fin + ["--configs", "HGB-C51", "RF-C51N", "--lane", "a"])
        fdir = R.main(fin + ["--configs", "HGB-C51N", "HGB-C51AbN", "--lane", "b"])
        self.assertEqual(len(R._read_runs(fdir)), 8)
        R.main(["verify", "--final", fdir, "--lock", lock, "--seed", "42", *self._common(FIX)])
        with open(os.path.join(fdir, "verify_retrain_main.json"), encoding="utf-8") as f:
            self.assertTrue(json.load(f)["all_identical"])


if __name__ == "__main__":
    unittest.main()
