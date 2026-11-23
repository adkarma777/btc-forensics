"""
mode_a_elliptic/tests/test_m9.py
--------------------------------
Milestone M9 runner tests on the 1,605-node synthetic fixture with synthetic address edge lists
(tiny budgets, temp dirs):

  * the pre-registration is internally consistent (families = primary comparisons, every compared
    configuration exists, column sets exclude the look-ahead/successor/unknown Elliptic columns);
  * the augmented matrix equals M2 on the base columns (asserted inside load_aug);
  * tuning never sees test labels: flipping every test-period label leaves every tuning row unchanged;
  * lock -> final across two lanes -> verify reproduces predictions bit-identically -> stats runs.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from mode_a_elliptic.m2 import common as C  # noqa: E402
from mode_a_elliptic.m9 import run as R  # noqa: E402

FIX = os.path.join(ROOT, "data", "mode_a", "fixtures", "elliptic_synthetic_1605")
PREREG = os.path.join(ROOT, R.DEFAULT_PREREG)
TINY = ["--n-trials", "2", "--max-epochs", "3", "--allow-uncommitted"]
STRIP = ("seconds", "peak_working_set_mb")


def _strip(rows):
    return [{k: v for k, v in r.items() if k not in STRIP} for r in rows]


def _address_dir(dst):
    """Synthetic AddrTx / TxAddr edge lists over the fixture's txIds (deterministic)."""
    os.makedirs(dst)
    ids = pd.read_csv(os.path.join(FIX, "elliptic_txs_features.csv"), header=None, usecols=[0])[0].to_numpy()
    rng = np.random.default_rng(0)
    ins, outs = [], []
    for t in ids:
        for a in rng.choice(400, rng.integers(1, 4), replace=False):
            ins.append((f"1Addr{a}", t))
        for a in rng.choice(400, rng.integers(1, 4), replace=False):
            outs.append((t, f"1Addr{a}"))
    pd.DataFrame(ins, columns=["input_address", "txId"]).to_csv(os.path.join(dst, "AddrTx_edgelist.csv"), index=False)
    pd.DataFrame(outs, columns=["txId", "output_address"]).to_csv(os.path.join(dst, "TxAddr_edgelist.csv"), index=False)
    return dst


def _flipped_fixture(dst):
    shutil.copytree(FIX, dst)
    feats = pd.read_csv(os.path.join(FIX, "elliptic_txs_features.csv"), header=None, usecols=[0, 1])
    ts = dict(zip(feats[0], feats[1]))
    p = os.path.join(dst, "elliptic_txs_classes.csv")
    cls = pd.read_csv(p, dtype=str)
    test = cls["txId"].astype(int).map(ts).between(35, 49)
    cls.loc[test, "class"] = cls.loc[test, "class"].map({"1": "2", "2": "1"}).fillna(cls.loc[test, "class"])
    cls.to_csv(p, index=False)


class TestPrereg(unittest.TestCase):

    def test_consistency(self):
        pre, _ = R.load_prereg(PREREG)
        st = pre["statistics"]
        union = [p for fam in st["families"].values() for p in fam]
        self.assertEqual(sorted(map(tuple, union)), sorted(map(tuple, st["primary_comparisons"])))
        known = set(pre["configs"]) | set(pre["external_counterparts"]["from_m2"])
        for a, b in st["primary_comparisons"] + st["secondary_comparisons"]:
            self.assertIn(a, known)
            self.assertIn(b, known)
        self.assertEqual(pre["seeds"], [42, 123, 456, 789, 2026, 17, 271, 828, 1729, 31415])
        self.assertEqual(pre["m2"]["preregistration_sha256"], C._sha256(pre["m2"]["preregistration"]))
        self.assertEqual(pre["m2"]["lock_sha256"], C._sha256(pre["m2"]["lock_file"]))
        for k, p in R.FEATURE_MODULES.items():
            self.assertEqual(pre["feature_modules_sha256"][k], C._sha256(os.path.join(ROOT, p)), k)

    def test_column_sets(self):
        c51 = R.COLUMN_SETS["C51"]
        self.assertEqual(len(c51), 51)
        self.assertEqual(len(R.COLUMN_SETS["C51+A"]), 67)
        self.assertEqual(c51[:21], list(range(21)))                       # intrinsic block first (local encoder)
        excluded = set(range(21, 93)) | set(range(129, 165)) | set(range(111, 117))
        self.assertFalse(excluded & set(c51))
        self.assertEqual(R.COLUMN_SETS["A"], list(range(165, 181)))


class TestRunner(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.addr = _address_dir(os.path.join(cls.tmp, "addr"))
        cls.flip = os.path.join(cls.tmp, "flip")
        _flipped_fixture(cls.flip)
        cls.out = os.path.join(cls.tmp, "runs")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def _common(self, data_dir):
        return ["--data-dir", data_dir, "--address-dir", self.addr, "--out-root", self.out]

    def test_pipeline(self):
        cfgs = ["RF-C51", "FusionGCN-C51A"]
        t1 = R.main(["tune", "--run-id", "t1", "--configs", *cfgs, *TINY, *self._common(FIX)])
        t2 = R.main(["tune", "--run-id", "t2", "--configs", *cfgs, *TINY, *self._common(self.flip)])
        for c in cfgs:
            a = _strip(C.read_jsonl(os.path.join(t1, f"trials_{c}.jsonl")))
            b = _strip(C.read_jsonl(os.path.join(t2, f"trials_{c}.jsonl")))
            self.assertEqual(a, b, f"{c}: tuning depends on test labels")

        # full tune of every tuned config, then lock, final in two lanes, verify, stats inputs
        pre, _ = R.load_prereg(PREREG)
        tuned = [c for c, s in pre["configs"].items() if s.get("tuned")]
        tdir = R.main(["tune", "--run-id", "tall", *TINY, *self._common(FIX)])
        lock = os.path.join(self.tmp, "lock.json")
        R.main(["lock", "--tune", tdir, "--lock", lock, "--n-trials", "2", "--allow-overrides"])
        with open(lock, encoding="utf-8") as f:
            self.assertEqual(sorted(json.load(f)["configs"]), sorted(tuned))
        fin = ["final", "--run-id", "fin", "--lock", lock, "--seeds", "42", "123", *self._common(FIX),
               "--max-epochs", "3", "--allow-uncommitted"]
        R.main(fin + ["--configs", "RF-C51", "RF-A", "--lane", "a"])
        fdir = R.main(fin + ["--configs", "HybridGCN-C51", "HybridGCN-C51A", "FusionGCN-C51A", "RF-C51A", "--lane", "b"])
        rows = R._read_runs(fdir)
        self.assertEqual(len(rows), 12)
        R.main(["verify", "--final", fdir, "--lock", lock, "--seed", "42", "--max-epochs", "3", *self._common(FIX)])
        with open(os.path.join(fdir, "verify_retrain.json"), encoding="utf-8") as f:
            self.assertTrue(json.load(f)["all_identical"])


if __name__ == "__main__":
    unittest.main()
