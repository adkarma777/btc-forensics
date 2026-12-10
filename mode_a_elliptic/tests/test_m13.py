"""
mode_a_elliptic/tests/test_m13.py
---------------------------------
Milestone M13 (rolling retraining with a label delay) on the 1,605-node synthetic fixture:

  * pre-registration consistency (configs, comparisons, pinned M11 lock and modules, delays inside the horizons);
  * the label rule, by perturbation: a refit at horizon H is bit-identical when every label of ts > H changes;
    FRESH-T scores of rows at t are identical when every label of ts >= t changes;
  * PRODUCTION LEAKAGE: a full final run on a fixture whose labels of ts >= 42 are flipped gives bit-identical
    ROLL-d1 scores for rows ts <= 42 and bit-identical FIX scores everywhere;
  * variant B (full refit on every label <= H) obeys the same label rule;
  * full pipeline: verify-data -> final in two lanes -> bit-identical verify -> stats.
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
import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from mode_a_elliptic.m2 import common as C  # noqa: E402
from mode_a_elliptic.m11 import run as M11  # noqa: E402
from mode_a_elliptic.m13 import run as R  # noqa: E402
from mode_a_elliptic.tests.test_m9 import FIX, _address_dir  # noqa: E402

PREREG = os.path.join(ROOT, R.DEFAULT_PREREG)
FAST_HP = {"learning_rate": 0.1, "max_iter": 10, "max_leaf_nodes": 15, "max_depth": 4, "min_samples_leaf": 5,
           "l2_regularization": 1.0, "max_features": 0.7, "class_weight": None}


def _flip_after(dst, after):
    """Copy of the fixture with every illicit/licit label of ts >= after swapped."""
    shutil.copytree(FIX, dst)
    feats = pd.read_csv(os.path.join(FIX, "elliptic_txs_features.csv"), header=None, usecols=[0, 1])
    ts = dict(zip(feats[0], feats[1]))
    p = os.path.join(dst, "elliptic_txs_classes.csv")
    cls = pd.read_csv(p, dtype=str)
    late = cls["txId"].astype(int).map(ts) >= after
    cls.loc[late, "class"] = cls.loc[late, "class"].map({"1": "2", "2": "1"}).fillna(cls.loc[late, "class"])
    cls.to_csv(p, index=False)
    return dst


def _fast_prereg(tmp):
    """Same protocol, fast HGB (sklearn HGB with class_weight is slow per feature), two seeds, no external runs."""
    with open(PREREG, encoding="utf-8") as f:
        pre = yaml.safe_load(f)
    lock = os.path.join(tmp, "lock.json")
    C.write_json(lock, {"configs": {"HGB-C51AbTN": {"hyperparameters": FAST_HP},
                                    "HGB-C51AbN-R": {"hyperparameters": dict(FAST_HP, max_features=0.5)}}})
    pre["hyperparameters"].update(lock=lock, lock_sha256=R.sha256_lf(lock))
    pre["external_counterparts"] = []
    pre["seeds"] = [42, 123]
    st = pre["statistics"]
    st["secondary_comparisons"] = [c for c in st["secondary_comparisons"] if c[1] != "RF-165"]
    st["hierarchical_bootstrap"]["n_boot"] = 50
    dst = os.path.join(tmp, "m13_fast.yaml")
    with open(dst, "w", encoding="utf-8") as f:
        yaml.safe_dump(pre, f)
    return dst


class TestPrereg(unittest.TestCase):

    def test_consistency(self):
        pre, _ = R.load_prereg(PREREG)
        st = pre["statistics"]
        known = set(pre["configs"]) | {c for e in pre["external_counterparts"] for c in e["configs"]}
        for a, b, w in st["primary_comparisons"] + st["secondary_comparisons"]:
            self.assertIn(a, known)
            self.assertIn(b, known)
            self.assertIn(w, st["windows"])
            self.assertNotEqual(a, b)
        self.assertEqual(pre["configs"][st["leakage_gate"]["config"]]["family"], "TN-Perm")
        self.assertEqual(pre["protocol"]["families"]["TN-Perm"]["labels"], "permuted_all")
        self.assertEqual(pre["seeds"], [42, 123, 456, 789, 2026, 17, 271, 828, 1729, 31415])
        self.assertEqual(pre["m2"]["preregistration_sha256"], C._sha256(pre["m2"]["preregistration"]))
        self.assertEqual(pre["hyperparameters"]["lock_sha256"], R.sha256_lf(os.path.join(ROOT, pre["hyperparameters"]["lock"])))
        m11, _ = M11.load_prereg(os.path.join(ROOT, M11.DEFAULT_PREREG))
        self.assertEqual(pre["feature_modules_sha256"], m11["feature_modules_sha256"])
        self.assertEqual(pre["address_data_sha256"], m11["address_data_sha256"])
        for k, p in R.FEATURE_MODULES.items():
            self.assertEqual(pre["feature_modules_sha256"][k], C._sha256(os.path.join(ROOT, p)), k)
        self.assertEqual(R.horizons_of(pre, "TN"), list(range(27, 49)))
        self.assertIn(R.FIXED_H, R.horizons_of(pre, "TN"))
        self.assertEqual([tuple(c) for c in st["primary_comparisons"]],
                         [("ROLL-TN-d1", "FIX-TN", "all"), ("ROLL-TN-d1", "FIX-TN", "late"), ("FRESH-T", "FIX-TN", "all")])

    def test_delay_parsing_and_label_mask(self):
        self.assertEqual(R.config_delay("ROLL-TN-d8"), 8)
        self.assertEqual(R.config_delay("ROLL-TN-d1-PermAll"), 1)
        self.assertIsNone(R.config_delay("FIX-TN"))
        y = np.array([1, 0, 1, -1, 0, 1])
        ts = np.array([33, 34, 35, 35, 36, 40])
        np.testing.assert_array_equal(R.visible_labels(y, ts, 35), [1, 0, 1, -1, -1, -1])
        np.testing.assert_array_equal(y, [1, 0, 1, -1, 0, 1])          # input untouched


class TestLineEndings(unittest.TestCase):

    def test_sha256_lf(self):
        tmp = tempfile.mkdtemp()
        try:
            a, b = os.path.join(tmp, "a"), os.path.join(tmp, "b")
            open(a, "wb").write(b'{"x": 1}\n{"y": 2}\n')
            open(b, "wb").write(b'{"x": 1}\r\n{"y": 2}\r\n')
            self.assertEqual(R.sha256_lf(a), R.sha256_lf(b))
            self.assertEqual(R.sha256_lf(a), C._sha256(a))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class TestLabelRule(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.addr = _address_dir(os.path.join(cls.tmp, "addr"))
        m2pre, _ = C.load_prereg(os.path.join(ROOT, "mode_a_elliptic/configs/m2_preregistration.yaml"))
        cls.d, _ = M11.load(m2pre, FIX, cls.addr, mask_test_labels=False)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def _refit(self, y, H, labels="true", fresh=None):
        self.d.cache = {}
        return R.refit(self.d, y, H, "hgb", FAST_HP, "C51AbT+N", labels, 42, fresh)

    def test_refit_ignores_labels_after_H(self):
        ts, y = self.d.ds.timesteps, self.d.ds.labels
        rng = np.random.default_rng(1)
        for H in (30, 34, 41):
            for labels in ("true", "permuted_all"):
                y2 = y.copy()
                y2[ts > H] = rng.choice([-1, 0, 1], int((ts > H).sum()))
                a, b = self._refit(y, H, labels), self._refit(y2, H, labels)
                np.testing.assert_array_equal(a[1], b[1], err_msg=f"H={H} {labels}: val probs")
                np.testing.assert_array_equal(a[3], b[3], err_msg=f"H={H} {labels}: test probs")
                self.assertEqual(a[2], b[2])
                self.assertEqual(a[4]["fit_ts_max"], H - 4)
                self.assertEqual(a[4]["val_ts"], [H - 3, H])

    def test_full_refit_ignores_labels_after_H(self):
        ts, y = self.d.ds.timesteps, self.d.ds.labels
        rng = np.random.default_rng(2)
        for H in (34, 41):
            y2 = y.copy()
            y2[ts > H] = rng.choice([-1, 0, 1], int((ts > H).sum()))
            self.d.cache = {}
            a = R.refit(self.d, y, H, "hgb", FAST_HP, "C51AbT+N", "true", 42, None, True)
            self.d.cache = {}
            b = R.refit(self.d, y2, H, "hgb", FAST_HP, "C51AbT+N", "true", 42, None, True)
            np.testing.assert_array_equal(a[4]["full_test_probs"], b[4]["full_test_probs"], err_msg=f"H={H}: full refit")
            self.assertEqual(a[2], b[2])
            self.assertEqual(a[4]["n_full"], int(((ts <= H) & (y >= 0)).sum()))
            self.assertFalse(np.array_equal(a[3], a[4]["full_test_probs"]), "full refit should differ from the H-4 refit")

    def test_refit_uses_labels_up_to_H(self):
        ts, y = self.d.ds.timesteps, self.d.ds.labels
        y2 = y.copy()
        k = (ts <= 30) & (y >= 0)
        y2[k] = 1 - y[k]
        self.assertFalse(np.array_equal(self._refit(y, 34)[3], self._refit(y2, 34)[3]))

    def test_fresh_taint_reads_only_earlier_timesteps(self):
        ts, y = self.d.ds.timesteps, self.d.ds.labels
        test_ts = ts[self.d.sp.test_mask]
        base = self._refit(y, 34, fresh=48)
        tm = self.d.sp.test_mask
        A = self.d.T(R.visible_labels(y, ts, 34), 34, "fix")
        B = self.d.T(R.visible_labels(y, ts, 48), 48, "fresh")
        self.assertTrue((A[tm] != B[tm]).any(), "fresh taint must read test-period labels of ts <= t - 1")
        for cut in (38, 45):
            y2 = y.copy()
            y2[ts >= cut] = np.where(y[ts >= cut] >= 0, 1 - y[ts >= cut], -1)
            got = self._refit(y2, 34, fresh=48)
            keep = test_ts <= cut
            np.testing.assert_array_equal(base[3][keep], got[3][keep], err_msg=f"cut {cut}")
            self.assertEqual(base[2], got[2])


class TestRunner(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.addr = _address_dir(os.path.join(cls.tmp, "addr"))
        cls.flip = _flip_after(os.path.join(cls.tmp, "flip42"), 42)
        cls.out = os.path.join(cls.tmp, "runs")
        cls.prereg = _fast_prereg(cls.tmp)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def _common(self, data_dir):
        return ["--data-dir", data_dir, "--address-dir", self.addr, "--out-root", self.out, "--prereg", self.prereg,
                "--allow-uncommitted"]

    def test_pipeline(self):
        vd = R.main(["verify-data", "--run-id", "vd", "--horizons", "30", "41", *self._common(FIX)])
        with open(os.path.join(vd, "verify_data.json"), encoding="utf-8") as f:
            self.assertTrue(json.load(f)["passed"])

        R.main(["final", "--run-id", "fin", "--families", "TN", "--lane", "a", *self._common(FIX)])
        fdir = R.main(["final", "--run-id", "fin", "--families", "AbN", "TN-Perm", "--lane", "b", *self._common(FIX)])
        pre, _ = R.load_prereg(self.prereg)
        n_jobs = len(R._jobs(pre, R.RUN_FAMILIES))
        rows = sum((C.read_jsonl(os.path.join(fdir, f"refits_{l}.jsonl")) for l in "ab"), [])
        self.assertEqual(len(rows), 2 * n_jobs)
        for H in R.horizons_of(pre, "TN-Full"):
            self.assertTrue(os.path.exists(R._pred_path(fdir, "TN-Full", H, 42)), H)

        # production leakage: labels of ts >= 42 flipped
        flipdir = R.main(["final", "--run-id", "finflip", "--seeds", "42", *self._common(self.flip)])
        idx = np.load(os.path.join(fdir, "predictions", "test_index.npz"))
        ts = idx["timestep"]
        for cfg in ("FIX-TN", "FRESH-T", "ROLL-TN-d1", "ROLL-TN-d4", "ROLL-AbN-d1", "ROLL-TN-d1-PermAll", "ROLL-TN-d1-Full"):
            a, ta = R.assemble(fdir, pre, cfg, 42, ts)
            b, tb = R.assemble(flipdir, pre, cfg, 42, ts)
            dly = R.config_delay(cfg)
            if cfg == "FIX-TN":
                keep = np.ones_like(ts, dtype=bool)
            elif cfg == "FRESH-T":
                keep = ts <= 42
            else:
                keep = ts - dly <= 41
            np.testing.assert_array_equal(a[keep], b[keep], err_msg=f"{cfg}: scores depend on labels of ts >= 42")
            np.testing.assert_array_equal(ta[keep], tb[keep], err_msg=f"{cfg}: thresholds depend on labels of ts >= 42")
        a, _ = R.assemble(fdir, pre, "ROLL-TN-d1", 42, ts)
        b, _ = R.assemble(flipdir, pre, "ROLL-TN-d1", 42, ts)
        self.assertFalse(np.array_equal(a[ts >= 44], b[ts >= 44]), "later refits should see the flipped labels")

        R.main(["verify", "--final", fdir, "--seed", "42", *self._common(FIX)])
        with open(os.path.join(fdir, "verify_retrain_main.json"), encoding="utf-8") as f:
            self.assertTrue(json.load(f)["all_identical"])

        sdir = R.main(["stats", "--final", fdir, "--run-id", "st", *self._common(FIX)])
        with open(os.path.join(sdir, "stats.json"), encoding="utf-8") as f:
            res = json.load(f)
        self.assertEqual(len(res["primary"]), 6)
        self.assertEqual(sorted(res["staleness_curve_TN"]), [str(k) for k in sorted(range(1, 9), key=str)])
        fix = {s: R.assemble(fdir, pre, "FIX-TN", s, ts)[1] for s in (42, 123)}
        for s, t in fix.items():
            self.assertEqual(len(np.unique(t)), 1, "FIX-TN must use one threshold")


if __name__ == "__main__":
    unittest.main()
