"""
mode_a_elliptic/tests/test_m8.py
--------------------------------
Milestone M8 runner tests on the 1,605-node synthetic fixture (tiny budgets, temp dirs):

  * the pre-registration is internally consistent (families = primary comparisons, every compared
    configuration exists, column sets have the stated sizes, hybrid configs keep the 93 local first);
  * the augmented matrix equals M2 on the 165 columns; motif columns are appended after the M3 ones;
  * tuning never sees test labels: they are masked in memory, and flipping them leaves every tuning
    row unchanged; tuning uses the M2 trial stream, and the lock step rejects any other stream;
  * final runs split across lanes give the same predictions as one lane; verify reproduces them
    bit-identically; duplicate (config, seed) rows across lanes are rejected.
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
from mode_a_elliptic.m8 import run as R  # noqa: E402

FIX = os.path.join(ROOT, "data", "mode_a", "fixtures", "elliptic_synthetic_1605")
PREREG = os.path.join(ROOT, R.DEFAULT_PREREG)
TINY = ["--n-trials", "2", "--max-epochs", "3", "--allow-uncommitted"]
STRIP = ("seconds", "peak_working_set_mb")


def _strip(rows):
    return [{k: v for k, v in r.items() if k not in STRIP} for r in rows]


def _flipped_fixture(dst):
    """Copy of the fixture with every test-period (ts 35-49) known label flipped."""
    shutil.copytree(FIX, dst)
    feats = pd.read_csv(os.path.join(FIX, "elliptic_txs_features.csv"), header=None, usecols=[0, 1])
    ts = dict(zip(feats[0], feats[1]))
    p = os.path.join(dst, "elliptic_txs_classes.csv")
    cls = pd.read_csv(p, dtype=str)
    test = cls["txId"].astype(int).map(ts).between(35, 49)
    n_flip = int((test & cls["class"].isin(["1", "2"])).sum())
    cls.loc[test, "class"] = cls.loc[test, "class"].map({"1": "2", "2": "1"}).fillna(cls.loc[test, "class"])
    cls.to_csv(p, index=False)
    return n_flip


class TestPrereg(unittest.TestCase):

    def test_consistency(self):
        pre, _ = R.load_prereg(PREREG)
        st = pre["statistics"]
        union = [p for fam in st["families"].values() for p in fam]
        self.assertEqual(sorted(map(tuple, union)), sorted(map(tuple, st["primary_comparisons"])))
        ext = pre["external_counterparts"]
        known = set(pre["configs"]) | set(ext["from_m2"]) | set(ext["from_m3"])
        for a, b in st["primary_comparisons"] + st["secondary_comparisons"]:
            self.assertIn(a, known)
            self.assertIn(b, known)
        self.assertEqual(pre["seeds"], [42, 123, 456, 789, 2026, 17, 271, 828, 1729, 31415])
        self.assertEqual(pre["m2"]["preregistration_sha256"], C._sha256(pre["m2"]["preregistration"]))
        self.assertEqual(pre["m2"]["lock_sha256"], C._sha256(pre["m2"]["lock_file"]))
        for k, p in R.FEATURE_MODULES.items():
            self.assertEqual(pre["feature_modules_sha256"][k], C._sha256(os.path.join(ROOT, p)), k)

    def test_column_sets(self):
        sizes = {k: len(v) for k, v in R.COLUMN_SETS.items()}
        self.assertEqual(sizes, {"165+8": 173, "165+8+11": 184, "93+8": 101, "93+8+11": 112, "8+11": 19})
        for k in ("165+8", "165+8+11"):
            self.assertEqual(R.COLUMN_SETS[k][:93], list(range(93)))     # HybridGCN local block
        self.assertEqual(R.COLUMN_SETS["93+8+11"][93:], list(range(165, 184)))
        for v in R.COLUMN_SETS.values():
            self.assertEqual(len(v), len(set(v)))


class TestData(unittest.TestCase):

    def test_augmented_matrix(self):
        m2pre, _ = C.load_prereg(C.DEFAULT_PREREG)
        aug = R.load_aug(m2pre, FIX, mask_test_labels=True)
        nb = aug.n_base                                   # 166 on the synthetic fixture, 165 on Elliptic
        self.assertEqual(aug.sp_aug.x_scaled.shape[1], nb + 19)
        np.testing.assert_array_equal(aug.sp_aug.x_scaled[:, :nb], aug.base.sp.x_scaled)
        self.assertEqual(int(aug.sp_aug.test_mask.sum()), 0)
        tr = aug.sp_aug.train_node_mask
        extra = aug.sp_aug.x_scaled[tr][:, nb:]
        nonconst = extra.std(0) > 0
        np.testing.assert_allclose(extra.mean(0)[nonconst], 0, atol=1e-4)   # scaler fitted on train nodes


class TestTuneLock(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _tune(self, data_dir, run_id, configs, lane="a"):
        return R.main(["tune", "--data-dir", data_dir, "--out-root", self.tmp, "--run-id", run_id, "--lane", lane,
                       "--configs", *configs, *TINY])

    def test_test_labels_never_influence_tuning(self):
        cfgs = ["RF-184", "MLP-112", "HybridGCN-184"]
        a = self._tune(FIX, "t_orig", cfgs)
        flipped = os.path.join(self.tmp, "fix_flipped")
        self.assertGreater(_flipped_fixture(flipped), 0)
        b = self._tune(flipped, "t_flip", cfgs)
        for c in cfgs:
            ra, rb = _strip(C.read_jsonl(R._trials_path(a, c))), _strip(C.read_jsonl(R._trials_path(b, c)))
            self.assertEqual(len(ra), 4)
            self.assertEqual(ra, rb, c)

    def test_lanes_lock_and_trial_stream(self):
        pre, _ = R.load_prereg(PREREG)
        tuned = [c for c, s in pre["configs"].items() if s.get("tuned")]
        out = self._tune(FIX, "t_lanes", tuned[:3], lane="a")
        self._tune(FIX, "t_lanes", tuned[3:], lane="b")
        with self.assertRaises(SystemExit):                     # same lane twice without --resume
            self._tune(FIX, "t_lanes", tuned[3:], lane="b")
        lock = os.path.join(self.tmp, "lock.json")
        R.main(["lock", "--tune", out, "--lock", lock, "--n-trials", "2", "--allow-overrides"])
        sel = json.load(open(lock, encoding="utf-8"))
        self.assertEqual(sorted(sel["configs"]), sorted(tuned))
        m2pre, _ = C.load_prereg(C.DEFAULT_PREREG)
        for c in tuned:
            fam = R.FAMILY[pre["configs"][c]["kind"]]
            self.assertIn(sel["configs"][c]["hyperparameters"], C.sample_trials(m2pre, fam, 2))
        # tamper with one trial's hyperparameters: lock must refuse
        p = R._trials_path(out, tuned[0])
        rows = C.read_jsonl(p)
        rows[0]["hyperparameters"] = dict(rows[0]["hyperparameters"], n_estimators=7)
        with open(p, "w", encoding="utf-8") as f:
            f.write("\n".join(json.dumps(r) for r in rows) + "\n")
        with self.assertRaises(SystemExit):
            R.main(["lock", "--tune", out, "--lock", lock, "--n-trials", "2", "--allow-overrides"])

    def test_untuned_config_cannot_be_tuned(self):
        with self.assertRaises(SystemExit):
            self._tune(FIX, "t_bad", ["RF-19"])


class TestFinal(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        pre, _ = R.load_prereg(PREREG)
        tuned = [c for c, s in pre["configs"].items() if s.get("tuned")]
        out = R.main(["tune", "--data-dir", FIX, "--out-root", cls.tmp, "--run-id", "tune", "--configs", *tuned, *TINY])
        cls.lock = os.path.join(cls.tmp, "lock.json")
        R.main(["lock", "--tune", out, "--lock", cls.lock, "--n-trials", "2", "--allow-overrides"])
        cls.cfgs = ["RF-184", "MLP-112", "HybridGCN-184", "RF-19"]

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def _final(self, run_id, configs, seeds, lane):
        return R.main(["final", "--data-dir", FIX, "--out-root", self.tmp, "--run-id", run_id, "--lock", self.lock,
                       "--configs", *configs, "--seeds", *map(str, seeds), "--lane", lane, "--max-epochs", "3",
                       "--allow-uncommitted"])

    def test_lanes_equal_single_and_verify(self):
        one = self._final("f_one", self.cfgs, [42, 123], "main")
        split = self._final("f_split", self.cfgs[:2], [42, 123], "a")
        self._final("f_split", self.cfgs[2:], [42, 123], "b")
        for c in self.cfgs:
            for s in (42, 123):
                a = np.load(os.path.join(one, "predictions", f"{c}_seed{s}.npz"))["test_probs"]
                b = np.load(os.path.join(split, "predictions", f"{c}_seed{s}.npz"))["test_probs"]
                np.testing.assert_array_equal(a, b)
        rows = R._read_runs(split)
        self.assertEqual(len(rows), 8)
        self.assertEqual({r["tuned"] for r in rows if r["config"] == "RF-19"}, {False})
        R.main(["verify", "--data-dir", FIX, "--final", one, "--lock", self.lock, "--seed", "42", "--max-epochs", "3",
                "--configs", *self.cfgs])
        v = json.load(open(os.path.join(one, "verify_retrain.json"), encoding="utf-8"))
        self.assertTrue(v["all_identical"])

    def test_stats_pipeline(self):
        """End-to-end stats on the fixture: a temp pre-registration with 2 seeds and fake M2/M3 counterpart
        runs (copies of M8 predictions with noise), so every comparison path is exercised."""
        import yaml
        pre, _ = R.load_prereg(PREREG)
        seeds = [42, 123]
        fin = self._final("f_stats", list(pre["configs"]), seeds, "main")
        rng = np.random.default_rng(0)
        src = {"RF-165": "RF-184", "HybridGCN-165": "HybridGCN-184", "MLP-93": "MLP-112", "RF-93": "RF-19",
               "RF-173": "RF-173T", "HybridGCN-173": "HybridGCN-173T", "MLP-101": "MLP-101T", "RF-8": "RF-19"}
        m8rows = {(r["config"], r["seed"]): r for r in R._read_runs(fin)}
        ext = {}
        for tag, cfgs in (("m2", pre["external_counterparts"]["from_m2"]), ("m3", pre["external_counterparts"]["from_m3"])):
            d = os.path.join(self.tmp, f"fake_{tag}")
            os.makedirs(os.path.join(d, "predictions"))
            shutil.copy(os.path.join(fin, "predictions", "test_index.npz"), os.path.join(d, "predictions"))
            with open(os.path.join(d, "runs.jsonl"), "w", encoding="utf-8") as f:
                for c in cfgs:
                    for sd in seeds:
                        z = np.load(os.path.join(fin, "predictions", f"{src[c]}_seed{sd}.npz"))
                        tp = np.clip(z["test_probs"] + rng.normal(0, 0.05, z["test_probs"].shape), 0, 1)
                        np.savez_compressed(os.path.join(d, "predictions", f"{c}_seed{sd}.npz"), test_probs=tp,
                                            val_probs=z["val_probs"], threshold=z["threshold"])
                        r = dict(m8rows[(src[c], sd)], config=c)
                        f.write(json.dumps(r) + "\n")
            ext[tag] = d
        pre2 = dict(pre, seeds=seeds, frozen_runs=[])
        pre2["external_counterparts"] = dict(pre["external_counterparts"], m2_final_run=ext["m2"], m3_final_run=ext["m3"])
        pp = os.path.join(self.tmp, "prereg_stats.yaml")
        with open(pp, "w", encoding="utf-8") as f:
            yaml.safe_dump(pre2, f, sort_keys=False)
        out = R.main(["stats", "--prereg", pp, "--final", fin, "--out-root", self.tmp, "--run-id", "stats"])
        res = json.load(open(os.path.join(out, "stats.json"), encoding="utf-8"))
        self.assertEqual(len(res["primary"]), 18)            # 9 comparisons x 2 metrics
        self.assertEqual(len(res["decisions"]), 18)
        self.assertEqual({d["family"] for d in res["decisions"]}, {"retune_m3", "motifs_beyond_m3", "overall"})
        self.assertEqual(len(res["secondary"]), 10)
        self.assertTrue(os.path.exists(os.path.join(out, "stats.md")))

    def test_duplicate_rows_across_lanes_rejected(self):
        d = self._final("f_dup", ["RF-19"], [42], "a")
        shutil.copy(os.path.join(d, "runs_a.jsonl"), os.path.join(d, "runs_b.jsonl"))
        with self.assertRaises(SystemExit):
            R._read_runs(d)

    def test_seed_outside_prereg_rejected(self):
        with self.assertRaises(AssertionError):
            self._final("f_badseed", ["RF-19"], [7], "a")


if __name__ == "__main__":
    unittest.main()
