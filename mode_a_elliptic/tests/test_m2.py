"""
mode_a_elliptic/tests/test_m2.py
--------------------------------
Milestone M2 infrastructure tests on the 1,605-node synthetic fixture (tiny budgets, temp dirs):

  * trial sampler: deterministic, trial 0 = M1 defaults, identical trials across a family;
  * tuning never sees test labels: they are masked in memory, and flipping them leaves every tuning
    result and the selection unchanged;
  * final evaluation saves a checkpoint per (config, seed) and the selected epoch (RB-19, RB-22);
  * reload-and-reproduce and retrain-and-reproduce are exact (RB-22);
  * provenance exists before the first model and records failures; --resume completes a run (RB-24);
  * the lock file and pre-registration checks; M2 refuses to write inside a frozen M1 run directory;
  * statistics helpers (average precision = scikit-learn; Holm) and the stats pipeline.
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
from mode_a_elliptic.m2 import final, reproduce, stats, tune  # noqa: E402

FIX = os.path.join(ROOT, "data", "mode_a", "fixtures", "elliptic_synthetic_1605")
PREREG = os.path.join(ROOT, C.DEFAULT_PREREG)
ALL = ["LR-93", "LR-165", "RF-93", "RF-165", "MLP-93", "MLP-165", "SparseGCN-93", "SparseGCN-165",
       "HybridGCN-165", "DirectedHybridGCN-165"]
STRIP = ("seconds", "peak_working_set_mb")


def _tune(out_root, run_id, data_dir=FIX, configs=ALL, extra=()):
    return tune.main(["--data-dir", data_dir, "--out-root", out_root, "--run-id", run_id, "--configs", *configs,
                      "--n-trials", "2", "--max-epochs", "3", "--allow-uncommitted-prereg", *extra])


def _rows(path):
    return [{k: v for k, v in r.items() if k not in STRIP} for r in C.read_jsonl(path)]


class TestSampler(unittest.TestCase):

    def test_trials_deterministic_and_trial0_is_m1(self):
        prereg, _ = C.load_prereg(PREREG)
        for fam in ("neural", "lr", "rf"):
            a, b = C.sample_trials(prereg, fam), C.sample_trials(prereg, fam)
            self.assertEqual(a, b)
            self.assertEqual(len(a), 20)
            self.assertEqual(a[0], prereg["m1_defaults"][fam])
            space = prereg["search_space"][fam]
            for t in a[1:]:
                for k, spec in space.items():
                    if "choice" in spec:
                        self.assertIn(t[k], spec["choice"])
                    else:
                        lo, hi = spec["loguniform"]
                        self.assertTrue(lo <= t[k] <= hi)
        self.assertEqual(prereg["configs"], ALL)

    def test_masked_data_has_no_test_labels(self):
        prereg, _ = C.load_prereg(PREREG)
        d = C.load_data(prereg, FIX, mask_test_labels=True)
        self.assertEqual(int(d.sp.test_mask.sum()), 0)
        self.assertTrue(np.all(d.ds.labels[d.sp.test_node_mask] == -1))
        full = C.load_data(prereg, FIX, mask_test_labels=False)
        np.testing.assert_array_equal(d.ds.labels[~d.sp.test_node_mask], full.ds.labels[~full.sp.test_node_mask])
        np.testing.assert_array_equal(d.sp.x_scaled, full.sp.x_scaled)


class TestTuningIgnoresTestLabels(unittest.TestCase):

    def test_flipping_test_labels_changes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            flipped = os.path.join(tmp, "fix_flipped")
            shutil.copytree(FIX, flipped)
            feats = pd.read_csv(os.path.join(FIX, "elliptic_txs_features.csv"), header=None, usecols=[0, 1])
            ts = dict(zip(feats[0], feats[1]))
            cl = pd.read_csv(os.path.join(FIX, "elliptic_txs_classes.csv"))
            is_test = cl.iloc[:, 0].map(ts).between(35, 49)
            col = cl.columns[1]
            lab = cl[col].astype(str)
            cl.loc[is_test & (lab == "1"), col] = "2"
            cl.loc[is_test & (lab == "2"), col] = "1"
            self.assertGreater(int((is_test & lab.isin(["1", "2"])).sum()), 0)
            cl.to_csv(os.path.join(flipped, "elliptic_txs_classes.csv"), index=False)
            cfgs = ["LR-165", "RF-93", "MLP-93", "SparseGCN-93", "HybridGCN-165", "DirectedHybridGCN-165"]
            a = _tune(tmp, "a", FIX, cfgs)
            b = _tune(tmp, "b", flipped, cfgs)
            self.assertEqual(_rows(os.path.join(a, "trials.jsonl")), _rows(os.path.join(b, "trials.jsonl")))
            sa = json.load(open(os.path.join(a, "selected_configs.json"), encoding="utf-8"))
            sb = json.load(open(os.path.join(b, "selected_configs.json"), encoding="utf-8"))
            self.assertEqual(sa["configs"], sb["configs"])
            for r in C.read_jsonl(os.path.join(a, "trials.jsonl")):
                self.assertNotIn("f1", r)          # no test metric is ever computed
                self.assertNotIn("pr_auc", r)


class TestFinalCheckpointsReproduce(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        t = _tune(cls.tmp, "tune")
        cls.lock = os.path.join(cls.tmp, "lock.json")
        shutil.copyfile(os.path.join(t, "selected_configs.json"), cls.lock)
        cls.out = final.main(["--data-dir", FIX, "--out-root", cls.tmp, "--run-id", "final", "--lock", cls.lock,
                              "--seeds", "1", "2", "--max-epochs", "3", "--allow-uncommitted"])

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_runs_checkpoints_and_epochs(self):
        runs = C.read_jsonl(os.path.join(self.out, "runs.jsonl"))
        self.assertEqual(len(runs), 2 * len(ALL))
        for r in runs:
            self.assertTrue(os.path.isfile(os.path.join(self.out, r["checkpoint"])), r["checkpoint"])
            tr = r["training"]
            if r["config"].split("-")[0] in ("LR", "RF"):
                self.assertIsNone(tr["best_epoch"])
            else:
                self.assertTrue(1 <= tr["best_epoch"] <= tr["epochs_run"] <= tr["max_epochs"] == 3)
                self.assertEqual(tr["stopped_early"], tr["epochs_run"] < 3)
            self.assertIn("f1", r["metrics"])
        self.assertTrue(os.path.isfile(os.path.join(self.out, "checkpoints", "MANIFEST.sha256")))
        prov = json.load(open(os.path.join(self.out, "provenance.json"), encoding="utf-8"))
        self.assertEqual(prov["status"], "completed")
        self.assertFalse(prov["test_labels_masked"])
        with self.assertRaises(SystemExit):  # never overwrites a run directory
            final.main(["--data-dir", FIX, "--out-root", self.tmp, "--run-id", "final", "--lock", self.lock,
                        "--seeds", "1", "--allow-uncommitted"])

    def test_reload_reproduces_exactly(self):
        prereg, _ = C.load_prereg(PREREG)
        rep = reproduce.do_reload(self.out, C.load_data(prereg, FIX))
        self.assertEqual(rep["n_checkpoints"], 2 * len(ALL))
        self.assertTrue(rep["all_identical"], [r for r in rep["rows"] if not r["test"]["identical"]])

    def test_retrain_reproduces_exactly(self):
        prereg, _ = C.load_prereg(PREREG)
        rep = reproduce.do_retrain(self.out, C.load_data(prereg, FIX), prereg, None)
        self.assertTrue(rep["all_identical"], [r for r in rep["rows"] if not r["test"]["identical"]])

    def test_stats_pipeline(self):
        out = stats.main(["--final", self.out, "--data-dir", FIX, "--n-boot", "20", "--out-root", self.tmp,
                          "--run-id", "stats", "--m1-dir", os.path.join(self.tmp, "no_m1")])
        res = json.load(open(os.path.join(out, "stats.json"), encoding="utf-8"))
        self.assertEqual(len(res["primary"]), 4 * 2)
        self.assertTrue(os.path.isfile(os.path.join(out, "stats.md")))


class TestLockAndFrozen(unittest.TestCase):

    def test_lock_must_match_prereg_and_be_committed(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "lock.json")
            json.dump({"preregistration_sha256": "0" * 64, "configs": {}}, open(p, "w"))
            with self.assertRaises(SystemExit):
                final.verify_lock(p, "f" * 64, require_git=False)
            with self.assertRaises(SystemExit):  # outside the repository = not committed
                final.verify_lock(p, "0" * 64, require_git=True)
            self.assertFalse(C.git_committed_unchanged(p))

    def test_refuses_frozen_m1_directory(self):
        prereg, _ = C.load_prereg(PREREG)
        frozen = os.path.join(ROOT, prereg["frozen_runs"][0])
        for path in (frozen, os.path.join(frozen, "sub")):
            with self.assertRaises(SystemExit):
                C.assert_not_frozen(path, prereg)
        C.assert_not_frozen(os.path.join(ROOT, "outputs", "mode_a", "runs", "m2_x"), prereg)
        with self.assertRaises(SystemExit):
            tune.main(["--data-dir", FIX, "--out-root", os.path.dirname(frozen), "--run-id", os.path.basename(frozen),
                       "--resume", "--allow-uncommitted-prereg", "--n-trials", "1", "--configs", "LR-93"])


class TestProvenanceOnFailure(unittest.TestCase):

    def test_provenance_before_first_model_and_resume(self):
        real = C.run_config
        calls = {"n": 0}

        def flaky(*a, **k):
            calls["n"] += 1
            if calls["n"] == 2:
                raise RuntimeError("simulated crash")
            return real(*a, **k)

        with tempfile.TemporaryDirectory() as tmp:
            C.run_config = flaky
            try:
                with self.assertRaises(RuntimeError):
                    _tune(tmp, "r", configs=["LR-93"])
            finally:
                C.run_config = real
            out = os.path.join(tmp, "r")
            prov = json.load(open(os.path.join(out, "provenance.json"), encoding="utf-8"))
            self.assertEqual(prov["status"], "failed")
            self.assertIn("simulated crash", prov["error"])
            self.assertIn("dataset_sha256", prov)
            self.assertEqual(len(C.read_jsonl(os.path.join(out, "trials.jsonl"))), 1)
            _tune(tmp, "r", configs=["LR-93"], extra=("--resume",))
            prov = json.load(open(os.path.join(out, "provenance.json"), encoding="utf-8"))
            self.assertEqual(prov["status"], "completed")
            self.assertEqual(len(C.read_jsonl(os.path.join(out, "trials.jsonl"))), 2 * 2)


class TestStatsHelpers(unittest.TestCase):

    def test_average_precision_matches_sklearn(self):
        from sklearn.metrics import average_precision_score
        rng = np.random.default_rng(0)
        for _ in range(20):
            y = (rng.random(500) < 0.1).astype(int)
            y[0] = 1
            p = np.round(rng.random(500), 2)  # many ties
            self.assertAlmostEqual(stats.average_precision(y, p), average_precision_score(y, p), places=12)

    def test_holm(self):
        np.testing.assert_allclose(stats.holm([0.01, 0.04, 0.03, 0.2]), [0.04, 0.09, 0.09, 0.2])

    def test_f1_at(self):
        y = np.array([1, 1, 0, 0])
        self.assertAlmostEqual(stats.f1_at(y, np.array([0.9, 0.2, 0.8, 0.1]), 0.5), 0.5)


if __name__ == "__main__":
    unittest.main()
