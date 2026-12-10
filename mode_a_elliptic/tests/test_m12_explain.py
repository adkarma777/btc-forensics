"""
mode_a_elliptic/tests/test_m12_explain.py
-----------------------------------------
M12 Phase 6 explainability (descriptive): column groups address the pattern column and exactly its four
neighbour aggregates; end-to-end smoke run on the synthetic fixture (importance + case studies written,
the checkpoint reproduces its saved test probabilities, case subgraphs are causal).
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

from mode_a_elliptic.m12 import explain as E  # noqa: E402
from mode_a_elliptic.m12 import run as R  # noqa: E402
from mode_a_elliptic.neighbour_features import neighbour_feature_names  # noqa: E402
from mode_a_elliptic.tests.test_m9 import FIX, _address_dir  # noqa: E402
from mode_a_elliptic.tests.test_m12 import _fast_prereg  # noqa: E402


class TestGroups(unittest.TestCase):

    def test_pattern_group_columns(self):
        ret = ["fwd_1to1", "fwd_chain_len", "fan_out"]
        width = E.N_C51 + E.N_FLAGS + E.N_TAINT + len(ret)
        base = [f"c{j}" for j in range(width)]
        names = neighbour_feature_names(base)
        g = E._groups(ret, width)
        j = E.N_C51 + E.N_FLAGS + E.N_TAINT + 1                       # fwd_chain_len
        self.assertEqual(sorted(names[i] for i in g["pattern:fwd_chain_len"]),
                         sorted([f"c{j}"] + [f"{k}_c{j}" for k in ("pred_mean", "pred_max", "succ_mean", "succ_max")]))
        self.assertEqual(len(g["block:all_patterns"]), 5 * len(ret))
        self.assertEqual(len(g["block:forwarding_group"]), 5 * 2)
        self.assertEqual(len(g["block:taint"]), 5 * E.N_TAINT)


class TestSmoke(unittest.TestCase):

    def test_fixture(self):
        tmp = tempfile.mkdtemp()
        try:
            addr = _address_dir(os.path.join(tmp, "addr"))
            pre = _fast_prereg(os.path.join(tmp, "fast.yaml"))
            common = ["--data-dir", FIX, "--address-dir", addr, "--out-root", os.path.join(tmp, "runs"), "--prereg", pre,
                      "--allow-uncommitted"]
            tdir = R.main(["tune", "--run-id", "t", "--n-trials", "1", "--configs", "HGB-C51AbTN-R", "HGB-C51AbTNP",
                           "HGB-C51AbTNF", "HGB-C51AbNP", *common])
            lock = os.path.join(tmp, "lock.json")
            R.main(["lock", "--tune", tdir, "--lock", lock, "--n-trials", "1", "--prereg", pre])
            fdir = R.main(["final", "--lock", lock, "--seeds", "42", "--configs", "HGB-C51AbTNP", "--run-id", "f", *common])
            out = E.main(["--final", fdir, "--run-id", "ex", "--n-repeats", "2", "--n-cases", "3", *common])
            with open(os.path.join(out, "explain.json"), encoding="utf-8") as f:
                res = json.load(f)
            self.assertEqual(res["checkpoint_reproduces_saved_test_probs_max_abs_diff"], 0.0)
            self.assertIn("pattern:fwd_1to1", res["importance_val_ts31_34"])
            for c in res["cases"]:
                with open(os.path.join(out, c["subgraph"]), encoding="utf-8") as f:
                    sub = json.load(f)
                self.assertTrue(all(n["timestep"] <= c["timestep"] for n in sub["nodes"] if n["type"] == "tx"))
                self.assertTrue(all(n["label"] != "licit" and n["label"] != "illicit" or n["timestep"] <= 34 or n["is_case"]
                                    for n in sub["nodes"] if n["type"] == "tx"))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
