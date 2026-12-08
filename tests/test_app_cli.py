"""
tests/test_app_cli.py
---------------------
Unified CLI tests (migration Phase 4). No model is trained: training entry points are replaced
by mocks wherever a command would otherwise train.

  * app/main.py statically imports neither mode; each mode's commands target only that mode.
  * Overview / mode / command help works; --help never runs commands without an option parser.
  * Selecting a Mode A command imports no Mode B module (and vice versa), measured with
    `python -X importtime` in a fresh interpreter.
  * The single-mode entry points (mode_a_elliptic.train, mode_b_bitcoin.experimental.train_npz)
    make exactly the same calls and write the same files as the legacy train_hybrid_gnn.py CLI.
"""

from __future__ import annotations

import ast
import contextlib
import io
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

FAKE_SUMMARY = {"Fake Model": {"f1_mean": 0.5, "f1_std": 0.1, "precision_mean": 0.4, "precision_std": 0.0,
                               "recall_mean": 0.6, "recall_std": 0.0, "pr_auc_mean": 0.7, "pr_auc_std": 0.0,
                               "roc_auc_mean": 0.8, "roc_auc_std": 0.0, "macro_f1_mean": 0.5, "macro_f1_std": 0.0, "runs": []}}


def _run(*args):
    return subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True, text=True, timeout=300)


class TestAppStructure(unittest.TestCase):

    def test_app_imports_no_mode_statically(self):
        tree = ast.parse((ROOT / "app" / "main.py").read_text(encoding="utf-8"))
        mods = [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
        mods += [n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module]
        self.assertFalse([m for m in mods if m.split(".")[0] in {"mode_a_elliptic", "mode_b_bitcoin"}], mods)

    def test_commands_target_their_own_mode(self):
        from app.main import MODES
        for cmd in MODES["mode-a"]["commands"].values():
            self.assertTrue(cmd.module.startswith("mode_a_elliptic."), cmd.module)
        for cmd in MODES["mode-b"]["commands"].values():
            self.assertTrue(cmd.module.startswith("mode_b_bitcoin."), cmd.module)


class TestAppHelpAndIsolation(unittest.TestCase):

    def test_help_screens(self):
        for args in ([], ["--help"], ["mode-a"], ["mode-b"], ["mode-a", "--help"], ["mode-b", "--help"]):
            r = _run("-m", "app.main", *args)
            self.assertEqual(r.returncode, 0, (args, r.stderr))
        self.assertIn("mode-a", _run("-m", "app.main").stdout)

    def test_unknown_mode_and_command(self):
        self.assertEqual(_run("-m", "app.main", "mode-z").returncode, 2)
        self.assertEqual(_run("-m", "app.main", "mode-a", "nope").returncode, 2)

    def test_help_never_runs_parserless_commands(self):
        for name in ("audit-data", "verify-leakage", "verify-acceptance"):
            r = _run("-m", "app.main", "mode-a", name, "--help")
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("does not run it", r.stdout)

    def test_mode_selection_does_not_import_other_mode(self):
        cases = [(["mode-a", "train", "--help"], "mode_b_bitcoin"), (["mode-a", "integrate", "--help"], "mode_b_bitcoin"),
                 (["mode-b", "analyze", "--help"], "mode_a_elliptic"), (["mode-b", "train-npz", "--help"], "mode_a_elliptic")]
        for args, forbidden in cases:
            r = _run("-X", "importtime", "-m", "app.main", *args)
            self.assertEqual(r.returncode, 0, (args, r.stderr[-500:]))
            self.assertIn("usage", r.stdout.lower(), args)
            leaked = [ln for ln in r.stderr.splitlines() if forbidden in ln]
            self.assertEqual(leaked, [], f"{args} imported {forbidden}: {leaked[:3]}")
            self.assertNotIn("train_hybrid_gnn", r.stderr, args)


class TestEntryPointEquivalence(unittest.TestCase):
    """New single-mode CLIs vs the legacy dual-mode CLI, with training mocked out."""

    def test_mode_a_train_matches_legacy_elliptic_branch(self):
        import mode_a_elliptic.train as new
        import train_hybrid_gnn as legacy
        outputs = {}
        for label, call in (("legacy", lambda a: (mock.patch.object(sys, "argv", ["train_hybrid_gnn.py", "--elliptic"] + a), legacy.main)),
                            ("new", lambda a: (contextlib.nullcontext(), lambda: new.main(a)))):
            with tempfile.TemporaryDirectory() as tmp:
                args = ["--epochs", "3", "--lr", "0.01", "--seeds", "7", "8",
                        "--latex", os.path.join(tmp, "t.tex"), "--json", os.path.join(tmp, "r.json"), "--preds", os.path.join(tmp, "p.json")]
                target = legacy if label == "legacy" else new
                with mock.patch.object(target, "run_all_baselines", return_value=FAKE_SUMMARY) as fake, \
                        contextlib.redirect_stdout(io.StringIO()) as out:
                    ctx, fn = call(args)
                    with ctx:
                        fn()
                cfg = fake.call_args.args[0]
                outputs[label] = {
                    "kwargs": {k: (v.replace(tmp, "<tmp>") if isinstance(v, str) else v) for k, v in fake.call_args.kwargs.items()},
                    "cfg": (cfg.model.__dict__, cfg.temporal_split.__dict__, cfg.evaluation.__dict__, cfg.dataset.__dict__, cfg.paths.__dict__),
                    "tex": pathlib.Path(tmp, "t.tex").read_text(encoding="utf-8"),
                    "json": json.loads(pathlib.Path(tmp, "r.json").read_text(encoding="utf-8")),
                    "stdout": out.getvalue(),
                }
        self.assertEqual(outputs["legacy"], outputs["new"])

    def test_mode_b_train_npz_matches_legacy_npz_branch(self):
        import mode_b_bitcoin.experimental.train_npz as new
        import train_hybrid_gnn as legacy
        calls = {}
        for label in ("legacy", "new"):
            target = legacy if label == "legacy" else new
            with mock.patch.object(target, "train_from_npz", return_value=FAKE_SUMMARY) as fake, \
                    contextlib.redirect_stdout(io.StringIO()) as out:
                if label == "legacy":
                    with mock.patch.object(sys, "argv", ["train_hybrid_gnn.py", "--npz", "x.npz", "--epochs", "5"]):
                        legacy.main()
                else:
                    new.main(["--npz", "x.npz", "--epochs", "5"])
            calls[label] = (fake.call_args.args, fake.call_args.kwargs, out.getvalue())
        self.assertEqual(calls["legacy"], calls["new"])
        self.assertTrue(calls["new"][1]["out_json"].startswith("outputs/mode_b/"))


if __name__ == "__main__":
    unittest.main()
