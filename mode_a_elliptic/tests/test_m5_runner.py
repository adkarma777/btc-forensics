"""M5 runner safeguards for tuning split across machines (no training, no data)."""
import types

import pytest

from mode_a_elliptic.m5 import run as R


def _row(cfg, trial, seed, val):
    return {"config": cfg, "trial": trial, "seed": seed, "val_pr_auc": val, "val_f1": 0.5, "best_epoch": 10,
            "n_params": 100, "hp": {"lr": 0.01}}


def test_select_picks_best_mean_and_counts_complete_trials():
    rows = [_row("V", 0, 1, 0.8), _row("V", 0, 2, 0.8), _row("V", 1, 1, 0.9), _row("V", 1, 2, 0.9), _row("V", 2, 1, 0.99)]
    s = R.select(rows, "V", 2)
    assert s["trial"] == 1 and s["n_trials_complete"] == 2      # trial 2 has one seed only -> ignored


def test_select_refuses_duplicate_rows():
    rows = [_row("V", 0, 1, 0.8), _row("V", 0, 2, 0.8), _row("V", 0, 2, 0.81)]
    with pytest.raises(SystemExit, match="duplicate"):
        R.select(rows, "V", 2)


def test_require_complete():
    pre = {"tuning": {"n_trials": 12}}
    strict = types.SimpleNamespace(allow_uncommitted=False)
    R._require_complete({"V": {"n_trials_complete": 12}}, pre, strict)
    with pytest.raises(SystemExit, match="incomplete"):
        R._require_complete({"V": {"n_trials_complete": 11}}, pre, strict)
    R._require_complete({"V": {"n_trials_complete": 2}}, pre, types.SimpleNamespace(allow_uncommitted=True))


def test_seeds_option_parses_and_does_not_shadow_seed():
    called = {}
    orig = R.cmd_final
    R.cmd_final = lambda a: called.setdefault("a", a)
    try:
        R.main(["final", "--run-id", "x", "--seeds", "42", "17"])
    finally:
        R.cmd_final = orig
    assert called["a"].seeds == [42, 17] and called["a"].seed is None


def test_trial_indices_option_parses():
    p_args = ["tune", "--run-id", "x", "--trial-indices", "0", "3", "5"]
    called = {}
    orig = R.cmd_tune
    R.cmd_tune = lambda a: called.setdefault("a", a)
    try:
        R.main(p_args)
    finally:
        R.cmd_tune = orig
    assert called["a"].trial_indices == [0, 3, 5]
