"""
mode_a_elliptic/m2/tune.py
--------------------------
Milestone M2.2: validation-only hyperparameter tuning with an equal budget for every configuration.

  * Test labels are removed before anything runs: the dataset copy given to every runner has all
    ts 35-49 labels set to -1, and the runners are called with evaluate_test=False.
  * Every configuration gets the same pre-registered trials (trial 0 = M1 defaults), each run on the
    same tuning seeds; the selection metric is the mean validation PR-AUC (ties: fewer parameters,
    then lower trial index).
  * Results are appended to trials.jsonl after every run; `--resume` continues an interrupted run
    with the same pre-registration.
  * Output: outputs/mode_a/runs/m2_tune_<id>/ {provenance.json, trials.jsonl, selected_configs.json,
    tuning_summary.md}. The selection must then be copied to the committed lock file before any
    test evaluation (see final.py).

Usage:
  python -m app.main mode-a m2-tune --run-id m2_tune_20261115
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import time
from typing import Any, Dict, List, Optional

import numpy as np

from mode_a_elliptic.m2 import common as C


def _key(r: Dict[str, Any]) -> tuple:
    return (r["config"], int(r["trial"]), int(r["seed"]))


def select(trials: List[Dict[str, Any]], configs: List[str], n_trials: int, tuning_seeds: List[int],
           prereg_sha: str, run_id: str) -> Dict[str, Any]:
    """Pick one trial per configuration: max mean val PR-AUC over tuning seeds; ties -> fewer params, lower trial."""
    out: Dict[str, Any] = {"preregistration_sha256": prereg_sha, "tune_run_id": run_id, "selection_metric": "val_pr_auc",
                           "tie_break": ["fewer_params", "lower_trial_index"], "configs": {}}
    for cfg in configs:
        rows = [r for r in trials if r["config"] == cfg]
        cands = []
        for t in range(n_trials):
            rs = [r for r in rows if int(r["trial"]) == t]
            if sorted(int(r["seed"]) for r in rs) != sorted(tuning_seeds):
                raise RuntimeError(f"{cfg} trial {t}: incomplete ({len(rs)} of {len(tuning_seeds)} seeds)")
            vals = [r["val_pr_auc"] for r in rs]
            if any(v is None for v in vals):
                raise RuntimeError(f"{cfg} trial {t}: undefined validation PR-AUC")
            cands.append({"trial": t, "hyperparameters": rs[0]["hyperparameters"], "mean_val_pr_auc": float(np.mean(vals)),
                          "val_pr_auc_per_seed": {str(r["seed"]): r["val_pr_auc"] for r in rs},
                          "mean_val_f1": float(np.mean([r["val_f1"] for r in rs])),
                          "n_params": int(max(r["n_params"] for r in rs)),
                          "mean_best_epoch": None if rs[0].get("best_epoch") is None else float(np.mean([r["best_epoch"] for r in rs]))})
        best = sorted(cands, key=lambda c: (-c["mean_val_pr_auc"], c["n_params"], c["trial"]))[0]
        default = cands[0]
        out["configs"][cfg] = {**best, "m1_default_mean_val_pr_auc": default["mean_val_pr_auc"],
                               "n_trials_evaluated": len(cands),
                               "rank_of_m1_default": 1 + sorted(cands, key=lambda c: (-c["mean_val_pr_auc"], c["n_params"], c["trial"])).index(default)}
    return out


def _summary_md(sel: Dict[str, Any], trials: List[Dict[str, Any]]) -> str:
    L = [f"# M2 tuning: run `{sel['tune_run_id']}`", "",
         "Validation split only (ts 31-34); test labels masked. Selection = mean validation PR-AUC over the tuning seeds.", "",
         "| Config | Selected trial | Mean val PR-AUC (selected) | Mean val PR-AUC (M1 default, trial 0) | Rank of M1 default | Params | Mean best epoch | Hyperparameters |",
         "|---|---|---|---|---|---|---|---|"]
    for cfg, s in sel["configs"].items():
        hp = ", ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}" for k, v in s["hyperparameters"].items())
        be = "n/a" if s["mean_best_epoch"] is None else f"{s['mean_best_epoch']:.1f}"
        L.append(f"| {cfg} | {s['trial']} | {s['mean_val_pr_auc']:.4f} | {s['m1_default_mean_val_pr_auc']:.4f} | "
                 f"{s['rank_of_m1_default']}/{s['n_trials_evaluated']} | {s['n_params']:,} | {be} | {hp} |")
    secs: Dict[str, float] = {}
    for r in trials:
        secs[r["config"]] = secs.get(r["config"], 0.0) + float(r["seconds"])
    L += ["", "## Tuning compute (wall seconds, all trials and seeds)", "", "| Config | Seconds |", "|---|---|"]
    L += [f"| {c} | {s:,.0f} |" for c, s in secs.items()]
    return "\n".join(L) + "\n"


def main(argv: Optional[List[str]] = None) -> str:
    p = argparse.ArgumentParser(description="M2 validation-only hyperparameter tuning (test labels masked).")
    p.add_argument("--prereg", default=C.DEFAULT_PREREG)
    p.add_argument("--data-dir", default=None, help="Override the dataset directory (fixture for tests)")
    p.add_argument("--out-root", default="outputs/mode_a/runs")
    p.add_argument("--run-id", default=None)
    p.add_argument("--resume", action="store_true", help="Continue an interrupted run in an existing directory")
    p.add_argument("--configs", nargs="+", default=None, help="TESTS ONLY: subset of configurations")
    p.add_argument("--n-trials", type=int, default=None, help="TESTS ONLY: override the pre-registered budget")
    p.add_argument("--max-epochs", type=int, default=None, help="TESTS ONLY: override max epochs")
    p.add_argument("--allow-uncommitted-prereg", action="store_true", help="TESTS ONLY")
    args = p.parse_args(argv)

    prereg, prereg_sha = C.load_prereg(args.prereg)
    if not args.allow_uncommitted_prereg and not C.git_committed_unchanged(args.prereg):
        raise SystemExit(f"{args.prereg} must be committed (and unchanged) before tuning starts")
    overridden = any(v is not None for v in (args.configs, args.n_trials, args.max_epochs))
    configs = args.configs or list(prereg["configs"])
    n_trials = args.n_trials or int(prereg["tuning"]["n_trials"])
    max_epochs = args.max_epochs or int(prereg["protocol"]["max_epochs"])
    tuning_seeds = [int(s) for s in prereg["tuning"]["tuning_seeds"]]
    C.set_threads(prereg)

    run_id = args.run_id or "m2_tune_" + _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    out = os.path.join(args.out_root, run_id)
    C.assert_not_frozen(out, prereg)
    prov_path = os.path.join(out, "provenance.json")
    if os.path.exists(out):
        if not args.resume:
            raise SystemExit(f"refusing to overwrite existing run directory {out} (use --resume)")
        with open(prov_path, encoding="utf-8") as f:
            old = json.load(f)
        if old["preregistration_sha256"] != prereg_sha:
            raise SystemExit("cannot resume: the pre-registration changed")
    else:
        os.makedirs(out)

    data = C.load_data(prereg, args.data_dir, mask_test_labels=True)
    prov = C.base_provenance("m2-tune", run_id, args.prereg, prereg_sha, data, argv)
    prov.update(configs=configs, n_trials=n_trials, max_epochs=max_epochs, tuning_seeds=tuning_seeds,
                test_overrides_used=overridden, resumed=bool(args.resume))
    C.write_json(prov_path, prov)  # RB-24: provenance before the first model

    trials_path = os.path.join(out, "trials.jsonl")
    done = {_key(r) for r in C.read_jsonl(trials_path)}
    t_start = time.time()
    try:
        for cfg in configs:
            family = C.CONFIGS[cfg][0]
            for t, hp in enumerate(C.sample_trials(prereg, family, n_trials)):
                for seed in tuning_seeds:
                    if (cfg, t, seed) in done:
                        continue
                    t0 = time.time()
                    metrics, rec = C.run_config(cfg, hp, data, seed, max_epochs, evaluate_test=False)
                    assert metrics.get("test_evaluated") is False
                    row = {"config": cfg, "trial": t, "seed": seed, "hyperparameters": hp,
                           "seconds": round(time.time() - t0, 2), "peak_working_set_mb": C.peak_working_set_mb(),
                           **C.training_info(rec)}
                    C.append_jsonl(trials_path, row)
                    print(f"[m2-tune] {cfg:22s} trial {t:2d} seed {seed}: val PR-AUC={row['val_pr_auc']:.4f} "
                          f"val F1={row['val_f1']:.4f} best_epoch={row.get('best_epoch')} ({row['seconds']:.0f}s)", flush=True)
        trials = [r for r in C.read_jsonl(trials_path) if r["config"] in configs]
        sel = select(trials, configs, n_trials, tuning_seeds, prereg_sha, run_id)
        sel["test_overrides_used"] = overridden
        C.write_json(os.path.join(out, "selected_configs.json"), sel)
        with open(os.path.join(out, "tuning_summary.md"), "w", encoding="utf-8") as f:
            f.write(_summary_md(sel, trials))
        prov.update(status="completed", finished=_dt.datetime.now().isoformat(timespec="seconds"),
                    wall_seconds_this_session=round(time.time() - t_start, 1))
        C.write_json(prov_path, prov)
    except BaseException as exc:
        prov.update(status="failed", error=f"{type(exc).__name__}: {exc}", failed_at=_dt.datetime.now().isoformat(timespec="seconds"))
        C.write_json(prov_path, prov)
        raise
    print(f"[m2-tune] done -> {out}", flush=True)
    return out


if __name__ == "__main__":
    main()
