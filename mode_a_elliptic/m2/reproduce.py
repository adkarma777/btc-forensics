"""
mode_a_elliptic/m2/reproduce.py
-------------------------------
Milestone M2.4: reproducibility on the real data (RB-22, RB-11).

  reload   Reload EVERY checkpoint of an M2 final run, re-score it causally and compare with the saved
           test/validation probabilities and threshold (exact equality expected).
  retrain  Retrain one seed per configuration from scratch with the locked hyperparameters and compare
           with the saved predictions bit for bit (differences are reported, not hidden).
  m1       Re-run the M1 grid (default settings, current code) for one seed and compare with the frozen
           M1 predictions (stored as float32). Shows that M1 is reproducible from code and that the M2
           runner refactor did not change M1 behaviour. Reads the M1 directory; never writes to it.

Each mode writes a report to a NEW directory outputs/mode_a/runs/<run-id>/.

Usage:
  python -m app.main mode-a m2-reproduce reload  --final outputs/mode_a/runs/m2_final_20261115
  python -m app.main mode-a m2-reproduce retrain --final outputs/mode_a/runs/m2_final_20261115
  python -m app.main mode-a m2-reproduce m1      --seed 42
"""

from __future__ import annotations

import argparse
import datetime as _dt
import glob
import json
import os
import time
from typing import Any, Dict, List, Optional

import joblib
import numpy as np

from mode_a_elliptic.m2 import checkpoints as K
from mode_a_elliptic.m2 import common as C


def _cmp(a: np.ndarray, b: np.ndarray) -> Dict[str, Any]:
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return {"n": int(a.size), "identical": bool(a.shape == b.shape and np.array_equal(a, b)),
            "max_abs_diff": float(np.max(np.abs(a - b))) if a.size and a.shape == b.shape else None}


def _runs(final_dir: str) -> List[Dict[str, Any]]:
    return C.read_jsonl(os.path.join(final_dir, "runs.jsonl"))


def do_reload(final_dir: str, data: C.Data) -> Dict[str, Any]:
    scaler = joblib.load(os.path.join(final_dir, "scaler.joblib"))
    scaler_same = bool(np.array_equal(scaler.mean_, data.sp.scaler.mean_) and np.array_equal(scaler.scale_, data.sp.scaler.scale_))
    x = scaler.transform(data.ds.features).astype(np.float32)  # inference uses the SAVED scaler
    graph_cache: Dict[Optional[str], Any] = {}
    rows = []
    for r in _runs(final_dir):
        ck = K.load_checkpoint(os.path.join(final_dir, r["checkpoint"]))
        g = ck.get("graph")
        if ck["kind"] == "torch" and g not in graph_cache:
            graph_cache[g] = K._graphs(data, g)
        s = K.score_checkpoint(ck, data, x_scaled=x, graphs=graph_cache.get(g))
        saved = np.load(os.path.join(final_dir, "predictions", f"{r['config']}_seed{r['seed']}.npz"))
        rows.append({"config": r["config"], "seed": r["seed"], "test": _cmp(s["test_probs"], saved["test_probs"]),
                     "val": _cmp(s["val_probs"], saved["val_probs"]),
                     "threshold_identical": bool(s["threshold"] == float(saved["threshold"]) == float(ck["threshold"])),
                     "metrics_threshold_identical": bool(float(r["metrics"]["threshold"]) == s["threshold"])})
    ok = scaler_same and all(x["test"]["identical"] and x["val"]["identical"] and x["threshold_identical"] for x in rows)
    return {"mode": "reload", "final_dir": final_dir, "n_checkpoints": len(rows), "scaler_identical_to_refit": scaler_same,
            "all_identical": ok, "rows": rows}


def do_retrain(final_dir: str, data: C.Data, prereg: Dict[str, Any], seed: Optional[int]) -> Dict[str, Any]:
    with open(os.path.join(final_dir, "provenance.json"), encoding="utf-8") as f:
        prov = json.load(f)
    hps = prov["selected_hyperparameters"]
    seed = seed if seed is not None else int(prov["seeds"][0])
    rows = []
    for cfg in prov["configs"]:
        t0 = time.time()
        metrics, rec = C.run_config(cfg, hps[cfg], data, seed, int(prov["max_epochs"]), evaluate_test=True)
        saved = np.load(os.path.join(final_dir, "predictions", f"{cfg}_seed{seed}.npz"))
        test = np.asarray(rec["test_probs"], dtype=np.float64)
        rows.append({"config": cfg, "seed": seed, "test": _cmp(test, saved["test_probs"]),
                     "val": _cmp(rec["val_probs"], saved["val_probs"]),
                     "threshold_identical": bool(rec["threshold"] == float(saved["threshold"])),
                     "best_epoch": rec.get("best_epoch"), "seconds": round(time.time() - t0, 1)})
        print(f"[m2-reproduce] retrain {cfg:22s} seed {seed}: identical={rows[-1]['test']['identical']} "
              f"max|d|={rows[-1]['test']['max_abs_diff']}", flush=True)
    return {"mode": "retrain", "final_dir": final_dir, "seed": seed,
            "all_identical": all(x["test"]["identical"] and x["val"]["identical"] and x["threshold_identical"] for x in rows),
            "rows": rows}


def do_m1(m1_dir: str, data_dir: Optional[str], seed: int) -> Dict[str, Any]:
    from mode_a_elliptic import experiment_grid as G
    from mode_a_elliptic.config import AppConfig
    cfg = AppConfig.from_yaml(os.path.join(m1_dir, "config.yaml"))
    with open(os.path.join(m1_dir, "provenance.json"), encoding="utf-8") as f:
        m1prov = json.load(f)
    with open(os.path.join(m1_dir, "runs.json"), encoding="utf-8") as f:
        m1runs = json.load(f)
    saved = np.load(os.path.join(m1_dir, f"predictions_seed{seed}.npz"))
    prereg, _ = C.load_prereg()
    data = C.load_data(prereg, data_dir, mask_test_labels=False)
    rows = []
    for name, fn in G._model_table(int(m1prov["epochs"]), float(m1prov["lr"])):
        t0 = time.time()
        metrics, y_true, y_prob = G._capture_test_probs(lambda: fn(data.ds, data.sp, data.sp93, seed))
        old = next(r for r in m1runs if r["model"] == name and int(r["seed"]) == seed)["metrics"]
        rows.append({"model": name, "seed": seed,
                     "test_probs_float32": _cmp(y_prob.astype(np.float32), saved[name.replace("-", "_")]),
                     "labels_identical": bool(np.array_equal(y_true, saved["y_true"])),
                     "threshold_identical": bool(metrics["threshold"] == old["threshold"]),
                     "metrics_identical": all(metrics[k] == old[k] for k in ("f1", "precision", "recall", "pr_auc", "roc_auc")),
                     "seconds": round(time.time() - t0, 1)})
        print(f"[m2-reproduce] m1 {name:22s} seed {seed}: probs identical={rows[-1]['test_probs_float32']['identical']} "
              f"metrics identical={rows[-1]['metrics_identical']}", flush=True)
    return {"mode": "m1", "m1_dir": m1_dir, "seed": seed, "m1_git_commit": m1prov["git_commit"],
            "all_identical": all(r["test_probs_float32"]["identical"] and r["threshold_identical"] and r["metrics_identical"] for r in rows),
            "rows": rows}


def main(argv: Optional[List[str]] = None) -> str:
    p = argparse.ArgumentParser(description="M2 reproducibility checks on the real data.")
    p.add_argument("mode", choices=["reload", "retrain", "m1"])
    p.add_argument("--final", default=None, help="M2 final run directory (reload, retrain)")
    p.add_argument("--m1-dir", default="outputs/mode_a/runs/m1_baseline_20261115")
    p.add_argument("--seed", type=int, default=None, help="retrain: default first final seed; m1: default 42")
    p.add_argument("--data-dir", default=None)
    p.add_argument("--prereg", default=C.DEFAULT_PREREG)
    p.add_argument("--out-root", default="outputs/mode_a/runs")
    p.add_argument("--run-id", default=None)
    args = p.parse_args(argv)

    prereg, prereg_sha = C.load_prereg(args.prereg)
    C.set_threads(prereg)
    run_id = args.run_id or f"m2_repro_{args.mode}_" + _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    out = os.path.join(args.out_root, run_id)
    C.assert_not_frozen(out, prereg)
    if os.path.exists(out):
        raise SystemExit(f"refusing to overwrite existing run directory {out}")
    if args.mode in ("reload", "retrain") and not args.final:
        raise SystemExit("--final is required")
    os.makedirs(out)
    data = C.load_data(prereg, args.data_dir, mask_test_labels=False)
    prov = C.base_provenance(f"m2-reproduce-{args.mode}", run_id, args.prereg, prereg_sha, data, argv)
    C.write_json(os.path.join(out, "provenance.json"), prov)
    if args.mode == "reload":
        rep = do_reload(args.final, data)
    elif args.mode == "retrain":
        rep = do_retrain(args.final, data, prereg, args.seed)
    else:
        rep = do_m1(args.m1_dir, args.data_dir, args.seed if args.seed is not None else 42)
    C.write_json(os.path.join(out, "report.json"), rep)
    prov.update(status="completed", finished=_dt.datetime.now().isoformat(timespec="seconds"), all_identical=rep["all_identical"])
    C.write_json(os.path.join(out, "provenance.json"), prov)
    print(f"[m2-reproduce] {args.mode}: all_identical={rep['all_identical']} -> {out}", flush=True)
    return out


if __name__ == "__main__":
    main()
