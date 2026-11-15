"""
mode_a_elliptic/m2/final.py
---------------------------
Milestone M2.3: final evaluation of the LOCKED configurations on the pre-registered seeds.

  * Refuses to run unless the lock file (selected hyperparameters) and the pre-registration are
    committed to git and unchanged, and the lock file was produced under this pre-registration.
    So the test set cannot influence the selection: it is fixed before the first test metric exists.
  * Every completed (configuration, seed) saves a checkpoint (RB-22), its selected epoch and early-
    stopping information (RB-19), the threshold, test and validation probabilities (float64) and cost
    figures (RB-23). runs.jsonl is appended after every model; `--resume` continues a crashed run.
  * Output: outputs/mode_a/runs/m2_final_<id>/ (never an M1 directory).

Usage:
  python -m app.main mode-a m2-final --run-id m2_final_20261115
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
from mode_a_elliptic.m2 import checkpoints as K
from shared.evaluate import evaluate_temporal_breakdown


def verify_lock(lock_path: str, prereg_sha: str, require_git: bool = True) -> Dict[str, Any]:
    if require_git and not C.git_committed_unchanged(lock_path):
        raise SystemExit(f"{lock_path} must be committed (and unchanged) before the final evaluation")
    with open(lock_path, encoding="utf-8") as f:
        lock = json.load(f)
    if lock.get("preregistration_sha256") != prereg_sha:
        raise SystemExit("lock file was not produced under the current pre-registration")
    if lock.get("test_overrides_used") and require_git:
        raise SystemExit("lock file comes from a tuning run with test-only overrides")
    return lock


def main(argv: Optional[List[str]] = None) -> str:
    p = argparse.ArgumentParser(description="M2 final evaluation of the locked configurations (saves checkpoints).")
    p.add_argument("--prereg", default=C.DEFAULT_PREREG)
    p.add_argument("--lock", default=None, help="Default: final.lock_file of the pre-registration")
    p.add_argument("--data-dir", default=None)
    p.add_argument("--out-root", default="outputs/mode_a/runs")
    p.add_argument("--run-id", default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--seeds", nargs="+", type=int, default=None, help="TESTS ONLY: override the seeds")
    p.add_argument("--configs", nargs="+", default=None, help="TESTS ONLY: subset of configurations")
    p.add_argument("--max-epochs", type=int, default=None, help="TESTS ONLY")
    p.add_argument("--allow-uncommitted", action="store_true", help="TESTS ONLY: skip the git checks")
    args = p.parse_args(argv)

    prereg, prereg_sha = C.load_prereg(args.prereg)
    if not args.allow_uncommitted and not C.git_committed_unchanged(args.prereg):
        raise SystemExit(f"{args.prereg} must be committed (and unchanged)")
    lock_path = args.lock or prereg["final"]["lock_file"]
    lock = verify_lock(lock_path, prereg_sha, require_git=not args.allow_uncommitted)
    overridden = any(v is not None for v in (args.seeds, args.configs, args.max_epochs))
    configs = args.configs or list(prereg["configs"])
    missing = [c for c in configs if c not in lock["configs"]]
    if missing:
        raise SystemExit(f"lock file has no selection for {missing}")
    seeds = args.seeds or [int(s) for s in prereg["final"]["eval_seeds"]]
    max_epochs = args.max_epochs or int(prereg["protocol"]["max_epochs"])
    C.set_threads(prereg)

    run_id = args.run_id or "m2_final_" + _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    out = os.path.join(args.out_root, run_id)
    C.assert_not_frozen(out, prereg)
    prov_path = os.path.join(out, "provenance.json")
    if os.path.exists(out):
        if not args.resume:
            raise SystemExit(f"refusing to overwrite existing run directory {out} (use --resume)")
        with open(prov_path, encoding="utf-8") as f:
            old = json.load(f)
        if old["preregistration_sha256"] != prereg_sha or old["lock_sha256"] != C._sha256(lock_path):
            raise SystemExit("cannot resume: the pre-registration or the lock file changed")
    else:
        os.makedirs(out)
    ckpt_root = os.path.join(out, "checkpoints")
    os.makedirs(ckpt_root, exist_ok=True)

    data = C.load_data(prereg, args.data_dir, mask_test_labels=False)
    prov = C.base_provenance("m2-final", run_id, args.prereg, prereg_sha, data, argv)
    prov.update(lock_file=lock_path, lock_sha256=C._sha256(lock_path), lock_committed_unchanged=C.git_committed_unchanged(lock_path),
                tune_run_id=lock.get("tune_run_id"), configs=configs, seeds=seeds, max_epochs=max_epochs,
                test_overrides_used=overridden, resumed=bool(args.resume),
                selected_hyperparameters={c: lock["configs"][c]["hyperparameters"] for c in configs})
    C.write_json(prov_path, prov)  # RB-24
    K.save_scaler(data, out)

    runs_path = os.path.join(out, "runs.jsonl")
    done = {(r["config"], int(r["seed"])) for r in C.read_jsonl(runs_path)}
    sp, ds = data.sp, data.ds
    y_test, ts_test, id_test = ds.labels[sp.test_mask], ds.timesteps[sp.test_mask], ds.node_ids[sp.test_mask]
    pred_dir = os.path.join(out, "predictions")
    os.makedirs(pred_dir, exist_ok=True)
    np.savez_compressed(os.path.join(pred_dir, "test_index.npz"), txId=id_test, timestep=ts_test, y_true=y_test,
                        val_txId=ds.node_ids[sp.val_mask], val_y_true=ds.labels[sp.val_mask])
    costs: Dict[str, Any] = {}
    t_start = time.time()
    try:
        for seed in seeds:
            for cfg in configs:
                if (cfg, seed) in done:
                    continue
                hp = lock["configs"][cfg]["hyperparameters"]
                t0 = time.time()
                metrics, rec = C.run_config(cfg, hp, data, seed, max_epochs, evaluate_test=True)
                seconds = round(time.time() - t0, 2)
                test_probs = np.asarray(rec["test_probs"], dtype=np.float64)  # the array the test metrics used
                assert test_probs.shape == (int(sp.test_mask.sum()),)
                ck = K.save_checkpoint(rec, ckpt_root, seed)
                np.savez_compressed(os.path.join(pred_dir, f"{cfg}_seed{seed}.npz"), test_probs=test_probs,
                                    val_probs=np.asarray(rec["val_probs"], dtype=np.float64), threshold=rec["threshold"])
                if cfg not in costs:
                    costs[cfg] = {"forward_macs": C.count_forward_macs(rec, data), "sklearn": C.sklearn_cost(rec)}
                row = {"config": cfg, "seed": seed, "hyperparameters": hp, "seconds": seconds,
                       "peak_working_set_mb": C.peak_working_set_mb(), "checkpoint": os.path.relpath(ck, out).replace(os.sep, "/"),
                       "training": C.training_info(rec), "metrics": metrics, "cost": costs[cfg],
                       "per_timestep": evaluate_temporal_breakdown(y_test, test_probs, ts_test, threshold=rec["threshold"])}
                C.append_jsonl(runs_path, row)
                print(f"[m2-final] seed {seed} {cfg:22s} F1={metrics['f1']:.4f} PR-AUC={metrics['pr_auc']:.4f} "
                      f"thr={metrics['threshold']:.3f} best_epoch={rec.get('best_epoch')} ({seconds:.0f}s)", flush=True)
        K.write_manifest(out)
        prov.update(status="completed", finished=_dt.datetime.now().isoformat(timespec="seconds"),
                    wall_seconds_this_session=round(time.time() - t_start, 1))
        C.write_json(prov_path, prov)
    except BaseException as exc:
        prov.update(status="failed", error=f"{type(exc).__name__}: {exc}", failed_at=_dt.datetime.now().isoformat(timespec="seconds"))
        C.write_json(prov_path, prov)
        raise
    print(f"[m2-final] done -> {out}", flush=True)
    return out


if __name__ == "__main__":
    main()
