"""
mode_a_elliptic/experiment_grid.py
----------------------------------
Milestone M1: feature-matched, multi-seed Mode A benchmark with full provenance.

Replaces the invalid E1-E6 grid (RB-01) and removes the feature confound of the default benchmark
(RB-06): every architecture is evaluated on BOTH feature sets where that is meaningful.

    Tabular:   LR-165, RF-165, MLP-93, MLP-165
    Graph:     SparseGCN-93, SparseGCN-165
    Proposed:  HybridGCN-165 (dual encoder 93 local + 72 aggregated), DirectedHybridGCN-165

Protocol: the production runners in mode_a_elliptic/baselines.py are reused UNCHANGED, so every
model shares one protocol:
  * strict temporal split (train 1-30 / val 31-34 / test 35-49), scaler fitted on train-period nodes;
  * focal loss on labeled training nodes only (unknown = -1 masked);
  * model selection and the decision threshold on validation labels only (F1-max in [0.05, 0.95]);
  * test metrics at that fixed threshold; causal graph inference (RB-18 fixed).
Test-set probabilities are captured by temporarily wrapping baselines.calculate_forensic_metrics
(the runners' final call), so per-timestep metrics and bootstrap intervals are available for every
model without modifying the runners.

Outputs (never overwritten; a new run directory each time): outputs/mode_a/runs/<run_id>/
  provenance.json   git commit, dirty files, dataset SHA-256, package versions, argv, config, timings
  config.yaml       copy of the YAML used
  runs.json         every metric for every (seed, model)
  summary.json/.md  mean, sample std (ddof=1), min, max over seeds; paired comparisons
  per_timestep.json test-period metrics per timestep (illicit-activity drift)
  predictions_seed<S>.npz  test txIds, timesteps, labels and each model's probabilities

Usage:
  python -m app.main mode-a experiment-grid                         # config seeds/epochs
  python -m app.main mode-a experiment-grid --seeds 42 123 --epochs 100
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as _dt
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from mode_a_elliptic import baselines as B
from mode_a_elliptic.config import AppConfig
from mode_a_elliptic.data_loader import load_elliptic_dataset
from mode_a_elliptic.temporal_split import create_temporal_splits
from shared.evaluate import evaluate_temporal_breakdown

METRICS = ("f1", "precision", "recall", "pr_auc", "roc_auc", "macro_f1", "balanced_accuracy", "fpr", "fnr", "threshold")
REFERENCE = "HybridGCN-165"


def _model_table(cfg_epochs: int, lr: float) -> List[Tuple[str, Callable]]:
    """(name, fn(dataset, splits, splits93, seed) -> metrics) for the feature-matched grid."""
    return [
        ("LR-165", lambda ds, sp, sp93, seed: B.train_eval_logistic_regression(sp, ds.labels, seed=seed)),
        ("RF-165", lambda ds, sp, sp93, seed: B.train_eval_random_forest(sp, ds.labels, seed=seed)),
        ("MLP-93", lambda ds, sp, sp93, seed: B.train_eval_tabular_mlp(sp93, ds.labels, seed=seed, epochs=cfg_epochs, lr=lr)),
        ("MLP-165", lambda ds, sp, sp93, seed: B.train_eval_tabular_mlp(sp, ds.labels, seed=seed, epochs=cfg_epochs, lr=lr)),
        ("SparseGCN-93", lambda ds, sp, sp93, seed: B.train_eval_sparse_gcn(ds, sp, features_to_use=sp.x_scaled[:, :93], model_name="SparseGCN-93", seed=seed, epochs=cfg_epochs, lr=lr)),
        ("SparseGCN-165", lambda ds, sp, sp93, seed: B.train_eval_sparse_gcn(ds, sp, features_to_use=sp.x_scaled, model_name="SparseGCN-165", seed=seed, epochs=cfg_epochs, lr=lr)),
        ("HybridGCN-165", lambda ds, sp, sp93, seed: B.train_eval_hybrid_gcn(ds, sp, local_dim=93, model_name="HybridGCN-165", seed=seed, epochs=cfg_epochs, lr=lr)[0]),
        ("DirectedHybridGCN-165", lambda ds, sp, sp93, seed: B.train_eval_directed_hybrid_gcn(ds, sp, local_dim=93, model_name="DirectedHybridGCN-165", seed=seed, epochs=cfg_epochs, lr=lr)[0]),
    ]


def _capture_test_probs(run: Callable[[], Dict[str, Any]]) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
    """Run one production runner; capture the (y_true, y_probs) of its final test-metrics call."""
    captured: List[Tuple[np.ndarray, np.ndarray]] = []
    original = B.calculate_forensic_metrics

    def spy(y_true, y_probs, *a, **k):
        captured.append((np.asarray(y_true).copy(), np.asarray(y_probs).copy()))
        return original(y_true, y_probs, *a, **k)

    B.calculate_forensic_metrics = spy
    try:
        metrics = run()
    finally:
        B.calculate_forensic_metrics = original
    if len(captured) != 1:
        raise RuntimeError(f"expected exactly one test-metrics call, saw {len(captured)}")
    return metrics, captured[0][0], captured[0][1]


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git(*args: str) -> str:
    try:
        return subprocess.check_output(["git", *args], stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "unavailable"


def _versions() -> Dict[str, str]:
    import pandas, scipy, sklearn, torch
    return {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pandas.__version__,
            "scipy": scipy.__version__, "scikit-learn": sklearn.__version__, "torch": torch.__version__,
            "platform": platform.platform()}


def _paired_bootstrap(y: np.ndarray, pa: np.ndarray, pb: np.ndarray, n: int = 1000, seed: int = 0) -> Dict[str, float]:
    """Paired bootstrap over test transactions of the PR-AUC difference (model a - model b)."""
    from sklearn.metrics import average_precision_score
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        diffs.append(average_precision_score(y[i], pa[i]) - average_precision_score(y[i], pb[i]))
    d = np.asarray(diffs)
    return {"delta_pr_auc": float(average_precision_score(y, pa) - average_precision_score(y, pb)),
            "ci95_low": float(np.percentile(d, 2.5)), "ci95_high": float(np.percentile(d, 97.5)), "n_boot": int(len(d))}


def _summarise(runs: List[Dict[str, Any]], names: List[str]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for name in names:
        rows = [r for r in runs if r["model"] == name]
        out[name] = {"n_seeds": len(rows)}
        for m in METRICS:
            v = np.array([r["metrics"][m] for r in rows], dtype=float)
            out[name][m] = {"mean": float(v.mean()), "std_sample": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                            "min": float(v.min()), "max": float(v.max())}
    return out


def _markdown(summary: Dict[str, Any], paired: Dict[str, Any], prov: Dict[str, Any]) -> str:
    L = [f"# Mode A feature-matched benchmark: run `{prov['run_id']}`", "",
         f"Commit `{prov['git_commit'][:10]}` (dirty: {bool(prov['git_dirty_files'])}) · seeds {prov['seeds']} · "
         f"epochs {prov['epochs']} · lr {prov['lr']} · dataset SHA-256 of features `{prov['dataset_sha256']['features'][:12]}…`", "",
         "Test period: timesteps 35-49, labeled nodes only, threshold fixed from validation. Mean ± sample std over seeds.", "",
         "| Model | F1 (illicit) | Precision | Recall | PR-AUC | ROC-AUC | Threshold |", "|---|---|---|---|---|---|---|"]
    for name, s in summary.items():
        f = lambda m: f"{s[m]['mean']:.4f} ± {s[m]['std_sample']:.4f}"
        L.append(f"| {name} | {f('f1')} | {f('precision')} | {f('recall')} | {f('pr_auc')} | {f('roc_auc')} | {f('threshold')} |")
    L += ["", f"## Paired comparison vs {REFERENCE} (per seed; PR-AUC difference = {REFERENCE} - other, paired bootstrap over test transactions)", "",
          "| Other model | mean ΔPR-AUC | seeds where reference is better | seeds whose 95% CI excludes 0 (ref better / worse) |", "|---|---|---|---|"]
    for other, p in paired.items():
        L.append(f"| {other} | {p['mean_delta_pr_auc']:+.4f} | {p['ref_better_seeds']}/{p['n_seeds']} | {p['ci_ref_better']} / {p['ci_ref_worse']} |")
    L += ["", "Caveats: one temporal split; ≤5 seeds; seed variance does not capture the dataset's temporal drift "
          "(see per_timestep.json); bootstrap CIs are conditional on each trained model."]
    return "\n".join(L) + "\n"


def main(argv: Optional[List[str]] = None) -> str:
    p = argparse.ArgumentParser(description="Mode A feature-matched multi-seed benchmark with provenance (Milestone M1).")
    p.add_argument("--config", default="mode_a_elliptic/configs/default.yaml")
    p.add_argument("--data-dir", default=None, help="Override the dataset directory (e.g. the synthetic fixture for smoke tests)")
    p.add_argument("--seeds", nargs="+", type=int, default=None, help="Default: config evaluation.seeds")
    p.add_argument("--epochs", type=int, default=None, help="Default: config model.epochs")
    p.add_argument("--lr", type=float, default=None, help="Default: config model.learning_rate")
    p.add_argument("--models", nargs="+", default=None, help="Subset of model names (default: all)")
    p.add_argument("--out-root", default="outputs/mode_a/runs")
    p.add_argument("--run-id", default=None)
    p.add_argument("--n-boot", type=int, default=1000)
    args = p.parse_args(argv)

    cfg = AppConfig.from_yaml(args.config) if os.path.exists(args.config) else AppConfig()
    seeds = args.seeds or list(cfg.evaluation.seeds)
    epochs = args.epochs if args.epochs is not None else cfg.model.epochs
    lr = args.lr if args.lr is not None else cfg.model.learning_rate
    paths = {k: getattr(cfg.dataset, f"{k}_csv") for k in ("features", "classes", "edgelist")}
    if args.data_dir:
        paths = {k: os.path.join(args.data_dir, f"elliptic_txs_{k}.csv") for k in paths}

    run_id = args.run_id or _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    out = os.path.join(args.out_root, run_id)
    if os.path.exists(out):
        raise SystemExit(f"refusing to overwrite existing run directory {out}")
    os.makedirs(out)

    t_start = time.time()
    ds = load_elliptic_dataset(paths["features"], paths["classes"], paths["edgelist"])
    sp = create_temporal_splits(ds.timesteps, ds.labels, ds.features,
                                train_range=(cfg.temporal_split.train_min_ts, cfg.temporal_split.train_max_ts),
                                val_range=(cfg.temporal_split.val_min_ts, cfg.temporal_split.val_max_ts),
                                test_range=(cfg.temporal_split.test_min_ts, cfg.temporal_split.test_max_ts))
    sp93 = dataclasses.replace(sp, x_scaled=sp.x_scaled[:, :93])  # per-column scaling, so identical to fitting on 93 alone
    table = [(n, f) for n, f in _model_table(epochs, lr) if not args.models or n in args.models]
    names = [n for n, _ in table]

    prov = {"run_id": run_id, "started": _dt.datetime.now().isoformat(timespec="seconds"), "argv": sys.argv,
            "git_commit": _git("rev-parse", "HEAD"), "git_branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
            "git_dirty_files": [ln for ln in _git("status", "--porcelain").splitlines() if ln.strip()],
            "dataset_paths": paths, "dataset_sha256": {k: _sha256(v) for k, v in paths.items()},
            "versions": _versions(), "seeds": seeds, "epochs": epochs, "lr": lr, "models": names,
            "fixed_hyperparameters": "hidden_dim=64, dropout=0.2, FocalLoss(alpha=0.75, gamma=2), Adam weight_decay=1e-4, "
                                     "early-stopping patience=15 on validation F1, RF n_estimators=150 max_depth=15, LR class_weight=balanced",
            "config": {s: getattr(cfg, s).__dict__ for s in ("dataset", "temporal_split", "model", "evaluation", "paths")},
            "split_sizes": {k: int(getattr(sp, k).sum()) for k in ("train_mask", "val_mask", "test_mask", "train_node_mask", "val_node_mask", "test_node_mask")},
            "protocol_notes": ["RB-18 fixed (causal threshold/inference)", "models share baselines.py runners unchanged"]}
    if os.path.exists(args.config):
        shutil.copyfile(args.config, os.path.join(out, "config.yaml"))
    # RB-24 (Milestone M2): provenance is written before any model runs and updated at the end, so a
    # crashed run still records the commit, dataset hashes, versions and config of its partial results.
    prov["status"] = "running"
    _write_json(os.path.join(out, "provenance.json"), prov)
    try:
        return _run_grid(args, ds, sp, sp93, table, names, seeds, out, prov, t_start)
    except BaseException as exc:
        prov.update(status="failed", error=f"{type(exc).__name__}: {exc}",
                    failed_at=_dt.datetime.now().isoformat(timespec="seconds"))
        _write_json(os.path.join(out, "provenance.json"), prov)
        raise


def _write_json(path: str, obj: Any) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def _run_grid(args, ds, sp, sp93, table, names, seeds, out, prov, t_start) -> str:
    test_ts = ds.timesteps[sp.test_mask]
    test_ids = ds.node_ids[sp.test_mask]
    runs: List[Dict[str, Any]] = []
    per_ts: Dict[str, Dict[str, Any]] = {}
    probs_by_seed: Dict[int, Dict[str, np.ndarray]] = {}
    for seed in seeds:
        probs_by_seed[seed] = {}
        for name, fn in table:
            t0 = time.time()
            metrics, y_true, y_prob = _capture_test_probs(lambda: fn(ds, sp, sp93, seed))
            assert np.array_equal(y_true, ds.labels[sp.test_mask]), "captured labels are not the test labels"
            dt = time.time() - t0
            runs.append({"seed": seed, "model": name, "seconds": round(dt, 2), "metrics": metrics})
            probs_by_seed[seed][name] = y_prob.astype(np.float32)
            per_ts.setdefault(name, {})[str(seed)] = evaluate_temporal_breakdown(y_true, y_prob, test_ts, threshold=metrics["threshold"])
            print(f"[grid] seed={seed} {name:24s} F1={metrics['f1']:.4f} PR-AUC={metrics['pr_auc']:.4f} thr={metrics['threshold']:.3f} ({dt:.1f}s)", flush=True)
            with open(os.path.join(out, "runs.json"), "w", encoding="utf-8") as f:  # checkpointed after every model
                json.dump(runs, f, indent=2)
        np.savez_compressed(os.path.join(out, f"predictions_seed{seed}.npz"), txId=test_ids, timestep=test_ts,
                            y_true=ds.labels[sp.test_mask], **{n.replace("-", "_"): v for n, v in probs_by_seed[seed].items()})

    summary = _summarise(runs, names)
    paired: Dict[str, Any] = {}
    if REFERENCE in names:
        y = ds.labels[sp.test_mask]
        for other in [n for n in names if n != REFERENCE]:
            per_seed = [_paired_bootstrap(y, probs_by_seed[s][REFERENCE], probs_by_seed[s][other], n=args.n_boot, seed=s) for s in seeds]
            paired[other] = {"per_seed": dict(zip(map(str, seeds), per_seed)), "n_seeds": len(seeds),
                             "mean_delta_pr_auc": float(np.mean([d["delta_pr_auc"] for d in per_seed])),
                             "ref_better_seeds": int(sum(d["delta_pr_auc"] > 0 for d in per_seed)),
                             "ci_ref_better": int(sum(d["ci95_low"] > 0 for d in per_seed)),
                             "ci_ref_worse": int(sum(d["ci95_high"] < 0 for d in per_seed))}
    prov["status"] = "completed"
    prov["finished"] = _dt.datetime.now().isoformat(timespec="seconds")
    prov["wall_seconds"] = round(time.time() - t_start, 1)
    for fname, obj in (("summary.json", {"summary": summary, "paired_vs_reference": paired}), ("per_timestep.json", per_ts), ("provenance.json", prov)):
        with open(os.path.join(out, fname), "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2)
    with open(os.path.join(out, "summary.md"), "w", encoding="utf-8") as f:
        f.write(_markdown(summary, paired, prov))
    print(f"[grid] done in {prov['wall_seconds']}s -> {out}", flush=True)
    return out


if __name__ == "__main__":
    main()
