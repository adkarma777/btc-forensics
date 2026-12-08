"""
mode_a_elliptic/m8/run.py
-------------------------
Milestone M8: forensic motif features (mode_a_elliptic/motif_features.py, 11 columns) on top of the
M3 structural features (8 columns), WITH re-tuning. Two questions:

  (1) Do the M3 features help once the models are re-tuned with them? (M3 reused the M2
      hyperparameters; listed as a limitation in MODE_A_RESULTS_DRAFT.md.)
  (2) Do the 11 M8 motif features add anything beyond the M3 features?

Every tuned M8 configuration receives exactly the M2 tuning protocol (same search space, same 20
trials from the same sampler stream, same tuning seeds, validation PR-AUC selection, test labels
masked in memory), so a tuned M8 configuration and its M2 counterpart had identical tuning budgets.

Subcommands
  explore   Training period only (ts 1-30): motif frequency among illicit vs licit transactions and
            correlation with the 165 + 8 existing columns. Descriptive; not used for any decision.
  tune      Validation-only tuning of the tuned configurations; test labels masked. `--configs` and
            `--lane` split the configurations across parallel processes (one trials file per config).
  lock      Selects one trial per tuned configuration (M2 rule) -> mode_a_elliptic/configs/m8_selected_configs.json.
            The lock must be committed before `final`.
  final     Trains every configuration on the 10 final seeds and evaluates the test period with the
            validation threshold. `--configs` / `--seeds` / `--lane` split the work across processes.
  verify    Retrains one seed of every configuration and checks the predictions are bit-identical.
  stats     Pre-registered comparisons: exact Wilcoxon + Holm, hierarchical bootstrap, windows.

Usage
  python -m app.main mode-a m8 explore
  python -m app.main mode-a m8 tune  --run-id m8_tune_<date> --configs RF-173T HybridGCN-173T --lane a
  python -m app.main mode-a m8 lock  --tune outputs/mode_a/runs/m8_tune_<date>
  python -m app.main mode-a m8 final --run-id m8_final_<date> --configs ... --lane a
  python -m app.main mode-a m8 verify --final outputs/mode_a/runs/m8_final_<date>
  python -m app.main mode-a m8 stats  --final outputs/mode_a/runs/m8_final_<date>
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as _dt
import glob
import json
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml

from mode_a_elliptic import baselines as B
from mode_a_elliptic.m2 import checkpoints as K
from mode_a_elliptic.m2 import common as C
from mode_a_elliptic.m2 import stats as S
from mode_a_elliptic.m2.tune import select as m2_select
from mode_a_elliptic.motif_features import MOTIF_FEATURE_NAMES, compute_motif_features
from mode_a_elliptic.structural_features import STRUCTURAL_FEATURE_NAMES, compute_structural_features
from mode_a_elliptic.temporal_split import create_temporal_splits
from shared.evaluate import evaluate_temporal_breakdown

DEFAULT_PREREG = "mode_a_elliptic/configs/m8_preregistration.yaml"
DEFAULT_LOCK = "mode_a_elliptic/configs/m8_selected_configs.json"
FEATURE_MODULES = {"structural": "mode_a_elliptic/structural_features.py", "motif": "mode_a_elliptic/motif_features.py"}
N_BASE, N_LOCAL = 165, 93
N_STRUCT, N_MOTIF = len(STRUCTURAL_FEATURE_NAMES), len(MOTIF_FEATURE_NAMES)


def column_set(name: str, n_base: int = N_BASE) -> List[int]:
    """Column indices of a named set. Layout: n_base Elliptic columns (93 local first), then the 8 M3
    structural columns, then the 11 M8 motif columns. n_base is 165 on Elliptic (166 only on the
    synthetic test fixture)."""
    s = list(range(n_base, n_base + N_STRUCT))
    m = list(range(n_base + N_STRUCT, n_base + N_STRUCT + N_MOTIF))
    return {"165+8": list(range(n_base)) + s, "165+8+11": list(range(n_base)) + s + m,
            "93+8": list(range(N_LOCAL)) + s, "93+8+11": list(range(N_LOCAL)) + s + m, "8+11": s + m}[name]


COLUMN_SETS = {k: column_set(k) for k in ("165+8", "165+8+11", "93+8", "93+8+11", "8+11")}   # Elliptic layout
FAMILY = {"rf": "rf", "mlp": "neural", "hybrid": "neural"}


# ── Setup ────────────────────────────────────────────────────────────────────

def load_prereg(path: str) -> Tuple[Dict[str, Any], str]:
    with open(path, encoding="utf-8") as f:
        pre = yaml.safe_load(f)
    for name, spec in pre["configs"].items():
        assert spec["columns"] in COLUMN_SETS, name
        assert spec["kind"] in FAMILY, name
        assert spec["kind"] != "hybrid" or spec["columns"].startswith("165"), name
        assert bool(spec.get("tuned")) != ("hyperparameters_from" in spec), name
    return pre, C._sha256(path)


@dataclasses.dataclass
class AugData:
    base: C.Data
    sp_aug: Any                  # TemporalSplits over 184 columns (scaler fitted on train nodes, ts <= 30)
    info: Dict[str, Any]
    n_base: int                  # 165 on Elliptic


def load_aug(m2pre: Dict[str, Any], data_dir: Optional[str], mask_test_labels: bool) -> AugData:
    base = C.load_data(m2pre, data_dir, mask_test_labels=mask_test_labels)
    ds = base.ds
    n_base = int(ds.features.shape[1])
    if data_dir is None and n_base != N_BASE:
        raise SystemExit(f"Elliptic must have {N_BASE} feature columns, found {n_base}")
    Xs, si = compute_structural_features(ds.edge_index, ds.timesteps, ds.num_nodes)
    Xm, mi = compute_motif_features(ds.edge_index, ds.timesteps, ds.num_nodes)
    feats = np.concatenate([ds.features.astype(np.float32), Xs, Xm], axis=1)
    s = m2pre["protocol"]["split"]
    sp_aug = create_temporal_splits(ds.timesteps, ds.labels, feats, train_range=tuple(s["train"]),
                                    val_range=tuple(s["val"]), test_range=tuple(s["test"]))
    # the first 165 scaled columns must equal the M2 matrix exactly (per-column scaler)
    assert np.array_equal(sp_aug.x_scaled[:, :n_base], base.sp.x_scaled), "augmented matrix differs from M2 on the 165 columns"
    for m in ("train_mask", "val_mask", "test_mask"):
        assert np.array_equal(getattr(sp_aug, m), getattr(base.sp, m))
    return AugData(base, sp_aug, {"structural": si, "motif": mi}, n_base)


def run_m8_config(spec: Dict[str, Any], hp: Dict[str, Any], aug: AugData, seed: int, max_epochs: int,
                  name: str, evaluate_test: bool) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Same call path as mode_a_elliptic.m2.common.run_config / m3.run.run_m3_config."""
    ds = aug.base.ds
    cols = column_set(spec["columns"], aug.n_base)
    sp = dataclasses.replace(aug.sp_aug, x_scaled=np.ascontiguousarray(aug.sp_aug.x_scaled[:, cols]))
    rec: Dict[str, Any] = {}
    common = dict(seed=seed, record=rec, evaluate_test=evaluate_test)
    kind = spec["kind"]
    if kind == "rf":
        m = B.train_eval_random_forest(sp, ds.labels, n_estimators=int(hp["n_estimators"]),
                                       max_depth=None if hp["max_depth"] is None else int(hp["max_depth"]),
                                       min_samples_leaf=int(hp["min_samples_leaf"]), max_features=hp["max_features"], **common)
    else:
        nk = dict(epochs=max_epochs, lr=float(hp["lr"]), hidden_dim=int(hp["hidden_dim"]), dropout=float(hp["dropout"]),
                  weight_decay=float(hp["weight_decay"]), focal_alpha=float(hp["focal_alpha"]),
                  focal_gamma=float(hp["focal_gamma"]), patience=int(hp["patience"]), **common)
        if kind == "mlp":
            m = B.train_eval_tabular_mlp(sp, ds.labels, **nk)
        else:   # hybrid: local block (93) first, then 72 aggregated + structural + motif columns
            m = B.train_eval_hybrid_gcn(ds, sp, local_dim=N_LOCAL, model_name=name, **nk)[0]
    rec["config"] = name
    rec["feature_dim"] = len(cols)
    return m, rec


def _check_committed(paths: List[str]) -> None:
    for p in paths:
        if not C.git_committed_unchanged(p):
            raise SystemExit(f"{p} must be committed (and unchanged) before this M8 step")


def _check_prereg_refs(pre: Dict[str, Any]) -> Dict[str, Any]:
    m2pre, m2sha = C.load_prereg(pre["m2"]["preregistration"])
    if m2sha != pre["m2"]["preregistration_sha256"]:
        raise SystemExit("M2 pre-registration differs from the one recorded in the M8 pre-registration")
    if C._sha256(pre["m2"]["lock_file"]) != pre["m2"]["lock_sha256"]:
        raise SystemExit("M2 lock file differs from the one recorded in the M8 pre-registration")
    for k, p in FEATURE_MODULES.items():
        if C._sha256(p) != pre["feature_modules_sha256"][k]:
            raise SystemExit(f"{p} differs from the version recorded in the M8 pre-registration")
    return m2pre


def _hp_for(name: str, spec: Dict[str, Any], m2lock: Dict[str, Any], m8lock: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if spec.get("tuned"):
        assert m8lock is not None, "tuned configuration needs the M8 lock"
        return m8lock["configs"][name]["hyperparameters"]
    return m2lock["configs"][spec["hyperparameters_from"]]["hyperparameters"]


def _out(args, prefix: str, pre: Dict[str, Any]) -> str:
    out = os.path.join(args.out_root, args.run_id or prefix + _dt.datetime.now().strftime("%Y%m%d_%H%M%S"))
    C.assert_not_frozen(out, pre)
    return out


# ── explore ──────────────────────────────────────────────────────────────────

def cmd_explore(args) -> str:
    pre, sha = load_prereg(args.prereg)
    m2pre = _check_prereg_refs(pre)
    aug = load_aug(m2pre, args.data_dir, mask_test_labels=True)
    ds = aug.base.ds
    s = m2pre["protocol"]["split"]["train"]
    tr = (ds.timesteps >= s[0]) & (ds.timesteps <= s[1])
    ill, lic = tr & (ds.labels == 1), tr & (ds.labels == 0)
    Xm = compute_motif_features(ds.edge_index, ds.timesteps, ds.num_nodes)[0]
    base = aug.sp_aug.x_scaled[tr][:, :aug.n_base + N_STRUCT]
    bz = (base - base.mean(0)) / np.where(base.std(0) > 0, base.std(0), 1)
    names173 = [f"local_{i}" for i in range(N_LOCAL)] + [f"agg_{i}" for i in range(aug.n_base - N_LOCAL)] + STRUCTURAL_FEATURE_NAMES
    rows = []
    for i, n in enumerate(MOTIF_FEATURE_NAMES):
        v = Xm[:, i].astype(np.float64)
        disp = np.expm1(v) if n.startswith("log_") else v
        st = v[tr]
        if st.std() > 0:
            z = (st - st.mean()) / st.std()
            corr = np.abs(bz.T @ z / len(z))
            j = int(np.nanargmax(corr))
            maxc, maxj = float(corr[j]), names173[j]
        else:
            maxc, maxj = float("nan"), None
        rows.append({"feature": n, "illicit_mean": float(disp[ill].mean()), "licit_mean": float(disp[lic].mean()),
                     "nonzero_share_train": float((v[tr] != 0).mean()),
                     "ratio_illicit_to_licit": float(disp[ill].mean() / disp[lic].mean()) if disp[lic].mean() > 0 else None,
                     "max_abs_corr_with_173": maxc, "most_correlated_column": maxj})
    res ={"split": "train (ts 1-30) only; test labels masked in memory; validation labels not read",
           "n_illicit": int(ill.sum()), "n_licit": int(lic.sum()), "feature_info": aug.info, "features": rows,
           "preregistration_sha256": sha}
    out = _out(args, "m8_explore_", pre)
    os.makedirs(out, exist_ok=False)
    C.write_json(os.path.join(out, "explore.json"), res)
    L = ["# M8 explore: motif features in the training period (ts 1-30, labeled only)", "",
         f"Illicit {res['n_illicit']:,} · licit {res['n_licit']:,}. Binary/fraction features: mean value; log_ features: "
         "mean of the raw count. Correlation = max |Pearson r| with any of the 165 + 8 scaled columns (train nodes).", "",
         "| Feature | Non-zero (train) | Illicit | Licit | Illicit / licit | Max abs corr with 173 | Most correlated column |",
         "|---|---|---|---|---|---|---|"]
    for r in rows:
        ratio = "n/a" if r["ratio_illicit_to_licit"] is None else f"{r['ratio_illicit_to_licit']:.2f}"
        L.append(f"| {r['feature']} | {r['nonzero_share_train']:.3f} | {r['illicit_mean']:.3f} | {r['licit_mean']:.3f} | {ratio} | "
                 f"{r['max_abs_corr_with_173']:.2f} | {r['most_correlated_column']} |")
    L += ["", f"Feature info: {aug.info}"]
    with open(os.path.join(out, "explore.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"[m8-explore] -> {out}")
    return out


# ── tune / lock ──────────────────────────────────────────────────────────────

def _trials_path(out: str, cfg: str) -> str:
    return os.path.join(out, f"trials_{cfg}.jsonl")


def cmd_tune(args) -> str:
    pre, sha = load_prereg(args.prereg)
    if not args.allow_uncommitted:
        _check_committed([args.prereg, *FEATURE_MODULES.values()])
    m2pre = _check_prereg_refs(pre)
    tuned = [c for c, s in pre["configs"].items() if s.get("tuned")]
    configs = args.configs or tuned
    bad = [c for c in configs if c not in tuned]
    if bad:
        raise SystemExit(f"not tuned configurations: {bad}")
    n_trials = args.n_trials or int(m2pre["tuning"]["n_trials"])
    max_epochs = args.max_epochs or int(m2pre["protocol"]["max_epochs"])
    tuning_seeds = [int(s) for s in m2pre["tuning"]["tuning_seeds"]]
    C.set_threads(m2pre)
    out = _out(args, "m8_tune_", pre)
    os.makedirs(out, exist_ok=True)
    lane = args.lane or "main"
    prov_path = os.path.join(out, f"provenance_{lane}.json")
    if os.path.exists(prov_path) and not args.resume:
        raise SystemExit(f"lane {lane} already exists in {out} (use --resume)")
    aug = load_aug(m2pre, args.data_dir, mask_test_labels=True)
    assert int(aug.sp_aug.test_mask.sum()) == 0 and bool(np.all(aug.base.ds.labels[aug.sp_aug.test_node_mask] == -1))
    prov = C.base_provenance("m8-tune", os.path.basename(out), args.prereg, sha, aug.base, None)
    prov.update(lane=lane, configs=configs, n_trials=n_trials, max_epochs=max_epochs, tuning_seeds=tuning_seeds,
                feature_info=aug.info, feature_modules_sha256={k: C._sha256(p) for k, p in FEATURE_MODULES.items()},
                test_overrides_used=bool(args.n_trials or args.max_epochs or args.allow_uncommitted), resumed=bool(args.resume))
    C.write_json(prov_path, prov)
    t_start = time.time()
    try:
        for cfg in configs:
            spec = pre["configs"][cfg]
            path = _trials_path(out, cfg)
            done = {(int(r["trial"]), int(r["seed"])) for r in C.read_jsonl(path)}
            for t, hp in enumerate(C.sample_trials(m2pre, FAMILY[spec["kind"]], n_trials)):
                for seed in tuning_seeds:
                    if (t, seed) in done:
                        continue
                    t0 = time.time()
                    metrics, rec = run_m8_config(spec, hp, aug, seed, max_epochs, cfg, evaluate_test=False)
                    assert metrics.get("test_evaluated") is False
                    row = {"config": cfg, "trial": t, "seed": seed, "hyperparameters": hp, "seconds": round(time.time() - t0, 2),
                           "peak_working_set_mb": C.peak_working_set_mb(), **C.training_info(rec)}
                    C.append_jsonl(path, row)
                    print(f"[m8-tune:{lane}] {cfg:16s} trial {t:2d} seed {seed}: val PR-AUC={row['val_pr_auc']:.4f} "
                          f"val F1={row['val_f1']:.4f} best_epoch={row.get('best_epoch')} ({row['seconds']:.0f}s)", flush=True)
        prov.update(status="completed", finished=_dt.datetime.now().isoformat(timespec="seconds"),
                    wall_seconds_this_session=round(time.time() - t_start, 1))
        C.write_json(prov_path, prov)
    except BaseException as exc:
        prov.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        C.write_json(prov_path, prov)
        raise
    print(f"[m8-tune:{lane}] done -> {out}", flush=True)
    return out


def cmd_lock(args) -> str:
    pre, sha = load_prereg(args.prereg)
    m2pre = _check_prereg_refs(pre)
    tuned = [c for c, s in pre["configs"].items() if s.get("tuned")]
    n_trials = args.n_trials or int(m2pre["tuning"]["n_trials"])
    tuning_seeds = [int(s) for s in m2pre["tuning"]["tuning_seeds"]]
    trials, shard_sha = [], {}
    for cfg in tuned:
        path = _trials_path(args.tune, cfg)
        rows = C.read_jsonl(path)
        keys = [(int(r["trial"]), int(r["seed"])) for r in rows]
        if len(keys) != len(set(keys)):
            raise SystemExit(f"{cfg}: duplicate trial rows")
        expect = C.sample_trials(m2pre, FAMILY[pre["configs"][cfg]["kind"]], n_trials)
        for r in rows:
            if r["hyperparameters"] != expect[int(r["trial"])]:
                raise SystemExit(f"{cfg} trial {r['trial']}: hyperparameters differ from the M2 trial stream")
        trials += rows
        shard_sha[cfg] = C._sha256(path)
    sel = m2_select(trials, tuned, n_trials, tuning_seeds, sha, os.path.basename(os.path.normpath(args.tune)))
    for prov in glob.glob(os.path.join(args.tune, "provenance_*.json")):
        with open(prov, encoding="utf-8") as f:
            p = json.load(f)
        if p.get("status") != "completed" or p.get("preregistration_sha256") != sha:
            raise SystemExit(f"{prov}: not completed or different pre-registration")
        if p.get("test_overrides_used") and not args.allow_overrides:
            raise SystemExit(f"{prov}: tuning used test-only overrides")
    sel.update(tune_dir=args.tune.replace(os.sep, "/"), trials_sha256=shard_sha, m2_trial_stream=True,
               test_overrides_used=bool(args.n_trials or args.allow_overrides))
    C.write_json(args.lock, sel)
    for c, s in sel["configs"].items():
        print(f"[m8-lock] {c:16s} trial {s['trial']:2d} mean val PR-AUC {s['mean_val_pr_auc']:.4f} "
              f"(M1 default {s['m1_default_mean_val_pr_auc']:.4f})")
    print(f"[m8-lock] -> {args.lock}  (commit it before `final`)")
    return args.lock


# ── final / verify ───────────────────────────────────────────────────────────

def _load_locks(pre, lock_path):
    with open(pre["m2"]["lock_file"], encoding="utf-8") as f:
        m2lock = json.load(f)
    m8lock = None
    if os.path.exists(lock_path):
        with open(lock_path, encoding="utf-8") as f:
            m8lock = json.load(f)
    return m2lock, m8lock


def _train_and_save(name, spec, hp, aug, seed, max_epochs, ckpt_root, pred_dir):
    t0 = time.time()
    metrics, rec = run_m8_config(spec, hp, aug, seed, max_epochs, name, evaluate_test=True)
    secs = round(time.time() - t0, 2)
    test_probs = np.asarray(rec["test_probs"], dtype=np.float64)
    assert test_probs.shape == (int(aug.sp_aug.test_mask.sum()),)
    ck = K.save_checkpoint(rec, ckpt_root, seed) if ckpt_root else None
    if pred_dir:
        np.savez_compressed(os.path.join(pred_dir, f"{name}_seed{seed}.npz"), test_probs=test_probs,
                            val_probs=np.asarray(rec["val_probs"], dtype=np.float64), threshold=rec["threshold"])
    return metrics, rec, test_probs, secs, ck


def cmd_final(args) -> str:
    pre, sha = load_prereg(args.prereg)
    if not args.allow_uncommitted:
        _check_committed([args.prereg, args.lock, *FEATURE_MODULES.values()])
    m2pre = _check_prereg_refs(pre)
    m2lock, m8lock = _load_locks(pre, args.lock)
    if m8lock is None or m8lock["preregistration_sha256"] != sha:
        raise SystemExit("M8 lock missing or made for a different pre-registration")
    if m8lock.get("test_overrides_used") and not args.allow_uncommitted:
        raise SystemExit("M8 lock was made with test-only overrides")
    C.set_threads(m2pre)
    configs = args.configs or list(pre["configs"])
    seeds = [int(s) for s in (args.seeds or pre["seeds"])]
    assert set(seeds) <= {int(s) for s in pre["seeds"]}, "seeds outside the pre-registered list"
    max_epochs = args.max_epochs or int(m2pre["protocol"]["max_epochs"])
    out = _out(args, "m8_final_", pre)
    lane = args.lane or "main"
    os.makedirs(out, exist_ok=True)
    ckpt_root, pred_dir = os.path.join(out, "checkpoints"), os.path.join(out, "predictions")
    os.makedirs(ckpt_root, exist_ok=True)
    os.makedirs(pred_dir, exist_ok=True)
    prov_path = os.path.join(out, f"provenance_{lane}.json")
    if os.path.exists(prov_path) and not args.resume:
        raise SystemExit(f"lane {lane} already exists in {out} (use --resume)")
    aug = load_aug(m2pre, args.data_dir, mask_test_labels=False)
    ds, sp = aug.base.ds, aug.sp_aug
    prov = C.base_provenance("m8-final", os.path.basename(out), args.prereg, sha, aug.base, None)
    prov.update(lane=lane, m8_lock=args.lock, m8_lock_sha256=C._sha256(args.lock), m2_lock_sha256=C._sha256(pre["m2"]["lock_file"]),
                feature_modules_sha256={k: C._sha256(p) for k, p in FEATURE_MODULES.items()}, feature_info=aug.info,
                configs=configs, seeds=seeds, max_epochs=max_epochs, resumed=bool(args.resume),
                test_overrides_used=bool(args.max_epochs or args.allow_uncommitted))
    C.write_json(prov_path, prov)
    y_test, ts_test = ds.labels[sp.test_mask], ds.timesteps[sp.test_mask]
    idx_path = os.path.join(pred_dir, "test_index.npz")
    if not os.path.exists(idx_path):
        np.savez_compressed(idx_path, txId=ds.node_ids[sp.test_mask], timestep=ts_test, y_true=y_test)
    runs_path = os.path.join(out, f"runs_{lane}.jsonl")
    done = {(r["config"], int(r["seed"])) for r in _read_runs(out)}
    t_start = time.time()
    try:
        for seed in seeds:
            for name in configs:
                if (name, seed) in done:
                    continue
                spec = pre["configs"][name]
                hp = _hp_for(name, spec, m2lock, m8lock)
                metrics, rec, tp, secs, ck = _train_and_save(name, spec, hp, aug, seed, max_epochs, ckpt_root, pred_dir)
                row = {"config": name, "seed": seed, "hyperparameters": hp, "tuned": bool(spec.get("tuned")),
                       "columns": spec["columns"], "seconds": secs, "lane": lane,
                       "checkpoint": os.path.relpath(ck, out).replace(os.sep, "/"),
                       "training": C.training_info(rec), "metrics": metrics, "cost": None,
                       "per_timestep": evaluate_temporal_breakdown(y_test, tp, ts_test, threshold=rec["threshold"])}
                C.append_jsonl(runs_path, row)
                print(f"[m8-final:{lane}] seed {seed} {name:16s} F1={metrics['f1']:.4f} PR-AUC={metrics['pr_auc']:.4f} "
                      f"thr={metrics['threshold']:.3f} best_epoch={rec.get('best_epoch')} ({secs:.0f}s)", flush=True)
        prov.update(status="completed", finished=_dt.datetime.now().isoformat(timespec="seconds"),
                    wall_seconds_this_session=round(time.time() - t_start, 1))
        C.write_json(prov_path, prov)
    except BaseException as exc:
        prov.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        C.write_json(prov_path, prov)
        raise
    print(f"[m8-final:{lane}] done -> {out}", flush=True)
    return out


def _read_runs(final_dir: str) -> List[Dict[str, Any]]:
    rows = []
    for p in sorted(glob.glob(os.path.join(final_dir, "runs_*.jsonl"))):
        rows += C.read_jsonl(p)
    keys = [(r["config"], int(r["seed"])) for r in rows]
    if len(keys) != len(set(keys)):
        raise SystemExit(f"{final_dir}: duplicate (config, seed) rows across lanes")
    return rows


def cmd_verify(args) -> str:
    pre, sha = load_prereg(args.prereg)
    m2pre = _check_prereg_refs(pre)
    m2lock, m8lock = _load_locks(pre, args.lock)
    C.set_threads(m2pre)
    seed = args.seed or int(pre["seeds"][0])
    aug = load_aug(m2pre, args.data_dir, mask_test_labels=False)
    max_epochs = args.max_epochs or int(m2pre["protocol"]["max_epochs"])
    rows, ok = [], True
    for name, spec in pre["configs"].items():
        if args.configs and name not in args.configs:
            continue
        _, _, tp, _, _ = _train_and_save(name, spec, _hp_for(name, spec, m2lock, m8lock), aug, seed, max_epochs, None, None)
        saved = np.load(os.path.join(args.final, "predictions", f"{name}_seed{seed}.npz"))["test_probs"]
        rows.append({"config": name, "seed": seed, "identical": bool(np.array_equal(saved, tp)),
                     "max_abs_diff": float(np.max(np.abs(saved - tp)))})
        ok &= rows[-1]["identical"]
        print(f"[m8-verify] {name:16s} seed {seed}: identical={rows[-1]['identical']} max|d|={rows[-1]['max_abs_diff']}", flush=True)
    out = os.path.join(args.final, "verify_retrain.json")
    C.write_json(out, {"all_identical": ok, "rows": rows})
    print(f"[m8-verify] all_identical={ok} -> {out}")
    return out


# ── stats ────────────────────────────────────────────────────────────────────

def _load_preds(sources: List[Tuple[str, List[Dict[str, Any]]]], seeds: List[int]):
    runs, probs, thr = [], {}, {}
    y = ts = None
    for d, rows in sources:
        idx = np.load(os.path.join(d, "predictions", "test_index.npz"))
        if y is None:
            y, ts = idx["y_true"].astype(int), idx["timestep"].astype(int)
        else:
            assert np.array_equal(y, idx["y_true"]) and np.array_equal(ts, idx["timestep"]), f"{d}: different test index"
        for r in rows:
            if int(r["seed"]) not in seeds:
                continue
            runs.append(r)
            z = np.load(os.path.join(d, "predictions", f"{r['config']}_seed{r['seed']}.npz"))
            probs.setdefault(r["config"], {})[int(r["seed"])] = z["test_probs"]
            thr.setdefault(r["config"], {})[int(r["seed"])] = float(z["threshold"])
    return runs, {"y": y, "ts": ts, "probs": probs, "thr": thr}


def cmd_stats(args) -> str:
    pre, sha = load_prereg(args.prereg)
    st = pre["statistics"]
    seeds = [int(s) for s in pre["seeds"]]
    m8cfgs = list(pre["configs"])
    m8rows = [r for r in _read_runs(args.final) if r["config"] in m8cfgs]
    missing = [(c, s) for c in m8cfgs for s in seeds if (c, s) not in {(r["config"], int(r["seed"])) for r in m8rows}]
    if missing:
        raise SystemExit(f"incomplete M8 final run: {len(missing)} missing (config, seed), e.g. {missing[:3]}")
    allc = {c for ab in st["primary_comparisons"] + st.get("secondary_comparisons", []) for c in ab}
    ext = pre["external_counterparts"]
    sources = [(args.final, m8rows)]
    for run_dir, cfgs in ((ext["m2_final_run"], ext["from_m2"]), (ext["m3_final_run"], ext["from_m3"])):
        rows = [r for r in C.read_jsonl(os.path.join(run_dir, "runs.jsonl")) if r["config"] in cfgs]
        sources.append((run_dir, rows))
    runs, P = _load_preds(sources, seeds)
    have = set(P["probs"])
    assert allc <= have, f"comparison configurations without runs: {allc - have}"
    cfgs = m8cfgs + list(ext["from_m2"]) + list(ext["from_m3"])
    primary = []
    for m in st["metrics"]:
        rows = [S.seed_level(runs, a, b, m, seeds) for a, b in st["primary_comparisons"]]
        for r, h in zip(rows, S.holm([1.0 if r["wilcoxon_p"] is None else r["wilcoxon_p"] for r in rows])):
            r["holm_p"] = h
        primary += rows
    secondary = [S.seed_level(runs, a, b, m, seeds) for a, b in st.get("secondary_comparisons", []) for m in st["metrics"]]
    comps = [tuple(c) for c in st["primary_comparisons"]]
    hb = S.hierarchical_bootstrap(P, comps, list(st["metrics"]), seeds, int(st["hierarchical_bootstrap"]["n_boot"]),
                                  int(st["hierarchical_bootstrap"]["seed"]))
    m2pre, _ = C.load_prereg(pre["m2"]["preregistration"])
    res = {"final_dir": args.final, "external": ext, "preregistration_sha256": sha, "seeds": seeds,
           "summary": S.summarise(runs, cfgs), "primary": primary, "secondary": secondary, "hierarchical_bootstrap": hb,
           "per_timestep": S.per_timestep(runs, P, cfgs, seeds, m2pre["per_timestep"]["windows"])}
    alpha = float(st["alpha"])
    res["decisions"] = [{"a": r["a"], "b": r["b"], "metric": r["metric"], "family": _family(pre, r["a"], r["b"]),
                         "significant_improvement": bool(r["holm_p"] < alpha and r["mean_diff"] > 0),
                         "significant_degradation": bool(r["holm_p"] < alpha and r["mean_diff"] < 0)} for r in primary]
    out = _out(args, "m8_stats_", pre)
    os.makedirs(out, exist_ok=False)
    C.write_json(os.path.join(out, "stats.json"), res)
    f_ = S._f
    src = {c: "M8" for c in m8cfgs} | {c: "M2" for c in ext["from_m2"]} | {c: "M3" for c in ext["from_m3"]}
    L = ["# M8 statistics (forensic motif features + re-tuning)", "",
         f"Seeds {seeds}. Test ts 35-49, fixed validation threshold. M2 and M3 counterparts are read from their final "
         "runs (same seeds; bit-identically reproducible).", "",
         "| Config | Source | Columns | Tuned | F1 | PR-AUC | ROC-AUC | Precision | Recall |", "|---|---|---|---|---|---|---|---|---|"]
    for c in cfgs:
        s = res["summary"][c]
        spec = pre["configs"].get(c, {})
        L.append(f"| {c} | {src[c]} | {spec.get('columns', '-')} | {'yes' if spec.get('tuned') or src[c] == 'M2' else 'no (M2 hp)'} | "
                 f"{f_(s['f1'])} | {f_(s['pr_auc'])} | {f_(s['roc_auc'])} | {f_(s['precision'])} | {f_(s['recall'])} |")
    L += ["", "## Primary comparisons (pre-registered; Holm across all primary comparisons, per metric)", "",
          "| Family | a - b | Metric | Mean diff ± SD | a better | Wilcoxon p | Holm p | Hier. bootstrap 95% CI |",
          "|---|---|---|---|---|---|---|---|"]
    for r in primary:
        b = hb[f"{r['a']} - {r['b']} | {r['metric']}"]
        L.append(f"| {_family(pre, r['a'], r['b'])} | {r['a']} - {r['b']} | {r['metric']} | {r['mean_diff']:+.4f} ± {r['sd_diff']:.4f} | "
                 f"{r['a_better_seeds']}/{r['n_seeds']} | {r['wilcoxon_p']:.4f} | {r['holm_p']:.4f} | [{b['ci95_low']:+.4f}, {b['ci95_high']:+.4f}] |")
    L += ["", "## Secondary (exploratory, unadjusted)", "", "| a - b | Metric | Mean diff ± SD | a better | Wilcoxon p |", "|---|---|---|---|---|"]
    for r in secondary:
        L.append(f"| {r['a']} - {r['b']} | {r['metric']} | {r['mean_diff']:+.4f} ± {r['sd_diff']:.4f} | {r['a_better_seeds']}/{r['n_seeds']} | {r['wilcoxon_p']:.4f} |")
    L += ["", "## Early (35-42) vs late (43-49)", "", "| Config | F1 early | F1 late | PR-AUC early | PR-AUC late |", "|---|---|---|---|---|"]
    for c, w in res["per_timestep"]["windows"].items():
        L.append(f"| {c} | {f_(w['early']['f1'])} | {f_(w['late']['f1'])} | {f_(w['early']['pr_auc'])} | {f_(w['late']['pr_auc'])} |")
    with open(os.path.join(out, "stats.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"[m8-stats] -> {out}")
    return out


def _family(pre: Dict[str, Any], a: str, b: str) -> str:
    for fam, pairs in pre["statistics"]["families"].items():
        if [a, b] in pairs:
            return fam
    return "-"


def main(argv: Optional[List[str]] = None):
    p = argparse.ArgumentParser(description="Milestone M8: forensic motif features + re-tuning.")
    p.add_argument("command", choices=["explore", "tune", "lock", "final", "verify", "stats"])
    p.add_argument("--prereg", default=DEFAULT_PREREG)
    p.add_argument("--lock", default=DEFAULT_LOCK)
    p.add_argument("--data-dir", default=None)
    p.add_argument("--out-root", default="outputs/mode_a/runs")
    p.add_argument("--run-id", default=None)
    p.add_argument("--tune", default=None, help="lock: the tuning run directory")
    p.add_argument("--final", default=None)
    p.add_argument("--lane", default=None, help="tune/final: name of this parallel process")
    p.add_argument("--configs", nargs="+", default=None, help="tune/final/verify: subset of configurations (work split)")
    p.add_argument("--seeds", nargs="+", type=int, default=None, help="final: subset of the pre-registered seeds (work split)")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--n-trials", type=int, default=None, help="TESTS ONLY")
    p.add_argument("--max-epochs", type=int, default=None, help="TESTS ONLY")
    p.add_argument("--allow-uncommitted", action="store_true", help="TESTS ONLY")
    p.add_argument("--allow-overrides", action="store_true", help="TESTS ONLY (lock)")
    a = p.parse_args(argv)
    return {"explore": cmd_explore, "tune": cmd_tune, "lock": cmd_lock, "final": cmd_final,
            "verify": cmd_verify, "stats": cmd_stats}[a.command](a)


if __name__ == "__main__":
    main()
