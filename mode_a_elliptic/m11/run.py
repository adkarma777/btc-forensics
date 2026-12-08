"""
mode_a_elliptic/m11/run.py
--------------------------
Milestone M11: causal address taint (cross-timestep links through addresses) on leakage-screened inputs.

M10's best leakage-screened model (HGB on C51 + 5 address flags + within-timestep neighbour aggregates,
test PR-AUC 0.694) still uses only information from a transaction's own timestep and address activity
counters. Addresses also link a transaction to EARLIER, already-labelled transactions. M11 adds 10
label-derived taint columns (mode_a_elliptic/taint_features.py): a transaction's addresses, or their
multi-input clusters, took part in a known-illicit / known-licit transaction at a timestep
<= min(t - 1, H), with H = 30 for training and threshold calibration and H = 34 for the test period.

Controls (pre-registered):
  * HGB-C51AbN-R: the M10 model re-tuned under the M11 selection protocol (taint is the only difference);
  * HGB-C51AbTN-ShufT: taint computed from labels shuffled WITHIN each timestep (label presence and
    per-timestep counts kept, illicit/licit identity destroyed);
  * HGB-C51AbTN-PermAll: leakage gate, every known label of ts <= 34 permuted (training, threshold and
    taint); its test PR-AUC must stay below prevalence + 0.05.
Selection: rolling-origin, three windows inside ts 1-34 (M6 lesson). Reporting adds precision@k.

Subcommands: verify-data | tune | lock | final | verify | stats.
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
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score

from mode_a_elliptic.address_features import compute_address_features, load_address_edges
from mode_a_elliptic.m2 import checkpoints as K
from mode_a_elliptic.m2 import common as C
from mode_a_elliptic.m2 import stats as S
from mode_a_elliptic.m9 import run as M9
from mode_a_elliptic.m10 import run as M10
from mode_a_elliptic.neighbour_features import ADDRESS_FLAGS, with_neighbours
from mode_a_elliptic.taint_features import (TAINT_FEATURE_NAMES, compute_taint_features, permute_labels,
                                            shuffle_labels_within_timestep)
from shared.evaluate import calculate_forensic_metrics, evaluate_temporal_breakdown, find_optimal_threshold

DEFAULT_PREREG = "mode_a_elliptic/configs/m11_preregistration.yaml"
DEFAULT_LOCK = "mode_a_elliptic/configs/m11_selected_configs.json"
FEATURE_SETS = ("C51Ab+N", "C51AbT", "C51AbT+N")
LABEL_VARIANTS = ("true", "shuffled_taint", "permuted_all")
FEATURE_MODULES = {"address": "mode_a_elliptic/address_features.py", "neighbour": "mode_a_elliptic/neighbour_features.py",
                   "taint": "mode_a_elliptic/taint_features.py"}

make_model, _predict, sample_trials, select = M10.make_model, M10._predict, M10.sample_trials, M10.select
_read_runs = M9._read_runs


# ── features ─────────────────────────────────────────────────────────────────

def feature_matrix(name: str, X165: np.ndarray, A: np.ndarray, T: Optional[np.ndarray], edge_index: np.ndarray) -> np.ndarray:
    """Raw feature matrix of a named M11 set (trees are invariant to the M2 standardisation)."""
    base = np.hstack([X165[:, M9.INTRINSIC + M9.PREDECESSOR], A[:, ADDRESS_FLAGS]]).astype(np.float32)
    if name == "C51Ab+N":
        return with_neighbours(base, edge_index)
    if name == "C51AbT":
        return np.hstack([base, T]).astype(np.float32)
    if name == "C51AbT+N":
        return with_neighbours(np.hstack([base, T]), edge_index)
    raise KeyError(name)


def uses_taint(name: str) -> bool:
    return "T" in name.replace("C51", "")


@dataclasses.dataclass
class M11Data:
    ds: Any
    sp: Any
    X165: np.ndarray
    A: np.ndarray
    ins: Any
    outs: Any
    paths: Dict[str, str]
    info: Dict[str, Any]
    cache: Dict[Tuple, np.ndarray] = dataclasses.field(default_factory=dict)
    taint_info: Dict[str, Any] = dataclasses.field(default_factory=dict)

    def T(self, labels: np.ndarray, horizon: int, key: str) -> np.ndarray:
        k = ("T", int(horizon), key)
        if k not in self.cache:
            self.cache[k], info = compute_taint_features(self.ds.node_ids, self.ds.timesteps, labels, int(horizon), self.ins, self.outs)
            self.taint_info[f"H{horizon}:{key}"] = info
        return self.cache[k]

    def X(self, name: str, horizon: int, labels: np.ndarray, key: str = "true") -> np.ndarray:
        k = (name, int(horizon), key) if uses_taint(name) else (name,)
        if k not in self.cache:
            T = self.T(labels, horizon, key) if uses_taint(name) else None
            self.cache[k] = feature_matrix(name, self.X165, self.A, T, self.ds.edge_index)
        return self.cache[k]


def load(m2pre, data_dir, address_dir, mask_test_labels) -> Tuple[M11Data, C.Data]:
    base = C.load_data(m2pre, data_dir, mask_test_labels=mask_test_labels)
    ins, outs = load_address_edges(address_dir)
    A, info = compute_address_features(base.ds.node_ids, base.ds.timesteps, ins, outs)
    return M11Data(base.ds, base.sp, base.ds.features.astype(np.float32), A.astype(np.float32), ins, outs, base.paths, info), base


def label_variant(variant: str, y: np.ndarray, ts: np.ndarray, seed: int, upto: int) -> Tuple[np.ndarray, np.ndarray, str]:
    """(labels used to fit and calibrate, labels used to build taint, cache key)."""
    if variant == "true":
        return y, y, "true"
    if variant == "shuffled_taint":
        return y, shuffle_labels_within_timestep(y, ts, seed, upto), f"shuf{seed}"
    if variant == "permuted_all":
        p = permute_labels(y, ts, seed, upto)
        return p, p, f"perm{seed}"
    raise KeyError(variant)


# ── fitting ──────────────────────────────────────────────────────────────────

def _period_mask(ts, rng):
    return (ts >= rng[0]) & (ts <= rng[1])


def tune_score(kind, hp, d: M11Data, name, y, seed, windows) -> Dict[str, float]:
    """Validation PR-AUC per rolling-origin window. y has ts 35-49 masked to -1. In each window the taint
    horizon is the last training timestep (= start of the scoring window - 1)."""
    ts = d.ds.timesteps
    out = {}
    for w in windows:
        H = int(w["train"][1])
        tr = _period_mask(ts, w["train"]) & (y >= 0)
        va = _period_mask(ts, w["score"]) & (y >= 0)
        assert ts[va].max() <= 34 and int(w["score"][0]) == H + 1, "bad tuning window"
        X = d.X(name, H, y, "true")
        m = make_model(kind, hp, seed).fit(X[tr], y[tr])
        out[w["name"]] = float(average_precision_score(y[va], _predict(m, X[va])))
    return out


def fit_final(kind, hp, d: M11Data, name, variant, seed, horizons):
    """Train on ts 1-30 and calibrate on ts 31-34 with taint horizon H_fit; score ts 35-49 with H_test."""
    sp, ts = d.sp, d.ds.timesteps
    y_fit, y_taint, key = label_variant(variant, d.ds.labels, ts, seed, int(horizons["test"]))
    X_fit = d.X(name, int(horizons["fit_and_threshold"]), y_taint, key)
    X_test = d.X(name, int(horizons["test"]), y_taint, key)
    m = make_model(kind, hp, seed).fit(X_fit[sp.train_mask], y_fit[sp.train_mask])
    val_p = _predict(m, X_fit[sp.val_mask])
    thr, _ = find_optimal_threshold(y_fit[sp.val_mask], val_p)
    test_p = _predict(m, X_test[sp.test_mask])
    return m, val_p, float(thr), test_p, y_fit


# ── setup / checks ───────────────────────────────────────────────────────────

def load_prereg(path):
    with open(path, encoding="utf-8") as f:
        pre = yaml.safe_load(f)
    for name, spec in pre["configs"].items():
        assert spec["kind"] in ("hgb", "rf"), name
        assert spec["features"] in FEATURE_SETS, name
        assert spec.get("labels", "true") in LABEL_VARIANTS, name
        assert bool(spec.get("tuned")) != ("hyperparameters_from" in spec), name
        assert not (spec.get("tuned") and spec.get("labels", "true") != "true"), f"{name}: label controls are never tuned"
    h = pre["protocol"]["taint_horizons"]
    assert int(h["fit_and_threshold"]) == 30 and int(h["test"]) == 34, "taint horizons must be 30 / 34"
    return pre, C._sha256(path)


def _check(pre, address_dir, strict):
    m2pre, m2sha = C.load_prereg(pre["m2"]["preregistration"])
    if m2sha != pre["m2"]["preregistration_sha256"]:
        raise SystemExit("M2 pre-registration changed")
    for k, p in FEATURE_MODULES.items():
        if C._sha256(p) != pre["feature_modules_sha256"][k]:
            raise SystemExit(f"{p} differs from the version recorded in the M11 pre-registration")
    for fname, sha in pre["address_data_sha256"].items():
        if strict and C._sha256(os.path.join(address_dir, fname)) != sha:
            raise SystemExit(f"{fname} differs from the pre-registered file")
    return m2pre


def _committed(paths):
    for p in paths:
        if not C.git_committed_unchanged(p):
            raise SystemExit(f"{p} must be committed (and unchanged) before this M11 step")


def _out(args, prefix, pre):
    out = os.path.join(args.out_root, args.run_id or prefix + _dt.datetime.now().strftime("%Y%m%d_%H%M%S"))
    C.assert_not_frozen(out, pre)
    return out


def _hp(name, spec, lock):
    if spec.get("tuned"):
        return lock["configs"][name]["hyperparameters"]
    src_lock, src_cfg = spec["hyperparameters_from"]
    if src_lock == "self":
        return lock["configs"][src_cfg]["hyperparameters"]
    with open(src_lock, encoding="utf-8") as f:
        return json.load(f)["configs"][src_cfg]["hyperparameters"]


# ── verify-data (no model, no test label) ────────────────────────────────────

def cmd_verify_data(args):
    """Label-horizon gate on the real data, plus descriptive taint coverage. Test labels are masked."""
    pre, sha = load_prereg(args.prereg)
    m2pre = _check(pre, args.address_dir, strict=not args.allow_uncommitted)
    d, base = load(m2pre, args.data_dir, args.address_dir, mask_test_labels=True)
    ts, y = d.ds.timesteps, d.ds.labels
    assert bool(np.all(y[ts >= 35] == -1)), "test labels not masked"
    H = int(pre["protocol"]["taint_horizons"]["test"])
    T = d.T(y, H, "true")
    rng = np.random.default_rng(0)
    y_fake = y.copy()
    y_fake[ts >= 35] = rng.choice([0, 1], int((ts >= 35).sum()))         # invented test-period labels
    T_fake, _ = compute_taint_features(d.ds.node_ids, ts, y_fake, H, d.ins, d.outs)
    k = ts <= 34
    T_trunc, _ = compute_taint_features(d.ds.node_ids[k], ts[k], y[k], H, d.ins, d.outs)
    gate = {"test_labels_cannot_change_any_row": bool(np.array_equal(T, T_fake)),
            "truncation_at_34_rows_identical": bool(np.array_equal(T_trunc, T[k]))}
    T30 = d.T(y, int(pre["protocol"]["taint_horizons"]["fit_and_threshold"]), "true")
    tr = d.sp.train_mask
    desc = {"train_period_share_with_column_1_or_positive (H=30, ts 1-30, descriptive)": {
        n: {"illicit": float((T30[tr & (y == 1), i] > 0).mean()), "licit": float((T30[tr & (y == 0), i] > 0).mean())}
        for i, n in enumerate(TAINT_FEATURE_NAMES)},
        "test_period_share_with_any_history (H=34, all test rows, label-free)": {
        n: float((T[ts >= 35, i] > 0).mean()) for i, n in enumerate(TAINT_FEATURE_NAMES)}}
    out = _out(args, "m11_verify_data_", pre)
    os.makedirs(out, exist_ok=False)
    res = {"preregistration_sha256": sha, "gate": gate, "passed": all(gate.values()), "taint_info": d.taint_info,
           "descriptive": desc, "provenance": C.base_provenance("m11-verify-data", os.path.basename(out), args.prereg, sha, base, None)}
    C.write_json(os.path.join(out, "verify_data.json"), res)
    print(json.dumps({"gate": gate, **desc}, indent=1))
    if not res["passed"]:
        raise SystemExit("M11 label-horizon gate FAILED")
    print(f"[m11-verify-data] passed -> {out}")
    return out


# ── tune / lock ──────────────────────────────────────────────────────────────

def cmd_tune(args):
    pre, sha = load_prereg(args.prereg)
    if not args.allow_uncommitted:
        _committed([args.prereg, *FEATURE_MODULES.values()])
    m2pre = _check(pre, args.address_dir, strict=not args.allow_uncommitted)
    tn = pre["tuning"]
    tuned = [c for c, s in pre["configs"].items() if s.get("tuned")]
    configs = args.configs or tuned
    assert set(configs) <= set(tuned), configs
    n_trials = args.n_trials or int(tn["n_trials"])
    out = _out(args, "m11_tune_", pre)
    os.makedirs(out, exist_ok=True)
    lane = args.lane or "main"
    prov_path = os.path.join(out, f"provenance_{lane}.json")
    if os.path.exists(prov_path) and not args.resume:
        raise SystemExit(f"lane {lane} exists (use --resume)")
    d, base = load(m2pre, args.data_dir, args.address_dir, mask_test_labels=True)
    y, ts = d.ds.labels, d.ds.timesteps
    assert int(d.sp.test_mask.sum()) == 0 and bool(np.all(y[ts >= 35] == -1)), "test labels not masked"
    prov = C.base_provenance("m11-tune", os.path.basename(out), args.prereg, sha, base, None)
    prov.update(lane=lane, configs=configs, n_trials=n_trials, address_info=d.info, resumed=bool(args.resume),
                test_overrides_used=bool(args.n_trials or args.allow_uncommitted))
    C.write_json(prov_path, prov)
    try:
        for cfg in configs:
            spec = pre["configs"][cfg]
            path = os.path.join(out, f"trials_{cfg}.jsonl")
            done = {(int(r["trial"]), int(r["seed"])) for r in C.read_jsonl(path)}
            for t, hp in enumerate(sample_trials(pre["search_space"][spec["kind"]], n_trials, int(tn["sampler_seed"]))):
                for seed in tn["seeds"]:
                    if (t, int(seed)) in done:
                        continue
                    t0 = time.time()
                    sc = tune_score(spec["kind"], hp, d, spec["features"], y, int(seed), tn["windows"])
                    row = {"config": cfg, "trial": t, "seed": int(seed), "hyperparameters": hp, "val_pr_auc_windows": sc,
                           "selection_score": float(np.mean(list(sc.values()))), "seconds": round(time.time() - t0, 1)}
                    C.append_jsonl(path, row)
                    print(f"[m11-tune:{lane}] {cfg:14s} trial {t:2d} seed {seed}: " +
                          " ".join(f"{k}={v:.4f}" for k, v in sc.items()) + f" ({row['seconds']:.0f}s)", flush=True)
        prov.update(status="completed", finished=_dt.datetime.now().isoformat(timespec="seconds"), taint_info=d.taint_info)
        C.write_json(prov_path, prov)
    except BaseException as exc:
        prov.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        C.write_json(prov_path, prov)
        raise
    print(f"[m11-tune:{lane}] done -> {out}", flush=True)
    return out


SAMPLER_FLOAT_RTOL = 1e-12


def same_hyperparameters(got: Dict[str, Any], want: Dict[str, Any]) -> bool:
    """Exact match, except that floats may differ by SAMPLER_FLOAT_RTOL: the log-uniform draws go through np.exp,
    whose last bit differs between the Kaggle (Linux) and laptop (Windows) maths libraries (observed: 1 ulp)."""
    if set(got) != set(want):
        return False
    for k, w in want.items():
        g = got[k]
        if isinstance(w, float) and isinstance(g, float):
            if abs(g - w) > SAMPLER_FLOAT_RTOL * abs(w):
                return False
        elif g != w or type(g) is not type(w):
            return False
    return True


def cmd_lock(args):
    pre, sha = load_prereg(args.prereg)
    tn = pre["tuning"]
    n_trials = args.n_trials or int(tn["n_trials"])
    sel = {"preregistration_sha256": sha, "tune_dir": args.tune.replace(os.sep, "/"),
           "sampler_float_rtol": SAMPLER_FLOAT_RTOL,
           "selection_metric": "mean over tuning seeds of mean validation PR-AUC over the windows " +
                               ", ".join(w["name"] for w in tn["windows"]), "tie_break": "lower trial index",
           "configs": {}, "trials_sha256": {}, "test_overrides_used": bool(args.n_trials)}
    for prov in glob.glob(os.path.join(args.tune, "provenance_*.json")):
        with open(prov, encoding="utf-8") as f:
            p = json.load(f)
        if p.get("status") != "completed" or p.get("preregistration_sha256") != sha:
            raise SystemExit(f"{prov}: not completed or different pre-registration")
        if p.get("test_overrides_used") and not args.n_trials:
            raise SystemExit(f"{prov}: tuning used test-only overrides")
    for cfg, spec in pre["configs"].items():
        if not spec.get("tuned"):
            continue
        path = os.path.join(args.tune, f"trials_{cfg}.jsonl")
        rows = C.read_jsonl(path)
        keys = [(int(r["trial"]), int(r["seed"])) for r in rows]
        if len(keys) != len(set(keys)):
            raise SystemExit(f"{cfg}: duplicate trial rows")
        expect = sample_trials(pre["search_space"][spec["kind"]], n_trials, int(tn["sampler_seed"]))
        for r in rows:
            if not same_hyperparameters(r["hyperparameters"], expect[int(r["trial"])]):
                raise SystemExit(f"{cfg} trial {r['trial']}: not from the pre-registered sampler")
        sel["configs"][cfg] = select(rows, cfg, n_trials, tn["seeds"])
        sel["trials_sha256"][cfg] = C._sha256(path)
        s = sel["configs"][cfg]
        print(f"[m11-lock] {cfg:14s} trial {s['trial']:2d} score {s['selection_score']:.4f} {s['val_pr_auc_windows']}")
    C.write_json(args.lock, sel)
    print(f"[m11-lock] -> {args.lock}  (commit it before `final`)")
    return args.lock


# ── final / verify ───────────────────────────────────────────────────────────

def _run_one(name, spec, hp, d, seed, horizons, ckpt_root, pred_dir):
    t0 = time.time()
    sp = d.sp
    variant = spec.get("labels", "true")
    m, val_p, thr, test_p, y_fit = fit_final(spec["kind"], hp, d, spec["features"], variant, seed, horizons)
    secs = round(time.time() - t0, 1)
    y_true = d.ds.labels
    metrics = calculate_forensic_metrics(y_true[sp.test_mask], test_p, threshold=thr)      # always the TRUE test labels
    ck = None
    if ckpt_root:
        ck = K.save_checkpoint({"config": name, "kind": "sklearn", "estimator": m, "threshold": thr, "hyperparameters": hp}, ckpt_root, seed)
    if pred_dir:
        np.savez_compressed(os.path.join(pred_dir, f"{name}_seed{seed}.npz"), test_probs=test_p, val_probs=val_p, threshold=thr)
    n_params = (int(sum(t.tree_.node_count for t in m.estimators_)) if isinstance(m, RandomForestClassifier)
                else int(sum(len(p.nodes) for it in m._predictors for p in it)))
    val = {"val_pr_auc": float(average_precision_score(y_fit[sp.val_mask], val_p)), "threshold": thr, "n_params": n_params,
           "labels": variant}
    return metrics, val, test_p, secs, ck


def cmd_final(args):
    pre, sha = load_prereg(args.prereg)
    if not args.allow_uncommitted:
        _committed([args.prereg, args.lock, *FEATURE_MODULES.values()])
    m2pre = _check(pre, args.address_dir, strict=not args.allow_uncommitted)
    with open(args.lock, encoding="utf-8") as f:
        lock = json.load(f)
    if lock["preregistration_sha256"] != sha or (lock.get("test_overrides_used") and not args.allow_uncommitted):
        raise SystemExit("M11 lock made for a different pre-registration or with test-only overrides")
    configs = args.configs or list(pre["configs"])
    seeds = [int(s) for s in (args.seeds or pre["seeds"])]
    assert set(seeds) <= {int(s) for s in pre["seeds"]}
    horizons = pre["protocol"]["taint_horizons"]
    out = _out(args, "m11_final_", pre)
    lane = args.lane or "main"
    ckpt_root, pred_dir = os.path.join(out, "checkpoints"), os.path.join(out, "predictions")
    os.makedirs(ckpt_root, exist_ok=True)
    os.makedirs(pred_dir, exist_ok=True)
    prov_path = os.path.join(out, f"provenance_{lane}.json")
    if os.path.exists(prov_path) and not args.resume:
        raise SystemExit(f"lane {lane} exists (use --resume)")
    d, base = load(m2pre, args.data_dir, args.address_dir, mask_test_labels=False)
    sp, ds = d.sp, d.ds
    prov = C.base_provenance("m11-final", os.path.basename(out), args.prereg, sha, base, None)
    prov.update(lane=lane, lock=args.lock, lock_sha256=C._sha256(args.lock), configs=configs, seeds=seeds,
                feature_modules_sha256={k: C._sha256(p) for k, p in FEATURE_MODULES.items()},
                test_overrides_used=bool(args.allow_uncommitted))
    C.write_json(prov_path, prov)
    y_test, ts_test = ds.labels[sp.test_mask], ds.timesteps[sp.test_mask]
    idx_path = os.path.join(pred_dir, "test_index.npz")
    if not os.path.exists(idx_path):
        np.savez_compressed(idx_path, txId=ds.node_ids[sp.test_mask], timestep=ts_test, y_true=y_test)
    done = {(r["config"], int(r["seed"])) for r in _read_runs(out)}
    try:
        for seed in seeds:
            for name in configs:
                if (name, seed) in done:
                    continue
                spec = pre["configs"][name]
                hp = _hp(name, spec, lock)
                metrics, val, tp, secs, ck = _run_one(name, spec, hp, d, seed, horizons, ckpt_root, pred_dir)
                row = {"config": name, "seed": seed, "hyperparameters": hp, "tuned": bool(spec.get("tuned")),
                       "features": spec["features"], "kind": spec["kind"], "labels": spec.get("labels", "true"),
                       "seconds": secs, "lane": lane, "checkpoint": os.path.relpath(ck, out).replace(os.sep, "/"),
                       "training": val, "metrics": metrics, "cost": None,
                       "per_timestep": evaluate_temporal_breakdown(y_test, tp, ts_test, threshold=val["threshold"])}
                C.append_jsonl(os.path.join(out, f"runs_{lane}.jsonl"), row)
                print(f"[m11-final:{lane}] seed {seed} {name:20s} F1={metrics['f1']:.4f} PR-AUC={metrics['pr_auc']:.4f} "
                      f"thr={val['threshold']:.3f} ({secs:.0f}s)", flush=True)
        prov.update(status="completed", finished=_dt.datetime.now().isoformat(timespec="seconds"), taint_info=d.taint_info)
        C.write_json(prov_path, prov)
    except BaseException as exc:
        prov.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        C.write_json(prov_path, prov)
        raise
    print(f"[m11-final:{lane}] done -> {out}", flush=True)
    return out


def cmd_verify(args):
    pre, sha = load_prereg(args.prereg)
    m2pre = _check(pre, args.address_dir, strict=not args.allow_uncommitted)
    with open(args.lock, encoding="utf-8") as f:
        lock = json.load(f)
    seed = args.seed or int(pre["seeds"][0])
    d, _ = load(m2pre, args.data_dir, args.address_dir, mask_test_labels=False)
    rows, ok = [], True
    for name, spec in pre["configs"].items():
        if args.configs and name not in args.configs:
            continue
        _, _, tp, _, _ = _run_one(name, spec, _hp(name, spec, lock), d, seed, pre["protocol"]["taint_horizons"], None, None)
        saved = np.load(os.path.join(args.final, "predictions", f"{name}_seed{seed}.npz"))["test_probs"]
        rows.append({"config": name, "seed": seed, "identical": bool(np.array_equal(saved, tp)),
                     "max_abs_diff": float(np.max(np.abs(saved - tp)))})
        ok &= rows[-1]["identical"]
        print(f"[m11-verify] {name:20s} identical={rows[-1]['identical']} max|d|={rows[-1]['max_abs_diff']}", flush=True)
    out = os.path.join(args.final, f"verify_retrain_{args.lane or 'main'}.json")
    C.write_json(out, {"all_identical": ok, "rows": rows, "omp_num_threads": os.environ.get("OMP_NUM_THREADS")})
    return out


# ── stats ────────────────────────────────────────────────────────────────────

def precision_at_k(y: np.ndarray, p: np.ndarray, k: int) -> float:
    """Share of illicit among the k highest-scored labelled test transactions (ties by index, stable)."""
    order = np.argsort(-p, kind="stable")[:k]
    return float(y[order].mean())


def cmd_stats(args):
    pre, sha = load_prereg(args.prereg)
    st = pre["statistics"]
    seeds = [int(s) for s in pre["seeds"]]
    own = list(pre["configs"])
    rows = [r for r in _read_runs(args.final) if r["config"] in own]
    have = {(r["config"], int(r["seed"])) for r in rows}
    missing = [(c, s) for c in own for s in seeds if (c, s) not in have]
    if missing:
        raise SystemExit(f"incomplete M11 final run: {missing[:3]} ...")
    for r in rows:
        r.setdefault("training", {})
    sources = [(args.final, rows)]
    ext_cfgs = []
    for e in pre["external_counterparts"]:
        rr = []
        for p in sorted(glob.glob(os.path.join(e["run"], "runs*.jsonl"))):
            rr += [r for r in C.read_jsonl(p) if r["config"] in e["configs"]]
        sources.append((e["run"], rr))
        ext_cfgs += [(c, e["source"]) for c in e["configs"]]
    runs, P = M9._load_preds(sources, seeds)
    cfgs = own + [c for c, _ in ext_cfgs]
    alpha = float(st["alpha"])

    g = st["leakage_gate"]
    prev = float(P["y"].mean())
    gate_vals = [float(r["metrics"]["pr_auc"]) for r in runs if r["config"] == g["config"]]
    gate = {"config": g["config"], "prevalence": prev, "limit": prev + float(g["margin"]),
            "mean_test_pr_auc": float(np.mean(gate_vals)), "max_test_pr_auc": float(np.max(gate_vals))}
    gate["passed"] = bool(gate["mean_test_pr_auc"] < gate["limit"])

    primary = []
    for m in st["metrics"]:
        prow = [S.seed_level(runs, a, b, m, seeds) for a, b in st["primary_comparisons"]]
        for r, h in zip(prow, S.holm([1.0 if r["wilcoxon_p"] is None else r["wilcoxon_p"] for r in prow])):
            r["holm_p"] = h
        primary += prow
    secondary = [S.seed_level(runs, a, b, m, seeds) for a, b in st.get("secondary_comparisons", []) for m in st["metrics"]]
    hb = S.hierarchical_bootstrap(P, [tuple(c) for c in st["primary_comparisons"]], list(st["metrics"]), seeds,
                                  int(st["hierarchical_bootstrap"]["n_boot"]), int(st["hierarchical_bootstrap"]["seed"]))
    m2pre, _ = C.load_prereg(pre["m2"]["preregistration"])
    pak = {c: {str(k): [precision_at_k(P["y"], P["probs"][c][s], int(k)) for s in seeds] for k in st["precision_at_k"]}
           for c in cfgs if c in P["probs"]}
    res = {"final_dir": args.final, "preregistration_sha256": sha, "seeds": seeds, "external": pre["external_counterparts"],
           "leakage_gate": gate, "summary": S.summarise(runs, cfgs), "primary": primary, "secondary": secondary,
           "hierarchical_bootstrap": hb, "precision_at_k": pak,
           "per_timestep": S.per_timestep(runs, P, cfgs, seeds, m2pre["per_timestep"]["windows"])}
    res["decisions"] = []
    for r in primary:      # pre-registered: Holm-Wilcoxon AND the hierarchical-bootstrap CI must agree, gate must pass
        b = hb[f"{r['a']} - {r['b']} | {r['metric']}"]
        res["decisions"].append({"a": r["a"], "b": r["b"], "metric": r["metric"],
                                 "significant_improvement": bool(gate["passed"] and r["holm_p"] < alpha and r["mean_diff"] > 0 and b["ci95_low"] > 0),
                                 "significant_degradation": bool(gate["passed"] and r["holm_p"] < alpha and r["mean_diff"] < 0 and b["ci95_high"] < 0)})
    out = _out(args, "m11_stats_", pre)
    os.makedirs(out, exist_ok=False)
    C.write_json(os.path.join(out, "stats.json"), res)
    f_ = S._f
    src = {c: "M11" for c in own} | {c: s for c, s in ext_cfgs}
    L = ["# M11 statistics (causal address taint, leakage-screened inputs)", "",
         f"Seeds {seeds}. Test ts 35-49, fixed validation threshold (ts 31-34). Taint horizons: fit/threshold H=30, test H=34.", "",
         f"**Leakage gate ({gate['config']}): {'PASSED' if gate['passed'] else 'FAILED'}**: mean test PR-AUC "
         f"{gate['mean_test_pr_auc']:.4f} (max {gate['max_test_pr_auc']:.4f}) vs limit {gate['limit']:.4f}.", "",
         "| Config | Source | Features | Labels | F1 | PR-AUC | ROC-AUC | Precision | Recall |", "|---|---|---|---|---|---|---|---|---|"]
    for c in cfgs:
        s = res["summary"][c]
        spec = pre["configs"].get(c, {})
        L.append(f"| {c} | {src[c]} | {spec.get('features', '-')} | {spec.get('labels', '-') if spec else '-'} | {f_(s['f1'])} | "
                 f"{f_(s['pr_auc'])} | {f_(s['roc_auc'])} | {f_(s['precision'])} | {f_(s['recall'])} |")
    L += ["", "## Primary comparisons (Holm across primary comparisons, per metric)", "",
          "| a - b | Metric | Mean diff ± SD | a better | Wilcoxon p | Holm p | Hier. bootstrap 95% CI |", "|---|---|---|---|---|---|---|"]
    for r in primary:
        b = hb[f"{r['a']} - {r['b']} | {r['metric']}"]
        L.append(f"| {r['a']} - {r['b']} | {r['metric']} | {r['mean_diff']:+.4f} ± {r['sd_diff']:.4f} | {r['a_better_seeds']}/{r['n_seeds']} | "
                 f"{r['wilcoxon_p']:.4f} | {r['holm_p']:.4f} | [{b['ci95_low']:+.4f}, {b['ci95_high']:+.4f}] |")
    L += ["", "Decision (gate passed AND Holm p < 0.05 AND bootstrap CI excludes 0): " + "; ".join(
        f"{d['a']} - {d['b']} {d['metric']}: " + ("improvement" if d["significant_improvement"] else "degradation"
                                                  if d["significant_degradation"] else "no significant effect") for d in res["decisions"])]
    L += ["", "## Secondary (exploratory, unadjusted)", "", "| a - b | Metric | Mean diff ± SD | a better | Wilcoxon p |", "|---|---|---|---|---|"]
    for r in secondary:
        L.append(f"| {r['a']} - {r['b']} | {r['metric']} | {r['mean_diff']:+.4f} ± {r['sd_diff']:.4f} | {r['a_better_seeds']}/{r['n_seeds']} | {r['wilcoxon_p']:.4f} |")
    ks = [str(k) for k in st["precision_at_k"]]
    L += ["", "## Precision@k over the labelled test transactions (descriptive, mean ± SD over seeds)", "",
          "| Config | " + " | ".join(f"P@{k}" for k in ks) + " |", "|---|" + "---|" * len(ks)]
    for c, v in pak.items():
        L.append(f"| {c} | " + " | ".join(f"{np.mean(v[k]):.3f} ± {np.std(v[k], ddof=1):.3f}" for k in ks) + " |")
    L += ["", "## Early (35-42) vs late (43-49)", "", "| Config | F1 early | F1 late | PR-AUC early | PR-AUC late |", "|---|---|---|---|---|"]
    for c, w in res["per_timestep"]["windows"].items():
        L.append(f"| {c} | {f_(w['early']['f1'])} | {f_(w['late']['f1'])} | {f_(w['early']['pr_auc'])} | {f_(w['late']['pr_auc'])} |")
    with open(os.path.join(out, "stats.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"[m11-stats] -> {out}")
    return out


def main(argv: Optional[List[str]] = None):
    p = argparse.ArgumentParser(description="Milestone M11: causal address taint on leakage-screened inputs.")
    p.add_argument("command", choices=["verify-data", "tune", "lock", "final", "verify", "stats"])
    p.add_argument("--prereg", default=DEFAULT_PREREG)
    p.add_argument("--lock", default=DEFAULT_LOCK)
    p.add_argument("--data-dir", default=None)
    p.add_argument("--address-dir", default=M9.DEFAULT_ADDRESS_DIR)
    p.add_argument("--out-root", default="outputs/mode_a/runs")
    p.add_argument("--run-id", default=None)
    p.add_argument("--tune", default=None)
    p.add_argument("--final", default=None)
    p.add_argument("--lane", default=None)
    p.add_argument("--configs", nargs="+", default=None)
    p.add_argument("--seeds", nargs="+", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--n-trials", type=int, default=None, help="TESTS ONLY")
    p.add_argument("--allow-uncommitted", action="store_true", help="TESTS ONLY")
    a = p.parse_args(argv)
    return {"verify-data": cmd_verify_data, "tune": cmd_tune, "lock": cmd_lock, "final": cmd_final,
            "verify": cmd_verify, "stats": cmd_stats}[a.command](a)


if __name__ == "__main__":
    main()
