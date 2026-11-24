"""
mode_a_elliptic/m10/run.py
--------------------------
Milestone M10: gradient boosting and within-timestep graph features on leakage-screened inputs.

M9 left two gaps (docs/research/MODE_A_RESULTS_DRAFT.md, section 9f): (1) the best leakage-screened
model was a random forest (RF-C51A, test PR-AUC 0.649) and every graph network trailed it; (2) model
selection on the four validation timesteps was unreliable (HybridGCN-C51A: validation 0.892, test
0.293). M10 tests, under the M9 input rules:

  * a stronger tabular learner: sklearn HistGradientBoostingClassifier (HGB);
  * graph information for a tabular model: in/out degree and mean/max of the neighbours' features
    over intra-timestep edges (mode_a_elliptic/neighbour_features.py);
  * the 5 binary M9 address flags (not running totals, so they do not drift with history length);
  * a sturdier selection rule: every trial is scored on TWO validation windows, inner (train ts 1-26,
    score ts 27-30, both inside the training period) and the official one (train 1-30, score 31-34),
    and the mean is used. The decision threshold is calibrated on ts 31-34 only, as in M2-M9.

Subcommands: tune | lock | final | verify | stats (same safeguards as M9: test labels masked during
tuning, pre-registration and lock must be committed, bit-identical retrain check, paired statistics).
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
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import average_precision_score

from mode_a_elliptic.address_features import compute_address_features, load_address_edges
from mode_a_elliptic.m2 import checkpoints as K
from mode_a_elliptic.m2 import common as C
from mode_a_elliptic.m2 import stats as S
from mode_a_elliptic.m9 import run as M9
from mode_a_elliptic.neighbour_features import ADDRESS_FLAGS, with_neighbours
from shared.evaluate import calculate_forensic_metrics, evaluate_temporal_breakdown, find_optimal_threshold

DEFAULT_PREREG = "mode_a_elliptic/configs/m10_preregistration.yaml"
DEFAULT_LOCK = "mode_a_elliptic/configs/m10_selected_configs.json"
FEATURE_SETS = ("C51", "C51A", "C51+N", "C51Ab+N")
FEATURE_MODULES = {"address": "mode_a_elliptic/address_features.py", "neighbour": "mode_a_elliptic/neighbour_features.py"}


# ── features ─────────────────────────────────────────────────────────────────

def feature_matrix(name: str, X165: np.ndarray, A: np.ndarray, timesteps: np.ndarray, edge_index: np.ndarray) -> np.ndarray:
    """Raw (unscaled) feature matrix of a named M10 set. Trees are invariant to the M2 standardisation."""
    c51 = X165[:, M9.INTRINSIC + M9.PREDECESSOR].astype(np.float32)
    if name == "C51":
        return c51
    if name == "C51A":
        return np.hstack([c51, A]).astype(np.float32)
    if name == "C51+N":
        return with_neighbours(c51, edge_index)
    if name == "C51Ab+N":
        return with_neighbours(np.hstack([c51, A[:, ADDRESS_FLAGS]]), edge_index)
    raise KeyError(name)


@dataclasses.dataclass
class M10Data:
    ds: Any
    sp: Any                    # M2 TemporalSplits (masks); x_scaled unused
    X165: np.ndarray
    A: np.ndarray
    paths: Dict[str, str]
    info: Dict[str, Any]
    cache: Dict[str, np.ndarray] = dataclasses.field(default_factory=dict)

    def X(self, name: str) -> np.ndarray:
        if name not in self.cache:
            self.cache[name] = feature_matrix(name, self.X165, self.A, self.ds.timesteps, self.ds.edge_index)
        return self.cache[name]


def load(m2pre, data_dir, address_dir, mask_test_labels) -> Tuple[M10Data, C.Data]:
    base = C.load_data(m2pre, data_dir, mask_test_labels=mask_test_labels)
    ins, outs = load_address_edges(address_dir)
    A, info = compute_address_features(base.ds.node_ids, base.ds.timesteps, ins, outs)
    return M10Data(base.ds, base.sp, base.ds.features.astype(np.float32), A.astype(np.float32), base.paths, info), base


# ── models ───────────────────────────────────────────────────────────────────

def make_model(kind: str, hp: Dict[str, Any], seed: int):
    if kind == "hgb":
        return HistGradientBoostingClassifier(
            learning_rate=float(hp["learning_rate"]), max_iter=int(hp["max_iter"]), max_leaf_nodes=int(hp["max_leaf_nodes"]),
            max_depth=None if hp["max_depth"] is None else int(hp["max_depth"]), min_samples_leaf=int(hp["min_samples_leaf"]),
            l2_regularization=float(hp["l2_regularization"]), max_features=float(hp["max_features"]),
            class_weight=hp["class_weight"], early_stopping=False, random_state=seed)
    if kind == "rf":
        return RandomForestClassifier(n_estimators=int(hp["n_estimators"]), max_depth=None if hp["max_depth"] is None else int(hp["max_depth"]),
                                      min_samples_leaf=int(hp["min_samples_leaf"]), max_features=hp["max_features"],
                                      class_weight="balanced", n_jobs=-1, random_state=seed)
    raise KeyError(kind)


def _predict(m, X):
    if isinstance(m, RandomForestClassifier):
        m.set_params(n_jobs=1)          # deterministic summation order (as M2)
    return m.predict_proba(X)[:, 1].astype(np.float64)


def _period_mask(ts, rng):
    return (ts >= rng[0]) & (ts <= rng[1])


def tune_score(kind, hp, X, y, ts, seed, windows) -> Dict[str, float]:
    """Validation PR-AUC on each pre-registered tuning window. y has ts 35-49 masked to -1."""
    out = {}
    for w in windows:
        tr = _period_mask(ts, w["train"]) & (y >= 0)
        va = _period_mask(ts, w["score"]) & (y >= 0)
        assert ts[va].max() <= 34, "a tuning window reaches the test period"
        m = make_model(kind, hp, seed).fit(X[tr], y[tr])
        out[w["name"]] = float(average_precision_score(y[va], _predict(m, X[va])))
    return out


def fit_final(kind, hp, X, y, sp, seed):
    """Train on ts 1-30, threshold on ts 31-34, score ts 35-49 (identical to M2-M9)."""
    m = make_model(kind, hp, seed).fit(X[sp.train_mask], y[sp.train_mask])
    val_p = _predict(m, X[sp.val_mask])
    thr, _ = find_optimal_threshold(y[sp.val_mask], val_p)
    test_p = _predict(m, X[sp.test_mask])
    return m, val_p, float(thr), test_p


# ── search space (pre-registered in m10_preregistration.yaml) ────────────────

def sample_trials(space: Dict[str, Any], n: int, seed: int) -> List[Dict[str, Any]]:
    rng = np.random.RandomState(seed)
    trials = [dict(space["default"])]
    while len(trials) < n:
        hp = {}
        for k, spec in space["params"].items():
            if "choices" in spec:
                hp[k] = spec["choices"][rng.randint(len(spec["choices"]))]
            else:
                lo, hi = np.log(spec["log_uniform"][0]), np.log(spec["log_uniform"][1])
                hp[k] = float(np.exp(rng.uniform(lo, hi)))
        trials.append(hp)
    return trials


# ── setup / checks ───────────────────────────────────────────────────────────

def load_prereg(path):
    with open(path, encoding="utf-8") as f:
        pre = yaml.safe_load(f)
    for name, spec in pre["configs"].items():
        assert spec["kind"] in ("hgb", "rf"), name
        assert spec["features"] in FEATURE_SETS, name
        assert bool(spec.get("tuned")) != ("hyperparameters_from" in spec), name
    return pre, C._sha256(path)


def _check(pre, address_dir, strict):
    m2pre, m2sha = C.load_prereg(pre["m2"]["preregistration"])
    if m2sha != pre["m2"]["preregistration_sha256"]:
        raise SystemExit("M2 pre-registration changed")
    for k, p in FEATURE_MODULES.items():
        if C._sha256(p) != pre["feature_modules_sha256"][k]:
            raise SystemExit(f"{p} differs from the version recorded in the M10 pre-registration")
    for fname, sha in pre["address_data_sha256"].items():
        if strict and C._sha256(os.path.join(address_dir, fname)) != sha:
            raise SystemExit(f"{fname} differs from the pre-registered file")
    return m2pre


def _committed(paths):
    for p in paths:
        if not C.git_committed_unchanged(p):
            raise SystemExit(f"{p} must be committed (and unchanged) before this M10 step")


def _out(args, prefix, pre):
    out = os.path.join(args.out_root, args.run_id or prefix + _dt.datetime.now().strftime("%Y%m%d_%H%M%S"))
    C.assert_not_frozen(out, pre)
    return out


def _hp(name, spec, pre, lock):
    if spec.get("tuned"):
        return lock["configs"][name]["hyperparameters"]
    src_lock, src_cfg = spec["hyperparameters_from"]
    with open(src_lock, encoding="utf-8") as f:
        return json.load(f)["configs"][src_cfg]["hyperparameters"]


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
    out = _out(args, "m10_tune_", pre)
    os.makedirs(out, exist_ok=True)
    lane = args.lane or "main"
    prov_path = os.path.join(out, f"provenance_{lane}.json")
    if os.path.exists(prov_path) and not args.resume:
        raise SystemExit(f"lane {lane} exists (use --resume)")
    d, base = load(m2pre, args.data_dir, args.address_dir, mask_test_labels=True)
    y, ts = d.ds.labels, d.ds.timesteps
    assert int(d.sp.test_mask.sum()) == 0 and bool(np.all(y[ts >= 35] == -1)), "test labels not masked"
    prov = C.base_provenance("m10-tune", os.path.basename(out), args.prereg, sha, base, None)
    prov.update(lane=lane, configs=configs, n_trials=n_trials, address_info=d.info, resumed=bool(args.resume),
                test_overrides_used=bool(args.n_trials or args.allow_uncommitted))
    C.write_json(prov_path, prov)
    try:
        for cfg in configs:
            spec = pre["configs"][cfg]
            X = d.X(spec["features"])
            path = os.path.join(out, f"trials_{cfg}.jsonl")
            done = {(int(r["trial"]), int(r["seed"])) for r in C.read_jsonl(path)}
            for t, hp in enumerate(sample_trials(pre["search_space"][spec["kind"]], n_trials, int(tn["sampler_seed"]))):
                for seed in tn["seeds"]:
                    if (t, int(seed)) in done:
                        continue
                    t0 = time.time()
                    sc = tune_score(spec["kind"], hp, X, y, ts, int(seed), tn["windows"])
                    row = {"config": cfg, "trial": t, "seed": int(seed), "hyperparameters": hp, "val_pr_auc_windows": sc,
                           "selection_score": float(np.mean(list(sc.values()))), "seconds": round(time.time() - t0, 1)}
                    C.append_jsonl(path, row)
                    print(f"[m10-tune:{lane}] {cfg:12s} trial {t:2d} seed {seed}: " +
                          " ".join(f"{k}={v:.4f}" for k, v in sc.items()) + f" ({row['seconds']:.0f}s)", flush=True)
        prov.update(status="completed", finished=_dt.datetime.now().isoformat(timespec="seconds"))
        C.write_json(prov_path, prov)
    except BaseException as exc:
        prov.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        C.write_json(prov_path, prov)
        raise
    print(f"[m10-tune:{lane}] done -> {out}", flush=True)
    return out


def select(rows, cfg, n_trials, seeds):
    cands = []
    for t in range(n_trials):
        rs = [r for r in rows if int(r["trial"]) == t]
        if sorted(int(r["seed"]) for r in rs) != sorted(int(s) for s in seeds):
            raise SystemExit(f"{cfg} trial {t}: incomplete")
        cands.append({"trial": t, "hyperparameters": rs[0]["hyperparameters"],
                      "selection_score": float(np.mean([r["selection_score"] for r in rs])),
                      "val_pr_auc_windows": {w: float(np.mean([r["val_pr_auc_windows"][w] for r in rs])) for w in rs[0]["val_pr_auc_windows"]}})
    order = sorted(cands, key=lambda c: (-c["selection_score"], c["trial"]))
    return {**order[0], "default_selection_score": cands[0]["selection_score"], "rank_of_default": 1 + order.index(cands[0])}


def cmd_lock(args):
    pre, sha = load_prereg(args.prereg)
    tn = pre["tuning"]
    n_trials = args.n_trials or int(tn["n_trials"])
    sel = {"preregistration_sha256": sha, "tune_dir": args.tune.replace(os.sep, "/"),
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
            if r["hyperparameters"] != expect[int(r["trial"])]:
                raise SystemExit(f"{cfg} trial {r['trial']}: not from the pre-registered sampler")
        sel["configs"][cfg] = select(rows, cfg, n_trials, tn["seeds"])
        sel["trials_sha256"][cfg] = C._sha256(path)
        s = sel["configs"][cfg]
        print(f"[m10-lock] {cfg:12s} trial {s['trial']:2d} score {s['selection_score']:.4f} {s['val_pr_auc_windows']}")
    C.write_json(args.lock, sel)
    print(f"[m10-lock] -> {args.lock}  (commit it before `final`)")
    return args.lock


# ── final / verify ───────────────────────────────────────────────────────────

def _run_one(name, spec, hp, d, seed, ckpt_root, pred_dir):
    t0 = time.time()
    y, sp = d.ds.labels, d.sp
    m, val_p, thr, test_p = fit_final(spec["kind"], hp, d.X(spec["features"]), y, sp, seed)
    secs = round(time.time() - t0, 1)
    metrics = calculate_forensic_metrics(y[sp.test_mask], test_p, threshold=thr)
    ck = None
    if ckpt_root:
        rec = {"config": name, "kind": "sklearn", "estimator": m, "threshold": thr, "hyperparameters": hp}
        ck = K.save_checkpoint(rec, ckpt_root, seed)
    if pred_dir:
        np.savez_compressed(os.path.join(pred_dir, f"{name}_seed{seed}.npz"), test_probs=test_p, val_probs=val_p, threshold=thr)
    n_params = (int(sum(t.tree_.node_count for t in m.estimators_)) if isinstance(m, RandomForestClassifier)
                else int(sum(len(p.nodes) for it in m._predictors for p in it)))     # total tree nodes
    val = {"val_pr_auc": float(average_precision_score(y[sp.val_mask], val_p)), "threshold": thr, "n_params": n_params}
    return metrics, val, test_p, secs, ck


def cmd_final(args):
    pre, sha = load_prereg(args.prereg)
    if not args.allow_uncommitted:
        _committed([args.prereg, args.lock, *FEATURE_MODULES.values()])
    m2pre = _check(pre, args.address_dir, strict=not args.allow_uncommitted)
    with open(args.lock, encoding="utf-8") as f:
        lock = json.load(f)
    if lock["preregistration_sha256"] != sha or (lock.get("test_overrides_used") and not args.allow_uncommitted):
        raise SystemExit("M10 lock made for a different pre-registration or with test-only overrides")
    configs = args.configs or list(pre["configs"])
    seeds = [int(s) for s in (args.seeds or pre["seeds"])]
    assert set(seeds) <= {int(s) for s in pre["seeds"]}
    out = _out(args, "m10_final_", pre)
    lane = args.lane or "main"
    ckpt_root, pred_dir = os.path.join(out, "checkpoints"), os.path.join(out, "predictions")
    os.makedirs(ckpt_root, exist_ok=True)
    os.makedirs(pred_dir, exist_ok=True)
    prov_path = os.path.join(out, f"provenance_{lane}.json")
    if os.path.exists(prov_path) and not args.resume:
        raise SystemExit(f"lane {lane} exists (use --resume)")
    d, base = load(m2pre, args.data_dir, args.address_dir, mask_test_labels=False)
    sp, ds = d.sp, d.ds
    prov = C.base_provenance("m10-final", os.path.basename(out), args.prereg, sha, base, None)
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
                hp = _hp(name, spec, pre, lock)
                metrics, val, tp, secs, ck = _run_one(name, spec, hp, d, seed, ckpt_root, pred_dir)
                row = {"config": name, "seed": seed, "hyperparameters": hp, "tuned": bool(spec.get("tuned")),
                       "features": spec["features"], "kind": spec["kind"], "seconds": secs, "lane": lane,
                       "checkpoint": os.path.relpath(ck, out).replace(os.sep, "/"), "training": val, "metrics": metrics, "cost": None,
                       "per_timestep": evaluate_temporal_breakdown(y_test, tp, ts_test, threshold=val["threshold"])}
                C.append_jsonl(os.path.join(out, f"runs_{lane}.jsonl"), row)
                print(f"[m10-final:{lane}] seed {seed} {name:12s} F1={metrics['f1']:.4f} PR-AUC={metrics['pr_auc']:.4f} "
                      f"thr={val['threshold']:.3f} ({secs:.0f}s)", flush=True)
        prov.update(status="completed", finished=_dt.datetime.now().isoformat(timespec="seconds"))
        C.write_json(prov_path, prov)
    except BaseException as exc:
        prov.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        C.write_json(prov_path, prov)
        raise
    print(f"[m10-final:{lane}] done -> {out}", flush=True)
    return out


_read_runs = M9._read_runs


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
        _, _, tp, _, _ = _run_one(name, spec, _hp(name, spec, pre, lock), d, seed, None, None)
        saved = np.load(os.path.join(args.final, "predictions", f"{name}_seed{seed}.npz"))["test_probs"]
        rows.append({"config": name, "seed": seed, "identical": bool(np.array_equal(saved, tp)),
                     "max_abs_diff": float(np.max(np.abs(saved - tp)))})
        ok &= rows[-1]["identical"]
        print(f"[m10-verify] {name:12s} identical={rows[-1]['identical']} max|d|={rows[-1]['max_abs_diff']}", flush=True)
    out = os.path.join(args.final, f"verify_retrain_{args.lane or 'main'}.json")
    C.write_json(out, {"all_identical": ok, "rows": rows, "omp_num_threads": os.environ.get("OMP_NUM_THREADS")})
    return out


# ── stats ────────────────────────────────────────────────────────────────────

def cmd_stats(args):
    pre, sha = load_prereg(args.prereg)
    st = pre["statistics"]
    seeds = [int(s) for s in pre["seeds"]]
    own = list(pre["configs"])
    rows = [r for r in _read_runs(args.final) if r["config"] in own]
    have = {(r["config"], int(r["seed"])) for r in rows}
    missing = [(c, s) for c in own for s in seeds if (c, s) not in have]
    if missing:
        raise SystemExit(f"incomplete M10 final run: {missing[:3]} ...")
    for r in rows:   # stats.seed_level reads r["metrics"]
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
    res = {"final_dir": args.final, "preregistration_sha256": sha, "seeds": seeds, "external": pre["external_counterparts"],
           "summary": S.summarise(runs, cfgs), "primary": primary, "secondary": secondary, "hierarchical_bootstrap": hb,
           "per_timestep": S.per_timestep(runs, P, cfgs, seeds, m2pre["per_timestep"]["windows"])}
    alpha = float(st["alpha"])
    res["decisions"] = []
    for r in primary:      # pre-registered: Holm-Wilcoxon AND the hierarchical-bootstrap CI must agree
        b = hb[f"{r['a']} - {r['b']} | {r['metric']}"]
        res["decisions"].append({"a": r["a"], "b": r["b"], "metric": r["metric"],
                                 "significant_improvement": bool(r["holm_p"] < alpha and r["mean_diff"] > 0 and b["ci95_low"] > 0),
                                 "significant_degradation": bool(r["holm_p"] < alpha and r["mean_diff"] < 0 and b["ci95_high"] < 0)})
    out = _out(args, "m10_stats_", pre)
    os.makedirs(out, exist_ok=False)
    C.write_json(os.path.join(out, "stats.json"), res)
    f_ = S._f
    src = {c: "M10" for c in own} | {c: s for c, s in ext_cfgs}
    L = ["# M10 statistics (gradient boosting + within-timestep graph features, leakage-screened inputs)", "",
         f"Seeds {seeds}. Test ts 35-49, fixed validation threshold (ts 31-34).", "",
         "| Config | Source | Features | F1 | PR-AUC | ROC-AUC | Precision | Recall |", "|---|---|---|---|---|---|---|---|"]
    for c in cfgs:
        s = res["summary"][c]
        L.append(f"| {c} | {src[c]} | {pre['configs'].get(c, {}).get('features', '-')} | {f_(s['f1'])} | {f_(s['pr_auc'])} | "
                 f"{f_(s['roc_auc'])} | {f_(s['precision'])} | {f_(s['recall'])} |")
    L += ["", "## Primary comparisons (Holm across primary comparisons, per metric)", "",
          "| a - b | Metric | Mean diff ± SD | a better | Wilcoxon p | Holm p | Hier. bootstrap 95% CI |", "|---|---|---|---|---|---|---|"]
    for r in primary:
        b = hb[f"{r['a']} - {r['b']} | {r['metric']}"]
        L.append(f"| {r['a']} - {r['b']} | {r['metric']} | {r['mean_diff']:+.4f} ± {r['sd_diff']:.4f} | {r['a_better_seeds']}/{r['n_seeds']} | "
                 f"{r['wilcoxon_p']:.4f} | {r['holm_p']:.4f} | [{b['ci95_low']:+.4f}, {b['ci95_high']:+.4f}] |")
    L += ["", "Decision (Holm p < 0.05 AND bootstrap CI excludes 0): " + "; ".join(
        f"{d['a']} - {d['b']} {d['metric']}: " + ("improvement" if d["significant_improvement"] else "degradation"
                                                  if d["significant_degradation"] else "no significant effect") for d in res["decisions"])]
    L += ["", "## Secondary (exploratory, unadjusted)", "", "| a - b | Metric | Mean diff ± SD | a better | Wilcoxon p |", "|---|---|---|---|---|"]
    for r in secondary:
        L.append(f"| {r['a']} - {r['b']} | {r['metric']} | {r['mean_diff']:+.4f} ± {r['sd_diff']:.4f} | {r['a_better_seeds']}/{r['n_seeds']} | {r['wilcoxon_p']:.4f} |")
    L += ["", "## Early (35-42) vs late (43-49)", "", "| Config | F1 early | F1 late | PR-AUC early | PR-AUC late |", "|---|---|---|---|---|"]
    for c, w in res["per_timestep"]["windows"].items():
        L.append(f"| {c} | {f_(w['early']['f1'])} | {f_(w['late']['f1'])} | {f_(w['early']['pr_auc'])} | {f_(w['late']['pr_auc'])} |")
    with open(os.path.join(out, "stats.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"[m10-stats] -> {out}")
    return out


def main(argv: Optional[List[str]] = None):
    p = argparse.ArgumentParser(description="Milestone M10: gradient boosting + within-timestep graph features.")
    p.add_argument("command", choices=["tune", "lock", "final", "verify", "stats"])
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
    return {"tune": cmd_tune, "lock": cmd_lock, "final": cmd_final, "verify": cmd_verify, "stats": cmd_stats}[a.command](a)


if __name__ == "__main__":
    main()
