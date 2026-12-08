"""
mode_a_elliptic/m3/run.py
-------------------------
Milestone M3: do 8 structural pattern features (mode_a_elliptic/structural_features.py) improve
illicit-transaction detection on Elliptic?

Subcommands
  explore   Training period only (ts 1-30, labeled): how often each pattern occurs among illicit vs
            licit transactions, and how strongly it correlates with the 165 existing features.
            No validation or test label is read.
  final     Trains the pre-registered M3 configurations on the M2 final seeds with the hyperparameters
            of the committed M2 lock file (no new tuning). Refuses to run unless the M3 pre-registration,
            the M2 lock and the feature module are committed and unchanged. Saves checkpoints,
            predictions, runs.jsonl and provenance, like M2.
  verify    Retrains one seed of every M3 configuration and checks the predictions are bit-identical.
  stats     Pre-registered comparisons (M3 configuration vs its M2 counterpart on the same seeds; the M2
            final run is reused, its predictions being bit-identically reproducible, RB-22),
            exact Wilcoxon + Holm, hierarchical bootstrap, per-timestep windows.

Usage
  python -m app.main mode-a m3 explore
  python -m app.main mode-a m3 final --run-id m3_final_20261116
  python -m app.main mode-a m3 verify --final outputs/mode_a/runs/m3_final_20261116
  python -m app.main mode-a m3 stats  --final outputs/mode_a/runs/m3_final_20261116
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as _dt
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
from mode_a_elliptic.structural_features import STRUCTURAL_FEATURE_NAMES, compute_structural_features
from mode_a_elliptic.temporal_split import create_temporal_splits
from shared.evaluate import evaluate_temporal_breakdown

DEFAULT_PREREG = "mode_a_elliptic/configs/m3_preregistration.yaml"
FEATURE_MODULE = "mode_a_elliptic/structural_features.py"
N_BASE, N_LOCAL, N_STRUCT = 165, 93, len(STRUCTURAL_FEATURE_NAMES)
COLUMN_SETS = {
    "all": list(range(N_BASE + N_STRUCT)),                                         # 173
    "local+struct": list(range(N_LOCAL)) + list(range(N_BASE, N_BASE + N_STRUCT)),  # 101
    "struct": list(range(N_BASE, N_BASE + N_STRUCT)),                               # 8
}


# ── Setup ────────────────────────────────────────────────────────────────────

def load_m3_prereg(path: str) -> Tuple[Dict[str, Any], str]:
    with open(path, encoding="utf-8") as f:
        pre = yaml.safe_load(f)
    return pre, C._sha256(path)


@dataclasses.dataclass
class AugData:
    base: C.Data
    sp_aug: Any                 # TemporalSplits over the 173 columns (scaler fitted on train nodes)
    struct_raw: np.ndarray
    struct_info: Dict[str, int]


def load_aug(m2_prereg: Dict[str, Any], data_dir: Optional[str]) -> AugData:
    base = C.load_data(m2_prereg, data_dir, mask_test_labels=False)
    ds = base.ds
    Xs, info = compute_structural_features(ds.edge_index, ds.timesteps, ds.num_nodes)
    feats = np.concatenate([ds.features.astype(np.float32), Xs], axis=1)
    s = m2_prereg["protocol"]["split"]
    sp_aug = create_temporal_splits(ds.timesteps, ds.labels, feats, train_range=tuple(s["train"]),
                                    val_range=tuple(s["val"]), test_range=tuple(s["test"]))
    # the first 165 scaled columns must equal the M2 matrix exactly (per-column scaler)
    assert np.array_equal(sp_aug.x_scaled[:, :N_BASE], base.sp.x_scaled), "augmented matrix differs from M2 on the 165 columns"
    for m in ("train_mask", "val_mask", "test_mask"):
        assert np.array_equal(getattr(sp_aug, m), getattr(base.sp, m))
    return AugData(base, sp_aug, Xs, info)


def run_m3_config(spec: Dict[str, Any], hp: Dict[str, Any], aug: AugData, seed: int, max_epochs: int,
                  name: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Same call path as mode_a_elliptic.m2.common.run_config, on the selected column set."""
    ds = aug.base.ds
    cols = COLUMN_SETS[spec["columns"]]
    sp = dataclasses.replace(aug.sp_aug, x_scaled=np.ascontiguousarray(aug.sp_aug.x_scaled[:, cols]))
    rec: Dict[str, Any] = {}
    common = dict(seed=seed, record=rec, evaluate_test=True)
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
        elif kind == "hybrid":
            assert spec["columns"] == "all"   # local block (93) first, then 72 aggregated + 8 structural
            m = B.train_eval_hybrid_gcn(ds, sp, local_dim=N_LOCAL, model_name=name, **nk)[0]
        else:
            raise ValueError(kind)
    rec["config"] = name
    rec["feature_dim"] = len(cols)
    return m, rec


def _check_committed(paths: List[str]) -> None:
    for p in paths:
        if not C.git_committed_unchanged(p):
            raise SystemExit(f"{p} must be committed (and unchanged) before the M3 final run")


# ── explore ──────────────────────────────────────────────────────────────────

def cmd_explore(args) -> str:
    m2pre, _ = C.load_prereg(C.DEFAULT_PREREG)
    aug = load_aug(m2pre, args.data_dir)
    ds = aug.base.ds
    s = m2pre["protocol"]["split"]["train"]
    tr = (ds.timesteps >= s[0]) & (ds.timesteps <= s[1])
    ill, lic = tr & (ds.labels == 1), tr & (ds.labels == 0)
    X = aug.struct_raw
    base = aug.base.sp.x_scaled[tr]
    rows = []
    for i, n in enumerate(STRUCTURAL_FEATURE_NAMES):
        v = X[:, i]
        binary = n in ("fan_in", "fan_out", "chain_hop", "split_rejoin")
        disp = v if binary else np.expm1(v)
        st = v[tr]
        if st.std() > 0:
            c = (base - base.mean(0)) / np.where(base.std(0) > 0, base.std(0), 1)
            z = (st - st.mean()) / st.std()
            corr = np.abs(c.T @ z / len(z))
            j = int(np.nanargmax(corr))
            maxc, maxj = float(corr[j]), j
        else:
            maxc, maxj = float("nan"), None
        rows.append({"feature": n, "binary": binary,
                     "illicit_mean": float(disp[ill].mean()), "licit_mean": float(disp[lic].mean()),
                     "all_train_nodes_mean": float(disp[tr].mean()),
                     "ratio_illicit_to_licit": float(disp[ill].mean() / disp[lic].mean()) if disp[lic].mean() > 0 else None,
                     "max_abs_corr_with_165": maxc,
                     "most_correlated_column": None if maxj is None else ("local_%d" % maxj if maxj < 93 else "agg_%d" % (maxj - 93))})
    res = {"split": "train (ts 1-30) only; validation/test labels not read", "n_illicit": int(ill.sum()),
           "n_licit": int(lic.sum()), "edge_info": aug.struct_info, "features": rows}
    out = os.path.join(args.out_root, args.run_id or "m3_explore_" + _dt.datetime.now().strftime("%Y%m%d_%H%M%S"))
    os.makedirs(out, exist_ok=False)
    C.write_json(os.path.join(out, "explore.json"), res)
    L = ["# M3 explore: structural patterns in the training period (ts 1-30, labeled only)", "",
         f"Illicit {res['n_illicit']:,} · licit {res['n_licit']:,}. Binary features: share of transactions; "
         "others: mean of the raw count. Correlation = max |Pearson r| with any of the 165 scaled features (train nodes).", "",
         "| Feature | Illicit | Licit | Illicit / licit | Max abs corr with 165 | Most correlated column |", "|---|---|---|---|---|---|"]
    for r in rows:
        ratio = "n/a" if r["ratio_illicit_to_licit"] is None else f"{r['ratio_illicit_to_licit']:.2f}"
        L.append(f"| {r['feature']} | {r['illicit_mean']:.3f} | {r['licit_mean']:.3f} | {ratio} | {r['max_abs_corr_with_165']:.2f} | {r['most_correlated_column']} |")
    L += ["", f"Edges: {aug.struct_info}"]
    with open(os.path.join(out, "explore.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"[m3-explore] -> {out}")
    return out


# ── final / verify ───────────────────────────────────────────────────────────

def _setup(args):
    pre, sha = load_m3_prereg(args.prereg)
    m2pre, m2sha = C.load_prereg(pre["m2"]["preregistration"])
    lock_path = pre["m2"]["lock_file"]
    if C._sha256(lock_path) != pre["m2"]["lock_sha256"]:
        raise SystemExit("M2 lock file differs from the one recorded in the M3 pre-registration")
    if m2sha != pre["m2"]["preregistration_sha256"]:
        raise SystemExit("M2 pre-registration differs from the one recorded in the M3 pre-registration")
    with open(lock_path, encoding="utf-8") as f:
        lock = json.load(f)
    return pre, sha, m2pre, lock


def _train_and_save(name, spec, hp, aug, seed, max_epochs, out, ckpt_root, pred_dir):
    t0 = time.time()
    metrics, rec = run_m3_config(spec, hp, aug, seed, max_epochs, name)
    secs = round(time.time() - t0, 2)
    sp = aug.sp_aug
    test_probs = np.asarray(rec["test_probs"], dtype=np.float64)
    assert test_probs.shape == (int(sp.test_mask.sum()),)
    ck = K.save_checkpoint(rec, ckpt_root, seed) if ckpt_root else None
    if pred_dir:
        np.savez_compressed(os.path.join(pred_dir, f"{name}_seed{seed}.npz"), test_probs=test_probs,
                            val_probs=np.asarray(rec["val_probs"], dtype=np.float64), threshold=rec["threshold"])
    return metrics, rec, test_probs, secs, ck


def cmd_final(args) -> str:
    pre, sha, m2pre, lock = _setup(args)
    if not args.allow_uncommitted:
        _check_committed([args.prereg, pre["m2"]["lock_file"], FEATURE_MODULE])
    if C._sha256(FEATURE_MODULE) != pre["feature_module_sha256"]:
        raise SystemExit("structural_features.py differs from the version recorded in the M3 pre-registration")
    C.set_threads(m2pre)
    configs = args.configs or list(pre["configs"])
    seeds = [int(s) for s in pre["seeds"]]
    max_epochs = int(m2pre["protocol"]["max_epochs"])
    run_id = args.run_id or "m3_final_" + _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    out = os.path.join(args.out_root, run_id)
    C.assert_not_frozen(out, pre)
    if os.path.exists(out) and not args.resume:
        raise SystemExit(f"refusing to overwrite {out} (use --resume)")
    os.makedirs(out, exist_ok=True)
    ckpt_root, pred_dir = os.path.join(out, "checkpoints"), os.path.join(out, "predictions")
    os.makedirs(ckpt_root, exist_ok=True)
    os.makedirs(pred_dir, exist_ok=True)
    aug = load_aug(m2pre, args.data_dir)
    ds, sp = aug.base.ds, aug.sp_aug
    prov = C.base_provenance("m3-final", run_id, args.prereg, sha, aug.base, None)
    prov.update(m2_lock_file=pre["m2"]["lock_file"], m2_lock_sha256=C._sha256(pre["m2"]["lock_file"]),
                feature_module_sha256=C._sha256(FEATURE_MODULE), structural_edge_info=aug.struct_info,
                configs=configs, seeds=seeds, max_epochs=max_epochs, resumed=bool(args.resume),
                test_overrides_used=bool(args.configs) or bool(args.allow_uncommitted))
    prov_path = os.path.join(out, "provenance.json")
    C.write_json(prov_path, prov)
    y_test, ts_test = ds.labels[sp.test_mask], ds.timesteps[sp.test_mask]
    np.savez_compressed(os.path.join(pred_dir, "test_index.npz"), txId=ds.node_ids[sp.test_mask], timestep=ts_test, y_true=y_test)
    runs_path = os.path.join(out, "runs.jsonl")
    done = {(r["config"], int(r["seed"])) for r in C.read_jsonl(runs_path)} if os.path.exists(runs_path) else set()
    t_start = time.time()
    try:
        for seed in seeds:
            for name in configs:
                if (name, seed) in done:
                    continue
                spec = pre["configs"][name]
                hp = lock["configs"][spec["hyperparameters_from"]]["hyperparameters"]
                metrics, rec, tp, secs, ck = _train_and_save(name, spec, hp, aug, seed, max_epochs, out, ckpt_root, pred_dir)
                row = {"config": name, "seed": seed, "hyperparameters": hp, "hyperparameters_from": spec["hyperparameters_from"],
                       "columns": spec["columns"], "seconds": secs, "checkpoint": os.path.relpath(ck, out).replace(os.sep, "/"),
                       "training": C.training_info(rec), "metrics": metrics, "cost": None,
                       "per_timestep": evaluate_temporal_breakdown(y_test, tp, ts_test, threshold=rec["threshold"])}
                C.append_jsonl(runs_path, row)
                print(f"[m3-final] seed {seed} {name:16s} F1={metrics['f1']:.4f} PR-AUC={metrics['pr_auc']:.4f} "
                      f"thr={metrics['threshold']:.3f} best_epoch={rec.get('best_epoch')} ({secs:.0f}s)", flush=True)
        K.write_manifest(out)
        prov.update(status="completed", finished=_dt.datetime.now().isoformat(timespec="seconds"),
                    wall_seconds_this_session=round(time.time() - t_start, 1))
        C.write_json(prov_path, prov)
    except BaseException as exc:
        prov.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        C.write_json(prov_path, prov)
        raise
    print(f"[m3-final] done -> {out}", flush=True)
    return out


def cmd_verify(args) -> str:
    pre, sha, m2pre, lock = _setup(args)
    C.set_threads(m2pre)
    seed = args.seed or int(pre["seeds"][0])
    aug = load_aug(m2pre, args.data_dir)
    max_epochs = int(m2pre["protocol"]["max_epochs"])
    rows, ok = [], True
    for name, spec in pre["configs"].items():
        hp = lock["configs"][spec["hyperparameters_from"]]["hyperparameters"]
        _, rec, tp, _, _ = _train_and_save(name, spec, hp, aug, seed, max_epochs, None, None, None)
        saved = np.load(os.path.join(args.final, "predictions", f"{name}_seed{seed}.npz"))["test_probs"]
        d = float(np.max(np.abs(saved - tp)))
        rows.append({"config": name, "seed": seed, "identical": bool(np.array_equal(saved, tp)), "max_abs_diff": d})
        ok &= rows[-1]["identical"]
        print(f"[m3-verify] {name:16s} seed {seed}: identical={rows[-1]['identical']} max|d|={d}", flush=True)
    out = os.path.join(args.final, "verify_retrain.json")
    C.write_json(out, {"all_identical": ok, "rows": rows})
    print(f"[m3-verify] all_identical={ok} -> {out}")
    return out


# ── stats ────────────────────────────────────────────────────────────────────

def _load_runs(dirs_cfgs: List[Tuple[str, List[str]]]):
    runs, probs, thr = [], {}, {}
    y = ts = None
    for d, cfgs in dirs_cfgs:
        idx = np.load(os.path.join(d, "predictions", "test_index.npz"))
        if y is None:
            y, ts = idx["y_true"].astype(int), idx["timestep"].astype(int)
        else:
            assert np.array_equal(y, idx["y_true"]) and np.array_equal(ts, idx["timestep"])
        for r in C.read_jsonl(os.path.join(d, "runs.jsonl")):
            if r["config"] not in cfgs:
                continue
            runs.append(r)
            z = np.load(os.path.join(d, "predictions", f"{r['config']}_seed{r['seed']}.npz"))
            probs.setdefault(r["config"], {})[int(r["seed"])] = z["test_probs"]
            thr.setdefault(r["config"], {})[int(r["seed"])] = float(z["threshold"])
    return runs, {"y": y, "ts": ts, "probs": probs, "thr": thr}


def cmd_stats(args) -> str:
    pre, sha = load_m3_prereg(args.prereg)
    st = pre["statistics"]
    m3cfgs = list(pre["configs"])
    m2cfgs = sorted({c for ab in st["primary_comparisons"] + st.get("secondary_comparisons", []) for c in ab} - set(m3cfgs))
    runs, P = _load_runs([(args.final, m3cfgs), (pre["m2"]["final_run"], m2cfgs)])
    seeds = [int(s) for s in pre["seeds"]]
    cfgs = m3cfgs + m2cfgs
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
    res = {"final_dir": args.final, "m2_final_dir": pre["m2"]["final_run"], "preregistration_sha256": sha, "seeds": seeds,
           "summary": S.summarise(runs, cfgs), "primary": primary, "secondary": secondary, "hierarchical_bootstrap": hb,
           "per_timestep": S.per_timestep(runs, P, cfgs, seeds, m2pre["per_timestep"]["windows"])}
    out = os.path.join(args.out_root, args.run_id or "m3_stats_" + _dt.datetime.now().strftime("%Y%m%d_%H%M%S"))
    C.assert_not_frozen(out, pre)
    os.makedirs(out, exist_ok=False)
    C.write_json(os.path.join(out, "stats.json"), res)
    f_ = S._f
    L = [f"# M3 statistics (structural pattern features)", "", f"Seeds {seeds}. Test ts 35-49, fixed validation threshold. "
         "M2 counterparts are read from the M2 final run (same seeds, same hyperparameters, bit-identically reproducible).", "",
         "| Config | Features | F1 | PR-AUC | ROC-AUC | Precision | Recall |", "|---|---|---|---|---|---|---|"]
    for c in cfgs:
        s = res["summary"][c]
        L.append(f"| {c} | {pre['configs'][c]['columns'] if c in pre['configs'] else 'M2'} | {f_(s['f1'])} | {f_(s['pr_auc'])} | "
                 f"{f_(s['roc_auc'])} | {f_(s['precision'])} | {f_(s['recall'])} |")
    L += ["", "## Primary comparisons (pre-registered)", "", "| a - b | Metric | Mean diff ± SD | a better | Wilcoxon p | Holm p | Hier. bootstrap 95% CI |", "|---|---|---|---|---|---|---|"]
    for r in primary:
        b = hb[f"{r['a']} - {r['b']} | {r['metric']}"]
        L.append(f"| {r['a']} - {r['b']} | {r['metric']} | {r['mean_diff']:+.4f} ± {r['sd_diff']:.4f} | {r['a_better_seeds']}/{r['n_seeds']} | "
                 f"{r['wilcoxon_p']:.4f} | {r['holm_p']:.4f} | [{b['ci95_low']:+.4f}, {b['ci95_high']:+.4f}] |")
    L += ["", "## Secondary (exploratory, unadjusted)", "", "| a - b | Metric | Mean diff ± SD | a better | Wilcoxon p |", "|---|---|---|---|---|"]
    for r in secondary:
        L.append(f"| {r['a']} - {r['b']} | {r['metric']} | {r['mean_diff']:+.4f} ± {r['sd_diff']:.4f} | {r['a_better_seeds']}/{r['n_seeds']} | {r['wilcoxon_p']:.4f} |")
    L += ["", "## Early (35-42) vs late (43-49)", "", "| Config | F1 early | F1 late | PR-AUC early | PR-AUC late |", "|---|---|---|---|---|"]
    for c, w in res["per_timestep"]["windows"].items():
        L.append(f"| {c} | {f_(w['early']['f1'])} | {f_(w['late']['f1'])} | {f_(w['early']['pr_auc'])} | {f_(w['late']['pr_auc'])} |")
    with open(os.path.join(out, "stats.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print(f"[m3-stats] -> {out}")
    return out


def main(argv: Optional[List[str]] = None):
    p = argparse.ArgumentParser(description="Milestone M3: structural pattern features.")
    p.add_argument("command", choices=["explore", "final", "verify", "stats"])
    p.add_argument("--prereg", default=DEFAULT_PREREG)
    p.add_argument("--data-dir", default=None)
    p.add_argument("--out-root", default="outputs/mode_a/runs")
    p.add_argument("--run-id", default=None)
    p.add_argument("--final", default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--configs", nargs="+", default=None, help="TESTS ONLY")
    p.add_argument("--allow-uncommitted", action="store_true", help="TESTS ONLY")
    a = p.parse_args(argv)
    return {"explore": cmd_explore, "final": cmd_final, "verify": cmd_verify, "stats": cmd_stats}[a.command](a)


if __name__ == "__main__":
    main()
