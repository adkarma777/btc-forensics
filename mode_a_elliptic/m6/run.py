"""
mode_a_elliptic/m6/run.py
-------------------------
Milestone M6 final evaluation and statistics.

  final  10-seed evaluation of every configuration in the committed lock file. Protocol identical to
         M2/M5: train ts 1-30 (transform fitted on ts <= 30 nodes only), early stopping and F1-max
         threshold on validation ts 31-34, test ts 35-49 evaluated once at that fixed threshold.
         Refuses to run unless the pre-registration, the lock file and the M6 code are committed unchanged.
  stats  pre-registered comparisons (exact Wilcoxon + Holm, hierarchical bootstrap), M2 references.

  python -m mode_a_elliptic.m6.run final --run-id m6_final_YYYYMMDD [--configs ...] [--seeds ...] [--tag a] [--device cuda]
  python -m mode_a_elliptic.m6.run stats --final outputs/mode_a/runs/m6_final_YYYYMMDD [--final-extra dir ...]
"""

from __future__ import annotations

import argparse
import datetime as _dt
import glob
import json
import os
import time
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import yaml

from mode_a_elliptic.m2 import common as C
from mode_a_elliptic.m2 import stats as S
from mode_a_elliptic.m6 import core
from shared.evaluate import calculate_forensic_metrics, evaluate_temporal_breakdown, find_optimal_threshold

DEFAULT_PREREG = "mode_a_elliptic/configs/m6_preregistration.yaml"
CODE = ["mode_a_elliptic/m6/core.py", "mode_a_elliptic/m6/run.py", "mode_a_elliptic/models_advanced.py"]


def load_pre(path: str):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f), C._sha256(path)


def check_lock(pre, sha, allow_uncommitted: bool) -> Dict[str, Any]:
    lock_path = pre["final"]["lock_file"]
    if not allow_uncommitted:
        for p in [DEFAULT_PREREG, lock_path] + CODE:
            if not C.git_committed_unchanged(p):
                raise SystemExit(f"{p} must be committed (and unchanged) before the M6 final evaluation")
    with open(lock_path, encoding="utf-8") as f:
        lock = json.load(f)
    if lock["preregistration_sha256"] != sha:
        raise SystemExit("lock file was not produced under the current M6 pre-registration")
    return lock


NPARAMS = [0]   # parameters of one GNN member (0 for tree-only models)


def member_seeds(seed: int, k: int) -> List[int]:
    return [seed] if k <= 1 else [seed * 100 + j for j in range(k)]


def run_one(L: Dict[str, Any], P: core.Period, seed: int, device: str) -> Dict[str, np.ndarray]:
    """Validation and test probabilities of one configuration for one evaluation seed."""
    kind = L.get("kind", "gnn")
    names = ("val", "test")
    if kind == "rf":
        return {n: core.rf_probs(P, seed, n, **L.get("rf", {})) for n in names}
    if kind == "tree":
        return {n: core.tree_probs(P, seed, L.get("tree", "hgb"), n, L.get("tree_kw")) for n in names}
    k = int(L.get("ensemble", 1))
    outs = []
    for s in member_seeds(seed, k):
        if kind == "tree2gnn":
            res = core.train_model(core.with_tree_scores(P, s, L.get("tree", "hgb"), L.get("tree_kw")), L["flags"], L["hp"],
                                   L.get("recipe", {}), s, predict=names, device=device)
            outs.append(res["probs"])
            NPARAMS[0] = res["n_params"]
        elif kind == "stack":
            outs.append(core.stack_probs(P, L["flags"], L["hp"], L.get("recipe", {}), s, predict=names,
                                         tree=L.get("tree", "rf"), device=device, tree_kw=L.get("tree_kw")))
        else:
            res = core.train_model(P, L["flags"], L["hp"], L.get("recipe", {}), s, predict=names, device=device)
            outs.append(res["probs"])
            NPARAMS[0] = res["n_params"]
    return {n: np.mean([o[n] for o in outs], axis=0) for n in names}


def cmd_final(a) -> str:
    pre, sha = load_pre(a.prereg)
    lock = check_lock(pre, sha, a.allow_uncommitted)
    torch.set_num_threads(a.threads)
    seeds = [int(s) for s in pre["final"]["eval_seeds"]]
    if a.seeds:
        if not set(a.seeds) <= set(seeds):
            raise SystemExit("--seeds must be a subset of the pre-registered eval seeds")
        seeds = [s for s in seeds if s in set(a.seeds)]
    configs = a.configs or list(lock["configs"])
    out = os.path.join(a.out_root, a.run_id)
    tag = ("_" + a.tag) if a.tag else ""
    os.makedirs(os.path.join(out, "predictions"), exist_ok=True)
    ds = core.load(a.data_dir, mask_test_labels=False)
    periods: Dict[str, core.Period] = {}
    prov = {"kind": "m6-final", "preregistration_sha256": sha, "lock_sha256": C._sha256(pre["final"]["lock_file"]),
            "code_sha256": {p: C._sha256(p) for p in CODE}, "git_commit": C._git("rev-parse", "HEAD"),
            "configs": configs, "seeds": seeds, "device": a.device, "test_overrides_used": bool(a.allow_uncommitted),
            "started": _dt.datetime.now().isoformat(timespec="seconds"), "status": "running"}
    C.write_json(os.path.join(out, f"provenance{tag}.json"), prov)
    runs_path = os.path.join(out, f"runs{tag}.jsonl")
    done = {(r["config"], int(r["seed"])) for r in C.read_jsonl(runs_path)}
    for cfg in configs:
        L = lock["configs"][cfg]
        tf = L.get("transform", "standard")
        if tf not in periods:
            periods[tf] = core.make_period(ds, 30, [("val", 31, 34), ("test", 35, 49)], tf)
        P = periods[tf]
        y_val = P.y[P.eval_sets["val"]].numpy()
        y_test = P.y[P.eval_sets["test"]].numpy()
        ts_test = P.ts[P.eval_sets["test"].numpy()]
        if not os.path.exists(os.path.join(out, "predictions", "test_index.npz")):
            np.savez_compressed(os.path.join(out, "predictions", "test_index.npz"),
                                txId=ds.node_ids[P.node_index[P.eval_sets["test"].numpy()]], timestep=ts_test,
                                y_true=y_test, val_y_true=y_val)
        for seed in seeds:
            if (cfg, seed) in done:
                continue
            t0 = time.time()
            NPARAMS[0] = 0
            pr = run_one(L, P, seed, a.device)
            thr, vf1 = find_optimal_threshold(y_val, pr["val"])
            m = calculate_forensic_metrics(y_test, pr["test"], threshold=float(thr))
            m["threshold"] = float(thr)
            np.savez_compressed(os.path.join(out, "predictions", f"{cfg}_seed{seed}.npz"), test_probs=pr["test"],
                                val_probs=pr["val"], threshold=float(thr))
            row = {"config": cfg, "seed": seed, "spec": L, "seconds": round(time.time() - t0, 1),
                   "training": {"val_pr_auc": float(S.average_precision(y_val, pr["val"])), "val_f1": float(vf1),
                                "threshold": float(thr), "n_params": int(NPARAMS[0])},
                   "cost": None, "hyperparameters": L.get("hp"),
                   "metrics": m, "per_timestep": evaluate_temporal_breakdown(y_test, pr["test"], ts_test, threshold=float(thr))}
            C.append_jsonl(runs_path, row)
            print(f"[m6-final] {cfg:28s} seed {seed}: F1={m['f1']:.4f} PR-AUC={m['pr_auc']:.4f} ({row['seconds']:.0f}s)", flush=True)
    prov.update(status="completed", finished=_dt.datetime.now().isoformat(timespec="seconds"))
    C.write_json(os.path.join(out, f"provenance{tag}.json"), prov)
    return out


def cmd_stats(a) -> str:
    pre, sha = load_pre(a.prereg)
    st = pre["statistics"]
    dirs = [a.final] + (a.final_extra or [])
    runs: List[Dict[str, Any]] = []
    loc: Dict[str, str] = {}
    for d in dirs:
        for p in sorted(glob.glob(os.path.join(d, "runs*.jsonl"))):
            for r in C.read_jsonl(p):
                runs.append(r)
                loc[r["config"]] = d
    m6cfgs = sorted({r["config"] for r in runs})
    singles = sorted({c for ab in st["primary_comparisons"] + st.get("secondary_comparisons", []) for c in ab} - set(m6cfgs))
    m2dir = pre["m2_final_run"]
    m2runs = [r for r in C.read_jsonl(os.path.join(m2dir, "runs.jsonl")) if r["config"] in singles]
    idx = np.load(os.path.join(a.final, "predictions", "test_index.npz"))
    idx2 = np.load(os.path.join(m2dir, "predictions", "test_index.npz"))
    assert np.array_equal(idx["y_true"], idx2["y_true"]) and np.array_equal(idx["timestep"], idx2["timestep"])
    assert np.array_equal(idx["txId"], idx2["txId"])
    seeds = [int(s) for s in pre["final"]["eval_seeds"]]
    for c in m6cfgs:
        got = sorted(int(r["seed"]) for r in runs if r["config"] == c)
        if got != sorted(seeds):
            raise SystemExit(f"final runs for {c} incomplete or duplicated: {got}")
    probs, thrs = {}, {}
    for r in runs:
        z = np.load(os.path.join(loc[r["config"]], "predictions", f"{r['config']}_seed{r['seed']}.npz"))
        probs.setdefault(r["config"], {})[int(r["seed"])] = z["test_probs"]
        thrs.setdefault(r["config"], {})[int(r["seed"])] = float(z["threshold"])
    for r in m2runs:
        z = np.load(os.path.join(m2dir, "predictions", f"{r['config']}_seed{r['seed']}.npz"))
        probs.setdefault(r["config"], {})[int(r["seed"])] = z["test_probs"]
        thrs.setdefault(r["config"], {})[int(r["seed"])] = float(z["threshold"])
    allruns = runs + m2runs
    P = {"y": idx["y_true"].astype(int), "ts": idx["timestep"].astype(int), "probs": probs, "thr": thrs}
    primary = []
    for m in st["metrics"]:
        rows = [S.seed_level(allruns, x, y, m, seeds) for x, y in st["primary_comparisons"]]
        for r, h in zip(rows, S.holm([1.0 if r["wilcoxon_p"] is None else r["wilcoxon_p"] for r in rows])):
            r["holm_p"] = h
        primary += rows
    secondary = [S.seed_level(allruns, x, y, m, seeds) for x, y in st.get("secondary_comparisons", []) for m in st["metrics"]]
    hb = S.hierarchical_bootstrap(P, [tuple(c) for c in st["primary_comparisons"]], list(st["metrics"]), seeds,
                                  int(st["hierarchical_bootstrap"]["n_boot"]), int(st["hierarchical_bootstrap"]["seed"]))
    cfgs = m6cfgs + singles
    windows = {"early": [35, 42], "late": [43, 49]}
    res = {"preregistration_sha256": sha, "final_dirs": dirs, "seeds": seeds, "summary": S.summarise(allruns, cfgs, seeds),
           "primary": primary, "secondary": secondary, "hierarchical_bootstrap": hb,
           "per_timestep": S.per_timestep(allruns, P, cfgs, seeds, windows)}
    out = os.path.join(a.out_root, a.run_id or "m6_stats_" + _dt.datetime.now().strftime("%Y%m%d_%H%M%S"))
    os.makedirs(out, exist_ok=False)
    C.write_json(os.path.join(out, "stats.json"), res)
    f_ = S._f
    L = ["# M6 statistics", "", f"Seeds {seeds}. Test ts 35-49 at the validation threshold. M2 references: {', '.join(singles)}.", "",
         "| Config | F1 | PR-AUC | ROC-AUC | Precision | Recall |", "|---|---|---|---|---|---|"]
    for c in cfgs:
        s_ = res["summary"][c]
        L.append(f"| {c} | {f_(s_['f1'])} | {f_(s_['pr_auc'])} | {f_(s_['roc_auc'])} | {f_(s_['precision'])} | {f_(s_['recall'])} |")
    L += ["", "## Primary comparisons (pre-registered)", "",
          "| a - b | Metric | Mean diff ± SD | a better | Wilcoxon p | Holm p | Hier. bootstrap 95% CI |", "|---|---|---|---|---|---|---|"]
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
    with open(os.path.join(out, "stats.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print(f"[m6-stats] -> {out}")
    return out


def main(argv: Optional[List[str]] = None):
    p = argparse.ArgumentParser(description="Milestone M6 final evaluation.")
    p.add_argument("command", choices=["final", "stats"])
    p.add_argument("--prereg", default=DEFAULT_PREREG)
    p.add_argument("--data-dir", default=None)
    p.add_argument("--out-root", default="outputs/mode_a/runs")
    p.add_argument("--run-id", default=None)
    p.add_argument("--final", default=None)
    p.add_argument("--final-extra", nargs="+", default=None)
    p.add_argument("--configs", nargs="+", default=None)
    p.add_argument("--seeds", type=int, nargs="+", default=None)
    p.add_argument("--tag", default=None)
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--allow-uncommitted", action="store_true", help="TESTS ONLY")
    a = p.parse_args(argv)
    return {"final": cmd_final, "stats": cmd_stats}[a.command](a)


if __name__ == "__main__":
    main()
