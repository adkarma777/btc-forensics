"""
mode_a_elliptic/m7/run.py
-------------------------
Milestone M7 final evaluation and statistics (defending T2G). Same protocol as M2/M5/M6: train ts 1-30
(transform fitted on ts <= 30 nodes only), early stopping and F1-max threshold on validation ts 31-34, test
ts 35-49 evaluated once at that fixed threshold. All configurations, references included, run in ONE
environment. Refuses to run unless the pre-registration, the lock file and the M6/M7 code are committed unchanged.

  python -m mode_a_elliptic.m7.run final --run-id m7_final_YYYYMMDD [--configs ...] [--seeds ...] [--tag a] [--device cuda]
  python -m mode_a_elliptic.m7.run stats --final outputs/mode_a/runs/m7_final_YYYYMMDD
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
from mode_a_elliptic.m6 import core as m6
from mode_a_elliptic.m7 import core
from shared.evaluate import calculate_forensic_metrics, evaluate_temporal_breakdown, find_optimal_threshold

DEFAULT_PREREG = "mode_a_elliptic/configs/m7_preregistration.yaml"
CODE = ["mode_a_elliptic/m6/core.py", "mode_a_elliptic/m7/core.py", "mode_a_elliptic/m7/run.py",
        "mode_a_elliptic/models_advanced.py"]


def load_pre(path: str):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f), C._sha256(path)


def check_lock(pre, sha, allow_uncommitted: bool) -> Dict[str, Any]:
    lock_path = pre["final"]["lock_file"]
    if not allow_uncommitted:
        for p in [DEFAULT_PREREG, lock_path] + CODE:
            if not C.git_committed_unchanged(p):
                raise SystemExit(f"{p} must be committed (and unchanged) before the M7 final evaluation")
    with open(lock_path, encoding="utf-8") as f:
        lock = json.load(f)
    if lock["preregistration_sha256"] != sha:
        raise SystemExit("lock file was not produced under the current M7 pre-registration")
    return lock


def assert_intra_timestep(ds) -> int:
    e = ds.edge_index
    bad = int(np.sum(ds.timesteps[e[0]] != ds.timesteps[e[1]]))
    if bad:
        raise SystemExit(f"{bad} edges cross timesteps: the cross-fitting argument does not hold")
    return int(e.shape[1])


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
    ds = m6.load(a.data_dir, mask_test_labels=False)
    n_edges = assert_intra_timestep(ds)
    prov = {"kind": "m7-final", "preregistration_sha256": sha, "lock_sha256": C._sha256(pre["final"]["lock_file"]),
            "code_sha256": {p: C._sha256(p) for p in CODE}, "git_commit": C._git("rev-parse", "HEAD"),
            "configs": configs, "seeds": seeds, "device": a.device, "test_overrides_used": bool(a.allow_uncommitted),
            "intra_timestep_edges_checked": n_edges,
            "started": _dt.datetime.now().isoformat(timespec="seconds"), "status": "running"}
    C.write_json(os.path.join(out, f"provenance{tag}.json"), prov)
    runs_path = os.path.join(out, f"runs{tag}.jsonl")
    done = {(r["config"], int(r["seed"])) for r in C.read_jsonl(runs_path)}
    real: Dict[str, m6.Period] = {}
    for cfg in configs:
        L = lock["configs"][cfg]
        tf = L.get("transform", "standard")
        if tf not in real:
            real[tf] = core.build_period(ds, {"transform": tf}, 0)
        R = real[tf]
        y_val, y_test = R.y[R.eval_sets["val"]].numpy(), R.y[R.eval_sets["test"]].numpy()
        ts_test = R.ts[R.eval_sets["test"].numpy()]
        if not os.path.exists(os.path.join(out, "predictions", "test_index.npz")):
            np.savez_compressed(os.path.join(out, "predictions", "test_index.npz"),
                                txId=ds.node_ids[R.node_index[R.eval_sets["test"].numpy()]], timestep=ts_test,
                                y_true=y_test, val_y_true=y_val)
        variant = L.get("edges", "real") != "real" or L.get("labels", "real") != "real"
        for seed in seeds:
            if (cfg, seed) in done:
                continue
            t0 = time.time()
            P = core.build_period(ds, L, seed) if variant else R
            assert torch.equal(P.eval_sets["test"], R.eval_sets["test"]) and torch.equal(P.eval_sets["val"], R.eval_sets["val"])
            res = core.run_one(L, P, seed, a.device)
            pr = res["probs"]
            # the threshold is chosen on the labels the model was trained under (permuted ones for the leakage test);
            # every test metric uses the REAL test labels
            yv_used = P.y[P.eval_sets["val"]].numpy()
            thr, vf1 = find_optimal_threshold(yv_used, pr["val"])
            m = calculate_forensic_metrics(y_test, pr["test"], threshold=float(thr))
            m["threshold"] = float(thr)
            np.savez_compressed(os.path.join(out, "predictions", f"{cfg}_seed{seed}.npz"), test_probs=pr["test"],
                                val_probs=pr["val"], threshold=float(thr))
            row = {"config": cfg, "seed": seed, "spec": L, "seconds": round(time.time() - t0, 1),
                   "training": {"val_pr_auc": float(S.average_precision(yv_used, pr["val"])), "val_f1": float(vf1),
                                "threshold": float(thr), "n_params": int(res.get("n_params", 0)),
                                "best_epoch": res.get("best_epoch")},
                   "cost": None, "hyperparameters": L.get("hp"), "metrics": m,
                   "per_timestep": evaluate_temporal_breakdown(y_test, pr["test"], ts_test, threshold=float(thr))}
            C.append_jsonl(runs_path, row)
            print(f"[m7-final] {cfg:22s} seed {seed}: F1={m['f1']:.4f} PR-AUC={m['pr_auc']:.4f} ({row['seconds']:.0f}s)", flush=True)
    prov.update(status="completed", finished=_dt.datetime.now().isoformat(timespec="seconds"))
    C.write_json(os.path.join(out, f"provenance{tag}.json"), prov)
    return out


def cmd_stats(a) -> str:
    pre, sha = load_pre(a.prereg)
    st = pre["statistics"]
    runs: List[Dict[str, Any]] = []
    for p in sorted(glob.glob(os.path.join(a.final, "runs*.jsonl"))):
        runs += C.read_jsonl(p)
    seeds = [int(s) for s in pre["final"]["eval_seeds"]]
    cfgs = list(pre["final"]["configs"])
    for c in cfgs:
        got = sorted(int(r["seed"]) for r in runs if r["config"] == c)
        if got != sorted(seeds):
            raise SystemExit(f"final runs for {c} incomplete or duplicated: {got}")
    for d in glob.glob(os.path.join(a.final, "provenance*.json")):
        pv = json.load(open(d, encoding="utf-8"))
        if pv["preregistration_sha256"] != sha or pv.get("test_overrides_used"):
            raise SystemExit(f"{d}: not produced under the committed M7 pre-registration")
    idx = np.load(os.path.join(a.final, "predictions", "test_index.npz"))
    probs, thrs = {}, {}
    for r in runs:
        z = np.load(os.path.join(a.final, "predictions", f"{r['config']}_seed{r['seed']}.npz"))
        probs.setdefault(r["config"], {})[int(r["seed"])] = z["test_probs"]
        thrs.setdefault(r["config"], {})[int(r["seed"])] = float(z["threshold"])
    y = idx["y_true"].astype(int)
    P = {"y": y, "ts": idx["timestep"].astype(int), "probs": probs, "thr": thrs}
    hb_cfg = st["hierarchical_bootstrap"]

    def compare(pairs, adjust):
        rows = []
        for m in st["metrics"]:
            rr = [S.seed_level(runs, x, yb, m, seeds) for x, yb in pairs]
            if adjust:
                for r, h in zip(rr, S.holm([1.0 if r["wilcoxon_p"] is None else r["wilcoxon_p"] for r in rr])):
                    r["holm_p"] = h
            rows += rr
        hb = S.hierarchical_bootstrap(P, [tuple(c) for c in pairs], list(st["metrics"]), seeds,
                                      int(hb_cfg["n_boot"]), int(hb_cfg["seed"]))
        for r in rows:
            b = hb[f"{r['a']} - {r['b']} | {r['metric']}"]
            r["boot_ci95"] = [b["ci95_low"], b["ci95_high"]]
            if adjust:
                r["claim"] = bool(r["mean_diff"] > 0 and r["holm_p"] < st["alpha"] and b["ci95_low"] > 0)
        return rows

    primary = compare(st["primary_comparisons"], True)
    secondary = compare(st.get("secondary_comparisons", []), False)
    prevalence = float(y.mean())
    gate = pre["leakage_gate"]
    perm = [float(r["metrics"]["pr_auc"]) for r in runs if r["config"] == gate["config"]]
    gate_res = {"config": gate["config"], "test_prevalence": prevalence, "mean_pr_auc": float(np.mean(perm)),
                "max_pr_auc": float(np.max(perm)), "limit": prevalence + float(gate["margin"]),
                "passed": bool(np.mean(perm) < prevalence + float(gate["margin"]))}
    windows = {"early": [35, 42], "late": [43, 49]}
    res = {"preregistration_sha256": sha, "final_dir": a.final, "seeds": seeds, "leakage_gate": gate_res,
           "summary": S.summarise(runs, cfgs, seeds), "primary": primary, "secondary": secondary,
           "per_timestep": S.per_timestep(runs, P, cfgs, seeds, windows)}
    out = os.path.join(a.out_root, a.run_id or "m7_stats_" + _dt.datetime.now().strftime("%Y%m%d_%H%M%S"))
    os.makedirs(out, exist_ok=False)
    C.write_json(os.path.join(out, "stats.json"), res)
    f_ = S._f
    g = gate_res
    L = ["# M7 statistics (defending T2G)", "", f"Seeds {seeds}. Test ts 35-49 at the validation threshold; all configs in one environment.", "",
         f"**Leakage gate ({g['config']}): {'PASSED' if g['passed'] else 'FAILED'}** - mean test PR-AUC {g['mean_pr_auc']:.4f} "
         f"(max {g['max_pr_auc']:.4f}) vs limit {g['limit']:.4f} (test prevalence {g['test_prevalence']:.4f} + {gate['margin']}).", "",
         "| Config | F1 | PR-AUC | ROC-AUC | Precision | Recall |", "|---|---|---|---|---|---|"]
    for c in cfgs:
        s_ = res["summary"][c]
        L.append(f"| {c} | {f_(s_['f1'])} | {f_(s_['pr_auc'])} | {f_(s_['roc_auc'])} | {f_(s_['precision'])} | {f_(s_['recall'])} |")
    L += ["", "## Primary comparisons (pre-registered; claim = positive AND Holm p < 0.05 AND bootstrap CI > 0)", "",
          "| a - b | Metric | Mean diff ± SD | a better | Wilcoxon p | Holm p | Hier. bootstrap 95% CI | Claim |", "|---|---|---|---|---|---|---|---|"]
    for r in primary:
        L.append(f"| {r['a']} - {r['b']} | {r['metric']} | {r['mean_diff']:+.4f} ± {r['sd_diff']:.4f} | {r['a_better_seeds']}/{r['n_seeds']} | "
                 f"{r['wilcoxon_p']:.4f} | {r['holm_p']:.4f} | [{r['boot_ci95'][0]:+.4f}, {r['boot_ci95'][1]:+.4f}] | {'YES' if r['claim'] else 'no'} |")
    L += ["", "## Secondary (exploratory, unadjusted)", "",
          "| a - b | Metric | Mean diff ± SD | a better | Wilcoxon p | Hier. bootstrap 95% CI |", "|---|---|---|---|---|---|"]
    for r in secondary:
        L.append(f"| {r['a']} - {r['b']} | {r['metric']} | {r['mean_diff']:+.4f} ± {r['sd_diff']:.4f} | {r['a_better_seeds']}/{r['n_seeds']} | "
                 f"{r['wilcoxon_p']:.4f} | [{r['boot_ci95'][0]:+.4f}, {r['boot_ci95'][1]:+.4f}] |")
    L += ["", "## Early (35-42) vs late (43-49)", "", "| Config | F1 early | F1 late | PR-AUC early | PR-AUC late |", "|---|---|---|---|---|"]
    for c, w in res["per_timestep"]["windows"].items():
        L.append(f"| {c} | {f_(w['early']['f1'])} | {f_(w['late']['f1'])} | {f_(w['early']['pr_auc'])} | {f_(w['late']['pr_auc'])} |")
    with open(os.path.join(out, "stats.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print(f"[m7-stats] -> {out}")
    return out


def main(argv: Optional[List[str]] = None):
    p = argparse.ArgumentParser(description="Milestone M7 final evaluation (defending T2G).")
    p.add_argument("command", choices=["final", "stats"])
    p.add_argument("--prereg", default=DEFAULT_PREREG)
    p.add_argument("--data-dir", default=None)
    p.add_argument("--out-root", default="outputs/mode_a/runs")
    p.add_argument("--run-id", default=None)
    p.add_argument("--final", default=None)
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
