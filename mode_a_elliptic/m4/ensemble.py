"""
mode_a_elliptic/m4/ensemble.py
------------------------------
Milestone M4: score-level ensembles of saved M2 final predictions (no training).

For each pre-registered ensemble and seed: weighted mean of the members' saved validation and test
probabilities; threshold re-derived on validation (find_optimal_threshold, as in M2); test metrics
at that threshold (calculate_forensic_metrics, as in M2). Then the pre-registered statistics.
Refuses to run unless the M4 pre-registration is committed and unchanged, and the M2 lock matches.

Usage:
  python -m app.main mode-a m4 --run-id m4_ensemble_20261116
"""

from __future__ import annotations

import argparse
import datetime as _dt
import os
from typing import Any, Dict, List, Optional

import numpy as np
import yaml

from mode_a_elliptic.m2 import common as C
from mode_a_elliptic.m2 import stats as S
from shared.evaluate import calculate_forensic_metrics, evaluate_temporal_breakdown, find_optimal_threshold

DEFAULT_PREREG = "mode_a_elliptic/configs/m4_preregistration.yaml"


def _load_member(m2dir: str, cfg: str, seed: int):
    z = np.load(os.path.join(m2dir, "predictions", f"{cfg}_seed{seed}.npz"))
    return np.asarray(z["val_probs"], dtype=np.float64), np.asarray(z["test_probs"], dtype=np.float64)


def build_ensemble(spec: Dict[str, Any], m2dir: str, seed: int, y_val: np.ndarray):
    members = spec["members"]
    P = [_load_member(m2dir, c, seed) for c in members]
    if "weights" in spec:
        w = [float(x) for x in spec["weights"]]
        chosen = None
    else:   # validation-only weight selection (secondary ensemble)
        best = None
        for w0 in spec["weight_grid_for_first_member"]:
            v = w0 * P[0][0] + (1 - w0) * P[1][0]
            ap = S.average_precision(y_val, v)
            if best is None or ap > best[0] + 1e-12:     # strict: ties keep the smaller weight (grid ascending)
                best = (ap, w0)
        w = [best[1], 1 - best[1]]
        chosen = best[1]
    val = sum(wi * p[0] for wi, p in zip(w, P))
    test = sum(wi * p[1] for wi, p in zip(w, P))
    return val, test, w, chosen


def main(argv: Optional[List[str]] = None) -> str:
    p = argparse.ArgumentParser(description="Milestone M4: score-level ensembles (no training).")
    p.add_argument("--prereg", default=DEFAULT_PREREG)
    p.add_argument("--out-root", default="outputs/mode_a/runs")
    p.add_argument("--run-id", default=None)
    p.add_argument("--allow-uncommitted", action="store_true", help="TESTS ONLY")
    a = p.parse_args(argv)

    with open(a.prereg, encoding="utf-8") as f:
        pre = yaml.safe_load(f)
    sha = C._sha256(a.prereg)
    if not a.allow_uncommitted and not C.git_committed_unchanged(a.prereg):
        raise SystemExit(f"{a.prereg} must be committed (and unchanged)")
    m2dir = pre["source"]["m2_final_run"]
    if C._sha256("mode_a_elliptic/configs/m2_selected_configs.json") != pre["source"]["m2_lock_sha256"]:
        raise SystemExit("M2 lock file differs from the one recorded in the M4 pre-registration")
    seeds = [int(s) for s in pre["seeds"]]
    out = os.path.join(a.out_root, a.run_id or "m4_ensemble_" + _dt.datetime.now().strftime("%Y%m%d_%H%M%S"))
    C.assert_not_frozen(out, pre)
    if os.path.exists(out):
        raise SystemExit(f"refusing to overwrite {out}")
    os.makedirs(os.path.join(out, "predictions"))

    idx = np.load(os.path.join(m2dir, "predictions", "test_index.npz"))
    y_test, ts_test, y_val = idx["y_true"].astype(int), idx["timestep"].astype(int), idx["val_y_true"].astype(int)
    np.savez_compressed(os.path.join(out, "predictions", "test_index.npz"), txId=idx["txId"], timestep=ts_test, y_true=y_test)

    runs: List[Dict[str, Any]] = []
    for name, spec in pre["ensembles"].items():
        for s in seeds:
            val, test, w, chosen = build_ensemble(spec, m2dir, s, y_val)
            thr, _ = find_optimal_threshold(y_val, val)
            metrics = calculate_forensic_metrics(y_test, test, threshold=thr)
            metrics["threshold"] = float(thr)
            np.savez_compressed(os.path.join(out, "predictions", f"{name}_seed{s}.npz"), test_probs=test, val_probs=val, threshold=thr)
            row = {"config": name, "seed": s, "members": spec["members"], "weights": w, "validation_chosen_weight": chosen,
                   "metrics": metrics, "seconds": 0.0, "hyperparameters": None, "cost": None,
                   "training": {"n_params": 0, "val_pr_auc": S.average_precision(y_val, val)},
                   "per_timestep": evaluate_temporal_breakdown(y_test, test, ts_test, threshold=thr)}
            C.append_jsonl(os.path.join(out, "runs.jsonl"), row)
            runs.append(row)
        print(f"[m4] {name}: done", flush=True)
    runs = C.read_jsonl(os.path.join(out, "runs.jsonl"))   # JSON round-trip: same key types as the M2 rows

    # statistics: ensembles + the M2 single models they are compared with
    st = pre["statistics"]
    ens = list(pre["ensembles"])
    singles = sorted({c for ab in st["primary_comparisons"] + st["secondary_comparisons"] for c in ab} - set(ens))
    m2runs = [r for r in C.read_jsonl(os.path.join(m2dir, "runs.jsonl")) if r["config"] in singles]
    allruns = runs + m2runs
    probs, thrs = {}, {}
    for r in runs:
        z = np.load(os.path.join(out, "predictions", f"{r['config']}_seed{r['seed']}.npz"))
        probs.setdefault(r["config"], {})[r["seed"]] = z["test_probs"]
        thrs.setdefault(r["config"], {})[r["seed"]] = float(z["threshold"])
    for r in m2runs:
        z = np.load(os.path.join(m2dir, "predictions", f"{r['config']}_seed{r['seed']}.npz"))
        probs.setdefault(r["config"], {})[int(r["seed"])] = z["test_probs"]
        thrs.setdefault(r["config"], {})[int(r["seed"])] = float(z["threshold"])
    P = {"y": y_test, "ts": ts_test, "probs": probs, "thr": thrs}
    primary = []
    for m in st["metrics"]:
        rows = [S.seed_level(allruns, x, y, m, seeds) for x, y in st["primary_comparisons"]]
        for r, h in zip(rows, S.holm([1.0 if r["wilcoxon_p"] is None else r["wilcoxon_p"] for r in rows])):
            r["holm_p"] = h
        primary += rows
    secondary = [S.seed_level(allruns, x, y, m, seeds) for x, y in st["secondary_comparisons"] for m in st["metrics"]]
    hb = S.hierarchical_bootstrap(P, [tuple(c) for c in st["primary_comparisons"]], list(st["metrics"]), seeds,
                                  int(st["hierarchical_bootstrap"]["n_boot"]), int(st["hierarchical_bootstrap"]["seed"]))
    m2pre, _ = C.load_prereg(C.DEFAULT_PREREG)
    cfgs = ens + singles
    res = {"preregistration_sha256": sha, "m2_final_dir": m2dir, "seeds": seeds,
           "summary": S.summarise(allruns, cfgs), "primary": primary, "secondary": secondary, "hierarchical_bootstrap": hb,
           "per_timestep": S.per_timestep(allruns, P, cfgs, seeds, m2pre["per_timestep"]["windows"]),
           "validation_chosen_weights": {r["seed"]: r["validation_chosen_weight"] for r in runs if r["validation_chosen_weight"] is not None}}
    C.write_json(os.path.join(out, "stats.json"), res)
    C.write_json(os.path.join(out, "provenance.json"), {
        "kind": "m4-ensemble", "preregistration": a.prereg, "preregistration_sha256": sha,
        "preregistration_committed_unchanged": C.git_committed_unchanged(a.prereg), "m2_final_run": m2dir,
        "git_commit": C._git("rev-parse", "HEAD"), "finished": _dt.datetime.now().isoformat(timespec="seconds"),
        "test_overrides_used": bool(a.allow_uncommitted)})
    f_ = S._f
    L = ["# M4 statistics (score-level ensembles; no training)", "",
         f"Seeds {seeds}. Test ts 35-49; threshold re-derived on validation as in M2. Mean ± SD.", "",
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
    L += ["", f"Validation-chosen HybridGCN weight per seed (ENS-Hybrid+RF-valw): {res['validation_chosen_weights']}", "",
          "## Early (35-42) vs late (43-49)", "", "| Config | F1 early | F1 late | PR-AUC early | PR-AUC late |", "|---|---|---|---|---|"]
    for c, w in res["per_timestep"]["windows"].items():
        L.append(f"| {c} | {f_(w['early']['f1'])} | {f_(w['late']['f1'])} | {f_(w['early']['pr_auc'])} | {f_(w['late']['pr_auc'])} |")
    with open(os.path.join(out, "stats.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print(f"[m4] -> {out}")
    return out


if __name__ == "__main__":
    main()
