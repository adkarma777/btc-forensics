"""
mode_a_elliptic/m2/stats.py
---------------------------
Milestones M2.5 (statistics, RB-20) and M2.6 (per-timestep analysis) for an M2 final run.
Evaluation only: nothing here feeds back into model or hyperparameter selection.

  * Per-configuration summary over the final seeds (mean, sample SD, min, max), with training
    information (selected epoch, early stopping) and costs (parameters, MACs, wall time).
  * Primary comparisons (pre-registered): seed-paired differences; exact two-sided Wilcoxon
    signed-rank test; Holm correction across the primary comparisons, separately per metric.
  * Hierarchical bootstrap (seeds x whole test timesteps) for the primary comparisons.
  * Sensitivity analysis: the M1-style per-seed transaction-level paired bootstrap.
  * Secondary comparisons (exploratory, unadjusted): reference vs every other configuration; X-93 vs X-165.
  * Per-timestep metrics, early (35-42) vs late (43-49) windows, illicit share and a descriptive
    feature-shift measure. No causal claim is made.
  * Comparison with the frozen M1 results (read-only).

Usage:
  python -m app.main mode-a m2-stats --final outputs/mode_a/runs/m2_final_20261115
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import stats as st

from mode_a_elliptic.m2 import common as C

METRICS = ("f1", "pr_auc", "roc_auc", "precision", "recall", "threshold")


# ── Fast metrics (validated against scikit-learn in the tests) ───────────────

def average_precision(y: np.ndarray, p: np.ndarray) -> float:
    """Average precision, identical to sklearn.metrics.average_precision_score (ties = one threshold)."""
    order = np.argsort(-p, kind="mergesort")
    y, p = y[order], p[order]
    distinct = np.where(np.diff(p))[0]
    idx = np.r_[distinct, y.size - 1]
    tps = np.cumsum(y)[idx]
    fps = 1 + idx - tps
    P = tps[-1]
    if P == 0:
        return float("nan")
    precision = tps / (tps + fps)
    recall = tps / P
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def f1_at(y: np.ndarray, p: np.ndarray, thr: float) -> float:
    pred = p >= thr
    tp = float(np.sum(pred & (y == 1)))
    fp = float(np.sum(pred & (y == 0)))
    fn = float(np.sum(~pred & (y == 1)))
    d = 2 * tp + fp + fn
    return 2 * tp / d if d > 0 else float("nan")


def holm(pvals: List[float]) -> List[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvals[i]))
        adj[i] = running
    return adj.tolist()


def wilcoxon_exact(d: np.ndarray) -> Optional[float]:
    d = np.asarray(d, dtype=float)
    if np.all(d == 0):
        return 1.0
    try:
        return float(st.wilcoxon(d, alternative="two-sided", method="exact").pvalue)
    except ValueError:
        return None


# ── Loading ──────────────────────────────────────────────────────────────────

def load_final(final_dir: str) -> Tuple[Dict[str, Any], List[Dict[str, Any]], Dict[str, Any]]:
    with open(os.path.join(final_dir, "provenance.json"), encoding="utf-8") as f:
        prov = json.load(f)
    runs = C.read_jsonl(os.path.join(final_dir, "runs.jsonl"))
    idx = np.load(os.path.join(final_dir, "predictions", "test_index.npz"))
    probs: Dict[str, Dict[int, np.ndarray]] = {}
    thr: Dict[str, Dict[int, float]] = {}
    for r in runs:
        z = np.load(os.path.join(final_dir, "predictions", f"{r['config']}_seed{r['seed']}.npz"))
        probs.setdefault(r["config"], {})[int(r["seed"])] = z["test_probs"]
        thr.setdefault(r["config"], {})[int(r["seed"])] = float(z["threshold"])
    return prov, runs, {"y": idx["y_true"].astype(int), "ts": idx["timestep"].astype(int), "probs": probs, "thr": thr}


def _desc(v: List[Optional[float]]) -> Dict[str, Optional[float]]:
    a = np.array([x for x in v if x is not None], dtype=float)
    if a.size == 0:
        return {"mean": None, "std_sample": None, "min": None, "max": None, "n": 0}
    return {"mean": float(a.mean()), "std_sample": float(a.std(ddof=1)) if a.size > 1 else 0.0,
            "min": float(a.min()), "max": float(a.max()), "n": int(a.size)}


def summarise(runs: List[Dict[str, Any]], configs: List[str], seeds: Optional[List[int]] = None) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for cfg in configs:
        rows = [r for r in runs if r["config"] == cfg and (seeds is None or int(r["seed"]) in seeds)]
        s: Dict[str, Any] = {"n_seeds": len(rows)}
        for m in METRICS:
            s[m] = _desc([r["metrics"][m] for r in rows])
        tr = [r["training"] for r in rows]
        s["best_epoch"] = _desc([t.get("best_epoch") for t in tr])
        s["epochs_run"] = _desc([t.get("epochs_run") for t in tr])
        se = [t.get("stopped_early") for t in tr if t.get("stopped_early") is not None]
        s["stopped_early_fraction"] = float(np.mean(se)) if se else None
        s["hit_max_epochs"] = int(sum(1 for t in tr if t.get("epochs_run") is not None and t["epochs_run"] == t.get("max_epochs")))
        s["n_params"] = int(rows[0]["training"]["n_params"]) if rows else None
        s["seconds"] = _desc([r["seconds"] for r in rows])
        s["cost"] = rows[0]["cost"] if rows else None
        s["hyperparameters"] = rows[0]["hyperparameters"] if rows else None
        out[cfg] = s
    return out


# ── Comparisons ──────────────────────────────────────────────────────────────

def seed_level(runs: List[Dict[str, Any]], a: str, b: str, metric: str, seeds: List[int]) -> Dict[str, Any]:
    va = {int(r["seed"]): r["metrics"][metric] for r in runs if r["config"] == a}
    vb = {int(r["seed"]): r["metrics"][metric] for r in runs if r["config"] == b}
    d = np.array([va[s] - vb[s] for s in seeds], dtype=float)
    return {"a": a, "b": b, "metric": metric, "n_seeds": int(d.size), "mean_diff": float(d.mean()),
            "sd_diff": float(d.std(ddof=1)) if d.size > 1 else 0.0, "a_better_seeds": int(np.sum(d > 0)),
            "b_better_seeds": int(np.sum(d < 0)), "ties": int(np.sum(d == 0)), "diffs": d.tolist(),
            "wilcoxon_p": wilcoxon_exact(d)}


def hierarchical_bootstrap(P: Dict[str, Any], comps: List[Tuple[str, str]], metrics: List[str], seeds: List[int],
                           n_boot: int, seed: int) -> Dict[str, Any]:
    """Resample seeds (paired across models) and whole test timesteps (blocks) with replacement.
    Statistic: mean over resampled seeds of metric(a) - metric(b) on the resampled transactions."""
    y, ts = P["y"], P["ts"]
    uts = np.unique(ts)
    groups = [np.where(ts == t)[0] for t in uts]
    rng = np.random.default_rng(seed)
    S = len(seeds)
    cfgs = sorted({c for ab in comps for c in ab})
    res = {(a, b, m): [] for a, b in comps for m in metrics}
    skipped = 0
    for _ in range(n_boot):
        sb = rng.integers(0, S, S)
        tb = rng.integers(0, len(uts), len(uts))
        idx = np.concatenate([groups[t] for t in tb])
        yy = y[idx]
        if yy.min() == yy.max():
            skipped += 1
            continue
        cache: Dict[Tuple[str, int, str], float] = {}
        for c in cfgs:
            for si in set(sb.tolist()):
                s = seeds[si]
                pp = P["probs"][c][s][idx]
                if "pr_auc" in metrics:
                    cache[(c, si, "pr_auc")] = average_precision(yy, pp)
                if "f1" in metrics:
                    cache[(c, si, "f1")] = f1_at(yy, pp, P["thr"][c][s])
        for a, b in comps:
            for m in metrics:
                res[(a, b, m)].append(float(np.mean([cache[(a, si, m)] - cache[(b, si, m)] for si in sb])))
    out = {}
    for (a, b, m), v in res.items():
        v = np.array([x for x in v if np.isfinite(x)])
        out[f"{a} - {b} | {m}"] = {"a": a, "b": b, "metric": m, "n_boot": int(v.size),
                                    "ci95_low": float(np.percentile(v, 2.5)), "ci95_high": float(np.percentile(v, 97.5)),
                                    "boot_mean": float(v.mean())}
    out["_skipped_single_class"] = skipped
    return out


def transaction_bootstrap(P: Dict[str, Any], a: str, b: str, seeds: List[int], n_boot: int) -> Dict[str, Any]:
    """M1-style sensitivity analysis: per seed, resample test transactions i.i.d. (PR-AUC difference)."""
    y = P["y"]
    per = {}
    for s in seeds:
        rng = np.random.default_rng(s)
        pa, pb = P["probs"][a][s], P["probs"][b][s]
        d = []
        for _ in range(n_boot):
            i = rng.integers(0, len(y), len(y))
            if y[i].min() == y[i].max():
                continue
            d.append(average_precision(y[i], pa[i]) - average_precision(y[i], pb[i]))
        d = np.array(d)
        per[str(s)] = {"delta": average_precision(y, pa) - average_precision(y, pb),
                       "ci95_low": float(np.percentile(d, 2.5)), "ci95_high": float(np.percentile(d, 97.5))}
    return {"a": a, "b": b, "per_seed": per, "ci_excludes_0_a_better": int(sum(v["ci95_low"] > 0 for v in per.values())),
            "ci_excludes_0_a_worse": int(sum(v["ci95_high"] < 0 for v in per.values()))}


# ── Per-timestep and shift ───────────────────────────────────────────────────

def per_timestep(runs: List[Dict[str, Any]], P: Dict[str, Any], configs: List[str], seeds: List[int],
                 windows: Dict[str, List[int]]) -> Dict[str, Any]:
    y, ts = P["y"], P["ts"]
    uts = [int(t) for t in np.unique(ts)]
    support = {str(t): {"labeled": int(np.sum(ts == t)), "illicit": int(np.sum(y[ts == t] == 1))} for t in uts}
    table: Dict[str, Any] = {}
    win: Dict[str, Any] = {}
    for cfg in configs:
        rows = {int(r["seed"]): r for r in runs if r["config"] == cfg}
        table[cfg] = {}
        for t in uts:
            vals = {m: [rows[s]["per_timestep"][str(t)][m] for s in seeds] for m in ("f1", "pr_auc", "recall", "precision")}
            table[cfg][str(t)] = {m: _desc(v) for m, v in vals.items()}
        win[cfg] = {}
        for wname, (lo, hi) in windows.items():
            mask = (ts >= lo) & (ts <= hi)
            f1s = [f1_at(y[mask], P["probs"][cfg][s][mask], P["thr"][cfg][s]) for s in seeds]
            aps = [average_precision(y[mask], P["probs"][cfg][s][mask]) for s in seeds]
            rec = [float(np.mean(P["probs"][cfg][s][mask][y[mask] == 1] >= P["thr"][cfg][s])) for s in seeds]
            win[cfg][wname] = {"f1": _desc(f1s), "pr_auc": _desc(aps), "recall": _desc(rec),
                               "labeled": int(mask.sum()), "illicit": int(np.sum(y[mask] == 1))}
    return {"support": support, "per_timestep": table, "windows": win}


def descriptive_shift(data: C.Data) -> Dict[str, Any]:
    """Per timestep (all 49): labeled count, illicit share, and the mean absolute standardized shift of
    the feature means relative to the training period (scaler fitted on ts <= 30, so the training mean
    is 0 and SD 1 per feature), for local (93) and aggregated (72) features. Descriptive only."""
    ds, x = data.ds, data.sp.x_scaled
    out = {}
    for t in range(1, int(ds.timesteps.max()) + 1):
        m = ds.timesteps == t
        lab = m & (ds.labels != -1)
        ill = m & (ds.labels == 1)
        mu = x[m].mean(axis=0)
        row = {"nodes": int(m.sum()), "labeled": int(lab.sum()), "illicit": int(ill.sum()),
               "illicit_share_of_labeled": float(ill.sum() / lab.sum()) if lab.sum() else None,
               "shift_local": float(np.mean(np.abs(mu[:93]))), "shift_aggregated": float(np.mean(np.abs(mu[93:])))}
        if ill.sum() >= 2:
            mi = x[ill].mean(axis=0)
            row["shift_illicit_local"] = float(np.mean(np.abs(mi[:93])))
            row["shift_illicit_aggregated"] = float(np.mean(np.abs(mi[93:])))
        out[str(t)] = row
    return out


# ── M1 comparison ────────────────────────────────────────────────────────────

def m1_comparison(m1_dir: str, m2_all: Dict[str, Any], m2_m1seeds: Dict[str, Any]) -> Dict[str, Any]:
    p = os.path.join(m1_dir, "summary.json")
    if not os.path.exists(p):
        return {}
    with open(p, encoding="utf-8") as f:
        m1 = json.load(f)["summary"]
    out = {}
    for cfg in m2_all:
        row = {"m2_10_seeds": {m: m2_all[cfg][m]["mean"] for m in ("f1", "pr_auc")},
               "m2_m1_seeds": {m: m2_m1seeds[cfg][m]["mean"] for m in ("f1", "pr_auc")} if cfg in m2_m1seeds else None}
        if cfg in m1:
            row["m1_5_seeds"] = {m: m1[cfg][m]["mean"] for m in ("f1", "pr_auc")}
            row["m1_sd"] = {m: m1[cfg][m]["std_sample"] for m in ("f1", "pr_auc")}
        out[cfg] = row
    return out


# ── Markdown ─────────────────────────────────────────────────────────────────

def _f(d: Dict[str, Any], k: int = 4) -> str:
    return "n/a" if d is None or d.get("mean") is None else f"{d['mean']:.{k}f} ± {d['std_sample']:.{k}f}"


def markdown(res: Dict[str, Any]) -> str:
    L = [f"# M2 statistics: final run `{res['final_run_id']}`", "",
         f"Seeds: {res['seeds']}. Test period ts 35-49, labeled nodes, threshold fixed from validation. "
         "Mean ± sample SD over seeds.", "", "## Test performance", "",
         "| Config | F1 | PR-AUC | ROC-AUC | Precision | Recall | Threshold | Params | Best epoch (mean, min-max) | Hit max epochs |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for c, s in res["summary"].items():
        be = s["best_epoch"]
        bes = "n/a" if be["mean"] is None else f"{be['mean']:.1f} ({be['min']:.0f}-{be['max']:.0f})"
        L.append(f"| {c} | {_f(s['f1'])} | {_f(s['pr_auc'])} | {_f(s['roc_auc'])} | {_f(s['precision'])} | {_f(s['recall'])} | "
                 f"{_f(s['threshold'], 3)} | {s['n_params']:,} | {bes} | {s['hit_max_epochs']}/{s['n_seeds']} |")
    L += ["", "## Cost", "", "| Config | Forward MACs (full graph) | Mean wall s / run | Notes |", "|---|---|---|---|"]
    for c, s in res["summary"].items():
        fm = (s["cost"] or {}).get("forward_macs")
        sk = (s["cost"] or {}).get("sklearn")
        L.append(f"| {c} | {'n/a' if not fm else format(fm['total_macs'], ',')} | {s['seconds']['mean']:.1f} | "
                 f"{'' if not sk else ', '.join(f'{k}={v}' for k, v in sk.items())} |")
    L += ["", "## Primary comparisons (pre-registered; difference = a - b)", "",
          "| a - b | Metric | Mean diff ± SD | a better (seeds) | Wilcoxon p | Holm p | Hierarchical bootstrap 95% CI |",
          "|---|---|---|---|---|---|---|"]
    for r in res["primary"]:
        hb = res["hierarchical_bootstrap"][f"{r['a']} - {r['b']} | {r['metric']}"]
        p = "n/a" if r["wilcoxon_p"] is None else f"{r['wilcoxon_p']:.4f}"
        L.append(f"| {r['a']} - {r['b']} | {r['metric']} | {r['mean_diff']:+.4f} ± {r['sd_diff']:.4f} | "
                 f"{r['a_better_seeds']}/{r['n_seeds']} | {p} | {r['holm_p']:.4f} | [{hb['ci95_low']:+.4f}, {hb['ci95_high']:+.4f}] |")
    L += ["", "## Sensitivity: M1-style transaction-level bootstrap (PR-AUC, per seed; probably too narrow)", "",
          "| a - b | Seeds whose CI excludes 0: a better / a worse |", "|---|---|"]
    for t in res["transaction_bootstrap"]:
        L.append(f"| {t['a']} - {t['b']} | {t['ci_excludes_0_a_better']} / {t['ci_excludes_0_a_worse']} |")
    L += ["", "## Secondary comparisons (exploratory, unadjusted)", "", "| a - b | Metric | Mean diff ± SD | a better | Wilcoxon p |", "|---|---|---|---|---|"]
    for r in res["secondary"]:
        p = "n/a" if r["wilcoxon_p"] is None else f"{r['wilcoxon_p']:.4f}"
        L.append(f"| {r['a']} - {r['b']} | {r['metric']} | {r['mean_diff']:+.4f} ± {r['sd_diff']:.4f} | {r['a_better_seeds']}/{r['n_seeds']} | {p} |")
    pt = res["per_timestep"]
    uts = sorted(pt["support"], key=int)
    L += ["", "## Mean F1 per test timestep", "", "| Config | " + " | ".join(uts) + " |", "|---|" + "---|" * len(uts)]
    for c, rows in pt["per_timestep"].items():
        L.append(f"| {c} | " + " | ".join("n/a" if rows[t]["f1"]["mean"] is None else f"{rows[t]['f1']['mean']:.2f}" for t in uts) + " |")
    L.append("| *illicit / labeled* | " + " | ".join(f"{pt['support'][t]['illicit']}/{pt['support'][t]['labeled']}" for t in uts) + " |")
    L += ["", "## Early (35-42) vs late (43-49) test windows", "", "| Config | F1 early | F1 late | PR-AUC early | PR-AUC late | Recall early | Recall late |", "|---|---|---|---|---|---|---|"]
    for c, w in pt["windows"].items():
        L.append(f"| {c} | {_f(w['early']['f1'])} | {_f(w['late']['f1'])} | {_f(w['early']['pr_auc'])} | {_f(w['late']['pr_auc'])} | "
                 f"{_f(w['early']['recall'])} | {_f(w['late']['recall'])} |")
    if res.get("shift"):
        L += ["", "## Descriptive shift per timestep (all periods)", "",
              "| ts | Labeled | Illicit share | Mean abs. shift, local | Mean abs. shift, aggregated | Illicit-only shift, local |", "|---|---|---|---|---|---|"]
        for t, r in res["shift"].items():
            sh = "n/a" if r["illicit_share_of_labeled"] is None else f"{r['illicit_share_of_labeled']:.3f}"
            L.append(f"| {t} | {r['labeled']} | {sh} | {r['shift_local']:.3f} | {r['shift_aggregated']:.3f} | "
                     f"{r.get('shift_illicit_local', float('nan')):.3f} |")
    if res.get("m1_comparison"):
        L += ["", "## M1 (frozen, untuned, 5 seeds) vs M2 (tuned)", "",
              "| Config | M1 F1 | M2 F1 (M1 seeds) | M2 F1 (10 seeds) | M1 PR-AUC | M2 PR-AUC (M1 seeds) | M2 PR-AUC (10 seeds) |", "|---|---|---|---|---|---|---|"]
        for c, r in res["m1_comparison"].items():
            m1 = r.get("m1_5_seeds")
            g = lambda d, m: "n/a" if not d else f"{d[m]:.4f}"
            L.append(f"| {c} | {g(m1, 'f1')} | {g(r['m2_m1_seeds'], 'f1')} | {g(r['m2_10_seeds'], 'f1')} | "
                     f"{g(m1, 'pr_auc')} | {g(r['m2_m1_seeds'], 'pr_auc')} | {g(r['m2_10_seeds'], 'pr_auc')} |")
    return "\n".join(L) + "\n"


def main(argv: Optional[List[str]] = None) -> str:
    p = argparse.ArgumentParser(description="M2 statistics and per-timestep analysis (evaluation only).")
    p.add_argument("--final", required=True)
    p.add_argument("--prereg", default=C.DEFAULT_PREREG)
    p.add_argument("--data-dir", default=None)
    p.add_argument("--m1-dir", default="outputs/mode_a/runs/m1_baseline_20261115")
    p.add_argument("--n-boot", type=int, default=None, help="TESTS ONLY")
    p.add_argument("--out-root", default="outputs/mode_a/runs")
    p.add_argument("--run-id", default=None)
    args = p.parse_args(argv)

    prereg, prereg_sha = C.load_prereg(args.prereg)
    run_id = args.run_id or "m2_stats_" + _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    out = os.path.join(args.out_root, run_id)
    C.assert_not_frozen(out, prereg)
    if os.path.exists(out):
        raise SystemExit(f"refusing to overwrite existing run directory {out}")
    os.makedirs(out)

    prov, runs, P = load_final(args.final)
    configs = [c for c in prov["configs"]]
    seeds = [int(s) for s in prov["seeds"]]
    stp = prereg["statistics"]
    n_boot = args.n_boot or int(stp["hierarchical_bootstrap"]["n_boot"])
    comps = [tuple(c) for c in stp["primary_comparisons"] if c[0] in configs and c[1] in configs]
    metrics = list(stp["metrics"])

    primary = []
    for m in metrics:
        rows = [seed_level(runs, a, b, m, seeds) for a, b in comps]
        adj = holm([1.0 if r["wilcoxon_p"] is None else r["wilcoxon_p"] for r in rows])
        for r, h in zip(rows, adj):
            r["holm_p"] = h
        primary += rows
    ref = stp["reference"]
    sec_pairs = [(ref, c) for c in configs if c != ref and (ref, c) not in comps and (c, ref) not in comps]
    for fam in ("LR", "RF", "MLP", "SparseGCN"):
        if f"{fam}-93" in configs and f"{fam}-165" in configs:
            sec_pairs.append((f"{fam}-165", f"{fam}-93"))
    secondary = [seed_level(runs, a, b, m, seeds) for a, b in sec_pairs for m in metrics] if ref in configs else []

    res: Dict[str, Any] = {
        "final_run_id": prov["run_id"], "final_dir": args.final, "preregistration_sha256": prereg_sha,
        "final_preregistration_sha256": prov["preregistration_sha256"], "seeds": seeds,
        "summary": summarise(runs, configs),
        "summary_m1_seeds": summarise(runs, configs, [s for s in seeds if s in (42, 123, 456, 789, 2026)]),
        "primary": primary, "secondary": secondary,
        "hierarchical_bootstrap": hierarchical_bootstrap(P, comps, metrics, seeds, n_boot, int(stp["hierarchical_bootstrap"]["seed"])),
        "transaction_bootstrap": [transaction_bootstrap(P, a, b, seeds, int(stp["sensitivity_bootstrap"]["n_boot"]) if args.n_boot is None else args.n_boot)
                                  for a, b in comps],
        "per_timestep": per_timestep(runs, P, configs, seeds, prereg["per_timestep"]["windows"]),
    }
    data = C.load_data(prereg, args.data_dir, mask_test_labels=False)
    res["shift"] = descriptive_shift(data)
    res["m1_comparison"] = m1_comparison(args.m1_dir, res["summary"], res["summary_m1_seeds"])
    C.write_json(os.path.join(out, "stats.json"), res)
    with open(os.path.join(out, "stats.md"), "w", encoding="utf-8") as f:
        f.write(markdown(res))
    print(f"[m2-stats] -> {out}", flush=True)
    return out


if __name__ == "__main__":
    main()
