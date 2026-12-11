"""
mode_a_elliptic/m13/addendum.py
-------------------------------
Milestone M13b (addendum to M13): the permuted-label leakage gate for variant B (ROLL-TN-d1-Full) and the
variant B label-delay curve (d = 2, 4, 8). Reuses the committed M13 refit unchanged:

  * threshold: `run.refit` (fit ts <= H-4, threshold ts H-3..H) on the job's labels (true or permuted);
  * variant B model: refitted on every labelled row ts <= H of the SAME labels, taint horizon H, as in M13.

Subcommands: final | verify | stats.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import glob
import json
import os
import time
from typing import List, Optional

import numpy as np
import yaml

from mode_a_elliptic.m2 import common as C
from mode_a_elliptic.m2 import stats as S
from mode_a_elliptic.m11 import run as M11
from mode_a_elliptic.m13 import run as R
from mode_a_elliptic.taint_features import permute_labels

DEFAULT_PREREG = "mode_a_elliptic/configs/m13b_preregistration.yaml"


def load_prereg(path):
    with open(path, encoding="utf-8") as f:
        pre = yaml.safe_load(f)
    assert set(pre["jobs"]) == {"Full", "FullPerm"}
    return pre, R.sha256_lf(path)


def job_labels(pre, job) -> str:
    """'permuted_all' or 'true' (YAML reads an unquoted true as a boolean)."""
    return "permuted_all" if pre["jobs"][job]["labels"] == "permuted_all" else "true"


def horizons(pre, job) -> List[int]:
    lo, hi = pre["jobs"][job]["horizons"]
    return list(range(int(lo), int(hi) + 1))


def refit_b(d, y_all, H, hp, features, labels, seed):
    """(threshold, standard-refit test probs, variant B test probs, info) at horizon H; only labels of ts <= H used."""
    _, _, thr, std_p, info = R.refit(d, y_all, H, "hgb", hp, features, labels, seed)
    ts = d.ds.timesteps
    y = R.visible_labels(y_all, ts, H)
    if labels == "permuted_all":
        y, key = permute_labels(y, ts, seed, H), f"perm{seed}H{H}"
    else:
        assert labels == "true", labels
        key = f"vis{H}"
    allr = (ts <= H) & (y >= 0)
    X_all = d.X(features, H, y, key)
    mf = R.make_model("hgb", hp, seed).fit(X_all[allr], y[allr])
    info.update(n_full=int(allr.sum()))
    return thr, std_p, R._predict(mf, X_all[d.sp.test_mask]), info


def _path(out, job, H, seed):
    return os.path.join(out, "predictions", f"{job}_H{H}_seed{seed}.npz")


def _setup(args):
    pre, sha = load_prereg(args.prereg)
    m13, _ = R.load_prereg(pre["m13"]["preregistration"])
    if not args.allow_uncommitted:
        M11._committed([args.prereg, pre["m13"]["preregistration"], pre["m13"]["runner"], "mode_a_elliptic/m13/addendum.py"])
    for k, p in (("preregistration", pre["m13"]["preregistration"]), ("runner", pre["m13"]["runner"])):
        if R.sha256_lf(p) != pre["m13"][f"{k}_sha256_lf"]:
            raise SystemExit(f"{p} differs from the version pinned in the M13b pre-registration")
    m2pre = R._check(m13, args.address_dir, strict=not args.allow_uncommitted)
    hp = R._hp(m13, "TN")
    feats = R.family_spec(m13, "TN")["features"]
    return pre, sha, m13, m2pre, hp, feats


def cmd_final(args):
    pre, sha, m13, m2pre, hp, feats = _setup(args)
    seeds = [int(s) for s in (args.seeds or pre["seeds"])]
    assert set(seeds) <= {int(s) for s in pre["seeds"]}
    out = os.path.join(args.out_root, args.run_id or "m13b_final_" + _dt.datetime.now().strftime("%Y%m%d_%H%M%S"))
    C.assert_not_frozen(out, pre)
    lane = args.lane or "main"
    os.makedirs(os.path.join(out, "predictions"), exist_ok=True)
    prov_path = os.path.join(out, f"provenance_{lane}.json")
    if os.path.exists(prov_path) and not args.resume:
        raise SystemExit(f"lane {lane} exists (use --resume)")
    d, base = M11.load(m2pre, args.data_dir, args.address_dir, mask_test_labels=False)
    prov = C.base_provenance("m13b-final", os.path.basename(out), args.prereg, sha, base, None)
    prov.update(lane=lane, seeds=seeds, test_overrides_used=bool(args.allow_uncommitted), omp_num_threads=os.environ.get("OMP_NUM_THREADS"))
    C.write_json(prov_path, prov)
    idx = os.path.join(out, "predictions", "test_index.npz")
    if not os.path.exists(idx):
        np.savez_compressed(idx, txId=d.ds.node_ids[d.sp.test_mask], timestep=d.ds.timesteps[d.sp.test_mask], y_true=d.ds.labels[d.sp.test_mask])
    try:
        for seed in seeds:
            for job in ("FullPerm", "Full"):
                for H in horizons(pre, job):
                    path = _path(out, job, H, seed)
                    if os.path.exists(path):
                        continue
                    t0 = time.time()
                    thr, std_p, full_p, info = refit_b(d, d.ds.labels, H, hp, feats, job_labels(pre, job), seed)
                    R.drop_feature_cache(d)
                    np.savez_compressed(path, test_probs=full_p, std_test_probs=std_p, threshold=thr)
                    row = {"job": job, "H": H, "seed": seed, "threshold": thr, "lane": lane, "seconds": round(time.time() - t0, 1), **info}
                    C.append_jsonl(os.path.join(out, f"refits_{lane}.jsonl"), row)
                    print(f"[m13b-final:{lane}] seed {seed} {job} H={H} thr={thr:.3f} n_full={info['n_full']} ({row['seconds']:.0f}s)", flush=True)
        prov.update(status="completed", finished=_dt.datetime.now().isoformat(timespec="seconds"))
        C.write_json(prov_path, prov)
    except BaseException as exc:
        prov.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        C.write_json(prov_path, prov)
        raise
    print(f"[m13b-final:{lane}] done -> {out}", flush=True)
    return out


def cmd_verify(args):
    """--against-m13: the M13b code reproduces M13's saved TN-Full prediction (H=34, seed 42).
    Otherwise: same-environment retrain of one horizon per job for --seed against --final."""
    pre, sha, m13, m2pre, hp, feats = _setup(args)
    seed = args.seed or 42
    d, _ = M11.load(m2pre, args.data_dir, args.address_dir, mask_test_labels=False)
    rows = []
    if args.against_m13:
        _, _, full_p, _ = refit_b(d, d.ds.labels, 34, hp, feats, "true", seed)
        saved = np.load(R._pred_path(pre["m13"]["final_run"], "TN-Full", 34, seed))
        rows.append({"check": "reproduces M13 TN-Full H34", "seed": seed, "identical": bool(np.array_equal(saved["test_probs"], full_p)),
                     "max_abs_diff": float(np.max(np.abs(saved["test_probs"] - full_p)))})
        out = os.path.join(args.out_root, args.run_id or "m13b_verify_m13_" + _dt.datetime.now().strftime("%Y%m%d_%H%M%S"))
    else:
        for job, H in (("Full", 30), ("FullPerm", 41)):
            _, _, full_p, _ = refit_b(d, d.ds.labels, H, hp, feats, job_labels(pre, job), seed)
            R.drop_feature_cache(d)
            saved = np.load(_path(args.final, job, H, seed))["test_probs"]
            rows.append({"check": f"retrain {job} H{H}", "seed": seed, "identical": bool(np.array_equal(saved, full_p)),
                         "max_abs_diff": float(np.max(np.abs(saved - full_p)))})
        out = args.final
    os.makedirs(out, exist_ok=True)
    ok = all(r["identical"] for r in rows)
    C.write_json(os.path.join(out, f"verify_{args.lane or 'main'}.json"), {"all_identical": ok, "rows": rows})
    print(json.dumps(rows, indent=1))
    if not ok:
        raise SystemExit("M13b verify: not bit-identical")
    return out


def _assemble(pre, m13_final, b_final, job_m13, job_b, d, seed, ts):
    """Row at t from H = t - d: M13 file (job_m13) when H >= 34 and that file exists, else the M13b file (job_b)."""
    p = np.full(ts.shape, np.nan)
    thr = np.full(ts.shape, np.nan)
    for t in np.unique(ts):
        H = int(t) - d
        f = R._pred_path(m13_final, job_m13, H, seed) if job_m13 else None
        if not (f and os.path.exists(f)):
            f = _path(b_final, job_b, H, seed)
        z = np.load(f)
        m = ts == t
        p[m] = z["test_probs"][m]
        thr[m] = float(z["threshold"])
    assert np.isfinite(p).all()
    return p, thr


def cmd_stats(args):
    pre, sha = load_prereg(args.prereg)
    m13, _ = R.load_prereg(pre["m13"]["preregistration"])
    mf = pre["m13"]["final_run"]
    seeds = [int(s) for s in pre["seeds"]]
    for p in glob.glob(os.path.join(args.final, "provenance_*.json")):
        with open(p, encoding="utf-8") as f:
            pv = json.load(f)
        if pv.get("status") != "completed" or pv.get("preregistration_sha256") not in (sha, C._sha256(args.prereg)):
            raise SystemExit(f"{p}: not completed or different pre-registration")
        if pv.get("test_overrides_used") and not args.allow_uncommitted:
            raise SystemExit(f"{p}: test-only overrides")
    idx = np.load(os.path.join(mf, "predictions", "test_index.npz"))
    y, ts = idx["y_true"].astype(int), idx["timestep"].astype(int)
    ib = np.load(os.path.join(args.final, "predictions", "test_index.npz"))
    assert np.array_equal(ib["y_true"], y) and np.array_equal(ib["timestep"], ts) and np.array_equal(ib["txId"], idx["txId"])
    W = {k: tuple(int(x) for x in v) for k, v in pre["descriptive"]["windows"].items()}

    def wm(w):
        return (ts >= W[w][0]) & (ts <= W[w][1])

    P = {}
    P["FIX-TN"] = {s: R.assemble(mf, m13, "FIX-TN", s, ts) for s in seeds}
    for dl in pre["descriptive"]["delays"]:
        P[f"ROLL-TN-d{dl}-Full"] = {s: _assemble(pre, mf, args.final, "TN-Full", "Full", dl, s, ts) for s in seeds}
    P["ROLL-TN-d1-Full-PermAll"] = {s: _assemble(pre, mf, args.final, None, "FullPerm", 1, s, ts) for s in seeds}

    met = {c: {w: {s: R.window_metrics(y[wm(w)], P[c][s][0][wm(w)], P[c][s][1][wm(w)]) for s in seeds} for w in W} for c in P}
    macro = {c: {w: S._desc([R.macro_pr_auc(y[wm(w)], P[c][s][0][wm(w)], ts[wm(w)]) for s in seeds]) for w in W} for c in P}
    summ = {c: {w: {m: S._desc([met[c][w][s][m] for s in seeds]) for m in ("pr_auc", "f1", "precision", "recall")} for w in W} for c in P}

    g = pre["gate"]
    prev = float(y[wm(g["window"])].mean())
    gv = [met[g["config"]][g["window"]][s]["pr_auc"] for s in seeds]
    gate = {"config": g["config"], "prevalence": prev, "limit": prev + float(g["margin"]), "mean_test_pr_auc": float(np.mean(gv)),
            "max_test_pr_auc": float(np.max(gv)), "per_seed": gv, "seeds_above_limit": int(sum(v >= prev + float(g["margin"]) for v in gv))}
    gate["passed"] = bool(gate["mean_test_pr_auc"] < gate["limit"])

    # consistency: d=1 assembled from M13 files must equal M13's ROLL-TN-d1-Full exactly
    same_d1 = all(np.array_equal(P["ROLL-TN-d1-Full"][s][0], R.assemble(mf, m13, "ROLL-TN-d1-Full", s, ts)[0]) for s in seeds)
    # the threshold recomputed in M13b (FullPerm) equals M13's TN-Perm threshold at the same H and seed
    thr_match = []
    for s in seeds:
        for H in horizons(pre, "FullPerm"):
            a = float(np.load(_path(args.final, "FullPerm", H, s))["threshold"])
            b = float(np.load(R._pred_path(mf, "TN-Perm", H, s))["threshold"])
            thr_match.append(a == b)
    std_match = []
    for s in seeds:
        for H in horizons(pre, "Full"):
            a = np.load(_path(args.final, "Full", H, s))
            b = np.load(R._pred_path(mf, "TN", H, s))
            std_match.append(bool(np.array_equal(a["std_test_probs"], b["test_probs"])) and float(a["threshold"]) == float(b["threshold"]))

    cmp = []
    for dl in pre["descriptive"]["delays"]:
        for w in W:
            for m in ("pr_auc", "f1"):
                dd = np.array([met[f"ROLL-TN-d{dl}-Full"][w][s][m] - met["FIX-TN"][w][s][m] for s in seeds])
                cmp.append({"a": f"ROLL-TN-d{dl}-Full", "b": "FIX-TN", "window": w, "metric": m, "mean_diff": float(dd.mean()),
                            "a_better_seeds": int((dd > 0).sum()), "wilcoxon_p": S.wilcoxon_exact(dd)})
    bs = pre["descriptive"]["bootstrap"]
    hb = R.hier_bootstrap({"y": y, "ts": ts, "p": {c: {s: P[c][s][0] for s in seeds} for c in P},
                           "thr": {c: {s: P[c][s][1] for s in seeds} for c in P}},
                          [(f"ROLL-TN-d{dl}-Full", "FIX-TN", w) for dl in pre["descriptive"]["delays"] for w in ("all", "late")],
                          ["pr_auc", "f1"], seeds, W, int(bs["n_boot"]), int(bs["seed"]))
    vfiles = sorted(glob.glob(os.path.join(args.out_root, "m13b_verify_m13_*", "verify_main.json")))
    repro = json.load(open(vfiles[-1], encoding="utf-8")) if vfiles else None
    res = {"preregistration_sha256_lf": sha, "final_dir": args.final, "gate": gate, "summary": summ, "macro_pr_auc": macro,
           "comparisons_unadjusted": cmp, "bootstrap": hb, "checks": {"d1_equals_m13": same_d1, "perm_thresholds_equal_m13": all(thr_match),
                                                                      "full_job_standard_refit_equals_m13": all(std_match),
                                                                      "m13b_code_reproduces_m13_TN_Full_H34": repro}}
    out = os.path.join(args.out_root, args.run_id or "m13b_stats_" + _dt.datetime.now().strftime("%Y%m%d_%H%M%S"))
    C.assert_not_frozen(out, pre)
    os.makedirs(out, exist_ok=False)
    C.write_json(os.path.join(out, "stats.json"), res)
    f_ = S._f
    L = ["# M13b: variant B leakage gate and label-delay curve", "",
         f"**Gate ({gate['config']}): {'PASSED' if gate['passed'] else 'FAILED'}**: mean pooled PR-AUC {gate['mean_test_pr_auc']:.4f} "
         f"(max {gate['max_test_pr_auc']:.4f}; {gate['seeds_above_limit']}/10 seeds at or above the limit) vs limit {gate['limit']:.4f}.", "",
         f"Checks: d=1 equals M13 {same_d1}; permuted thresholds equal M13 TN-Perm {all(thr_match)}; standard refits of the Full job equal M13 TN "
         f"{all(std_match)}; M13b code reproduces M13 TN-Full H34 seed 42: {repro['all_identical'] if repro else 'not run'}.", "",
         "| Config | PR-AUC all | F1 all | PR-AUC early | PR-AUC late | F1 late | macro PR-AUC all |", "|---|---|---|---|---|---|---|"]
    for c in P:
        L.append(f"| {c} | {f_(summ[c]['all']['pr_auc'])} | {f_(summ[c]['all']['f1'])} | {f_(summ[c]['early']['pr_auc'])} | "
                 f"{f_(summ[c]['late']['pr_auc'])} | {f_(summ[c]['late']['f1'])} | {f_(macro[c]['all'])} |")
    L += ["", "## Variant B vs FIX-TN (exploratory, unadjusted)", "", "| a - b | Window | Metric | Mean diff | a better | Wilcoxon p | Bootstrap 95% CI |",
          "|---|---|---|---|---|---|---|"]
    for r in cmp:
        b = hb.get(f"{r['a']} - {r['b']} | {r['window']} | {r['metric']}")
        ci = f"[{b['ci95_low']:+.4f}, {b['ci95_high']:+.4f}]" if b else "-"
        L.append(f"| {r['a']} - {r['b']} | {r['window']} | {r['metric']} | {r['mean_diff']:+.4f} | {r['a_better_seeds']}/10 | "
                 f"{'-' if r['wilcoxon_p'] is None else format(r['wilcoxon_p'], '.4f')} | {ci} |")
    with open(os.path.join(out, "stats.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"[m13b-stats] -> {out}")
    return out


def main(argv: Optional[List[str]] = None):
    p = argparse.ArgumentParser(description="Milestone M13b: variant B leakage gate and label-delay curve.")
    p.add_argument("command", choices=["final", "verify", "stats"])
    p.add_argument("--prereg", default=DEFAULT_PREREG)
    p.add_argument("--data-dir", default=None)
    p.add_argument("--address-dir", default=R.M9.DEFAULT_ADDRESS_DIR)
    p.add_argument("--out-root", default="outputs/mode_a/runs")
    p.add_argument("--run-id", default=None)
    p.add_argument("--final", default=None)
    p.add_argument("--lane", default=None)
    p.add_argument("--seeds", nargs="+", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--against-m13", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--allow-uncommitted", action="store_true", help="TESTS ONLY")
    a = p.parse_args(argv)
    return {"final": cmd_final, "verify": cmd_verify, "stats": cmd_stats}[a.command](a)


if __name__ == "__main__":
    main()
