"""
mode_a_elliptic/m13/run.py
--------------------------
Milestone M13: rolling retraining with a label delay (a second, deployment-realism evaluation protocol).

The fixed split (train ts 1-30, threshold 31-34, test 35-49) stays the main benchmark. M13 asks what a deployed
system would score if it refitted the M11 model whenever new labels arrive: the prediction for test timestep t
comes from a refit at label horizon H = t - d (delay d >= 1). A refit at H mirrors M11 shifted to H:

  * every label of a timestep > H is set to unknown BEFORE any feature, fit or threshold (`visible_labels`);
  * fit on labelled rows ts <= H - 4, F1-optimal threshold on labelled rows ts H-3..H;
  * taint horizon H - 4 for fit/threshold rows and H for the predicted rows (each row also limited to t - 1);
  * hyperparameters are M11's locked ones (selected on ts <= 34), never re-tuned.

At H = 34 a refit is exactly the M11 model. One model per (family, H, seed) serves every delay: the row at t
uses the refit at H = t - d. Families: TN (the M11 model, H 27-48), AbN (M10 features, H 34-48), TN-Perm (the
leakage gate, every visible label permuted, H 34-48). FRESH-T keeps the H = 34 model but scores the test rows
with taint horizon 48 (fresher taint without refitting).

Subcommands: verify-data | final | verify | stats.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import glob
import json
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml
from sklearn.metrics import roc_auc_score

from mode_a_elliptic.m2 import common as C
from mode_a_elliptic.m2 import stats as S
from mode_a_elliptic.m9 import run as M9
from mode_a_elliptic.m11 import run as M11
from mode_a_elliptic.taint_features import compute_taint_features, permute_labels
from shared.evaluate import find_optimal_threshold

DEFAULT_PREREG = "mode_a_elliptic/configs/m13_preregistration.yaml"
FEATURE_MODULES = M11.FEATURE_MODULES
FAMILIES = ("TN", "AbN", "TN-Perm", "TN-Full")
RUN_FAMILIES = ("TN", "AbN", "TN-Perm")      # TN-Full is produced inside the TN job
VAL_WIDTH = 4               # threshold window H-3..H, fit rows <= H-4 (M11 structure: 30 / 31-34)
FIXED_H = 34
FRESH_TEST_TAINT_H = 48
TEST_RANGE = (35, 49)

make_model, _predict = M11.make_model, M11._predict


def sha256_lf(path: str) -> str:
    """SHA-256 of a text file with CRLF normalised to LF: the laptop checkout (core.autocrlf) and the Kaggle (Linux)
    checkout of the same committed blob then give the same value."""
    import hashlib
    with open(path, "rb") as f:
        return hashlib.sha256(f.read().replace(b"\r\n", b"\n")).hexdigest()


# ── the label rule ───────────────────────────────────────────────────────────

def visible_labels(y: np.ndarray, ts: np.ndarray, H: int) -> np.ndarray:
    """Labels known at horizon H: every label of a timestep > H is set to unknown (-1)."""
    out = y.copy()
    out[ts > H] = -1
    return out


def drop_feature_cache(d) -> None:
    """Keep only label-free matrices and the small true-label taint blocks (a full matrix is ~270 MB)."""
    d.cache = {k: v for k, v in d.cache.items() if len(k) == 1 or (k[0] == "T" and not str(k[2]).startswith("perm"))}


def family_spec(pre, family):
    return pre["protocol"]["families"][family]


def horizons_of(pre, family) -> List[int]:
    lo, hi = family_spec(pre, family)["horizons"]
    return list(range(int(lo), int(hi) + 1))


def refit(d: M11.M11Data, y_all: np.ndarray, H: int, kind: str, hp: Dict[str, Any], features: str, labels: str, seed: int,
          test_taint_H: Optional[int] = None, also_full: bool = False):
    """One refit at horizon H. Only `visible_labels(y_all, H)` reaches features, fit and threshold.
    Returns (model, val_probs, threshold, test_probs over the labelled test rows, info). With also_full, info["full_test_probs"]
    holds variant B: the same threshold, model refitted on every labelled row ts <= H (taint horizon H)."""
    ts = d.ds.timesteps
    y = visible_labels(y_all, ts, H)
    if labels == "permuted_all":
        y, key = permute_labels(y, ts, seed, H), f"perm{seed}H{H}"
    else:
        assert labels == "true", labels
        key = f"vis{H}"
    fit = (ts <= H - VAL_WIDTH) & (y >= 0)
    val = (ts > H - VAL_WIDTH) & (ts <= H) & (y >= 0)
    X_fit = d.X(features, H - VAL_WIDTH, y, key)
    if test_taint_H is None:
        X_pred = d.X(features, H, y, key)
    else:                    # FRESH-T: the H model scores rows whose taint reads the labels of ts <= min(t - 1, test_taint_H)
        assert labels == "true" and int(test_taint_H) >= H
        X_pred = d.X(features, int(test_taint_H), visible_labels(y_all, ts, int(test_taint_H)), f"vis{int(test_taint_H)}")
    m = make_model(kind, hp, seed).fit(X_fit[fit], y[fit])
    val_p = _predict(m, X_fit[val])
    thr, _ = find_optimal_threshold(y[val], val_p)
    test_p = _predict(m, X_pred[d.sp.test_mask])
    info = {"n_fit": int(fit.sum()), "n_val": int(val.sum()), "val_illicit": int(y[val].sum()),
            "fit_ts_max": int(ts[fit].max()), "val_ts": [int(ts[val].min()), int(ts[val].max())]}
    if also_full:
        assert labels == "true" and test_taint_H is None
        allr = (ts <= H) & (y >= 0)
        X_all = d.X(features, H, y, key)
        mf = make_model(kind, hp, seed).fit(X_all[allr], y[allr])
        info.update(full_test_probs=_predict(mf, X_all[d.sp.test_mask]), n_full=int(allr.sum()))
    return m, val_p, float(thr), test_p, info


# ── setup / checks ───────────────────────────────────────────────────────────

def load_prereg(path):
    with open(path, encoding="utf-8") as f:
        pre = yaml.safe_load(f)
    fam = pre["protocol"]["families"]
    assert set(fam) == set(FAMILIES), sorted(fam)
    for name, spec in pre["configs"].items():
        assert spec["family"] in FAMILIES, name
    lo = min(horizons_of(pre, "TN"))
    for name in pre["configs"]:
        dly = config_delay(name)
        if dly is not None:
            assert TEST_RANGE[0] - dly >= min(horizons_of(pre, pre["configs"][name]["family"])), name
            assert TEST_RANGE[1] - dly <= max(horizons_of(pre, pre["configs"][name]["family"])), name
    assert lo - VAL_WIDTH >= 1
    return pre, C._sha256(path)


def config_delay(name: str) -> Optional[int]:
    """Delay d of a rolling config (ROLL-...-d<d>[-...]); None for the fixed-horizon configs."""
    if not name.startswith("ROLL-"):
        return None
    for part in name.split("-"):
        if part.startswith("d") and part[1:].isdigit():
            return int(part[1:])
    raise ValueError(name)


def _check(pre, address_dir, strict):
    m2pre, m2sha = C.load_prereg(pre["m2"]["preregistration"])
    if m2sha != pre["m2"]["preregistration_sha256"]:
        raise SystemExit("M2 pre-registration changed")
    for k, p in FEATURE_MODULES.items():
        if C._sha256(p) != pre["feature_modules_sha256"][k]:
            raise SystemExit(f"{p} differs from the version recorded in the M13 pre-registration")
    if sha256_lf(pre["hyperparameters"]["lock"]) != pre["hyperparameters"]["lock_sha256"]:
        raise SystemExit("M11 lock differs from the pre-registered file")
    for fname, sha in pre["address_data_sha256"].items():
        if strict and C._sha256(os.path.join(address_dir, fname)) != sha:
            raise SystemExit(f"{fname} differs from the pre-registered file")
    return m2pre


def _hp(pre, family):
    with open(pre["hyperparameters"]["lock"], encoding="utf-8") as f:
        lock = json.load(f)
    return lock["configs"][pre["hyperparameters"][family_spec(pre, family)["hyperparameters"]]]["hyperparameters"]


def _out(args, prefix, pre):
    out = os.path.join(args.out_root, args.run_id or prefix + _dt.datetime.now().strftime("%Y%m%d_%H%M%S"))
    C.assert_not_frozen(out, pre)
    return out


def _pred_path(out, family, H, seed, fresh=False):
    return os.path.join(out, "predictions", f"{family}{'-fresh' if fresh else ''}_H{H}_seed{seed}.npz")


# ── verify-data (no model, no real test label) ───────────────────────────────

def cmd_verify_data(args):
    """Label-horizon gate on the real data with invented test-period labels: the taint input of the predicted
    rows at horizon H must not change when every label of ts > H changes. Real test labels stay masked."""
    pre, sha = load_prereg(args.prereg)
    m2pre = _check(pre, args.address_dir, strict=not args.allow_uncommitted)
    d, base = M11.load(m2pre, args.data_dir, args.address_dir, mask_test_labels=True)
    ts, y = d.ds.timesteps, d.ds.labels
    assert bool(np.all(y[ts >= 35] == -1)), "test labels not masked"
    gate, timing = {}, {}
    for H in (args.horizons or [27, 34, 41, 48]):
        rng = np.random.default_rng(H)
        ya = y.copy()
        ya[ts >= 35] = rng.choice([0, 1], int((ts >= 35).sum()))           # invented test-period labels
        yb = ya.copy()
        yb[ts > H] = rng.choice([-1, 0, 1], int((ts > H).sum()))            # every label after H changed again
        t0 = time.time()
        Ta, _ = compute_taint_features(d.ds.node_ids, ts, visible_labels(ya, ts, H), H, d.ins, d.outs)
        timing[str(H)] = round(time.time() - t0, 1)
        Tb, _ = compute_taint_features(d.ds.node_ids, ts, visible_labels(yb, ts, H), H, d.ins, d.outs)
        Tr, _ = compute_taint_features(d.ds.node_ids, ts, ya, H, d.ins, d.outs)   # horizon argument alone
        gate[f"H{H}: labels after H cannot change any row"] = bool(np.array_equal(Ta, Tb))
        gate[f"H{H}: masking equals the module's own horizon"] = bool(np.array_equal(Ta, Tr))
    out = _out(args, "m13_verify_data_", pre)
    os.makedirs(out, exist_ok=False)
    res = {"preregistration_sha256": sha, "gate": gate, "passed": all(gate.values()), "taint_seconds": timing,
           "provenance": C.base_provenance("m13-verify-data", os.path.basename(out), args.prereg, sha, base, None)}
    C.write_json(os.path.join(out, "verify_data.json"), res)
    print(json.dumps({"gate": gate, "taint_seconds": timing}, indent=1))
    if not res["passed"]:
        raise SystemExit("M13 label-horizon gate FAILED")
    print(f"[m13-verify-data] passed -> {out}")
    return out


# ── final ────────────────────────────────────────────────────────────────────

def _jobs(pre, families):
    """(family, H, fresh) in run order; FRESH-T is the TN H=34 model scored with taint horizon 48."""
    jobs = []
    for fam in families:
        if fam not in RUN_FAMILIES:
            continue
        for H in horizons_of(pre, fam):
            jobs.append((fam, H, False))
            if fam == "TN" and H == FIXED_H:
                jobs.append((fam, H, True))
    return jobs


def _run_job(pre, d, fam, H, fresh, seed):
    spec = family_spec(pre, fam)
    hp = _hp(pre, fam)
    labels = "permuted_all" if spec["labels"] == "permuted_all" else "true"
    full = fam == "TN" and not fresh and H in horizons_of(pre, "TN-Full")
    return refit(d, d.ds.labels, H, "hgb", hp, spec["features"], labels, seed, FRESH_TEST_TAINT_H if fresh else None, full)


def cmd_final(args):
    pre, sha = load_prereg(args.prereg)
    if not args.allow_uncommitted:
        M11._committed([args.prereg, pre["hyperparameters"]["lock"], *FEATURE_MODULES.values()])
    m2pre = _check(pre, args.address_dir, strict=not args.allow_uncommitted)
    seeds = [int(s) for s in (args.seeds or pre["seeds"])]
    assert set(seeds) <= {int(s) for s in pre["seeds"]}
    families = args.families or list(RUN_FAMILIES)
    out = _out(args, "m13_final_", pre)
    lane = args.lane or "main"
    os.makedirs(os.path.join(out, "predictions"), exist_ok=True)
    prov_path = os.path.join(out, f"provenance_{lane}.json")
    if os.path.exists(prov_path) and not args.resume:
        raise SystemExit(f"lane {lane} exists (use --resume)")
    d, base = M11.load(m2pre, args.data_dir, args.address_dir, mask_test_labels=False)
    ds, sp = d.ds, d.sp
    prov = C.base_provenance("m13-final", os.path.basename(out), args.prereg, sha, base, None)
    prov.update(lane=lane, seeds=seeds, families=families, feature_modules_sha256={k: C._sha256(p) for k, p in FEATURE_MODULES.items()},
                test_overrides_used=bool(args.allow_uncommitted), omp_num_threads=os.environ.get("OMP_NUM_THREADS"))
    C.write_json(prov_path, prov)
    idx_path = os.path.join(out, "predictions", "test_index.npz")
    if not os.path.exists(idx_path):
        np.savez_compressed(idx_path, txId=ds.node_ids[sp.test_mask], timestep=ds.timesteps[sp.test_mask], y_true=ds.labels[sp.test_mask])
    try:
        for seed in seeds:
            for fam, H, fresh in _jobs(pre, families):
                path = _pred_path(out, fam, H, seed, fresh)
                if os.path.exists(path):
                    continue
                t0 = time.time()
                _, val_p, thr, test_p, info = _run_job(pre, d, fam, H, fresh, seed)
                drop_feature_cache(d)
                full_p = info.pop("full_test_probs", None)
                if full_p is not None:
                    np.savez_compressed(_pred_path(out, "TN-Full", H, seed), test_probs=full_p, val_probs=val_p, threshold=thr)
                np.savez_compressed(path, test_probs=test_p, val_probs=val_p, threshold=thr)
                row = {"family": fam, "H": H, "fresh_taint": fresh, "seed": seed, "threshold": thr, "lane": lane,
                       "seconds": round(time.time() - t0, 1), **info}
                C.append_jsonl(os.path.join(out, f"refits_{lane}.jsonl"), row)
                print(f"[m13-final:{lane}] seed {seed} {fam}{'-fresh' if fresh else ''} H={H} thr={thr:.3f} "
                      f"n_fit={info['n_fit']} ({row['seconds']:.0f}s)", flush=True)
        prov.update(status="completed", finished=_dt.datetime.now().isoformat(timespec="seconds"))
        C.write_json(prov_path, prov)
    except BaseException as exc:
        prov.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        C.write_json(prov_path, prov)
        raise
    print(f"[m13-final:{lane}] done -> {out}", flush=True)
    return out


def cmd_verify(args):
    """Same-environment retrain of a few refits of one seed; bit-identical expected."""
    pre, sha = load_prereg(args.prereg)
    m2pre = _check(pre, args.address_dir, strict=not args.allow_uncommitted)
    seed = args.seed or int(pre["seeds"][0])
    d, _ = M11.load(m2pre, args.data_dir, args.address_dir, mask_test_labels=False)
    rows, ok = [], True
    for fam, H, fresh in [("TN", 34, False), ("TN", 34, True), ("TN", 41, False), ("TN", 48, False),
                          ("AbN", 41, False), ("TN-Perm", 41, False)]:
        if fam not in (args.families or FAMILIES):
            continue
        _, _, _, tp, info = _run_job(pre, d, fam, H, fresh, seed)
        drop_feature_cache(d)
        pairs = [(fam, tp)] + ([("TN-Full", info["full_test_probs"])] if "full_test_probs" in info else [])
        for f2, p2 in pairs:
            saved = np.load(_pred_path(args.final, f2, H, seed, fresh))["test_probs"]
            rows.append({"family": f2, "H": H, "fresh_taint": fresh, "seed": seed, "identical": bool(np.array_equal(saved, p2)),
                         "max_abs_diff": float(np.max(np.abs(saved - p2)))})
            ok &= rows[-1]["identical"]
            print(f"[m13-verify] {f2} H={H} fresh={fresh} identical={rows[-1]['identical']} max|d|={rows[-1]['max_abs_diff']}", flush=True)
    out = os.path.join(args.final, f"verify_retrain_{args.lane or 'main'}.json")
    C.write_json(out, {"all_identical": ok, "rows": rows, "omp_num_threads": os.environ.get("OMP_NUM_THREADS")})
    return out


# ── assembly + metrics ───────────────────────────────────────────────────────

def assemble(final_dir: str, pre, config: str, seed: int, ts_test: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """(probs, per-row thresholds) over the labelled test rows: the row at t comes from the refit at H(t)."""
    spec = pre["configs"][config]
    fam, dly = spec["family"], config_delay(config)
    fresh = "test_taint_horizon" in spec
    p = np.full(ts_test.shape, np.nan)
    thr = np.full(ts_test.shape, np.nan)
    cache = {}
    for t in np.unique(ts_test):
        H = FIXED_H if dly is None else int(t) - dly
        assert H < int(t), (config, t, H)
        if H not in cache:
            cache[H] = np.load(_pred_path(final_dir, fam, H, seed, fresh))
        z = cache[H]
        m = ts_test == t
        p[m] = z["test_probs"][m]
        thr[m] = float(z["threshold"])
    assert np.isfinite(p).all() and np.isfinite(thr).all()
    return p, thr


def f1_rows(y, p, thr) -> float:
    pred = p >= thr
    tp, fp, fn = float(np.sum(pred & (y == 1))), float(np.sum(pred & (y == 0))), float(np.sum(~pred & (y == 1)))
    return 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else float("nan")


def window_metrics(y, p, thr) -> Dict[str, float]:
    pred = p >= thr
    tp, fp = int(np.sum(pred & (y == 1))), int(np.sum(pred & (y == 0)))
    return {"pr_auc": S.average_precision(y, p), "f1": f1_rows(y, p, thr),
            "roc_auc": float(roc_auc_score(y, p)) if 0 < y.sum() < y.size else float("nan"),
            "precision": tp / (tp + fp) if tp + fp else float("nan"), "recall": tp / max(int(y.sum()), 1)}


def macro_pr_auc(y, p, ts) -> float:
    v = [S.average_precision(y[ts == t], p[ts == t]) for t in np.unique(ts) if y[ts == t].sum() > 0]
    return float(np.mean(v))


def _metric(m, y, p, thr):
    return S.average_precision(y, p) if m == "pr_auc" else f1_rows(y, p, thr)


def hier_bootstrap(P, comps, metrics, seeds, windows, n_boot, seed):
    """Resample seeds (paired) and whole test timesteps of the comparison's window, with replacement."""
    y, ts = P["y"], P["ts"]
    rng = np.random.default_rng(seed)
    res = {(a, b, w, m): [] for a, b, w in comps for m in metrics}
    S_ = len(seeds)
    win_groups = {w: [np.where(ts == t)[0] for t in range(lo, hi + 1) if np.any(ts == t)] for w, (lo, hi) in windows.items()}
    skipped = 0
    for _ in range(n_boot):
        sb = rng.integers(0, S_, S_)
        draws = {w: rng.integers(0, len(g), len(g)) for w, g in win_groups.items()}
        for a, b, w in comps:
            idx = np.concatenate([win_groups[w][i] for i in draws[w]])
            yy = y[idx]
            if yy.min() == yy.max():
                skipped += 1
                continue
            for m in metrics:
                vals = []
                for si in sb:
                    s = seeds[si]
                    vals.append(_metric(m, yy, P["p"][a][s][idx], P["thr"][a][s][idx]) -
                                _metric(m, yy, P["p"][b][s][idx], P["thr"][b][s][idx]))
                res[(a, b, w, m)].append(float(np.mean(vals)))
    out = {}
    for (a, b, w, m), v in res.items():
        v = np.array([x for x in v if np.isfinite(x)])
        out[f"{a} - {b} | {w} | {m}"] = {"n_boot": int(v.size), "ci95_low": float(np.percentile(v, 2.5)),
                                         "ci95_high": float(np.percentile(v, 97.5)), "boot_mean": float(v.mean())}
    out["_skipped_single_class"] = skipped
    return out


def cmd_stats(args):
    pre, sha = load_prereg(args.prereg)
    st = pre["statistics"]
    seeds = [int(s) for s in pre["seeds"]]
    idx = np.load(os.path.join(args.final, "predictions", "test_index.npz"))
    y, ts = idx["y_true"].astype(int), idx["timestep"].astype(int)
    for p in glob.glob(os.path.join(args.final, "provenance_*.json")):
        with open(p, encoding="utf-8") as f:
            pv = json.load(f)
        if pv.get("status") != "completed" or pv.get("preregistration_sha256") not in (sha, sha256_lf(args.prereg)):
            raise SystemExit(f"{p}: not completed or different pre-registration")
        if pv.get("test_overrides_used") and not args.allow_uncommitted:
            raise SystemExit(f"{p}: test-only overrides")
    own = list(pre["configs"])
    P = {"y": y, "ts": ts, "p": {}, "thr": {}}
    for c in own:
        for s in seeds:
            pp, tt = assemble(args.final, pre, c, s, ts)
            P["p"].setdefault(c, {})[s] = pp
            P["thr"].setdefault(c, {})[s] = tt
    ext = []
    for e in pre["external_counterparts"]:
        ei = np.load(os.path.join(e["run"], "predictions", "test_index.npz"))
        assert np.array_equal(ei["y_true"], y) and np.array_equal(ei["timestep"], ts), f"{e['run']}: different test index"
        if "txId" in ei.files:
            assert np.array_equal(ei["txId"], idx["txId"]), f"{e['run']}: different test index"
        for c in e["configs"]:
            for s in seeds:
                z = np.load(os.path.join(e["run"], "predictions", f"{c}_seed{s}.npz"))
                P["p"].setdefault(c, {})[s] = z["test_probs"]
                P["thr"].setdefault(c, {})[s] = np.full(ts.shape, float(z["threshold"]))
            ext.append((c, e["source"]))
    cfgs = own + [c for c, _ in ext]
    W = {k: tuple(int(x) for x in v) for k, v in st["windows"].items()}

    def wmask(w):
        lo, hi = W[w]
        return (ts >= lo) & (ts <= hi)

    per_seed = {c: {w: {s: window_metrics(y[wmask(w)], P["p"][c][s][wmask(w)], P["thr"][c][s][wmask(w)]) for s in seeds}
                    for w in W} for c in cfgs}
    summary = {c: {w: {m: S._desc([per_seed[c][w][s][m] for s in seeds]) for m in ("pr_auc", "f1", "roc_auc", "precision", "recall")}
                   for w in W} for c in cfgs}
    macro = {c: {w: S._desc([macro_pr_auc(y[wmask(w)], P["p"][c][s][wmask(w)], ts[wmask(w)]) for s in seeds]) for w in W} for c in cfgs}

    g = st["leakage_gate"]
    gm = wmask(g["window"])
    prev = float(y[gm].mean())
    gv = [per_seed[g["config"]][g["window"]][s]["pr_auc"] for s in seeds]
    gate = {"config": g["config"], "prevalence": prev, "limit": prev + float(g["margin"]), "mean_test_pr_auc": float(np.mean(gv)),
            "max_test_pr_auc": float(np.max(gv)), "per_seed": gv}
    gate["passed"] = bool(gate["mean_test_pr_auc"] < gate["limit"])

    def seed_cmp(a, b, w, m):
        dd = np.array([per_seed[a][w][s][m] - per_seed[b][w][s][m] for s in seeds])
        return {"a": a, "b": b, "window": w, "metric": m, "mean_diff": float(dd.mean()), "sd_diff": float(dd.std(ddof=1)),
                "a_better_seeds": int(np.sum(dd > 0)), "n_seeds": len(seeds), "diffs": dd.tolist(), "wilcoxon_p": S.wilcoxon_exact(dd)}

    comps = [tuple(c) for c in st["primary_comparisons"]]
    primary = []
    for m in st["metrics"]:
        rows = [seed_cmp(a, b, w, m) for a, b, w in comps]
        for r, h in zip(rows, S.holm([1.0 if r["wilcoxon_p"] is None else r["wilcoxon_p"] for r in rows])):
            r["holm_p"] = h
        primary += rows
    secondary = [seed_cmp(a, b, w, m) for a, b, w in (tuple(c) for c in st["secondary_comparisons"]) for m in st["metrics"]]
    hb = hier_bootstrap(P, comps, list(st["metrics"]), seeds, W, int(st["hierarchical_bootstrap"]["n_boot"]),
                        int(st["hierarchical_bootstrap"]["seed"]))
    decisions = []
    alpha = float(st["alpha"])
    for r in primary:
        b = hb[f"{r['a']} - {r['b']} | {r['window']} | {r['metric']}"]
        decisions.append({"a": r["a"], "b": r["b"], "window": r["window"], "metric": r["metric"],
                          "significant_improvement": bool(gate["passed"] and r["holm_p"] < alpha and r["mean_diff"] > 0 and b["ci95_low"] > 0),
                          "significant_degradation": bool(gate["passed"] and r["holm_p"] < alpha and r["mean_diff"] < 0 and b["ci95_high"] < 0)})

    # descriptive
    uts = [int(t) for t in np.unique(ts)]
    per_t = {c: {str(t): {"pr_auc": float(np.mean([S.average_precision(y[ts == t], P["p"][c][s][ts == t]) for s in seeds])),
                          "f1": float(np.mean([f1_rows(y[ts == t], P["p"][c][s][ts == t], P["thr"][c][s][ts == t]) for s in seeds]))}
                 for t in uts} for c in cfgs}
    stale = {}
    lo_tn = min(horizons_of(pre, "TN"))
    for dly in range(1, TEST_RANGE[0] - lo_tn + 1):
        v = []
        for s in seeds:
            v.append(np.mean([S.average_precision(y[ts == t], np.load(_pred_path(args.final, "TN", t - dly, s))["test_probs"][ts == t])
                              for t in uts]))
        stale[str(dly)] = S._desc(v)
    repro = {}
    m11 = next((e for e in pre["external_counterparts"] if e["source"] == "M11"), None)
    if m11:
        repro = {str(s): float(np.max(np.abs(P["p"]["FIX-TN"][s] - P["p"][m11["configs"][0]][s]))) for s in seeds}
    pak = {c: {str(k): S._desc([M11.precision_at_k(y, P["p"][c][s], int(k)) for s in seeds]) for k in st["precision_at_k"]} for c in cfgs}
    thr_by_H = {}
    for p in sorted(glob.glob(os.path.join(args.final, "refits_*.jsonl"))):
        for r in C.read_jsonl(p):
            thr_by_H.setdefault(f"{r['family']}{'-fresh' if r['fresh_taint'] else ''}", {}).setdefault(str(r["H"]), []).append(r["threshold"])

    res = {"final_dir": args.final, "preregistration_sha256": sha, "seeds": seeds, "leakage_gate": gate, "summary": summary,
           "macro_pr_auc": macro, "primary": primary, "secondary": secondary, "hierarchical_bootstrap": hb, "decisions": decisions,
           "per_timestep": per_t, "staleness_curve_TN": stale, "reproducibility_fix_vs_m11_max_abs": repro,
           "precision_at_k": pak, "thresholds_by_horizon": {k: {h: S._desc(v) for h, v in d_.items()} for k, d_ in thr_by_H.items()}}
    out = _out(args, "m13_stats_", pre)
    os.makedirs(out, exist_ok=False)
    C.write_json(os.path.join(out, "stats.json"), res)

    f_ = S._f

    def pf(v):
        return "-" if v is None else f"{v:.4f}"
    L = ["# M13 statistics (rolling retraining with a label delay)", "",
         f"Seeds {seeds}. Labelled test rows ts 35-49 (prevalence {float(y.mean()):.4f}). Refit at H: fit ts <= H-4, threshold ts H-3..H, "
         "taint H-4 / H. Row at t scored by the refit at H = t - d (ROLL) or H = 34 (FIX, FRESH-T).", "",
         f"**Leakage gate ({gate['config']}): {'PASSED' if gate['passed'] else 'FAILED'}**: mean PR-AUC {gate['mean_test_pr_auc']:.4f} "
         f"(max {gate['max_test_pr_auc']:.4f}) vs limit {gate['limit']:.4f}.", "",
         "Reproducibility (FIX-TN vs saved M11 HGB-C51AbTN, max |diff| per seed): " +
         (", ".join(f"{s}: {v:.1e}" for s, v in repro.items()) if repro else "-"), "",
         "| Config | PR-AUC all | F1 all | PR-AUC early | PR-AUC late | F1 late | macro PR-AUC all | Precision | Recall |",
         "|---|---|---|---|---|---|---|---|---|"]
    for c in cfgs:
        s_ = summary[c]
        L.append(f"| {c} | {f_(s_['all']['pr_auc'])} | {f_(s_['all']['f1'])} | {f_(s_['early']['pr_auc'])} | {f_(s_['late']['pr_auc'])} | "
                 f"{f_(s_['late']['f1'])} | {f_(macro[c]['all'])} | {f_(s_['all']['precision'])} | {f_(s_['all']['recall'])} |")
    L += ["", "## Primary comparisons (Holm across the 3 primary comparisons, per metric)", "",
          "| a - b | Window | Metric | Mean diff ± SD | a better | Wilcoxon p | Holm p | Hier. bootstrap 95% CI |", "|---|---|---|---|---|---|---|---|"]
    for r in primary:
        b = hb[f"{r['a']} - {r['b']} | {r['window']} | {r['metric']}"]
        L.append(f"| {r['a']} - {r['b']} | {r['window']} | {r['metric']} | {r['mean_diff']:+.4f} ± {r['sd_diff']:.4f} | "
                 f"{r['a_better_seeds']}/{r['n_seeds']} | {pf(r['wilcoxon_p'])} | {pf(r['holm_p'])} | [{b['ci95_low']:+.4f}, {b['ci95_high']:+.4f}] |")
    L += ["", "Decision (gate passed AND Holm p < 0.05 AND bootstrap CI excludes 0): " + "; ".join(
        f"{d_['a']} - {d_['b']} {d_['window']} {d_['metric']}: " + ("improvement" if d_["significant_improvement"] else "degradation"
                                                                  if d_["significant_degradation"] else "no significant effect") for d_ in decisions)]
    L += ["", "## Secondary (exploratory, unadjusted)", "", "| a - b | Window | Metric | Mean diff ± SD | a better | Wilcoxon p |", "|---|---|---|---|---|---|"]
    for r in secondary:
        L.append(f"| {r['a']} - {r['b']} | {r['window']} | {r['metric']} | {r['mean_diff']:+.4f} ± {r['sd_diff']:.4f} | "
                 f"{r['a_better_seeds']}/{r['n_seeds']} | {pf(r['wilcoxon_p'])} |")
    L += ["", "## Staleness curve (TN family; mean over t in 35-49 of per-timestep PR-AUC at delay d)", "",
          "| d | " + " | ".join(stale) + " |", "|---|" + "---|" * len(stale),
          "| PR-AUC | " + " | ".join(f"{v['mean']:.3f}" for v in stale.values()) + " |"]
    L += ["", "## Per-timestep PR-AUC (mean over seeds)", "", "| t | illicit | " + " | ".join(cfgs) + " |", "|---|---|" + "---|" * len(cfgs)]
    for t in uts:
        L.append(f"| {t} | {int(y[ts == t].sum())} | " + " | ".join(f"{per_t[c][str(t)]['pr_auc']:.3f}" for c in cfgs) + " |")
    ks = [str(k) for k in st["precision_at_k"]]
    L += ["", "## Precision@k (labelled test rows)", "", "| Config | " + " | ".join(f"P@{k}" for k in ks) + " |", "|---|" + "---|" * len(ks)]
    for c in cfgs:
        L.append(f"| {c} | " + " | ".join(f"{pak[c][k]['mean']:.3f}" for k in ks) + " |")
    with open(os.path.join(out, "stats.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"[m13-stats] -> {out}")
    return out


def main(argv: Optional[List[str]] = None):
    p = argparse.ArgumentParser(description="Milestone M13: rolling retraining with a label delay.")
    p.add_argument("command", choices=["verify-data", "final", "verify", "stats"])
    p.add_argument("--prereg", default=DEFAULT_PREREG)
    p.add_argument("--data-dir", default=None)
    p.add_argument("--address-dir", default=M9.DEFAULT_ADDRESS_DIR)
    p.add_argument("--out-root", default="outputs/mode_a/runs")
    p.add_argument("--run-id", default=None)
    p.add_argument("--final", default=None)
    p.add_argument("--lane", default=None)
    p.add_argument("--families", nargs="+", default=None, choices=list(RUN_FAMILIES))
    p.add_argument("--seeds", nargs="+", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--horizons", nargs="+", type=int, default=None, help="verify-data only")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--allow-uncommitted", action="store_true", help="TESTS ONLY")
    a = p.parse_args(argv)
    return {"verify-data": cmd_verify_data, "final": cmd_final, "verify": cmd_verify, "stats": cmd_stats}[a.command](a)


if __name__ == "__main__":
    main()
