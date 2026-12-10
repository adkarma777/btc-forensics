"""
mode_a_elliptic/m12/run.py
--------------------------
Milestone M12: causal, label-free multi-hop transaction patterns (forwarding chains, pass-through,
peel chains, fan-out, cluster merges, CoinJoin-like shapes, round trips; mode_a_elliptic/pattern_features.py)
added to M11's best leakage-screened model (HGB on C51 + 5 address flags + causal taint + within-timestep
neighbour aggregates, test PR-AUC 0.723).

Configurations (pre-registered in configs/m12_preregistration.yaml):
  * HGB-C51AbTN-R: the M11 model re-tuned under the M12 protocol (the patterns are the only difference);
  * HGB-C51AbTNP: + the selected pattern columns (the M12 model);
  * HGB-C51AbTNF: + the forwarding group only (secondary);
  * HGB-C51AbNP: patterns without taint (secondary);
  * HGB-C51AbTNP-ShufP: pattern rows permuted WITHIN each timestep (same per-timestep pattern distribution,
    link to the transaction destroyed), model fitted on true labels;
  * HGB-C51AbTNP-PermAll: leakage gate (every known label of ts <= 34 permuted for fitting, threshold and taint).
Pattern columns are label-free; the taint columns follow the M11 label horizons (fit/threshold 30, test 34).

Subcommands: explore | verify-data | tune | lock | final | verify | stats.
`explore` is the Phase 2 description written BEFORE the pre-registration: label-free statistics on every
timestep, the label-free column-retention rule, and labelled statistics restricted to ts <= 22 (the training
range of the first tuning window), so no tuning-window score and no validation or test label is consulted.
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
from sklearn.metrics import average_precision_score

from mode_a_elliptic.address_features import ADDRESS_FEATURE_NAMES, compute_address_features, load_address_edges
from mode_a_elliptic.m2 import checkpoints as K
from mode_a_elliptic.m2 import common as C
from mode_a_elliptic.m2 import stats as S
from mode_a_elliptic.m9 import run as M9
from mode_a_elliptic.m11 import run as M11
from mode_a_elliptic.neighbour_features import ADDRESS_FLAGS, with_neighbours
from mode_a_elliptic.pattern_features import FORWARDING_COLUMNS, PATTERN_FEATURE_NAMES, compute_pattern_features
from mode_a_elliptic.taint_features import compute_taint_features, permute_labels
from shared.evaluate import calculate_forensic_metrics, evaluate_temporal_breakdown, find_optimal_threshold

DEFAULT_PREREG = "mode_a_elliptic/configs/m12_preregistration.yaml"
DEFAULT_LOCK = "mode_a_elliptic/configs/m12_selected_configs.json"
M2_PREREG = "mode_a_elliptic/configs/m2_preregistration.yaml"
M11_PREREG = "mode_a_elliptic/configs/m11_preregistration.yaml"
FEATURE_SETS = ("C51AbT+N", "C51AbTP+N", "C51AbTF+N", "C51AbP+N")
LABEL_VARIANTS = ("true", "shuffled_patterns", "permuted_all")
FEATURE_MODULES = {**M11.FEATURE_MODULES, "pattern": "mode_a_elliptic/pattern_features.py"}
EXPLORE_LABEL_MAX_TS = 22

# Phase 2 column-retention rule (label-free, fixed before `explore` was first run on the real data)
RETAIN_MIN_NONZERO = 0.001
RETAIN_MAX_NONZERO = 0.999
RETAIN_MAX_ABS_R = 0.95

make_model, _predict, sample_trials, select = M11.make_model, M11._predict, M11.sample_trials, M11.select
same_hyperparameters, precision_at_k, SAMPLER_FLOAT_RTOL = M11.same_hyperparameters, M11.precision_at_k, M11.SAMPLER_FLOAT_RTOL
_read_runs = M9._read_runs


# ── features ─────────────────────────────────────────────────────────────────

def uses_taint(name: str) -> bool:
    return "T" in name.replace("C51Ab", "").replace("+N", "")


def pattern_part(name: str) -> Optional[str]:
    tag = name.replace("C51Ab", "").replace("+N", "")
    return "P" if "P" in tag else "F" if "F" in tag else None


def pattern_indices(part: Optional[str], retained: List[str]) -> List[int]:
    if part is None:
        return []
    names = retained if part == "P" else [c for c in retained if c in FORWARDING_COLUMNS]
    return [PATTERN_FEATURE_NAMES.index(c) for c in names]


def feature_matrix(name: str, X165: np.ndarray, A: np.ndarray, T: Optional[np.ndarray], P: Optional[np.ndarray],
                   edge_index: np.ndarray) -> np.ndarray:
    """Raw feature matrix of a named M12 set: [C51 | 5 address flags | taint? | patterns?] + neighbour aggregates."""
    if name not in FEATURE_SETS:
        raise KeyError(name)
    blocks = [X165[:, M9.INTRINSIC + M9.PREDECESSOR], A[:, ADDRESS_FLAGS]]
    if uses_taint(name):
        blocks.append(T)
    if pattern_part(name):
        blocks.append(P)
    return with_neighbours(np.hstack(blocks).astype(np.float32), edge_index)


def shuffle_rows_within_timestep(ts: np.ndarray, seed: int) -> np.ndarray:
    """Row index: inside each timestep a random permutation (numpy default_rng(seed)), timesteps in order."""
    rng = np.random.default_rng(seed)
    idx = np.arange(len(ts))
    for t in np.unique(ts):
        m = np.where(ts == t)[0]
        idx[m] = m[rng.permutation(len(m))]
    return idx


@dataclasses.dataclass
class M12Data:
    ds: Any
    sp: Any
    X165: np.ndarray
    A: np.ndarray
    P: np.ndarray
    ins: Any
    outs: Any
    paths: Dict[str, str]
    info: Dict[str, Any]
    pattern_info: Dict[str, Any]
    retained: List[str]
    cache: Dict[Tuple, np.ndarray] = dataclasses.field(default_factory=dict)
    taint_info: Dict[str, Any] = dataclasses.field(default_factory=dict)

    def T(self, labels: np.ndarray, horizon: int, key: str) -> np.ndarray:
        k = ("T", int(horizon), key)
        if k not in self.cache:
            self.cache[k], info = compute_taint_features(self.ds.node_ids, self.ds.timesteps, labels, int(horizon), self.ins, self.outs)
            self.taint_info[f"H{horizon}:{key}"] = info
        return self.cache[k]

    def Pm(self, part: str, pkey: str) -> np.ndarray:
        M = self.P[:, pattern_indices(part, self.retained)]
        if pkey == "true":
            return M
        assert pkey.startswith("shufP"), pkey
        return M[shuffle_rows_within_timestep(self.ds.timesteps, int(pkey[5:]))]

    def X(self, name: str, horizon: int, labels: np.ndarray, tkey: str = "true", pkey: str = "true") -> np.ndarray:
        part = pattern_part(name)
        k = (name, int(horizon) if uses_taint(name) else None, tkey if uses_taint(name) else None, pkey if part else None)
        if k not in self.cache:
            T = self.T(labels, horizon, tkey) if uses_taint(name) else None
            P = self.Pm(part, pkey) if part else None
            self.cache[k] = feature_matrix(name, self.X165, self.A, T, P, self.ds.edge_index)
        return self.cache[k]


def load(m2pre, data_dir, address_dir, mask_test_labels, retained: List[str]) -> Tuple[M12Data, C.Data]:
    base = C.load_data(m2pre, data_dir, mask_test_labels=mask_test_labels)
    ins, outs = load_address_edges(address_dir)
    A, info = compute_address_features(base.ds.node_ids, base.ds.timesteps, ins, outs)
    P, pinfo = compute_pattern_features(base.ds.node_ids, base.ds.timesteps, ins, outs)
    return M12Data(base.ds, base.sp, base.ds.features.astype(np.float32), A.astype(np.float32), P.astype(np.float32),
                   ins, outs, base.paths, info, pinfo, list(retained)), base


def label_variant(variant: str, y: np.ndarray, ts: np.ndarray, seed: int, upto: int) -> Tuple[np.ndarray, np.ndarray, str, str]:
    """(labels to fit and calibrate, labels to build taint, taint cache key, pattern key)."""
    if variant == "true":
        return y, y, "true", "true"
    if variant == "shuffled_patterns":
        return y, y, "true", f"shufP{seed}"
    if variant == "permuted_all":
        p = permute_labels(y, ts, seed, upto)
        return p, p, f"perm{seed}", "true"
    raise KeyError(variant)


# ── fitting ──────────────────────────────────────────────────────────────────

def _period_mask(ts, rng):
    return (ts >= rng[0]) & (ts <= rng[1])


def tune_score(kind, hp, d: M12Data, name, y, seed, windows) -> Dict[str, float]:
    """Validation PR-AUC per rolling-origin window (ts 35-49 masked); taint horizon = last training timestep."""
    ts = d.ds.timesteps
    out = {}
    for w in windows:
        H = int(w["train"][1])
        tr = _period_mask(ts, w["train"]) & (y >= 0)
        va = _period_mask(ts, w["score"]) & (y >= 0)
        assert ts[va].max() <= 34 and int(w["score"][0]) == H + 1, "bad tuning window"
        X = d.X(name, H, y)
        m = make_model(kind, hp, seed).fit(X[tr], y[tr])
        out[w["name"]] = float(average_precision_score(y[va], _predict(m, X[va])))
    return out


def fit_final(kind, hp, d: M12Data, name, variant, seed, horizons):
    """Train on ts 1-30 and calibrate on ts 31-34 with taint horizon H_fit; score ts 35-49 with H_test."""
    sp, ts = d.sp, d.ds.timesteps
    y_fit, y_taint, tkey, pkey = label_variant(variant, d.ds.labels, ts, seed, int(horizons["test"]))
    X_fit = d.X(name, int(horizons["fit_and_threshold"]), y_taint, tkey, pkey)
    X_test = d.X(name, int(horizons["test"]), y_taint, tkey, pkey)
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
        assert spec["kind"] in ("hgb",), name
        assert spec["features"] in FEATURE_SETS, name
        assert spec.get("labels", "true") in LABEL_VARIANTS, name
        assert bool(spec.get("tuned")) != ("hyperparameters_from" in spec), name
        assert not (spec.get("tuned") and spec.get("labels", "true") != "true"), f"{name}: controls are never tuned"
        assert not (spec.get("labels") == "shuffled_patterns" and not pattern_part(spec["features"])), name
    h = pre["protocol"]["taint_horizons"]
    assert int(h["fit_and_threshold"]) == 30 and int(h["test"]) == 34, "taint horizons must be 30 / 34"
    ret = pre["protocol"]["pattern_columns"]
    assert ret and set(ret) <= set(PATTERN_FEATURE_NAMES) and len(set(ret)) == len(ret), "bad pattern_columns"
    return pre, C._sha256(path)


def _check(pre, address_dir, strict):
    m2pre, m2sha = C.load_prereg(pre["m2"]["preregistration"])
    if m2sha != pre["m2"]["preregistration_sha256"]:
        raise SystemExit("M2 pre-registration changed")
    for k, p in FEATURE_MODULES.items():
        if C._sha256(p) != pre["feature_modules_sha256"][k]:
            raise SystemExit(f"{p} differs from the version recorded in the M12 pre-registration")
    for fname, sha in pre["address_data_sha256"].items():
        if strict and C._sha256(os.path.join(address_dir, fname)) != sha:
            raise SystemExit(f"{fname} differs from the pre-registered file")
    return m2pre


def _committed(paths):
    for p in paths:
        if not C.git_committed_unchanged(p):
            raise SystemExit(f"{p} must be committed (and unchanged) before this M12 step")


def _out(args, prefix, pre):
    out = os.path.join(args.out_root, args.run_id or prefix + _dt.datetime.now().strftime("%Y%m%d_%H%M%S"))
    C.assert_not_frozen(out, pre)
    return out


_hp = M11._hp


# ── explore (Phase 2, before the pre-registration) ───────────────────────────

def retention(P: np.ndarray, refs: Dict[str, np.ndarray]) -> Tuple[List[str], Dict[str, Any]]:
    """Label-free column-retention rule. A pattern column is dropped if its non-zero share over all timesteps is
    < RETAIN_MIN_NONZERO or > RETAIN_MAX_NONZERO, or if |Pearson r| >= RETAIN_MAX_ABS_R with a reference column
    (M9 address flags, C51, tx-graph degrees) or with an earlier RETAINED pattern column (PATTERN_FEATURE_NAMES order)."""
    def corr(a, b):
        sa, sb = a.std(), b.std()
        return 0.0 if sa == 0 or sb == 0 else float(np.corrcoef(a, b)[0, 1])
    kept, report = [], {}
    for i, name in enumerate(PATTERN_FEATURE_NAMES):
        x = P[:, i].astype(np.float64)
        nz = float(np.count_nonzero(x) / len(x))
        r_ref = {k: corr(x, v.astype(np.float64)) for k, v in refs.items()}
        r_pat = {k: corr(x, P[:, PATTERN_FEATURE_NAMES.index(k)].astype(np.float64)) for k in kept}
        top_ref = max(r_ref, key=lambda k: abs(r_ref[k])) if r_ref else None
        top_pat = max(r_pat, key=lambda k: abs(r_pat[k])) if r_pat else None
        reason = None
        if nz < RETAIN_MIN_NONZERO:
            reason = f"non-zero share {nz:.5f} < {RETAIN_MIN_NONZERO}"
        elif nz > RETAIN_MAX_NONZERO:
            reason = f"non-zero share {nz:.5f} > {RETAIN_MAX_NONZERO}"
        elif top_ref and abs(r_ref[top_ref]) >= RETAIN_MAX_ABS_R:
            reason = f"|r| = {abs(r_ref[top_ref]):.3f} with reference column {top_ref}"
        elif top_pat and abs(r_pat[top_pat]) >= RETAIN_MAX_ABS_R:
            reason = f"|r| = {abs(r_pat[top_pat]):.3f} with retained pattern column {top_pat}"
        report[name] = {"nonzero_share_all_ts": nz,
                        "max_abs_r_reference": [top_ref, abs(r_ref[top_ref]) if top_ref else None],
                        "max_abs_r_retained_pattern": [top_pat, abs(r_pat[top_pat]) if top_pat else None],
                        "retained": reason is None, "drop_reason": reason}
        if reason is None:
            kept.append(name)
    return kept, report


def cmd_explore(args):
    """Phase 2. Label-free description on all timesteps + retention rule; labelled description on ts <= 22 only."""
    m2pre, m2sha = C.load_prereg(M2_PREREG)
    with open(M11_PREREG, encoding="utf-8") as f:
        frozen = {"frozen_runs": yaml.safe_load(f)["frozen_runs"] + ["outputs/mode_a/runs/m11_tune_20261207",
                                                                    "outputs/mode_a/runs/m11_final_20261208"]}
    out = _out(args, "m12_explore_", frozen)
    os.makedirs(out, exist_ok=False)
    base = C.load_data(m2pre, args.data_dir, mask_test_labels=True)
    ds = base.ds
    ts = ds.timesteps
    y = ds.labels.copy()
    y[ts > EXPLORE_LABEL_MAX_TS] = -1                                     # labels of ts > 22 are never read below
    assert bool(np.all(y[ts > EXPLORE_LABEL_MAX_TS] == -1))
    ins, outs = load_address_edges(args.address_dir)
    A, _ = compute_address_features(ds.node_ids, ts, ins, outs)
    t0 = time.time()
    P, pinfo = compute_pattern_features(ds.node_ids, ts, ins, outs)
    secs = round(time.time() - t0, 1)

    # causality gate on the real data: truncating at ts <= cut leaves those rows unchanged
    gate = {}
    for cut in (22, 30, 34):
        k = ts <= cut
        kid = set(ds.node_ids[k].tolist())
        Pc, _ = compute_pattern_features(ds.node_ids[k], ts[k], ins[ins["txId"].isin(kid)], outs[outs["txId"].isin(kid)])
        gate[f"truncation_at_{cut}_rows_identical"] = bool(np.array_equal(Pc, P[k]))

    ei = ds.edge_index
    deg_in = np.bincount(ei[1], minlength=len(ts)).astype(np.float64)
    deg_out = np.bincount(ei[0], minlength=len(ts)).astype(np.float64)
    refs = {f"addr:{ADDRESS_FEATURE_NAMES[i]}": A[:, i] for i in ADDRESS_FLAGS}
    refs.update({f"C51:{j}": ds.features[:, j] for j in M9.INTRINSIC + M9.PREDECESSOR})
    refs.update({"tx_in_degree": deg_in, "tx_out_degree": deg_out})
    kept, rep = retention(P, refs)

    periods = {"train_1_30": (1, 30), "val_31_34": (31, 34), "test_35_49": (35, 49)}
    lab = (ts <= EXPLORE_LABEL_MAX_TS) & (y >= 0)
    ill, lic = lab & (y == 1), lab & (y == 0)
    cols = {}
    for i, name in enumerate(PATTERN_FEATURE_NAMES):
        x = P[:, i]
        nzx = x != 0
        c = {"nonzero_share": {p: float(nzx[_period_mask(ts, r)].mean()) for p, r in periods.items()},
             "mean": {p: float(x[_period_mask(ts, r)].mean()) for p, r in periods.items()},
             "ts1_22_illicit_nonzero": int((nzx & ill).sum()), "ts1_22_licit_nonzero": int((nzx & lic).sum()),
             "ts1_22_illicit_zero": int((~nzx & ill).sum()), "ts1_22_licit_zero": int((~nzx & lic).sum()),
             "ts1_22_mean_illicit": float(x[ill].mean()), "ts1_22_mean_licit": float(x[lic].mean())}
        n1 = c["ts1_22_illicit_nonzero"] + c["ts1_22_licit_nonzero"]
        n0 = c["ts1_22_illicit_zero"] + c["ts1_22_licit_zero"]
        c["ts1_22_illicit_share_if_nonzero"] = c["ts1_22_illicit_nonzero"] / n1 if n1 else None
        c["ts1_22_illicit_share_if_zero"] = c["ts1_22_illicit_zero"] / n0 if n0 else None
        cols[name] = c
    one = P[:, PATTERN_FEATURE_NAMES.index("fwd_1to1")] > 0
    sub = {}
    for name in ("fwd_chain_member", "fwd_chain_from_fresh", "fwd_root_split", "pass_through_in", "pass_through_out"):
        x = P[:, PATTERN_FEATURE_NAMES.index(name)] > 0
        sub[name] = {f"{lbl}_{'with' if flag else 'without'}": int(((x == flag) & one & m).sum())
                     for lbl, m in (("illicit", ill), ("licit", lic)) for flag in (True, False)}
    chain_len = {"fwd_hops_before_hist_all_ts": np.bincount(np.rint(np.expm1(P[:, 1])).astype(int)).tolist(),
                 "peel_hops_before_hist_capped_all_ts": np.bincount(np.rint(np.expm1(P[:, 8])).astype(int)).tolist()}
    res = {"seconds_pattern_features": secs, "pattern_info": pinfo, "gate": gate, "passed": all(gate.values()),
           "label_rule": f"labels of ts > {EXPLORE_LABEL_MAX_TS} masked to -1 before any statistic; test labels masked at load",
           "retention_rule": {"min_nonzero": RETAIN_MIN_NONZERO, "max_nonzero": RETAIN_MAX_NONZERO, "max_abs_r": RETAIN_MAX_ABS_R,
                              "references": "5 M9 address flags, 51 C51 columns, tx in/out degree; earlier retained pattern columns"},
           "retention": rep, "retained": kept, "columns": cols, "one_to_one_subgroups_ts1_22": sub, "chain_lengths": chain_len,
           "provenance": C.base_provenance("m12-explore", os.path.basename(out), M2_PREREG, m2sha, base, None)}
    C.write_json(os.path.join(out, "explore.json"), res)

    f_ = lambda v: "-" if v is None else f"{100 * v:.1f}%"
    L = ["# M12 Phase 2 exploration (label-free on all ts; labels of ts 1-22 only)", "",
         f"Pattern features: {secs:.0f} s; {pinfo}. Truncation gate on the real data: {gate}.", "",
         "| Column | Non-zero train / val / test | ts1-22 illicit share if non-zero | if zero | Retained | Reason |",
         "|---|---|---|---|---|---|"]
    for name in PATTERN_FEATURE_NAMES:
        c, r = cols[name], rep[name]
        nzs = " / ".join(f_(c["nonzero_share"][p]) for p in periods)
        L.append(f"| {name} | {nzs} | {f_(c['ts1_22_illicit_share_if_nonzero'])} ({c['ts1_22_illicit_nonzero']}/"
                 f"{c['ts1_22_illicit_nonzero'] + c['ts1_22_licit_nonzero']}) | {f_(c['ts1_22_illicit_share_if_zero'])} | "
                 f"{'yes' if r['retained'] else 'no'} | {r['drop_reason'] or ''} |")
    L += ["", f"Retained ({len(kept)}): {', '.join(kept)}", "", "1->1 subgroups, ts 1-22 (counts):", "", "```",
          json.dumps(sub, indent=1), "```"]
    with open(os.path.join(out, "explore.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))
    if not res["passed"]:
        raise SystemExit("M12 truncation gate on the real data FAILED")
    print(f"[m12-explore] -> {out}")
    return out


# ── verify-data (no model, no test label) ────────────────────────────────────

def cmd_verify_data(args):
    """Taint label-horizon gate (as M11) and pattern truncation gate on the real data; test labels masked."""
    pre, sha = load_prereg(args.prereg)
    m2pre = _check(pre, args.address_dir, strict=not args.allow_uncommitted)
    d, base = load(m2pre, args.data_dir, args.address_dir, True, pre["protocol"]["pattern_columns"])
    ts, y = d.ds.timesteps, d.ds.labels
    assert bool(np.all(y[ts >= 35] == -1)), "test labels not masked"
    H = int(pre["protocol"]["taint_horizons"]["test"])
    T = d.T(y, H, "true")
    y_fake = y.copy()
    y_fake[ts >= 35] = np.random.default_rng(0).choice([0, 1], int((ts >= 35).sum()))
    T_fake, _ = compute_taint_features(d.ds.node_ids, ts, y_fake, H, d.ins, d.outs)
    k = ts <= 34
    kid = set(d.ds.node_ids[k].tolist())
    P_trunc, _ = compute_pattern_features(d.ds.node_ids[k], ts[k], d.ins[d.ins["txId"].isin(kid)], d.outs[d.outs["txId"].isin(kid)])
    gate = {"test_labels_cannot_change_any_taint_row": bool(np.array_equal(T, T_fake)),
            "pattern_truncation_at_34_rows_identical": bool(np.array_equal(P_trunc, d.P[k])),
            "patterns_have_no_label_argument": "labels" not in compute_pattern_features.__code__.co_varnames}
    out = _out(args, "m12_verify_data_", pre)
    os.makedirs(out, exist_ok=False)
    res = {"preregistration_sha256": sha, "gate": gate, "passed": all(gate.values()), "pattern_info": d.pattern_info,
           "taint_info": d.taint_info,
           "provenance": C.base_provenance("m12-verify-data", os.path.basename(out), args.prereg, sha, base, None)}
    C.write_json(os.path.join(out, "verify_data.json"), res)
    print(json.dumps(gate, indent=1))
    if not res["passed"]:
        raise SystemExit("M12 data gate FAILED")
    print(f"[m12-verify-data] passed -> {out}")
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
    out = _out(args, "m12_tune_", pre)
    os.makedirs(out, exist_ok=True)
    lane = args.lane or "main"
    prov_path = os.path.join(out, f"provenance_{lane}.json")
    if os.path.exists(prov_path) and not args.resume:
        raise SystemExit(f"lane {lane} exists (use --resume)")
    d, base = load(m2pre, args.data_dir, args.address_dir, True, pre["protocol"]["pattern_columns"])
    y, ts = d.ds.labels, d.ds.timesteps
    assert int(d.sp.test_mask.sum()) == 0 and bool(np.all(y[ts >= 35] == -1)), "test labels not masked"
    prov = C.base_provenance("m12-tune", os.path.basename(out), args.prereg, sha, base, None)
    prov.update(lane=lane, configs=configs, n_trials=n_trials, address_info=d.info, pattern_info=d.pattern_info,
                resumed=bool(args.resume), test_overrides_used=bool(args.n_trials or args.allow_uncommitted))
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
                    print(f"[m12-tune:{lane}] {cfg:14s} trial {t:2d} seed {seed}: " +
                          " ".join(f"{k}={v:.4f}" for k, v in sc.items()) + f" ({row['seconds']:.0f}s)", flush=True)
        prov.update(status="completed", finished=_dt.datetime.now().isoformat(timespec="seconds"), taint_info=d.taint_info)
        C.write_json(prov_path, prov)
    except BaseException as exc:
        prov.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        C.write_json(prov_path, prov)
        raise
    print(f"[m12-tune:{lane}] done -> {out}", flush=True)
    return out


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
        print(f"[m12-lock] {cfg:14s} trial {s['trial']:2d} score {s['selection_score']:.4f} {s['val_pr_auc_windows']}")
    C.write_json(args.lock, sel)
    print(f"[m12-lock] -> {args.lock}  (commit it before `final`)")
    return args.lock


# ── final / verify ───────────────────────────────────────────────────────────

def _run_one(name, spec, hp, d, seed, horizons, ckpt_root, pred_dir):
    t0 = time.time()
    sp = d.sp
    variant = spec.get("labels", "true")
    m, val_p, thr, test_p, y_fit = fit_final(spec["kind"], hp, d, spec["features"], variant, seed, horizons)
    secs = round(time.time() - t0, 1)
    metrics = calculate_forensic_metrics(d.ds.labels[sp.test_mask], test_p, threshold=thr)      # always the TRUE test labels
    ck = None
    if ckpt_root:
        ck = K.save_checkpoint({"config": name, "kind": "sklearn", "estimator": m, "threshold": thr, "hyperparameters": hp}, ckpt_root, seed)
    if pred_dir:
        np.savez_compressed(os.path.join(pred_dir, f"{name}_seed{seed}.npz"), test_probs=test_p, val_probs=val_p, threshold=thr)
    n_params = int(sum(len(p.nodes) for it in m._predictors for p in it))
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
        raise SystemExit("M12 lock made for a different pre-registration or with test-only overrides")
    configs = args.configs or list(pre["configs"])
    seeds = [int(s) for s in (args.seeds or pre["seeds"])]
    assert set(seeds) <= {int(s) for s in pre["seeds"]}
    horizons = pre["protocol"]["taint_horizons"]
    out = _out(args, "m12_final_", pre)
    lane = args.lane or "main"
    ckpt_root, pred_dir = os.path.join(out, "checkpoints"), os.path.join(out, "predictions")
    os.makedirs(ckpt_root, exist_ok=True)
    os.makedirs(pred_dir, exist_ok=True)
    prov_path = os.path.join(out, f"provenance_{lane}.json")
    if os.path.exists(prov_path) and not args.resume:
        raise SystemExit(f"lane {lane} exists (use --resume)")
    d, base = load(m2pre, args.data_dir, args.address_dir, False, pre["protocol"]["pattern_columns"])
    sp, ds = d.sp, d.ds
    prov = C.base_provenance("m12-final", os.path.basename(out), args.prereg, sha, base, None)
    prov.update(lane=lane, lock=args.lock, lock_sha256=C._sha256(args.lock), configs=configs, seeds=seeds,
                feature_modules_sha256={k: C._sha256(p) for k, p in FEATURE_MODULES.items()},
                pattern_info=d.pattern_info, test_overrides_used=bool(args.allow_uncommitted))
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
                print(f"[m12-final:{lane}] seed {seed} {name:20s} F1={metrics['f1']:.4f} PR-AUC={metrics['pr_auc']:.4f} "
                      f"thr={val['threshold']:.3f} ({secs:.0f}s)", flush=True)
        prov.update(status="completed", finished=_dt.datetime.now().isoformat(timespec="seconds"), taint_info=d.taint_info)
        C.write_json(prov_path, prov)
    except BaseException as exc:
        prov.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        C.write_json(prov_path, prov)
        raise
    print(f"[m12-final:{lane}] done -> {out}", flush=True)
    return out


def cmd_verify(args):
    pre, sha = load_prereg(args.prereg)
    m2pre = _check(pre, args.address_dir, strict=not args.allow_uncommitted)
    with open(args.lock, encoding="utf-8") as f:
        lock = json.load(f)
    seed = args.seed or int(pre["seeds"][0])
    d, _ = load(m2pre, args.data_dir, args.address_dir, False, pre["protocol"]["pattern_columns"])
    rows, ok = [], True
    for name, spec in pre["configs"].items():
        if args.configs and name not in args.configs:
            continue
        _, _, tp, _, _ = _run_one(name, spec, _hp(name, spec, lock), d, seed, pre["protocol"]["taint_horizons"], None, None)
        saved = np.load(os.path.join(args.final, "predictions", f"{name}_seed{seed}.npz"))["test_probs"]
        rows.append({"config": name, "seed": seed, "identical": bool(np.array_equal(saved, tp)),
                     "max_abs_diff": float(np.max(np.abs(saved - tp)))})
        ok &= rows[-1]["identical"]
        print(f"[m12-verify] {name:20s} identical={rows[-1]['identical']} max|d|={rows[-1]['max_abs_diff']}", flush=True)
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
        raise SystemExit(f"incomplete M12 final run: {missing[:3]} ...")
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
    out = _out(args, "m12_stats_", pre)
    os.makedirs(out, exist_ok=False)
    C.write_json(os.path.join(out, "stats.json"), res)
    f_ = S._f
    src = {c: "M12" for c in own} | {c: s for c, s in ext_cfgs}
    L = ["# M12 statistics (causal multi-hop patterns on leakage-screened inputs)", "",
         f"Seeds {seeds}. Test ts 35-49, fixed validation threshold (ts 31-34). Taint horizons: fit/threshold H=30, test H=34. "
         f"Pattern columns: {', '.join(pre['protocol']['pattern_columns'])}.", "",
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
    print(f"[m12-stats] -> {out}")
    return out


def main(argv: Optional[List[str]] = None):
    p = argparse.ArgumentParser(description="Milestone M12: causal multi-hop transaction patterns on leakage-screened inputs.")
    p.add_argument("command", choices=["explore", "verify-data", "tune", "lock", "final", "verify", "stats"])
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
    return {"explore": cmd_explore, "verify-data": cmd_verify_data, "tune": cmd_tune, "lock": cmd_lock,
            "final": cmd_final, "verify": cmd_verify, "stats": cmd_stats}[a.command](a)


if __name__ == "__main__":
    main()
