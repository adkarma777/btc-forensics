"""
mode_a_elliptic/m9/run.py
-------------------------
Milestone M9: Mode A + Mode B fusion on leakage-screened inputs.

Background (verified 2026-11-23 from Safar et al., FSI: Digital Investigation 57 (2026) 302124, and
the feature mapping in github.com/nesfit/DeanonymizedEllipticBitcoinDataset): of the 165 Elliptic
columns only local features 2-22 (column indices 0-20) describe the transaction itself; local
features 23-94 (indices 21-92) are aggregates of the participating addresses computed at block
575,059, after the test period (look-ahead); aggregated features 131-166 (indices 129-164) summarise
SUCCESSOR (spending) transactions, i.e. later activity; aggregated features 113-118 (indices 111-116)
have no recovered meaning. The screened set "C51" keeps the 21 intrinsic columns and the 30
predecessor-aggregate columns of known meaning (indices 93-110 and 117-128).

M9 replaces the leaky address information with 16 causal, label-free address heuristics
(mode_a_elliptic/address_features.py: Mode B ideas such as multi-input clustering, first-time
recipients, change, sweep and peel indicators) computed from the Elliptic++ address-transaction edge
lists, and fuses them with the HybridGCN in a tri-encoder model (models.FusionHybridGCN).

Subcommands (same workflow and safeguards as M8)
  verify-data  Label-free Phase 1 gate: Elliptic++ edges vs Elliptic counts, checksums, tx edges.
  tune         Validation-only tuning (M2 protocol and trial stream); test labels masked in memory.
  lock         One trial per tuned configuration -> mode_a_elliptic/configs/m9_selected_configs.json.
  final        10 final seeds, test evaluated with the validation threshold (lock must be committed).
  verify       Retrain one seed of every configuration; predictions must be bit-identical.
  stats        Pre-registered comparisons: exact Wilcoxon + Holm, hierarchical bootstrap, windows.

Usage
  python -m app.main mode-a m9 verify-data
  python -m app.main mode-a m9 tune  --run-id m9_tune_<date> [--configs ...] [--lane a]
  python -m app.main mode-a m9 lock  --tune outputs/mode_a/runs/m9_tune_<date>
  python -m app.main mode-a m9 final --run-id m9_final_<date> [--configs ...] [--lane a]
  python -m app.main mode-a m9 verify --final outputs/mode_a/runs/m9_final_<date>
  python -m app.main mode-a m9 stats  --final outputs/mode_a/runs/m9_final_<date>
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

from mode_a_elliptic import baselines as B
from mode_a_elliptic.address_features import (ADDRESS_FEATURE_NAMES, compute_address_features, load_address_edges,
                                              verify_linkage)
from mode_a_elliptic.m2 import checkpoints as K
from mode_a_elliptic.m2 import common as C
from mode_a_elliptic.m2 import stats as S
from mode_a_elliptic.m2.tune import select as m2_select
from mode_a_elliptic.temporal_split import create_temporal_splits
from shared.evaluate import evaluate_temporal_breakdown

DEFAULT_PREREG = "mode_a_elliptic/configs/m9_preregistration.yaml"
DEFAULT_LOCK = "mode_a_elliptic/configs/m9_selected_configs.json"
DEFAULT_ADDRESS_DIR = "data/ellipticpp"
FEATURE_MODULES = {"address": "mode_a_elliptic/address_features.py"}
N_BASE = 165
N_ADDR = len(ADDRESS_FEATURE_NAMES)

INTRINSIC = list(range(0, 21))                                  # Elliptic local features 2-22
PREDECESSOR = list(range(93, 111)) + list(range(117, 129))      # aggregated 95-112 and 119-130
N_INTR, N_PRED = len(INTRINSIC), len(PREDECESSOR)


def column_set(name: str, n_base: int = N_BASE) -> List[int]:
    """Column indices of a named set. Layout: n_base Elliptic columns, then the 16 address columns."""
    a = list(range(n_base, n_base + N_ADDR))
    return {"C51": INTRINSIC + PREDECESSOR, "C51+A": INTRINSIC + PREDECESSOR + a, "A": a}[name]


COLUMN_SETS = {k: column_set(k) for k in ("C51", "C51+A", "A")}
FAMILY = {"rf": "rf", "hybrid": "neural", "fusion": "neural"}


# ── Setup ────────────────────────────────────────────────────────────────────

def load_prereg(path: str) -> Tuple[Dict[str, Any], str]:
    with open(path, encoding="utf-8") as f:
        pre = yaml.safe_load(f)
    for name, spec in pre["configs"].items():
        assert spec["columns"] in COLUMN_SETS, name
        assert spec["kind"] in FAMILY, name
        assert spec["kind"] != "fusion" or spec["columns"] == "C51+A", name
        assert spec["kind"] not in ("hybrid", "fusion") or spec["columns"].startswith("C51"), name
        assert bool(spec.get("tuned")) != ("hyperparameters_from" in spec), name
    return pre, C._sha256(path)


@dataclasses.dataclass
class AugData:
    base: C.Data
    sp_aug: Any                  # TemporalSplits over 165 + 16 columns (scaler fitted on train nodes, ts <= 30)
    info: Dict[str, Any]
    n_base: int


def load_aug(m2pre: Dict[str, Any], data_dir: Optional[str], address_dir: str, mask_test_labels: bool) -> AugData:
    base = C.load_data(m2pre, data_dir, mask_test_labels=mask_test_labels)
    ds = base.ds
    n_base = int(ds.features.shape[1])
    if data_dir is None and n_base != N_BASE:
        raise SystemExit(f"Elliptic must have {N_BASE} feature columns, found {n_base}")
    ins, outs = load_address_edges(address_dir)
    Xa, info = compute_address_features(ds.node_ids, ds.timesteps, ins, outs)    # label-free
    feats = np.concatenate([ds.features.astype(np.float32), Xa], axis=1)
    s = m2pre["protocol"]["split"]
    sp_aug = create_temporal_splits(ds.timesteps, ds.labels, feats, train_range=tuple(s["train"]),
                                    val_range=tuple(s["val"]), test_range=tuple(s["test"]))
    assert np.array_equal(sp_aug.x_scaled[:, :n_base], base.sp.x_scaled), "augmented matrix differs from M2 on the base columns"
    for m in ("train_mask", "val_mask", "test_mask"):
        assert np.array_equal(getattr(sp_aug, m), getattr(base.sp, m))
    return AugData(base, sp_aug, {"address": info}, n_base)


def run_m9_config(spec: Dict[str, Any], hp: Dict[str, Any], aug: AugData, seed: int, max_epochs: int,
                  name: str, evaluate_test: bool) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Same call path as the M8 runner; adds the tri-encoder fusion model."""
    ds = aug.base.ds
    cols = column_set(spec["columns"], aug.n_base)
    sp = dataclasses.replace(aug.sp_aug, x_scaled=np.ascontiguousarray(aug.sp_aug.x_scaled[:, cols]))
    rec: Dict[str, Any] = {}
    common = dict(seed=seed, record=rec, evaluate_test=evaluate_test)
    kind = spec["kind"]
    if kind == "rf":
        m = B.train_eval_random_forest(sp, ds.labels, n_estimators=int(hp["n_estimators"]),
                                       max_depth=None if hp["max_depth"] is None else int(hp["max_depth"]),
                                       min_samples_leaf=int(hp["min_samples_leaf"]), max_features=hp["max_features"], **common)
    else:
        nk = dict(epochs=max_epochs, lr=float(hp["lr"]), hidden_dim=int(hp["hidden_dim"]), dropout=float(hp["dropout"]),
                  weight_decay=float(hp["weight_decay"]), focal_alpha=float(hp["focal_alpha"]),
                  focal_gamma=float(hp["focal_gamma"]), patience=int(hp["patience"]), **common)
        if kind == "hybrid":   # local encoder = 21 intrinsic columns; second encoder = everything after
            m = B.train_eval_hybrid_gcn(ds, sp, local_dim=N_INTR, model_name=name, **nk)[0]
        else:                  # fusion: 21 intrinsic | 30 predecessor | 16 address
            m = B.train_eval_fusion_gcn(ds, sp, local_dim=N_INTR, agg_dim=N_PRED, model_name=name, **nk)[0]
    rec["config"] = name
    rec["feature_dim"] = len(cols)
    return m, rec


def _check_committed(paths: List[str]) -> None:
    for p in paths:
        if not C.git_committed_unchanged(p):
            raise SystemExit(f"{p} must be committed (and unchanged) before this M9 step")


def _check_prereg_refs(pre: Dict[str, Any]) -> Dict[str, Any]:
    m2pre, m2sha = C.load_prereg(pre["m2"]["preregistration"])
    if m2sha != pre["m2"]["preregistration_sha256"]:
        raise SystemExit("M2 pre-registration differs from the one recorded in the M9 pre-registration")
    if C._sha256(pre["m2"]["lock_file"]) != pre["m2"]["lock_sha256"]:
        raise SystemExit("M2 lock file differs from the one recorded in the M9 pre-registration")
    for k, p in FEATURE_MODULES.items():
        if C._sha256(p) != pre["feature_modules_sha256"][k]:
            raise SystemExit(f"{p} differs from the version recorded in the M9 pre-registration")
    return m2pre


def _check_address_data(pre: Dict[str, Any], address_dir: str, strict: bool) -> None:
    for fname, sha in pre["address_data_sha256"].items():
        p = os.path.join(address_dir, fname)
        if strict and C._sha256(p) != sha:
            raise SystemExit(f"{p} differs from the file recorded in the M9 pre-registration")


def _hp_for(name: str, spec: Dict[str, Any], m2lock: Dict[str, Any], m9lock: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if spec.get("tuned"):
        assert m9lock is not None, "tuned configuration needs the M9 lock"
        return m9lock["configs"][name]["hyperparameters"]
    return m2lock["configs"][spec["hyperparameters_from"]]["hyperparameters"]


def _out(args, prefix: str, pre: Dict[str, Any]) -> str:
    out = os.path.join(args.out_root, args.run_id or prefix + _dt.datetime.now().strftime("%Y%m%d_%H%M%S"))
    C.assert_not_frozen(out, pre)
    return out


# ── verify-data (Phase 1 gate) ───────────────────────────────────────────────

def cmd_verify_data(args) -> str:
    pre, sha = load_prereg(args.prereg)
    m2pre, _ = C.load_prereg(pre["m2"]["preregistration"])
    base = C.load_data(m2pre, args.data_dir, mask_test_labels=True)     # labels are not read below
    ds = base.ds
    ins, outs = load_address_edges(args.address_dir)
    res = verify_linkage(ds.node_ids, ds.timesteps, ds.features, ds.edge_index, ins, outs)
    _, info = compute_address_features(ds.node_ids, ds.timesteps, ins, outs)
    g = pre["linkage_gate"]
    checks = {
        "coverage": min(res["tx_with_input_address"], res["tx_with_output_address"]) >= g["min_coverage"],
        "feature7_r2": res["unique_input_addresses_vs_feature7"]["r2"] >= g["min_r2"],
        "feature15_r2": res["unique_output_addresses_vs_feature15"]["r2"] >= g["min_r2"],
        "checksums": (res["legacy_address_checksum"]["valid_share"] or 0) >= g["min_checksum_valid"],
        "tx_edges": res["tx_edges"]["share_with_shared_address_out_to_in"] >= g["min_tx_edge_consistency"],
    }
    out = _out(args, "m9_verify_data_", pre)
    os.makedirs(out, exist_ok=False)
    C.write_json(os.path.join(out, "linkage.json"), {"result": res, "feature_info": info, "gate": g, "checks": checks,
                                                     "passed": all(checks.values()), "preregistration_sha256": sha})
    print(json.dumps({"checks": checks, "passed": all(checks.values())}, indent=1))
    print(f"[m9-verify-data] -> {out}")
    if not all(checks.values()):
        raise SystemExit("M9 linkage gate FAILED")
    return out


# ── tune / lock ──────────────────────────────────────────────────────────────

def _trials_path(out: str, cfg: str) -> str:
    return os.path.join(out, f"trials_{cfg}.jsonl")


def cmd_tune(args) -> str:
    pre, sha = load_prereg(args.prereg)
    if not args.allow_uncommitted:
        _check_committed([args.prereg, *FEATURE_MODULES.values()])
    m2pre = _check_prereg_refs(pre)
    _check_address_data(pre, args.address_dir, strict=not args.allow_uncommitted)
    tuned = [c for c, s in pre["configs"].items() if s.get("tuned")]
    configs = args.configs or tuned
    bad = [c for c in configs if c not in tuned]
    if bad:
        raise SystemExit(f"not tuned configurations: {bad}")
    n_trials = args.n_trials or int(m2pre["tuning"]["n_trials"])
    max_epochs = args.max_epochs or int(m2pre["protocol"]["max_epochs"])
    tuning_seeds = [int(s) for s in m2pre["tuning"]["tuning_seeds"]]
    C.set_threads(m2pre)
    out = _out(args, "m9_tune_", pre)
    os.makedirs(out, exist_ok=True)
    lane = args.lane or "main"
    prov_path = os.path.join(out, f"provenance_{lane}.json")
    if os.path.exists(prov_path) and not args.resume:
        raise SystemExit(f"lane {lane} already exists in {out} (use --resume)")
    aug = load_aug(m2pre, args.data_dir, args.address_dir, mask_test_labels=True)
    assert int(aug.sp_aug.test_mask.sum()) == 0 and bool(np.all(aug.base.ds.labels[aug.sp_aug.test_node_mask] == -1))
    prov = C.base_provenance("m9-tune", os.path.basename(out), args.prereg, sha, aug.base, None)
    prov.update(lane=lane, configs=configs, n_trials=n_trials, max_epochs=max_epochs, tuning_seeds=tuning_seeds,
                feature_info=aug.info, feature_modules_sha256={k: C._sha256(p) for k, p in FEATURE_MODULES.items()},
                test_overrides_used=bool(args.n_trials or args.max_epochs or args.allow_uncommitted), resumed=bool(args.resume))
    C.write_json(prov_path, prov)
    t_start = time.time()
    try:
        for cfg in configs:
            spec = pre["configs"][cfg]
            path = _trials_path(out, cfg)
            done = {(int(r["trial"]), int(r["seed"])) for r in C.read_jsonl(path)}
            for t, hp in enumerate(C.sample_trials(m2pre, FAMILY[spec["kind"]], n_trials)):
                for seed in tuning_seeds:
                    if (t, seed) in done:
                        continue
                    t0 = time.time()
                    metrics, rec = run_m9_config(spec, hp, aug, seed, max_epochs, cfg, evaluate_test=False)
                    assert metrics.get("test_evaluated") is False
                    row = {"config": cfg, "trial": t, "seed": seed, "hyperparameters": hp, "seconds": round(time.time() - t0, 2),
                           "peak_working_set_mb": C.peak_working_set_mb(), **C.training_info(rec)}
                    C.append_jsonl(path, row)
                    print(f"[m9-tune:{lane}] {cfg:16s} trial {t:2d} seed {seed}: val PR-AUC={row['val_pr_auc']:.4f} "
                          f"val F1={row['val_f1']:.4f} best_epoch={row.get('best_epoch')} ({row['seconds']:.0f}s)", flush=True)
        prov.update(status="completed", finished=_dt.datetime.now().isoformat(timespec="seconds"),
                    wall_seconds_this_session=round(time.time() - t_start, 1))
        C.write_json(prov_path, prov)
    except BaseException as exc:
        prov.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        C.write_json(prov_path, prov)
        raise
    print(f"[m9-tune:{lane}] done -> {out}", flush=True)
    return out


def cmd_lock(args) -> str:
    pre, sha = load_prereg(args.prereg)
    m2pre = _check_prereg_refs(pre)
    tuned = [c for c, s in pre["configs"].items() if s.get("tuned")]
    n_trials = args.n_trials or int(m2pre["tuning"]["n_trials"])
    tuning_seeds = [int(s) for s in m2pre["tuning"]["tuning_seeds"]]
    trials, shard_sha = [], {}
    for cfg in tuned:
        path = _trials_path(args.tune, cfg)
        rows = C.read_jsonl(path)
        keys = [(int(r["trial"]), int(r["seed"])) for r in rows]
        if len(keys) != len(set(keys)):
            raise SystemExit(f"{cfg}: duplicate trial rows")
        expect = C.sample_trials(m2pre, FAMILY[pre["configs"][cfg]["kind"]], n_trials)
        for r in rows:
            if r["hyperparameters"] != expect[int(r["trial"])]:
                raise SystemExit(f"{cfg} trial {r['trial']}: hyperparameters differ from the M2 trial stream")
        trials += rows
        shard_sha[cfg] = C._sha256(path)
    sel = m2_select(trials, tuned, n_trials, tuning_seeds, sha, os.path.basename(os.path.normpath(args.tune)))
    for prov in glob.glob(os.path.join(args.tune, "provenance_*.json")):
        with open(prov, encoding="utf-8") as f:
            p = json.load(f)
        if p.get("status") != "completed" or p.get("preregistration_sha256") != sha:
            raise SystemExit(f"{prov}: not completed or different pre-registration")
        if p.get("test_overrides_used") and not args.allow_overrides:
            raise SystemExit(f"{prov}: tuning used test-only overrides")
    sel.update(tune_dir=args.tune.replace(os.sep, "/"), trials_sha256=shard_sha, m2_trial_stream=True,
               test_overrides_used=bool(args.n_trials or args.allow_overrides))
    C.write_json(args.lock, sel)
    for c, s in sel["configs"].items():
        print(f"[m9-lock] {c:16s} trial {s['trial']:2d} mean val PR-AUC {s['mean_val_pr_auc']:.4f}")
    print(f"[m9-lock] -> {args.lock}  (commit it before `final`)")
    return args.lock


# ── final / verify ───────────────────────────────────────────────────────────

def _load_locks(pre, lock_path):
    with open(pre["m2"]["lock_file"], encoding="utf-8") as f:
        m2lock = json.load(f)
    m9lock = None
    if os.path.exists(lock_path):
        with open(lock_path, encoding="utf-8") as f:
            m9lock = json.load(f)
    return m2lock, m9lock


def _train_and_save(name, spec, hp, aug, seed, max_epochs, ckpt_root, pred_dir):
    t0 = time.time()
    metrics, rec = run_m9_config(spec, hp, aug, seed, max_epochs, name, evaluate_test=True)
    secs = round(time.time() - t0, 2)
    test_probs = np.asarray(rec["test_probs"], dtype=np.float64)
    assert test_probs.shape == (int(aug.sp_aug.test_mask.sum()),)
    ck = K.save_checkpoint(rec, ckpt_root, seed) if ckpt_root else None
    if pred_dir:
        np.savez_compressed(os.path.join(pred_dir, f"{name}_seed{seed}.npz"), test_probs=test_probs,
                            val_probs=np.asarray(rec["val_probs"], dtype=np.float64), threshold=rec["threshold"])
    return metrics, rec, test_probs, secs, ck


def cmd_final(args) -> str:
    pre, sha = load_prereg(args.prereg)
    if not args.allow_uncommitted:
        _check_committed([args.prereg, args.lock, *FEATURE_MODULES.values()])
    m2pre = _check_prereg_refs(pre)
    _check_address_data(pre, args.address_dir, strict=not args.allow_uncommitted)
    m2lock, m9lock = _load_locks(pre, args.lock)
    if m9lock is None or m9lock["preregistration_sha256"] != sha:
        raise SystemExit("M9 lock missing or made for a different pre-registration")
    if m9lock.get("test_overrides_used") and not args.allow_uncommitted:
        raise SystemExit("M9 lock was made with test-only overrides")
    C.set_threads(m2pre)
    configs = args.configs or list(pre["configs"])
    seeds = [int(s) for s in (args.seeds or pre["seeds"])]
    assert set(seeds) <= {int(s) for s in pre["seeds"]}, "seeds outside the pre-registered list"
    max_epochs = args.max_epochs or int(m2pre["protocol"]["max_epochs"])
    out = _out(args, "m9_final_", pre)
    lane = args.lane or "main"
    os.makedirs(out, exist_ok=True)
    ckpt_root, pred_dir = os.path.join(out, "checkpoints"), os.path.join(out, "predictions")
    os.makedirs(ckpt_root, exist_ok=True)
    os.makedirs(pred_dir, exist_ok=True)
    prov_path = os.path.join(out, f"provenance_{lane}.json")
    if os.path.exists(prov_path) and not args.resume:
        raise SystemExit(f"lane {lane} already exists in {out} (use --resume)")
    aug = load_aug(m2pre, args.data_dir, args.address_dir, mask_test_labels=False)
    ds, sp = aug.base.ds, aug.sp_aug
    prov = C.base_provenance("m9-final", os.path.basename(out), args.prereg, sha, aug.base, None)
    prov.update(lane=lane, m9_lock=args.lock, m9_lock_sha256=C._sha256(args.lock), m2_lock_sha256=C._sha256(pre["m2"]["lock_file"]),
                feature_modules_sha256={k: C._sha256(p) for k, p in FEATURE_MODULES.items()}, feature_info=aug.info,
                configs=configs, seeds=seeds, max_epochs=max_epochs, resumed=bool(args.resume),
                test_overrides_used=bool(args.max_epochs or args.allow_uncommitted))
    C.write_json(prov_path, prov)
    y_test, ts_test = ds.labels[sp.test_mask], ds.timesteps[sp.test_mask]
    idx_path = os.path.join(pred_dir, "test_index.npz")
    if not os.path.exists(idx_path):
        np.savez_compressed(idx_path, txId=ds.node_ids[sp.test_mask], timestep=ts_test, y_true=y_test)
    runs_path = os.path.join(out, f"runs_{lane}.jsonl")
    done = {(r["config"], int(r["seed"])) for r in _read_runs(out)}
    t_start = time.time()
    try:
        for seed in seeds:
            for name in configs:
                if (name, seed) in done:
                    continue
                spec = pre["configs"][name]
                hp = _hp_for(name, spec, m2lock, m9lock)
                metrics, rec, tp, secs, ck = _train_and_save(name, spec, hp, aug, seed, max_epochs, ckpt_root, pred_dir)
                row = {"config": name, "seed": seed, "hyperparameters": hp, "tuned": bool(spec.get("tuned")),
                       "columns": spec["columns"], "seconds": secs, "lane": lane,
                       "checkpoint": os.path.relpath(ck, out).replace(os.sep, "/"),
                       "training": C.training_info(rec), "metrics": metrics, "cost": None,
                       "per_timestep": evaluate_temporal_breakdown(y_test, tp, ts_test, threshold=rec["threshold"])}
                C.append_jsonl(runs_path, row)
                print(f"[m9-final:{lane}] seed {seed} {name:16s} F1={metrics['f1']:.4f} PR-AUC={metrics['pr_auc']:.4f} "
                      f"thr={metrics['threshold']:.3f} best_epoch={rec.get('best_epoch')} ({secs:.0f}s)", flush=True)
        prov.update(status="completed", finished=_dt.datetime.now().isoformat(timespec="seconds"),
                    wall_seconds_this_session=round(time.time() - t_start, 1))
        C.write_json(prov_path, prov)
    except BaseException as exc:
        prov.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        C.write_json(prov_path, prov)
        raise
    print(f"[m9-final:{lane}] done -> {out}", flush=True)
    return out


def _read_runs(final_dir: str) -> List[Dict[str, Any]]:
    rows = []
    for p in sorted(glob.glob(os.path.join(final_dir, "runs_*.jsonl"))):
        rows += C.read_jsonl(p)
    keys = [(r["config"], int(r["seed"])) for r in rows]
    if len(keys) != len(set(keys)):
        raise SystemExit(f"{final_dir}: duplicate (config, seed) rows across lanes")
    return rows


def cmd_verify(args) -> str:
    pre, sha = load_prereg(args.prereg)
    m2pre = _check_prereg_refs(pre)
    m2lock, m9lock = _load_locks(pre, args.lock)
    C.set_threads(m2pre)
    seed = args.seed or int(pre["seeds"][0])
    aug = load_aug(m2pre, args.data_dir, args.address_dir, mask_test_labels=False)
    max_epochs = args.max_epochs or int(m2pre["protocol"]["max_epochs"])
    rows, ok = [], True
    for name, spec in pre["configs"].items():
        if args.configs and name not in args.configs:
            continue
        _, _, tp, _, _ = _train_and_save(name, spec, _hp_for(name, spec, m2lock, m9lock), aug, seed, max_epochs, None, None)
        saved = np.load(os.path.join(args.final, "predictions", f"{name}_seed{seed}.npz"))["test_probs"]
        rows.append({"config": name, "seed": seed, "identical": bool(np.array_equal(saved, tp)),
                     "max_abs_diff": float(np.max(np.abs(saved - tp)))})
        ok &= rows[-1]["identical"]
        print(f"[m9-verify] {name:16s} seed {seed}: identical={rows[-1]['identical']} max|d|={rows[-1]['max_abs_diff']}", flush=True)
    out = os.path.join(args.final, "verify_retrain.json")
    C.write_json(out, {"all_identical": ok, "rows": rows})
    print(f"[m9-verify] all_identical={ok} -> {out}")
    return out


# ── stats ────────────────────────────────────────────────────────────────────

def _load_preds(sources: List[Tuple[str, List[Dict[str, Any]]]], seeds: List[int]):
    runs, probs, thr = [], {}, {}
    y = ts = None
    for d, rows in sources:
        idx = np.load(os.path.join(d, "predictions", "test_index.npz"))
        if y is None:
            y, ts = idx["y_true"].astype(int), idx["timestep"].astype(int)
        else:
            assert np.array_equal(y, idx["y_true"]) and np.array_equal(ts, idx["timestep"]), f"{d}: different test index"
        for r in rows:
            if int(r["seed"]) not in seeds:
                continue
            runs.append(r)
            z = np.load(os.path.join(d, "predictions", f"{r['config']}_seed{r['seed']}.npz"))
            probs.setdefault(r["config"], {})[int(r["seed"])] = z["test_probs"]
            thr.setdefault(r["config"], {})[int(r["seed"])] = float(z["threshold"])
    return runs, {"y": y, "ts": ts, "probs": probs, "thr": thr}


def _family(pre: Dict[str, Any], a: str, b: str) -> str:
    for fam, pairs in pre["statistics"]["families"].items():
        if [a, b] in pairs:
            return fam
    return "-"


def cmd_stats(args) -> str:
    pre, sha = load_prereg(args.prereg)
    st = pre["statistics"]
    seeds = [int(s) for s in pre["seeds"]]
    m9cfgs = list(pre["configs"])
    m9rows = [r for r in _read_runs(args.final) if r["config"] in m9cfgs]
    missing = [(c, s) for c in m9cfgs for s in seeds if (c, s) not in {(r["config"], int(r["seed"])) for r in m9rows}]
    if missing:
        raise SystemExit(f"incomplete M9 final run: {len(missing)} missing (config, seed), e.g. {missing[:3]}")
    allc = {c for ab in st["primary_comparisons"] + st.get("secondary_comparisons", []) for c in ab}
    ext = pre["external_counterparts"]
    sources = [(args.final, m9rows)]
    rows = [r for r in C.read_jsonl(os.path.join(ext["m2_final_run"], "runs.jsonl")) if r["config"] in ext["from_m2"]]
    sources.append((ext["m2_final_run"], rows))
    runs, P = _load_preds(sources, seeds)
    have = set(P["probs"])
    assert allc <= have, f"comparison configurations without runs: {allc - have}"
    cfgs = m9cfgs + list(ext["from_m2"])
    primary = []
    for m in st["metrics"]:
        prow = [S.seed_level(runs, a, b, m, seeds) for a, b in st["primary_comparisons"]]
        for r, h in zip(prow, S.holm([1.0 if r["wilcoxon_p"] is None else r["wilcoxon_p"] for r in prow])):
            r["holm_p"] = h
        primary += prow
    secondary = [S.seed_level(runs, a, b, m, seeds) for a, b in st.get("secondary_comparisons", []) for m in st["metrics"]]
    comps = [tuple(c) for c in st["primary_comparisons"]]
    hb = S.hierarchical_bootstrap(P, comps, list(st["metrics"]), seeds, int(st["hierarchical_bootstrap"]["n_boot"]),
                                  int(st["hierarchical_bootstrap"]["seed"]))
    m2pre, _ = C.load_prereg(pre["m2"]["preregistration"])
    res = {"final_dir": args.final, "external": ext, "preregistration_sha256": sha, "seeds": seeds,
           "summary": S.summarise(runs, cfgs), "primary": primary, "secondary": secondary, "hierarchical_bootstrap": hb,
           "per_timestep": S.per_timestep(runs, P, cfgs, seeds, m2pre["per_timestep"]["windows"])}
    alpha = float(st["alpha"])
    res["decisions"] = [{"a": r["a"], "b": r["b"], "metric": r["metric"], "family": _family(pre, r["a"], r["b"]),
                         "significant_improvement": bool(r["holm_p"] < alpha and r["mean_diff"] > 0),
                         "significant_degradation": bool(r["holm_p"] < alpha and r["mean_diff"] < 0)} for r in primary]
    out = _out(args, "m9_stats_", pre)
    os.makedirs(out, exist_ok=False)
    C.write_json(os.path.join(out, "stats.json"), res)
    f_ = S._f
    src = {c: "M9" for c in m9cfgs} | {c: "M2" for c in ext["from_m2"]}
    L = ["# M9 statistics (Mode A + Mode B fusion on leakage-screened inputs)", "",
         f"Seeds {seeds}. Test ts 35-49, fixed validation threshold. M2 counterparts (165 columns, including the "
         "look-ahead columns) are read from the M2 final run (same seeds).", "",
         "| Config | Source | Columns | Tuned | F1 | PR-AUC | ROC-AUC | Precision | Recall |", "|---|---|---|---|---|---|---|---|---|"]
    for c in cfgs:
        s = res["summary"][c]
        spec = pre["configs"].get(c, {})
        L.append(f"| {c} | {src[c]} | {spec.get('columns', '165')} | {'yes' if spec.get('tuned') or src[c] == 'M2' else 'no (M2 hp)'} | "
                 f"{f_(s['f1'])} | {f_(s['pr_auc'])} | {f_(s['roc_auc'])} | {f_(s['precision'])} | {f_(s['recall'])} |")
    L += ["", "## Primary comparisons (pre-registered; Holm across all primary comparisons, per metric)", "",
          "| Family | a - b | Metric | Mean diff ± SD | a better | Wilcoxon p | Holm p | Hier. bootstrap 95% CI |",
          "|---|---|---|---|---|---|---|---|"]
    for r in primary:
        b = hb[f"{r['a']} - {r['b']} | {r['metric']}"]
        L.append(f"| {_family(pre, r['a'], r['b'])} | {r['a']} - {r['b']} | {r['metric']} | {r['mean_diff']:+.4f} ± {r['sd_diff']:.4f} | "
                 f"{r['a_better_seeds']}/{r['n_seeds']} | {r['wilcoxon_p']:.4f} | {r['holm_p']:.4f} | [{b['ci95_low']:+.4f}, {b['ci95_high']:+.4f}] |")
    L += ["", "## Secondary (exploratory, unadjusted)", "", "| a - b | Metric | Mean diff ± SD | a better | Wilcoxon p |", "|---|---|---|---|---|"]
    for r in secondary:
        L.append(f"| {r['a']} - {r['b']} | {r['metric']} | {r['mean_diff']:+.4f} ± {r['sd_diff']:.4f} | {r['a_better_seeds']}/{r['n_seeds']} | {r['wilcoxon_p']:.4f} |")
    L += ["", "## Early (35-42) vs late (43-49)", "", "| Config | F1 early | F1 late | PR-AUC early | PR-AUC late |", "|---|---|---|---|---|"]
    for c, w in res["per_timestep"]["windows"].items():
        L.append(f"| {c} | {f_(w['early']['f1'])} | {f_(w['late']['f1'])} | {f_(w['early']['pr_auc'])} | {f_(w['late']['pr_auc'])} |")
    with open(os.path.join(out, "stats.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"[m9-stats] -> {out}")
    return out


def main(argv: Optional[List[str]] = None):
    p = argparse.ArgumentParser(description="Milestone M9: Mode A + Mode B fusion on leakage-screened inputs.")
    p.add_argument("command", choices=["verify-data", "tune", "lock", "final", "verify", "stats"])
    p.add_argument("--prereg", default=DEFAULT_PREREG)
    p.add_argument("--lock", default=DEFAULT_LOCK)
    p.add_argument("--data-dir", default=None)
    p.add_argument("--address-dir", default=DEFAULT_ADDRESS_DIR)
    p.add_argument("--out-root", default="outputs/mode_a/runs")
    p.add_argument("--run-id", default=None)
    p.add_argument("--tune", default=None, help="lock: the tuning run directory")
    p.add_argument("--final", default=None)
    p.add_argument("--lane", default=None, help="tune/final: name of this parallel process")
    p.add_argument("--configs", nargs="+", default=None, help="tune/final/verify: subset of configurations (work split)")
    p.add_argument("--seeds", nargs="+", type=int, default=None, help="final: subset of the pre-registered seeds (work split)")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--n-trials", type=int, default=None, help="TESTS ONLY")
    p.add_argument("--max-epochs", type=int, default=None, help="TESTS ONLY")
    p.add_argument("--allow-uncommitted", action="store_true", help="TESTS ONLY")
    p.add_argument("--allow-overrides", action="store_true", help="TESTS ONLY (lock)")
    a = p.parse_args(argv)
    return {"verify-data": cmd_verify_data, "tune": cmd_tune, "lock": cmd_lock, "final": cmd_final,
            "verify": cmd_verify, "stats": cmd_stats}[a.command](a)


if __name__ == "__main__":
    main()
