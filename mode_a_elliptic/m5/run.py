"""
mode_a_elliptic/m5/run.py
-------------------------
Milestone M5: Advanced HybridGCN (mode_a_elliptic/models_advanced.py).

Subcommands (in order)
  tune     validation-only tuning of the variants (test labels masked); --configs/--tag allow parallel
           processes writing separate trials_<tag>.jsonl files
  include  applies the pre-registered V7 inclusion rule -> <tune>/v7_spec.json
  side     validation-only side ablations (scalar/channel gate, node-wise scale weights)
  lock     writes the lock file (selected hyperparameters of every final configuration)
  final    10-seed test evaluation of the committed lock file (refuses otherwise); --configs/--tag for parallelism
  verify   retrains one seed of every configuration and compares the predictions bit-for-bit
  stats    pre-registered statistics (RF-165 / MLP-93 read from the M2 final run)

Usage
  python -m app.main mode-a m5 tune    --run-id m5_tune_20261116 [--configs ...] [--tag a] [--resume]
  python -m app.main mode-a m5 include --tune outputs/mode_a/runs/m5_tune_20261116
  python -m app.main mode-a m5 side    --tune outputs/mode_a/runs/m5_tune_20261116
  python -m app.main mode-a m5 lock    --tune outputs/mode_a/runs/m5_tune_20261116
  python -m app.main mode-a m5 final   --run-id m5_final_20261116 [--configs ...] [--tag a] [--resume]
  python -m app.main mode-a m5 verify  --final outputs/mode_a/runs/m5_final_20261116
  python -m app.main mode-a m5 stats   --final outputs/mode_a/runs/m5_final_20261116
"""

from __future__ import annotations

import argparse
import copy
import datetime as _dt
import glob
import json
import math
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from mode_a_elliptic.graph_builder import filter_temporal_edges
from mode_a_elliptic.m2 import common as C
from mode_a_elliptic.m2 import stats as S
from mode_a_elliptic.models_advanced import AdvancedHybridGCN, build_graph_bundle
from shared.evaluate import calculate_forensic_metrics, evaluate_temporal_breakdown, find_optimal_threshold
from shared.models import FocalLoss
from shared.seeding import set_seed

DEFAULT_PREREG = "mode_a_elliptic/configs/m5_preregistration.yaml"
V7 = "V7_AdvancedFull"


# ── Setup ────────────────────────────────────────────────────────────────────

def load_pre(path: str) -> Tuple[Dict[str, Any], str]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f), C._sha256(path)


def graphs_for(ds) -> List[Any]:
    """One GraphBundle per period: train (<=30), validation (<=34), test (<=49)."""
    return [build_graph_bundle(filter_temporal_edges(ds.edge_index, ds.timesteps, max_timestep=k), ds.num_nodes)
            for k in (30, 34, 49)]


def sample_trials(pre: Dict[str, Any]) -> List[Dict[str, Any]]:
    t = pre["tuning"]
    rng = np.random.default_rng(int(t["sampler_seed"]))
    trials = [dict(t["trial_0"])]
    space = t["search_space"]
    while len(trials) < int(t["n_trials"]):
        hp = {}
        for k in sorted(space):
            spec = space[k]
            if "choice" in spec:
                hp[k] = spec["choice"][int(rng.integers(len(spec["choice"])))]
            else:
                lo, hi = spec["loguniform"]
                hp[k] = float(math.exp(rng.uniform(math.log(lo), math.log(hi))))
        trials.append(hp)
    return trials


def variant_flags(pre: Dict[str, Any], name: str, tune_dir: Optional[str] = None,
                  lock: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    if lock is not None:
        return dict(lock["configs"][name]["flags"])
    if name == V7:
        with open(os.path.join(tune_dir, "v7_spec.json"), encoding="utf-8") as f:
            return dict(json.load(f)["flags"])
    return dict(pre["variants"][name])


# ── Training one model ───────────────────────────────────────────────────────

def train_eval(flags: Dict[str, Any], hp: Dict[str, Any], data: C.Data, graphs: List[Any], seed: int,
               max_epochs: int, evaluate_test: bool) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
    set_seed(seed)
    ds, sp = data.ds, data.sp
    x = torch.tensor(sp.x_scaled, dtype=torch.float32)
    y = torch.tensor(ds.labels, dtype=torch.long)
    train_idx = torch.tensor(np.where(sp.train_mask)[0], dtype=torch.long)
    val_idx = torch.tensor(np.where(sp.val_mask)[0], dtype=torch.long)
    test_idx = torch.tensor(np.where(sp.test_mask)[0], dtype=torch.long)
    y_val = ds.labels[sp.val_mask]
    ctor = dict(in_dim=int(x.shape[1]), local_dim=93, hidden_dim=int(hp["hidden_dim"]), out_dim=2,
                dropout=float(hp["dropout"]), **flags)
    model = AdvancedHybridGCN(**ctor)
    crit = FocalLoss(alpha=float(hp["focal_alpha"]), gamma=float(hp["focal_gamma"]))
    opt = torch.optim.Adam(model.parameters(), lr=float(hp["lr"]), weight_decay=float(hp["weight_decay"]))
    g_tr, g_va, g_te = graphs
    best, best_state, best_epoch, wait, epochs_run = -1.0, None, 0, 0, 0
    patience = int(hp["patience"])
    for epoch in range(max_epochs):
        epochs_run = epoch + 1
        model.train()
        opt.zero_grad()
        loss = crit(model(x, g_tr)[train_idx], y[train_idx])
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            vp = F.softmax(model(x, g_va)[val_idx], dim=-1)[:, 1].numpy()
        ap = S.average_precision(y_val, vp)
        if ap > best:
            best, best_state, best_epoch, wait = ap, copy.deepcopy(model.state_dict()), epoch + 1, 0
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        val_probs = F.softmax(model(x, g_va), dim=-1)[val_idx, 1].numpy().astype(np.float64)
        thr, val_f1 = find_optimal_threshold(y_val, val_probs)
        test_probs = None
        metrics = None
        if evaluate_test and test_idx.numel():
            test_probs = F.softmax(model(x, g_te), dim=-1)[test_idx, 1].numpy().astype(np.float64)
            metrics = calculate_forensic_metrics(ds.labels[sp.test_mask], test_probs, threshold=float(thr))
            metrics["threshold"] = float(thr)
    rec = {"ctor": ctor, "state_dict": model.state_dict(), "threshold": float(thr), "val_probs": val_probs,
           "test_probs": test_probs, "best_epoch": best_epoch, "epochs_run": epochs_run, "max_epochs": max_epochs,
           "stopped_early": epochs_run < max_epochs, "n_params": int(sum(p.numel() for p in model.parameters())),
           "val_pr_auc": float(S.average_precision(y_val, val_probs)), "val_f1": float(val_f1)}
    return metrics, rec


TRAIN_FIELDS = ("best_epoch", "epochs_run", "max_epochs", "stopped_early", "n_params", "val_pr_auc", "val_f1", "threshold")


# ── tune / include / side / lock ─────────────────────────────────────────────

def _read_trials(tune_dir: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for p in sorted(glob.glob(os.path.join(tune_dir, "trials*.jsonl"))):
        rows += C.read_jsonl(p)
    return rows


def select(rows: List[Dict[str, Any]], cfg: str, n_seeds: int) -> Dict[str, Any]:
    by: Dict[int, List[Dict[str, Any]]] = {}
    for r in rows:
        if r["config"] == cfg:
            by.setdefault(int(r["trial"]), []).append(r)
    cands = []
    for t, rs in by.items():
        if len({int(r["seed"]) for r in rs}) != len(rs):
            raise SystemExit(f"duplicate tuning rows for {cfg} trial {t} (runs split across machines overlap)")
        if len(rs) < n_seeds:
            continue
        cands.append((-float(np.mean([r["val_pr_auc"] for r in rs])), rs[0]["n_params"], t, rs))
    if not cands:
        raise SystemExit(f"no complete trials for {cfg}")
    cands.sort(key=lambda c: (c[0], c[1], c[2]))
    neg, npar, t, rs = cands[0]
    return {"trial": t, "hyperparameters": rs[0]["hp"], "mean_val_pr_auc": -neg, "n_params": npar,
            "val_pr_auc_per_seed": {str(r["seed"]): r["val_pr_auc"] for r in rs},
            "mean_val_f1": float(np.mean([r["val_f1"] for r in rs])),
            "mean_best_epoch": float(np.mean([r["best_epoch"] for r in rs])),
            "n_trials_complete": len(cands)}


def cmd_tune(a) -> str:
    pre, sha = load_pre(a.prereg)
    if not a.allow_uncommitted and not C.git_committed_unchanged(a.prereg):
        raise SystemExit(f"{a.prereg} must be committed (and unchanged) before tuning")
    m2pre, _ = C.load_prereg(pre["m2"]["preregistration"])
    C.set_threads(m2pre)
    out = os.path.join(a.out_root, a.run_id)
    C.assert_not_frozen(out, pre)
    os.makedirs(out, exist_ok=True)
    data = C.load_data(m2pre, a.data_dir, mask_test_labels=True)
    graphs = graphs_for(data.ds)
    trials = sample_trials(pre)
    if a.n_trials:
        trials = trials[:a.n_trials]
    seeds = [int(s) for s in pre["tuning"]["tuning_seeds"]]
    max_epochs = a.max_epochs or int(pre["protocol"]["max_epochs"])
    configs = a.configs or list(pre["variants"])
    path = os.path.join(out, f"trials{('_' + a.tag) if a.tag else ''}.jsonl")
    done = {(r["config"], int(r["trial"]), int(r["seed"])) for r in _read_trials(out)}
    C.write_json(os.path.join(out, f"provenance{('_' + a.tag) if a.tag else ''}.json"),
                 {"kind": "m5-tune", "preregistration_sha256": sha, "git_commit": C._git("rev-parse", "HEAD"),
                  "configs": configs, "n_trials": len(trials), "seeds": seeds, "max_epochs": max_epochs,
                  "test_labels_masked": True, "test_overrides_used": bool(a.allow_uncommitted or a.n_trials or a.max_epochs),
                  "trial_indices": a.trial_indices,
                  "started": _dt.datetime.now().isoformat(timespec="seconds")})
    wanted = set(a.trial_indices) if a.trial_indices else None
    for cfg in configs:
        flags = variant_flags(pre, cfg, tune_dir=out)
        for t, hp in enumerate(trials):
            if wanted is not None and t not in wanted:
                continue
            for s in seeds:
                if (cfg, t, s) in done:
                    continue
                t0 = time.time()
                _, rec = train_eval(flags, hp, data, graphs, s, max_epochs, evaluate_test=False)
                row = {"config": cfg, "trial": t, "seed": s, "hp": hp, "flags": flags, "seconds": round(time.time() - t0, 1),
                       **{k: rec[k] for k in TRAIN_FIELDS}}
                C.append_jsonl(path, row)
                print(f"[m5-tune] {cfg:20s} trial {t:2d} seed {s}: val PR-AUC={rec['val_pr_auc']:.4f} "
                      f"val F1={rec['val_f1']:.4f} best_epoch={rec['best_epoch']} ({row['seconds']:.0f}s)", flush=True)
    print(f"[m5-tune] done -> {out}", flush=True)
    return out


def _require_complete(sel: Dict[str, Dict[str, Any]], pre: Dict[str, Any], a) -> None:
    """Every configuration must have all pre-registered trials complete (all tuning seeds) before selection."""
    want = int(pre["tuning"]["n_trials"])
    short = {c: s["n_trials_complete"] for c, s in sel.items() if s["n_trials_complete"] != want}
    if short and not a.allow_uncommitted:
        raise SystemExit(f"incomplete tuning (complete trials per config, expected {want}): {short}")


def cmd_include(a) -> str:
    pre, sha = load_pre(a.prereg)
    rows = _read_trials(a.tune)
    n = len(pre["tuning"]["tuning_seeds"])
    sel = {c: select(rows, c, n) for c in pre["variants"]}
    _require_complete(sel, pre, a)
    base = sel["V0_Original"]["mean_val_pr_auc"]
    inc = {c: sel[c]["mean_val_pr_auc"] >= base + 0.005 for c in pre["v7_rule"]["component_variants"]}
    flags = dict(pre["variants"]["V0_Original"])
    if inc["V2_EnhancedEncoder"]:
        flags["encoder"] = "resmlp"
    if inc["V3_GatedFusion"]:
        flags["fusion"] = "node"
    if inc["V4_AdaptiveProp"] and inc["V6_MultiAggregator"]:
        flags.update(propagation="adaptive_multiagg", directed=True)
    elif inc["V4_AdaptiveProp"]:
        flags.update(propagation="adaptive", directed=True)
    elif inc["V6_MultiAggregator"]:
        flags.update(propagation="multiagg", directed=False)
    if inc["V5_MultiScale"]:
        flags["multiscale"] = "global"
    none = not any(inc.values())
    if none:
        flags["multiscale"] = "global"
    flags["head"] = "mlp"
    spec = {"rule": pre["v7_rule"], "v0_mean_val_pr_auc": base,
            "variant_mean_val_pr_auc": {c: sel[c]["mean_val_pr_auc"] for c in sel}, "included": inc,
            "none_included": none, "flags": flags, "preregistration_sha256": sha}
    C.write_json(os.path.join(a.tune, "v7_spec.json"), spec)
    print(json.dumps(spec, indent=1, default=str))
    return a.tune


def cmd_side(a) -> str:
    pre, sha = load_pre(a.prereg)
    m2pre, _ = C.load_prereg(pre["m2"]["preregistration"])
    C.set_threads(m2pre)
    rows = _read_trials(a.tune)
    n = len(pre["tuning"]["tuning_seeds"])
    data = C.load_data(m2pre, a.data_dir, mask_test_labels=True)
    graphs = graphs_for(data.ds)
    path = os.path.join(a.tune, "side.jsonl")
    for sa in pre["side_ablations"]:
        s0 = select(rows, sa["base"], n)
        flags = dict(pre["variants"][sa["base"]])
        flags.update(sa["change"])
        for s in pre["tuning"]["tuning_seeds"]:
            _, rec = train_eval(flags, s0["hyperparameters"], data, graphs, int(s), int(pre["protocol"]["max_epochs"]), False)
            C.append_jsonl(path, {"base": sa["base"], "change": sa["change"], "seed": int(s), "flags": flags,
                                  "base_mean_val_pr_auc": s0["mean_val_pr_auc"], **{k: rec[k] for k in TRAIN_FIELDS}})
            print(f"[m5-side] {sa['base']} {sa['change']} seed {s}: val PR-AUC={rec['val_pr_auc']:.4f} "
                  f"(base {s0['mean_val_pr_auc']:.4f})", flush=True)
    return path


def cmd_lock(a) -> str:
    pre, sha = load_pre(a.prereg)
    rows = _read_trials(a.tune)
    if any(r.get("hp") is None for r in rows):
        raise SystemExit("malformed trials")
    provs = [json.load(open(p, encoding="utf-8")) for p in glob.glob(os.path.join(a.tune, "provenance*.json"))]
    overrides = any(p.get("test_overrides_used") for p in provs)
    if overrides and not a.allow_uncommitted:
        raise SystemExit("tuning used test-only overrides; cannot lock")
    n = len(pre["tuning"]["tuning_seeds"])
    with open(os.path.join(a.tune, "v7_spec.json"), encoding="utf-8") as f:
        v7 = json.load(f)
    configs = {}
    for c in pre["final"]["configs"]:
        s_ = select(rows, c, n)
        s_["flags"] = variant_flags(pre, c, tune_dir=a.tune)
        configs[c] = s_
    _require_complete(configs, pre, a)
    side =C.read_jsonl(os.path.join(a.tune, "side.jsonl")) if os.path.exists(os.path.join(a.tune, "side.jsonl")) else []
    lock = {"preregistration_sha256": sha, "tune_run": a.tune, "selection_metric": "val_pr_auc", "test_overrides_used": overrides,
            "v7_inclusion": {k: v7[k] for k in ("included", "none_included", "v0_mean_val_pr_auc", "variant_mean_val_pr_auc")},
            "side_ablations": side, "configs": configs}
    path = pre["final"]["lock_file"]
    C.write_json(path, lock)
    print(f"[m5-lock] -> {path}  (commit it before m5 final)")
    for c, s_ in configs.items():
        print(f"  {c:20s} val PR-AUC {s_['mean_val_pr_auc']:.4f}  trial {s_['trial']}  params {s_['n_params']:,}  hp {s_['hyperparameters']}")
    return path


# ── final / verify / stats ───────────────────────────────────────────────────

def _check_lock(pre, sha, allow_uncommitted: bool) -> Dict[str, Any]:
    path = pre["final"]["lock_file"]
    if not allow_uncommitted:
        for p in (DEFAULT_PREREG, path, pre["model_module"]):
            if not C.git_committed_unchanged(p):
                raise SystemExit(f"{p} must be committed (and unchanged) before the M5 final evaluation")
    with open(path, encoding="utf-8") as f:
        lock = json.load(f)
    if lock["preregistration_sha256"] != sha:
        raise SystemExit("lock file was not produced under the current M5 pre-registration")
    if lock.get("test_overrides_used") and not allow_uncommitted:
        raise SystemExit("lock file comes from a tuning run with test-only overrides")
    return lock


def cmd_final(a) -> str:
    pre, sha = load_pre(a.prereg)
    lock = _check_lock(pre, sha, a.allow_uncommitted)
    m2pre, _ = C.load_prereg(pre["m2"]["preregistration"])
    C.set_threads(m2pre)
    configs = a.configs or list(pre["final"]["configs"])
    seeds = [int(s) for s in pre["final"]["eval_seeds"]]
    if a.seeds:                           # split one config's seeds across machines; every seed still runs once
        if not set(a.seeds) <= set(seeds):
            raise SystemExit(f"--seeds must be a subset of the pre-registered eval seeds {seeds}")
        seeds = [s for s in seeds if s in set(a.seeds)]
    max_epochs = int(pre["protocol"]["max_epochs"])
    out = os.path.join(a.out_root, a.run_id)
    C.assert_not_frozen(out, pre)
    tag = ("_" + a.tag) if a.tag else ""
    prov_path = os.path.join(out, f"provenance{tag}.json")
    if os.path.exists(prov_path) and not a.resume:
        raise SystemExit(f"{prov_path} exists (use --resume)")
    for d in ("predictions", "checkpoints"):
        os.makedirs(os.path.join(out, d), exist_ok=True)
    data = C.load_data(m2pre, a.data_dir, mask_test_labels=False)
    ds, sp = data.ds, data.sp
    graphs = graphs_for(ds)
    y_test, ts_test = ds.labels[sp.test_mask], ds.timesteps[sp.test_mask]
    np.savez_compressed(os.path.join(out, "predictions", "test_index.npz"), txId=ds.node_ids[sp.test_mask],
                        timestep=ts_test, y_true=y_test, val_y_true=ds.labels[sp.val_mask])
    prov = {"kind": "m5-final", "preregistration_sha256": sha, "lock_sha256": C._sha256(pre["final"]["lock_file"]),
            "model_module_sha256": C._sha256(pre["model_module"]), "git_commit": C._git("rev-parse", "HEAD"),
            "configs": configs, "seeds": seeds, "max_epochs": max_epochs, "resumed": bool(a.resume),
            "test_overrides_used": bool(a.allow_uncommitted), "status": "running",
            "started": _dt.datetime.now().isoformat(timespec="seconds")}
    C.write_json(prov_path, prov)
    runs_path = os.path.join(out, f"runs{tag}.jsonl")
    done = {(r["config"], int(r["seed"])) for r in C.read_jsonl(runs_path)} if os.path.exists(runs_path) else set()
    try:
        for seed in seeds:
            for cfg in configs:
                if (cfg, seed) in done:
                    continue
                L = lock["configs"][cfg]
                t0 = time.time()
                metrics, rec = train_eval(L["flags"], L["hyperparameters"], data, graphs, seed, max_epochs, evaluate_test=True)
                secs = round(time.time() - t0, 1)
                np.savez_compressed(os.path.join(out, "predictions", f"{cfg}_seed{seed}.npz"), test_probs=rec["test_probs"],
                                    val_probs=rec["val_probs"], threshold=rec["threshold"])
                ck = os.path.join(out, "checkpoints", f"{cfg}_seed{seed}.pt")
                torch.save({"ctor": rec["ctor"], "state_dict": rec["state_dict"], "hyperparameters": L["hyperparameters"],
                            "seed": seed, "threshold": rec["threshold"]}, ck)
                row = {"config": cfg, "seed": seed, "hyperparameters": L["hyperparameters"], "flags": L["flags"], "seconds": secs,
                       "training": {k: rec[k] for k in TRAIN_FIELDS}, "metrics": metrics, "cost": None,
                       "per_timestep": evaluate_temporal_breakdown(y_test, rec["test_probs"], ts_test, threshold=rec["threshold"])}
                C.append_jsonl(runs_path, row)
                print(f"[m5-final] seed {seed} {cfg:20s} F1={metrics['f1']:.4f} PR-AUC={metrics['pr_auc']:.4f} "
                      f"best_epoch={rec['best_epoch']} ({secs:.0f}s)", flush=True)
        prov.update(status="completed", finished=_dt.datetime.now().isoformat(timespec="seconds"))
        C.write_json(prov_path, prov)
    except BaseException as exc:
        prov.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        C.write_json(prov_path, prov)
        raise
    print(f"[m5-final] done -> {out}", flush=True)
    return out


def cmd_verify(a) -> str:
    pre, sha = load_pre(a.prereg)
    lock = _check_lock(pre, sha, True)
    m2pre, _ = C.load_prereg(pre["m2"]["preregistration"])
    C.set_threads(m2pre)
    data = C.load_data(m2pre, a.data_dir, mask_test_labels=False)
    graphs = graphs_for(data.ds)
    seed = a.seed or int(pre["final"]["eval_seeds"][0])
    rows, ok = [], True
    for cfg in (a.configs or pre["final"]["configs"]):
        L = lock["configs"][cfg]
        _, rec = train_eval(L["flags"], L["hyperparameters"], data, graphs, seed, int(pre["protocol"]["max_epochs"]), True)
        saved = np.load(os.path.join(a.final, "predictions", f"{cfg}_seed{seed}.npz"))["test_probs"]
        same = bool(np.array_equal(saved, rec["test_probs"]))
        ok &= same
        rows.append({"config": cfg, "seed": seed, "identical": same, "max_abs_diff": float(np.max(np.abs(saved - rec["test_probs"])))})
        print(f"[m5-verify] {cfg:20s} seed {seed}: identical={same} max|d|={rows[-1]['max_abs_diff']}", flush=True)
    C.write_json(os.path.join(a.final, "verify_retrain.json"), {"all_identical": ok, "rows": rows})
    print(f"[m5-verify] all_identical={ok}")
    return a.final


def cmd_stats(a) -> str:
    pre, sha = load_pre(a.prereg)
    st = pre["statistics"]
    m5cfgs = list(pre["final"]["configs"])
    singles = sorted({c for ab in st["primary_comparisons"] + st["secondary_comparisons"] for c in ab} - set(m5cfgs))
    m2dir = pre["m2"]["final_run"]
    runs: List[Dict[str, Any]] = []
    for p in sorted(glob.glob(os.path.join(a.final, "runs*.jsonl"))):
        runs += C.read_jsonl(p)
    m2runs = [r for r in C.read_jsonl(os.path.join(m2dir, "runs.jsonl")) if r["config"] in singles]
    idx = np.load(os.path.join(a.final, "predictions", "test_index.npz"))
    idx2 = np.load(os.path.join(m2dir, "predictions", "test_index.npz"))
    assert np.array_equal(idx["y_true"], idx2["y_true"]) and np.array_equal(idx["timestep"], idx2["timestep"])
    probs, thrs = {}, {}
    for d, rs in ((a.final, runs), (m2dir, m2runs)):
        for r in rs:
            z = np.load(os.path.join(d, "predictions", f"{r['config']}_seed{r['seed']}.npz"))
            probs.setdefault(r["config"], {})[int(r["seed"])] = z["test_probs"]
            thrs.setdefault(r["config"], {})[int(r["seed"])] = float(z["threshold"])
    allruns = runs + m2runs
    seeds = [int(s) for s in pre["final"]["eval_seeds"]]
    for c in m5cfgs:                      # runs may come from several machines: exactly one run per (config, seed)
        got = sorted(int(r["seed"]) for r in runs if r["config"] == c)
        if got != sorted(seeds) and not a.allow_uncommitted:
            raise SystemExit(f"final runs for {c} are incomplete or duplicated: seeds {got}")
    P = {"y": idx["y_true"].astype(int), "ts": idx["timestep"].astype(int), "probs": probs, "thr": thrs}
    primary = []
    for m in st["metrics"]:
        rows = [S.seed_level(allruns, x, y, m, seeds) for x, y in st["primary_comparisons"]]
        for r, h in zip(rows, S.holm([1.0 if r["wilcoxon_p"] is None else r["wilcoxon_p"] for r in rows])):
            r["holm_p"] = h
        primary += rows
    secondary = [S.seed_level(allruns, x, y, m, seeds) for x, y in st["secondary_comparisons"] for m in st["metrics"]]
    hb = S.hierarchical_bootstrap(P, [tuple(c) for c in st["primary_comparisons"]], list(st["metrics"]), seeds,
                                  int(st["hierarchical_bootstrap"]["n_boot"]), int(st["hierarchical_bootstrap"]["seed"]))
    m2pre, _ = C.load_prereg(pre["m2"]["preregistration"])
    cfgs = m5cfgs + singles
    res = {"preregistration_sha256": sha, "final_dir": a.final, "m2_final_dir": m2dir, "seeds": seeds,
           "summary": S.summarise(allruns, cfgs), "primary": primary, "secondary": secondary, "hierarchical_bootstrap": hb,
           "per_timestep": S.per_timestep(allruns, P, cfgs, seeds, m2pre["per_timestep"]["windows"])}
    out = os.path.join(a.out_root, a.run_id or "m5_stats_" + _dt.datetime.now().strftime("%Y%m%d_%H%M%S"))
    C.assert_not_frozen(out, pre)
    os.makedirs(out, exist_ok=False)
    C.write_json(os.path.join(out, "stats.json"), res)
    f_ = S._f
    L = ["# M5 statistics (Advanced HybridGCN)", "", f"Seeds {seeds}. Test ts 35-49, validation threshold. RF-165 and MLP-93 from M2.", "",
         "| Config | F1 | PR-AUC | ROC-AUC | Precision | Recall | Params | Best epoch |", "|---|---|---|---|---|---|---|---|"]
    for c in cfgs:
        s_ = res["summary"][c]
        be = s_["best_epoch"]["mean"]
        be_txt = "n/a" if be is None else f"{be:.0f}"
        L.append(f"| {c} | {f_(s_['f1'])} | {f_(s_['pr_auc'])} | {f_(s_['roc_auc'])} | {f_(s_['precision'])} | {f_(s_['recall'])} | "
                 f"{s_['n_params']} | {be_txt} |")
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
    print(f"[m5-stats] -> {out}")
    return out


def main(argv: Optional[List[str]] = None):
    p = argparse.ArgumentParser(description="Milestone M5: Advanced HybridGCN.")
    p.add_argument("command", choices=["tune", "include", "side", "lock", "final", "verify", "stats"])
    p.add_argument("--prereg", default=DEFAULT_PREREG)
    p.add_argument("--data-dir", default=None)
    p.add_argument("--out-root", default="outputs/mode_a/runs")
    p.add_argument("--run-id", default=None)
    p.add_argument("--tune", default=None)
    p.add_argument("--final", default=None)
    p.add_argument("--configs", nargs="+", default=None)
    p.add_argument("--tag", default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--allow-uncommitted", action="store_true", help="TESTS ONLY")
    p.add_argument("--seeds", type=int, nargs="+", default=None,
                   help="final: run only these pre-registered eval seeds (to split across machines)")
    p.add_argument("--trial-indices", type=int, nargs="+", default=None,
                   help="tune: run only these trial indices of the pre-registered list (to split one config across "
                        "machines; every trial is still run somewhere, unchanged)")
    p.add_argument("--n-trials", type=int, default=None, help="TESTS ONLY")
    p.add_argument("--max-epochs", type=int, default=None, help="TESTS ONLY")
    a = p.parse_args(argv)
    return {"tune": cmd_tune, "include": cmd_include, "side": cmd_side, "lock": cmd_lock, "final": cmd_final,
            "verify": cmd_verify, "stats": cmd_stats}[a.command](a)


if __name__ == "__main__":
    main()
