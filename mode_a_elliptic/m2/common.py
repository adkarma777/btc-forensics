"""
mode_a_elliptic/m2/common.py
----------------------------
Shared infrastructure for Milestone M2 (Fair Model Tuning and Reproducibility).

  * the 10 pre-registered configurations and how each one calls a production runner in
    mode_a_elliptic/baselines.py (the runners are the M1 runners, extended with explicit
    hyperparameters; default calls are byte-identical to M1);
  * the deterministic trial sampler (trial 0 = M1 defaults);
  * data loading, and the structural test-label mask used during tuning;
  * the frozen-run guard (M2 never writes inside an M1 run directory);
  * provenance (written at start, updated at the end: RB-24) and cost accounting (RB-23).
"""

from __future__ import annotations

import copy
import ctypes
import dataclasses
import datetime as _dt
import hashlib
import json
import math
import os
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import yaml

from mode_a_elliptic import baselines as B
from mode_a_elliptic.data_loader import EllipticDataset, load_elliptic_dataset
from mode_a_elliptic.experiment_grid import _git, _sha256, _versions
from mode_a_elliptic.temporal_split import TemporalSplits, create_temporal_splits

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEFAULT_PREREG = "mode_a_elliptic/configs/m2_preregistration.yaml"
DEFAULT_DATA_DIR = "data/elliptic_bitcoin_dataset"

# name -> (family, feature dimension, runner kind)
CONFIGS: Dict[str, Tuple[str, int, str]] = {
    "LR-93": ("lr", 93, "lr"), "LR-165": ("lr", 165, "lr"),
    "RF-93": ("rf", 93, "rf"), "RF-165": ("rf", 165, "rf"),
    "MLP-93": ("neural", 93, "mlp"), "MLP-165": ("neural", 165, "mlp"),
    "SparseGCN-93": ("neural", 93, "gcn"), "SparseGCN-165": ("neural", 165, "gcn"),
    "HybridGCN-165": ("neural", 165, "hybrid"), "DirectedHybridGCN-165": ("neural", 165, "directed"),
}


# ── Pre-registration ─────────────────────────────────────────────────────────

def load_prereg(path: str = DEFAULT_PREREG) -> Tuple[Dict[str, Any], str]:
    with open(path, "r", encoding="utf-8") as f:
        prereg = yaml.safe_load(f)
    unknown = [c for c in prereg["configs"] if c not in CONFIGS]
    if unknown:
        raise ValueError(f"unknown configurations in pre-registration: {unknown}")
    return prereg, _sha256(path)


def git_committed_unchanged(path: str) -> bool:
    """True if `path` is tracked by git and identical to HEAD (so it was committed before use)."""
    rel = os.path.relpath(os.path.abspath(path), ROOT).replace(os.sep, "/")
    if rel.startswith(".."):
        return False
    tracked = _git("ls-files", "--error-unmatch", rel)
    if tracked in ("", "unavailable"):
        return False
    return _git("status", "--porcelain", "--", rel) == ""


def _sample_one(rng: np.random.Generator, spec: Dict[str, Any]) -> Any:
    if "choice" in spec:
        opts = spec["choice"]
        return opts[int(rng.integers(len(opts)))]
    if "loguniform" in spec:
        lo, hi = spec["loguniform"]
        return float(math.exp(rng.uniform(math.log(lo), math.log(hi))))
    raise ValueError(f"unsupported search-space spec {spec}")


def sample_trials(prereg: Dict[str, Any], family: str, n_trials: Optional[int] = None) -> List[Dict[str, Any]]:
    """Deterministic trial list for a family: trial 0 = M1 defaults, then random samples.
    One numpy stream per family (seed = sampler_seed + family offset), so every configuration of a
    family receives the identical trials, independently of which other configurations are run."""
    n = n_trials if n_trials is not None else int(prereg["tuning"]["n_trials"])
    space = prereg["search_space"][family]
    offset = {"neural": 0, "lr": 1, "rf": 2}[family]
    rng = np.random.default_rng(int(prereg["tuning"]["sampler_seed"]) + offset)
    trials = [dict(prereg["m1_defaults"][family])]
    while len(trials) < n:
        trials.append({k: _sample_one(rng, space[k]) for k in sorted(space)})
    return trials[:n]


# ── Data ─────────────────────────────────────────────────────────────────────

@dataclasses.dataclass
class Data:
    ds: EllipticDataset
    sp: TemporalSplits
    sp93: TemporalSplits
    paths: Dict[str, str]
    test_labels_masked: bool


def load_data(prereg: Dict[str, Any], data_dir: Optional[str] = None, mask_test_labels: bool = False) -> Data:
    d = data_dir or DEFAULT_DATA_DIR
    paths = {k: os.path.join(d, f"elliptic_txs_{k}.csv") for k in ("features", "classes", "edgelist")}
    ds = load_elliptic_dataset(paths["features"], paths["classes"], paths["edgelist"])
    s = prereg["protocol"]["split"]
    if mask_test_labels:
        ds = mask_test_period_labels(ds, tuple(s["test"]))
    sp = create_temporal_splits(ds.timesteps, ds.labels, ds.features, train_range=tuple(s["train"]),
                                val_range=tuple(s["val"]), test_range=tuple(s["test"]))
    if mask_test_labels:
        assert int(sp.test_mask.sum()) == 0, "test labels are not masked"
        assert bool(np.all(ds.labels[sp.test_node_mask] == -1)), "test labels are not masked"
    sp93 = dataclasses.replace(sp, x_scaled=sp.x_scaled[:, :93])
    return Data(ds, sp, sp93, paths, mask_test_labels)


def mask_test_period_labels(ds: EllipticDataset, test_range: Tuple[int, int]) -> EllipticDataset:
    """Return a copy whose test-period labels are all -1 (unknown). Used for tuning, so no tuning code
    path can read a test label: they are not in memory."""
    labels = ds.labels.copy()
    labels[(ds.timesteps >= test_range[0]) & (ds.timesteps <= test_range[1])] = -1
    return dataclasses.replace(ds, labels=labels)


# ── Running one configuration ────────────────────────────────────────────────

def run_config(name: str, hp: Dict[str, Any], data: Data, seed: int, max_epochs: int,
               evaluate_test: bool) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Run one configuration with hyperparameters `hp`; return (metrics, record)."""
    family, fdim, kind = CONFIGS[name]
    ds, sp = data.ds, (data.sp93 if fdim == 93 else data.sp)
    rec: Dict[str, Any] = {}
    common = dict(seed=seed, record=rec, evaluate_test=evaluate_test)
    if kind == "lr":
        m = B.train_eval_logistic_regression(sp, ds.labels, C=float(hp["C"]), **common)
    elif kind == "rf":
        m = B.train_eval_random_forest(sp, ds.labels, n_estimators=int(hp["n_estimators"]),
                                       max_depth=None if hp["max_depth"] is None else int(hp["max_depth"]),
                                       min_samples_leaf=int(hp["min_samples_leaf"]),
                                       max_features=hp["max_features"], **common)
    else:
        nk = dict(epochs=max_epochs, lr=float(hp["lr"]), hidden_dim=int(hp["hidden_dim"]),
                  dropout=float(hp["dropout"]), weight_decay=float(hp["weight_decay"]),
                  focal_alpha=float(hp["focal_alpha"]), focal_gamma=float(hp["focal_gamma"]),
                  patience=int(hp["patience"]), **common)
        if kind == "mlp":
            m = B.train_eval_tabular_mlp(sp, ds.labels, **nk)
        elif kind == "gcn":
            m = B.train_eval_sparse_gcn(ds, data.sp, features_to_use=sp.x_scaled, model_name=name, **nk)
        elif kind == "hybrid":
            m = B.train_eval_hybrid_gcn(ds, sp, local_dim=93, model_name=name, **nk)[0]
        else:
            m = B.train_eval_directed_hybrid_gcn(ds, sp, local_dim=93, model_name=name, **nk)[0]
    rec["config"] = name
    rec["feature_dim"] = int(sp.x_scaled.shape[1])  # 93, or all columns (165 on Elliptic)
    return m, rec


TRAINING_FIELDS = ("best_epoch", "epochs_run", "stopped_early", "max_epochs", "n_params", "threshold",
                   "val_pr_auc", "val_f1", "val_n", "val_illicit", "best_val_f1_training", "n_iter")


def training_info(rec: Dict[str, Any]) -> Dict[str, Any]:
    return {k: rec.get(k) for k in TRAINING_FIELDS if k in rec}


# ── Frozen runs, files, provenance ───────────────────────────────────────────

def assert_not_frozen(out_dir: str, prereg: Dict[str, Any]) -> None:
    """Refuse any output path that is, or is inside, a frozen (M1) run directory."""
    target = os.path.normcase(os.path.abspath(out_dir))
    for fr in prereg.get("frozen_runs", []):
        frozen = os.path.normcase(os.path.abspath(os.path.join(ROOT, fr)))
        if target == frozen or target.startswith(frozen + os.sep):
            raise SystemExit(f"refusing to write inside the frozen run directory {fr}")


def write_json(path: str, obj: Any) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=_json_default)
    os.replace(tmp, path)


def append_jsonl(path: str, obj: Any) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, default=_json_default) + "\n")
        f.flush()
        os.fsync(f.fileno())


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not JSON serialisable: {type(o)}")


def base_provenance(kind: str, run_id: str, prereg_path: str, prereg_sha: str, data: Data,
                    argv: Optional[List[str]] = None) -> Dict[str, Any]:
    sp = data.sp
    return {"kind": kind, "run_id": run_id, "status": "running",
            "started": _dt.datetime.now().isoformat(timespec="seconds"), "argv": argv if argv is not None else sys.argv,
            "git_commit": _git("rev-parse", "HEAD"), "git_branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
            "git_dirty_files": [ln for ln in _git("status", "--porcelain").splitlines() if ln.strip()],
            "preregistration": prereg_path, "preregistration_sha256": prereg_sha,
            "preregistration_committed_unchanged": git_committed_unchanged(prereg_path),
            "dataset_paths": data.paths, "dataset_sha256": {k: _sha256(v) for k, v in data.paths.items()},
            "test_labels_masked": data.test_labels_masked, "versions": _versions(),
            "torch_num_threads": torch.get_num_threads(),
            "split_sizes": {k: int(getattr(sp, k).sum()) for k in
                            ("train_mask", "val_mask", "test_mask", "train_node_mask", "val_node_mask", "test_node_mask")}}


def peak_working_set_mb() -> Optional[float]:
    """Process peak working set (Windows) or max RSS (POSIX), in MB. Cumulative over the process."""
    try:
        if os.name == "nt":
            class PMC(ctypes.Structure):
                _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                            ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                            ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
            c = PMC()
            c.cb = ctypes.sizeof(PMC)
            h = ctypes.windll.kernel32.GetCurrentProcess()
            if ctypes.windll.psapi.GetProcessMemoryInfo(h, ctypes.byref(c), c.cb):
                return round(c.PeakWorkingSetSize / 2**20, 1)
            return None
        import resource
        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    except Exception:
        return None


# ── Cost accounting (RB-23) ──────────────────────────────────────────────────

def count_forward_macs(rec: Dict[str, Any], data: Data) -> Optional[Dict[str, int]]:
    """Multiply-accumulates of ONE full-graph inference forward pass (all 203,769 nodes) on the
    test-period graph: dense layers (nn.Linear, torch.matmul) and sparse propagation (nnz x columns).
    LayerNorm, activations and softmax are not counted. None for sklearn models."""
    if rec.get("kind") != "torch":
        return None
    model = rec["model"]
    fdim = rec["feature_dim"]
    x = torch.tensor(data.sp.x_scaled[:, :fdim], dtype=torch.float32)
    test_max = 49
    from mode_a_elliptic.graph_builder import filter_temporal_edges
    from shared.graph_builder import build_directed_sparse_laplacians, build_sparse_normalized_laplacian
    e = filter_temporal_edges(data.ds.edge_index, data.ds.timesteps, max_timestep=test_max)
    if rec["graph"] == "symmetric":
        args: tuple = (build_sparse_normalized_laplacian(e, data.ds.num_nodes),)
    elif rec["graph"] == "directed":
        args = build_directed_sparse_laplacians(e, data.ds.num_nodes)
    else:
        args = ()
    counts = {"dense": 0, "sparse": 0}
    hooks = []

    def lin_hook(mod, inp, out):
        counts["dense"] += int(inp[0].shape[0]) * mod.in_features * mod.out_features

    for mod in model.modules():
        if isinstance(mod, torch.nn.Linear):
            hooks.append(mod.register_forward_hook(lin_hook))
    orig_mm, orig_sparse = torch.matmul, torch.sparse.mm

    def mm(a, b, *k, **kw):
        if a.dim() == 2 and b.dim() == 2:
            counts["dense"] += int(a.shape[0]) * int(a.shape[1]) * int(b.shape[1])
        return orig_mm(a, b, *k, **kw)

    def smm(a, b, *k, **kw):
        counts["sparse"] += int(a._nnz()) * int(b.shape[1])
        return orig_sparse(a, b, *k, **kw)

    torch.matmul, torch.sparse.mm = mm, smm
    try:
        model.eval()
        with torch.no_grad():
            model(x, *args)
    finally:
        torch.matmul, torch.sparse.mm = orig_mm, orig_sparse
        for h in hooks:
            h.remove()
    return {"dense_macs": counts["dense"], "sparse_macs": counts["sparse"],
            "total_macs": counts["dense"] + counts["sparse"], "nodes": int(x.shape[0])}


def sklearn_cost(rec: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    est = rec.get("estimator")
    if est is None:
        return None
    if hasattr(est, "estimators_"):
        depths = [t.tree_.max_depth for t in est.estimators_]
        return {"n_trees": len(est.estimators_), "total_tree_nodes": int(rec["n_params"]),
                "mean_max_depth": float(np.mean(depths))}
    return {"coefficients": int(rec["n_params"]), "lbfgs_iterations": rec.get("n_iter")}


def set_threads(prereg: Dict[str, Any]) -> None:
    torch.set_num_threads(int(prereg["protocol"]["torch_num_threads"]))
