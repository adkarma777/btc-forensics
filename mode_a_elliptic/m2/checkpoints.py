"""
mode_a_elliptic/m2/checkpoints.py
---------------------------------
Model checkpoints for Milestone M2 (RB-22): save every completed (configuration, seed), reload it,
and re-score it causally (each node with the graph of its own period, as the runners do).

Format "btxc-m2-ckpt-v1":
  torch models  -> <config>/seed<S>.pt      {model_class, ctor_kwargs, state_dict, feature_dim, graph, ...}
  sklearn       -> <config>/seed<S>.joblib  {estimator, feature_dim, ...}
  scaler        -> scaler.joblib (one per run; fitted on train-period nodes only)
  MANIFEST.sha256 lists every checkpoint file.
"""

from __future__ import annotations

import hashlib
import os
from typing import Any, Dict, Optional, Tuple

import joblib
import numpy as np
import torch
import torch.nn.functional as F

from mode_a_elliptic.graph_builder import filter_temporal_edges
from mode_a_elliptic.models import DirectedHybridGCN, FusionHybridGCN, HybridGCN
from mode_a_elliptic.m2.common import Data
from shared.evaluate import find_optimal_threshold
from shared.graph_builder import build_directed_sparse_laplacians, build_sparse_normalized_laplacian
from shared.models import SparseGCN, TabularMLP

FORMAT = "btxc-m2-ckpt-v1"
MODEL_CLASSES = {"TabularMLP": TabularMLP, "SparseGCN": SparseGCN, "HybridGCN": HybridGCN,
                 "DirectedHybridGCN": DirectedHybridGCN, "FusionHybridGCN": FusionHybridGCN}
META_FIELDS = ("config", "feature_dim", "threshold", "best_epoch", "epochs_run", "stopped_early", "max_epochs",
               "hyperparameters", "n_params", "val_pr_auc", "val_f1")


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_checkpoint(rec: Dict[str, Any], ckpt_root: str, seed: int) -> str:
    d = os.path.join(ckpt_root, rec["config"])
    os.makedirs(d, exist_ok=True)
    meta = {k: rec.get(k) for k in META_FIELDS}
    meta.update(format=FORMAT, seed=seed, kind=rec["kind"])
    if rec["kind"] == "torch":
        path = os.path.join(d, f"seed{seed}.pt")
        meta.update(model_class=rec["model_class"], ctor_kwargs=rec["ctor_kwargs"], graph=rec["graph"],
                    state_dict={k: v.detach().clone() for k, v in rec["model"].state_dict().items()})
        torch.save(meta, path)
    else:
        path = os.path.join(d, f"seed{seed}.joblib")
        meta.update(estimator=rec["estimator"])
        joblib.dump(meta, path, compress=3)
    return path


def save_scaler(data: Data, run_dir: str) -> str:
    path = os.path.join(run_dir, "scaler.joblib")
    joblib.dump(data.sp.scaler, path)
    return path


def write_manifest(run_dir: str) -> str:
    lines = []
    for base, _, files in os.walk(os.path.join(run_dir, "checkpoints")):
        for fn in sorted(files):
            p = os.path.join(base, fn)
            lines.append(f"{_sha256(p)}  {os.path.relpath(p, run_dir).replace(os.sep, '/')}")
    path = os.path.join(run_dir, "checkpoints", "MANIFEST.sha256")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(sorted(lines, key=lambda s: s.split("  ", 1)[1])) + "\n")
    return path


def load_checkpoint(path: str) -> Dict[str, Any]:
    if path.endswith(".pt"):
        ck = torch.load(path, map_location="cpu", weights_only=False)
    else:
        ck = joblib.load(path)
    if ck.get("format") != FORMAT:
        raise ValueError(f"{path}: unknown checkpoint format {ck.get('format')}")
    return ck


def build_model(ck: Dict[str, Any]) -> torch.nn.Module:
    model = MODEL_CLASSES[ck["model_class"]](**ck["ctor_kwargs"])
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model


def _graphs(data: Data, graph: Optional[str]) -> Tuple[tuple, tuple, tuple]:
    out = []
    for k in (30, 34, 49):
        e = filter_temporal_edges(data.ds.edge_index, data.ds.timesteps, max_timestep=k)
        if graph == "symmetric":
            out.append((build_sparse_normalized_laplacian(e, data.ds.num_nodes),))
        elif graph == "directed":
            out.append(build_directed_sparse_laplacians(e, data.ds.num_nodes))
        else:
            out.append(())
    return out[0], out[1], out[2]


def score_checkpoint(ck: Dict[str, Any], data: Data, x_scaled: Optional[np.ndarray] = None,
                     graphs: Optional[Tuple[tuple, tuple, tuple]] = None) -> Dict[str, Any]:
    """Re-score a checkpoint. Returns per-node probabilities (each node with its own period's graph),
    the validation and test probabilities, and the threshold re-derived from validation labels.
    The computation mirrors the runner exactly (same batches, same indexing order), so the result is
    bit-identical to the saved predictions: e.g. sklearn scores the validation and test rows as
    separate batches, because BLAS rounding depends on the batch."""
    x = (x_scaled if x_scaled is not None else data.sp.x_scaled)[:, :ck["feature_dim"]]
    sp = data.sp
    if ck["kind"] == "sklearn":
        est = ck["estimator"]
        all_probs = np.empty(x.shape[0], dtype=np.float64)
        for m in (sp.train_node_mask, sp.val_node_mask, sp.test_node_mask):  # as baselines._sklearn_period_probs
            all_probs[m] = est.predict_proba(x[m])[:, 1]
        val_probs = est.predict_proba(x[sp.val_mask])[:, 1]
        test_probs = est.predict_proba(x[sp.test_mask])[:, 1]
    elif ck["graph"] is None:  # TabularMLP: one forward pass, then index (as train_eval_tabular_mlp)
        model = build_model(ck)
        xt = torch.tensor(x, dtype=torch.float32)
        val_idx = torch.tensor(np.where(sp.val_mask)[0], dtype=torch.long)
        test_idx = torch.tensor(np.where(sp.test_mask)[0], dtype=torch.long)
        with torch.no_grad():
            logits = model(xt)
            val_probs = F.softmax(logits[val_idx], dim=-1)[:, 1].numpy()
            test_probs = F.softmax(logits[test_idx], dim=-1)[:, 1].numpy()
            all_probs = F.softmax(logits, dim=-1)[:, 1].numpy()
    else:  # graph models: full-graph forward per period, then index (as _finish_graph_model)
        model = build_model(ck)
        g = graphs if graphs is not None else _graphs(data, ck["graph"])
        xt = torch.tensor(x, dtype=torch.float32)
        with torch.no_grad():
            p = [F.softmax(model(xt, *gi), dim=-1)[:, 1].numpy() for gi in g]
        all_probs = np.where(sp.train_node_mask, p[0], np.where(sp.val_node_mask, p[1], p[2]))
        val_probs = p[1][np.where(sp.val_mask)[0]]
        test_probs = p[2][np.where(sp.test_mask)[0]]
    thr, _ = find_optimal_threshold(data.ds.labels[sp.val_mask], val_probs)
    return {"all_probs": all_probs, "val_probs": val_probs, "test_probs": test_probs, "threshold": float(thr)}
