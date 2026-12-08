"""
src/data_loader.py
------------------
Robust dataset loader and validator for Elliptic AML Benchmark (Mode A)
and Raw Bitcoin UTXO Forensics (Mode B).
"""

from __future__ import annotations

import csv
import logging
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


@dataclass
class EllipticDataset:
    """Container for validated Elliptic benchmark data."""
    node_ids: np.ndarray             # shape [N], int64 original tx IDs
    id_to_idx: Dict[int, int]        # mapping txId -> 0..N-1
    features: np.ndarray             # shape [N, D], float32 features (excluding txId and timestep)
    timesteps: np.ndarray            # shape [N], int32 timesteps 1..49
    labels: np.ndarray               # shape [N], int64 labels (1: illicit, 0: licit, -1: unknown)
    edge_index: np.ndarray           # shape [2, E], int64 directed edges [src_idx, dst_idx]
    num_nodes: int
    num_edges: int
    feature_dim: int
    class_distribution: Dict[str, int]
    timesteps_distribution: Dict[int, int]
    provenance: Dict[str, Any]


def resolve_elliptic_path(path: str) -> str:
    """Resolves path between data/elliptic and data/elliptic_bitcoin_dataset gracefully."""
    if os.path.exists(path):
        return path
    alt = path.replace("data/elliptic/", "data/elliptic_bitcoin_dataset/").replace("data\\elliptic\\", "data\\elliptic_bitcoin_dataset\\")
    if os.path.exists(alt):
        return alt
    alt2 = path.replace("data/elliptic_bitcoin_dataset/", "data/elliptic/").replace("data\\elliptic_bitcoin_dataset\\", "data\\elliptic\\")
    if os.path.exists(alt2):
        return alt2
    return path


def validate_elliptic_files(
    features_path: str,
    classes_path: str,
    edgelist_path: str,
) -> Tuple[str, str, str]:
    """Validates presence of required Elliptic CSV files and raises clear actionable errors."""
    features_path = resolve_elliptic_path(features_path)
    classes_path = resolve_elliptic_path(classes_path)
    edgelist_path = resolve_elliptic_path(edgelist_path)

    missing = []
    for p, name in [
        (features_path, "Features CSV (elliptic_txs_features.csv)"),
        (classes_path, "Classes CSV (elliptic_txs_classes.csv)"),
        (edgelist_path, "Edgelist CSV (elliptic_txs_edgelist.csv)"),
    ]:
        if not os.path.exists(p):
            missing.append(f"  - {name} expected at: {os.path.abspath(p)}")

    if missing:
        msg = (
            "Required Elliptic dataset files are missing!\n"
            + "\n".join(missing)
            + "\n\nPlease place the Elliptic benchmark CSV files into data/elliptic_bitcoin_dataset/ or specify their path in configs/default.yaml."
        )
        logger.error(msg)
        raise FileNotFoundError(msg)

    return features_path, classes_path, edgelist_path


DEFAULT_ELLIPTIC_DIR = "data/elliptic_bitcoin_dataset" if os.path.exists("data/elliptic_bitcoin_dataset") else "data/elliptic"


def load_elliptic_dataset(
    features_path: str = os.path.join(DEFAULT_ELLIPTIC_DIR, "elliptic_txs_features.csv"),
    classes_path: str = os.path.join(DEFAULT_ELLIPTIC_DIR, "elliptic_txs_classes.csv"),
    edgelist_path: str = os.path.join(DEFAULT_ELLIPTIC_DIR, "elliptic_txs_edgelist.csv"),
) -> EllipticDataset:
    """
    Loads, validates, and aligns the Elliptic benchmark dataset.

    Returns:
        EllipticDataset with aligned features, timesteps, labels, and directed edge_index.
    """
    features_path, classes_path, edgelist_path = validate_elliptic_files(features_path, classes_path, edgelist_path)

    logger.info(f"Loading Elliptic dataset from:\n  Features: {features_path}\n  Classes:  {classes_path}\n  Edges:    {edgelist_path}")

    # 1. Load Classes
    df_classes = pd.read_csv(classes_path)
    if "txId" not in df_classes.columns or "class" not in df_classes.columns:
        raise ValueError(f"Classes CSV must have columns ['txId', 'class'], found: {list(df_classes.columns)}")

    # Check for duplicate IDs in classes
    dup_classes = df_classes["txId"].duplicated().sum()
    if dup_classes > 0:
        logger.warning(f"Found {dup_classes} duplicate txIds in classes file. Keeping first occurrences.")
        df_classes = df_classes.drop_duplicates(subset=["txId"], keep="first")

    # Map class strings to numeric labels: '1' -> 1 (illicit), '2' -> 0 (licit), 'unknown' -> -1
    label_map = {"1": 1, 1: 1, "2": 0, 2: 0, "unknown": -1}
    df_classes["numeric_label"] = df_classes["class"].map(label_map).fillna(-1).astype(np.int64)
    class_lookup: Dict[int, int] = dict(zip(df_classes["txId"].astype(np.int64), df_classes["numeric_label"]))

    # 2. Load Features
    # Note: official Elliptic features CSV has no header. Col 0 is txId, Col 1 is timestep, Cols 2.. are features.
    df_features = pd.read_csv(features_path, header=None)
    raw_tx_ids = df_features[0].astype(np.int64).values
    raw_timesteps = df_features[1].astype(np.int32).values
    raw_feats = df_features.iloc[:, 2:].values.astype(np.float32)

    num_nodes = len(raw_tx_ids)
    feat_dim = raw_feats.shape[1]

    # Validate duplicate txIds in features
    unique_tx_ids, unique_indices = np.unique(raw_tx_ids, return_index=True)
    if len(unique_tx_ids) < num_nodes:
        logger.warning(f"Found {num_nodes - len(unique_tx_ids)} duplicate txIds in features. Deduplicating.")
        raw_tx_ids = raw_tx_ids[unique_indices]
        raw_timesteps = raw_timesteps[unique_indices]
        raw_feats = raw_feats[unique_indices]
        num_nodes = len(raw_tx_ids)

    # Check for NaN / Inf in features
    nan_count = np.isnan(raw_feats).sum()
    inf_count = np.isinf(raw_feats).sum()
    if nan_count > 0 or inf_count > 0:
        logger.warning(f"Features contain {nan_count} NaNs and {inf_count} Infs. Imputing NaNs with 0.0.")
        raw_feats = np.nan_to_num(raw_feats, nan=0.0, posinf=0.0, neginf=0.0)

    # Create stable transaction-ID-to-node-index mapping
    id_to_idx: Dict[int, int] = {int(tx_id): idx for idx, tx_id in enumerate(raw_tx_ids)}

    # Align labels with node index order
    aligned_labels = np.array([class_lookup.get(int(tx_id), -1) for tx_id in raw_tx_ids], dtype=np.int64)

    # 3. Load Edgelist
    df_edges = pd.read_csv(edgelist_path)
    src_col = df_edges.columns[0]
    dst_col = df_edges.columns[1]

    edges_src_raw = df_edges[src_col].astype(np.int64).values
    edges_dst_raw = df_edges[dst_col].astype(np.int64).values

    valid_src_idx: List[int] = []
    valid_dst_idx: List[int] = []
    orphaned_edges = 0

    for src, dst in zip(edges_src_raw, edges_dst_raw):
        if src in id_to_idx and dst in id_to_idx:
            valid_src_idx.append(id_to_idx[src])
            valid_dst_idx.append(id_to_idx[dst])
        else:
            orphaned_edges += 1

    if orphaned_edges > 0:
        logger.warning(f"Filtered out {orphaned_edges} edges pointing to transactions not in feature table.")

    edge_index = np.array([valid_src_idx, valid_dst_idx], dtype=np.int64)
    num_edges = edge_index.shape[1]

    # Calculate statistics
    licit_cnt = int(np.sum(aligned_labels == 0))
    illicit_cnt = int(np.sum(aligned_labels == 1))
    unknown_cnt = int(np.sum(aligned_labels == -1))

    class_dist = {
        "licit (class 0 / orig 2)": licit_cnt,
        "illicit (class 1 / orig 1)": illicit_cnt,
        "unknown (class -1)": unknown_cnt,
        "total_nodes": num_nodes,
        "labeled_ratio": (licit_cnt + illicit_cnt) / num_nodes if num_nodes > 0 else 0.0,
    }

    unique_ts, ts_counts = np.unique(raw_timesteps, return_counts=True)
    ts_dist = {int(t): int(c) for t, c in zip(unique_ts, ts_counts)}

    logger.info(
        f"Elliptic Dataset Loaded Successfully:\n"
        f"  Total Nodes:      {num_nodes:,}\n"
        f"  Total Edges:      {num_edges:,}\n"
        f"  Feature Dim:      {feat_dim}\n"
        f"  Timesteps:        {len(unique_ts)} (range {unique_ts.min()} to {unique_ts.max()})\n"
        f"  Class Breakdown:  Licit: {licit_cnt:,} | Illicit: {illicit_cnt:,} | Unknown: {unknown_cnt:,}"
    )

    provenance = {
        "features_path": features_path,
        "classes_path": classes_path,
        "edgelist_path": edgelist_path,
        "features_bytes": os.path.getsize(features_path),
        "classes_bytes": os.path.getsize(classes_path),
        "edgelist_bytes": os.path.getsize(edgelist_path),
    }

    return EllipticDataset(
        node_ids=raw_tx_ids,
        id_to_idx=id_to_idx,
        features=raw_feats,
        timesteps=raw_timesteps,
        labels=aligned_labels,
        edge_index=edge_index,
        num_nodes=num_nodes,
        num_edges=num_edges,
        feature_dim=feat_dim,
        class_distribution=class_dist,
        timesteps_distribution=ts_dist,
        provenance=provenance,
    )


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Validate and load Elliptic dataset.")
    parser.add_argument("--features", default="data/elliptic_bitcoin_dataset/elliptic_txs_features.csv", help="Features CSV path")
    parser.add_argument("--classes", default="data/elliptic_bitcoin_dataset/elliptic_txs_classes.csv", help="Classes CSV path")
    parser.add_argument("--edges", default="data/elliptic_bitcoin_dataset/elliptic_txs_edgelist.csv", help="Edgelist CSV path")
    args = parser.parse_args()

    ds = load_elliptic_dataset(args.features, args.classes, args.edges)
    print("\nDataset validation passed.")
