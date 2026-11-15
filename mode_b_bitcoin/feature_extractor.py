"""
src/feature_extractor.py
------------------------
29-Dimensional Hybrid Feature Tensor Extractor & Formal Feature Dictionary
for Raw Bitcoin UTXO Forensics (Mode B).
"""

from __future__ import annotations

import csv
import logging
import math
import os
import statistics
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set, Tuple

# Ensure project root is in sys.path
root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

import numpy as np

from mode_b_bitcoin.tangle_heuristic_mapper import (
    DisjointSet,
    HeuristicResult,
    Transaction,
    cluster_and_analyze,
    detect_wash_trading_pass,
    load_transactions_csv,
)

logger = logging.getLogger(__name__)


# ── Complete 29-Dimensional Feature Dictionary ───────────────────────────────

FEATURE_DICTIONARY: Dict[str, Dict[str, Any]] = {
    # ── Group A: Topological & Statistical Attributes (16 Features) ───────────
    "in_degree": {
        "index": 0,
        "group": "Topological",
        "definition": "Number of input addresses consuming UTXOs in the transaction",
        "formula": "len(tx.input_addresses)",
        "source": "UTXO input vector",
        "type": "integer (float32)",
        "missing_treatment": "0 if empty",
        "leakage_risk": "None (observable at tx creation)",
    },
    "out_degree": {
        "index": 1,
        "group": "Topological",
        "definition": "Number of output addresses receiving funds",
        "formula": "len(tx.output_addresses)",
        "source": "UTXO output vector",
        "type": "integer (float32)",
        "missing_treatment": "0 if empty",
        "leakage_risk": "None (observable at tx creation)",
    },
    "total_input_sat": {
        "index": 2,
        "group": "Statistical Value",
        "definition": "Total satoshis consumed by all inputs",
        "formula": "sum(tx.input_values)",
        "source": "Input satoshi values",
        "type": "float32",
        "missing_treatment": "0.0 if empty",
        "leakage_risk": "None",
    },
    "total_output_sat": {
        "index": 3,
        "group": "Statistical Value",
        "definition": "Total satoshis distributed across all outputs",
        "formula": "sum(tx.output_values)",
        "source": "Output satoshi values",
        "type": "float32",
        "missing_treatment": "0.0 if empty",
        "leakage_risk": "None",
    },
    "fee_sat": {
        "index": 4,
        "group": "Statistical Value",
        "definition": "Miner transaction fee in satoshis",
        "formula": "max(0, total_input_sat - total_output_sat)",
        "source": "Input minus output satoshis",
        "type": "float32",
        "missing_treatment": "0.0",
        "leakage_risk": "None",
    },
    "fee_ratio": {
        "index": 5,
        "group": "Statistical Value",
        "definition": "Miner fee as a proportion of total input value",
        "formula": "fee_sat / total_input_sat if total_input_sat > 0 else 0.0",
        "source": "Calculated ratio",
        "type": "float32",
        "missing_treatment": "0.0",
        "leakage_risk": "None",
    },
    "mean_input_sat": {
        "index": 6,
        "group": "Statistical Value",
        "definition": "Mean satoshi amount per input UTXO",
        "formula": "mean(tx.input_values)",
        "source": "Input values",
        "type": "float32",
        "missing_treatment": "0.0",
        "leakage_risk": "None",
    },
    "std_input_sat": {
        "index": 7,
        "group": "Statistical Value",
        "definition": "Sample standard deviation of input amounts",
        "formula": "stdev(tx.input_values) if len(inputs) > 1 else 0.0",
        "source": "Input values",
        "type": "float32",
        "missing_treatment": "0.0",
        "leakage_risk": "None",
    },
    "min_input_sat": {
        "index": 8,
        "group": "Statistical Value",
        "definition": "Minimum input satoshi amount",
        "formula": "min(tx.input_values)",
        "source": "Input values",
        "type": "float32",
        "missing_treatment": "0.0",
        "leakage_risk": "None",
    },
    "max_input_sat": {
        "index": 9,
        "group": "Statistical Value",
        "definition": "Maximum input satoshi amount",
        "formula": "max(tx.input_values)",
        "source": "Input values",
        "type": "float32",
        "missing_treatment": "0.0",
        "leakage_risk": "None",
    },
    "mean_output_sat": {
        "index": 10,
        "group": "Statistical Value",
        "definition": "Mean satoshi amount per output address",
        "formula": "mean(tx.output_values)",
        "source": "Output values",
        "type": "float32",
        "missing_treatment": "0.0",
        "leakage_risk": "None",
    },
    "std_output_sat": {
        "index": 11,
        "group": "Statistical Value",
        "definition": "Sample standard deviation of output amounts",
        "formula": "stdev(tx.output_values) if len(outputs) > 1 else 0.0",
        "source": "Output values",
        "type": "float32",
        "missing_treatment": "0.0",
        "leakage_risk": "None",
    },
    "min_output_sat": {
        "index": 12,
        "group": "Statistical Value",
        "definition": "Minimum output satoshi amount",
        "formula": "min(tx.output_values)",
        "source": "Output values",
        "type": "float32",
        "missing_treatment": "0.0",
        "leakage_risk": "None",
    },
    "max_output_sat": {
        "index": 13,
        "group": "Statistical Value",
        "definition": "Maximum output satoshi amount",
        "formula": "max(tx.output_values)",
        "source": "Output values",
        "type": "float32",
        "missing_treatment": "0.0",
        "leakage_risk": "None",
    },
    "output_discrepancy_ratio": {
        "index": 14,
        "group": "Statistical Ratio",
        "definition": "Discrepancy ratio between maximum output and remaining outputs",
        "formula": "(O_max - sum(O_others)) / O_max if len >= 2 and O_max > 0 else 0.0",
        "source": "Output values",
        "type": "float32",
        "missing_treatment": "0.0",
        "leakage_risk": "None",
    },
    "dag_parent_count": {
        "index": 15,
        "group": "Graph Topology",
        "definition": "Number of direct upstream parent transactions in the UTXO DAG",
        "formula": "len(tx.parents)",
        "source": "UTXO fund-flow graph",
        "type": "integer (float32)",
        "missing_treatment": "0.0",
        "leakage_risk": "None",
    },

    # ── Group B: Domain-Specific Forensic Heuristics (13 Features) ───────────
    "flag_excess_input": {
        "index": 16,
        "group": "Forensic Heuristic",
        "definition": "Algorithm 1: Binary indicator if an output < min(inputs)",
        "formula": "1.0 if 'excess_input_filter' in flags else 0.0",
        "source": "Algorithm 1 (Paper II-A)",
        "type": "binary (float32)",
        "missing_treatment": "0.0",
        "leakage_risk": "None (uses current transaction UTXO amounts only)",
    },
    "flag_large_value_examiner": {
        "index": 17,
        "group": "Forensic Heuristic",
        "definition": "Algorithm 2: Binary indicator if O_max dominates output by > 85%",
        "formula": "1.0 if 'large_value_examiner' in flags else 0.0",
        "source": "Algorithm 2 (Paper II-B)",
        "type": "binary (float32)",
        "missing_treatment": "0.0",
        "leakage_risk": "None",
    },
    "flag_first_time_recipient": {
        "index": 18,
        "group": "Forensic Heuristic",
        "definition": "Algorithm 3: Binary indicator if exactly one brand new recipient address exists",
        "formula": "1.0 if 'first_time_recipient' in flags else 0.0",
        "source": "Algorithm 3 (Paper II-C)",
        "type": "binary (float32)",
        "missing_treatment": "0.0",
        "leakage_risk": "Low (requires historical address set H strictly up to current tx)",
    },
    "flag_sweep": {
        "index": 19,
        "group": "Forensic Heuristic",
        "definition": "Consolidation sweep indicator (multiple inputs merged into single output)",
        "formula": "1.0 if 'sweep' in flags else 0.0",
        "source": "Predicate II-E",
        "type": "binary (float32)",
        "missing_treatment": "0.0",
        "leakage_risk": "None",
    },
    "flag_wash_trading": {
        "index": 20,
        "group": "Forensic Heuristic",
        "definition": "Suspected circular fund flow: all >=2 outputs resolve to sender DSU cluster",
        "formula": "1.0 if 'wash_trading' in flags else 0.0",
        "source": "Predicate II-F + DSU",
        "type": "binary (float32)",
        "missing_treatment": "0.0",
        "leakage_risk": "None",
    },
    "flag_peeling_chain": {
        "index": 21,
        "group": "Forensic Heuristic",
        "definition": "Peeling chain indicator: 1-input, 2-output structure forwarding change",
        "formula": "1.0 if 'peeling_chain' in flags else 0.0",
        "source": "Peeling heuristic",
        "type": "binary (float32)",
        "missing_treatment": "0.0",
        "leakage_risk": "None",
    },
    "flag_dust_attack": {
        "index": 22,
        "group": "Forensic Heuristic",
        "definition": "Dust attack sender indicator (sub-economic outputs sent to numerous addresses)",
        "formula": "1.0 if 'dust_attack' in flags else 0.0",
        "source": "Dust module",
        "type": "binary (float32)",
        "missing_treatment": "0.0",
        "leakage_risk": "None",
    },
    "flag_dust_linkage": {
        "index": 23,
        "group": "Forensic Heuristic",
        "definition": "Dust linkage victim indicator (recipient consolidating dust output)",
        "formula": "1.0 if 'dust_linkage' in flags else 0.0",
        "source": "Dust module",
        "type": "binary (float32)",
        "missing_treatment": "0.0",
        "leakage_risk": "None",
    },
    "has_change_detected": {
        "index": 24,
        "group": "Forensic Heuristic",
        "definition": "Change address successfully identified by Alg 1, 2, or 3",
        "formula": "1.0 if res.change_address is not None else 0.0",
        "source": "Heuristic mapper",
        "type": "binary (float32)",
        "missing_treatment": "0.0",
        "leakage_risk": "None",
    },
    "sender_cluster_size": {
        "index": 25,
        "group": "Entity Cluster",
        "definition": "Number of known co-spent addresses merged into sender entity cluster via DSU",
        "formula": "cluster_sizes.get(sender_root, 1)",
        "source": "Union-Find DSU (Algorithm 4)",
        "type": "integer (float32)",
        "missing_treatment": "1.0",
        "leakage_risk": "None (built from co-spending & detected change addrs)",
    },
    "receiver_cluster_size_mean": {
        "index": 26,
        "group": "Entity Cluster",
        "definition": "Mean entity cluster size of all recipient output addresses",
        "formula": "mean([cluster_sizes.get(r_root, 1) for r_root in out_roots])",
        "source": "Union-Find DSU",
        "type": "float32",
        "missing_treatment": "1.0",
        "leakage_risk": "None",
    },
    "cluster_internal_ratio": {
        "index": 27,
        "group": "Entity Cluster",
        "definition": "Fraction of outputs that loop back into sender entity cluster",
        "formula": "internal_outputs / len(outputs) if outputs else 0.0",
        "source": "Union-Find DSU",
        "type": "float32",
        "missing_treatment": "0.0",
        "leakage_risk": "None",
    },
    "heuristic_risk_score": {
        "index": 28,
        "group": "Composite Forensic",
        "definition": "Rule-based composite risk score [0.0, 1.0] from weighted heuristic flags",
        "formula": "min(1.0, 0.35*wash + 0.25*peel + 0.20*dust_link + 0.10*sweep + 0.10*dust_att)",
        "source": "Composite forensic formula",
        "type": "float32",
        "missing_treatment": "0.0",
        "leakage_risk": "Note: rule-based prior, not ground-truth label",
    },
}

RAW_FEATURE_NAMES = [name for name, d in FEATURE_DICTIONARY.items() if d["index"] < 16]
FORENSIC_FEATURE_NAMES = [name for name, d in FEATURE_DICTIONARY.items() if d["index"] >= 16]
ALL_FEATURE_NAMES = RAW_FEATURE_NAMES + FORENSIC_FEATURE_NAMES


# ── Feature Extraction Functions ─────────────────────────────────────────────

def compute_raw_features(tx: Transaction) -> List[float]:
    """Computes pure statistical and topological attributes for a transaction."""
    in_deg = len(tx.input_addresses)
    out_deg = len(tx.output_addresses)

    in_vals = tx.input_values if tx.input_values else [0]
    out_vals = tx.output_values if tx.output_values else [0]

    tot_in = sum(in_vals)
    tot_out = sum(out_vals)
    fee = max(0, tot_in - tot_out)
    fee_ratio = (fee / tot_in) if tot_in > 0 else 0.0

    mean_in = float(statistics.mean(in_vals))
    std_in = float(statistics.stdev(in_vals)) if len(in_vals) > 1 else 0.0
    min_in = float(min(in_vals))
    max_in = float(max(in_vals))

    mean_out = float(statistics.mean(out_vals))
    std_out = float(statistics.stdev(out_vals)) if len(out_vals) > 1 else 0.0
    min_out = float(min(out_vals))
    max_out = float(max(out_vals))

    # Discrepancy ratio between top output and other outputs
    if len(out_vals) >= 2 and max_out > 0:
        sorted_outs = sorted(out_vals, reverse=True)
        disc_ratio = float((sorted_outs[0] - sum(sorted_outs[1:])) / sorted_outs[0])
    else:
        disc_ratio = 0.0

    parent_cnt = float(len(tx.parents))

    return [
        float(in_deg),
        float(out_deg),
        float(tot_in),
        float(tot_out),
        float(fee),
        float(fee_ratio),
        mean_in,
        std_in,
        min_in,
        max_in,
        mean_out,
        std_out,
        min_out,
        max_out,
        disc_ratio,
        parent_cnt,
    ]


def compute_forensic_features(
    tx: Transaction,
    res: HeuristicResult,
    ds: DisjointSet,
    cluster_sizes: Dict[str, int],
) -> List[float]:
    """Computes domain-specific heuristic signals and entity cluster metrics."""
    flags_set = set(res.flags)

    f_excess = 1.0 if "excess_input_filter" in flags_set else 0.0
    f_lve = 1.0 if "large_value_examiner" in flags_set else 0.0
    f_ftr = 1.0 if "first_time_recipient" in flags_set else 0.0
    f_sweep = 1.0 if "sweep" in flags_set else 0.0
    f_wash = 1.0 if "wash_trading" in flags_set else 0.0
    f_peel = 1.0 if "peeling_chain" in flags_set else 0.0
    f_dust_att = 1.0 if "dust_attack" in flags_set else 0.0
    f_dust_link = 1.0 if "dust_linkage" in flags_set else 0.0
    has_change = 1.0 if res.change_address is not None else 0.0

    # Sender cluster size
    sender_root = ds.find_root(tx.input_addresses[0]) if tx.input_addresses else ""
    sender_size = float(cluster_sizes.get(sender_root, 1))

    # Receiver cluster sizes & internal loopback ratio
    receiver_sizes: List[int] = []
    internal_count = 0
    for out_addr in tx.output_addresses:
        out_root = ds.find_root(out_addr)
        receiver_sizes.append(cluster_sizes.get(out_root, 1))
        if sender_root and out_root == sender_root:
            internal_count += 1

    mean_rec_size = float(statistics.mean(receiver_sizes)) if receiver_sizes else 1.0
    internal_ratio = float(internal_count / len(tx.output_addresses)) if tx.output_addresses else 0.0

    # Composite Forensic Risk Score (0.0 to 1.0)
    risk_score = min(
        1.0,
        (f_wash * 0.35)
        + (f_peel * 0.25)
        + (f_dust_link * 0.20)
        + (f_sweep * 0.10)
        + (f_dust_att * 0.10)
        + (internal_ratio * 0.10 if internal_ratio > 0.5 and len(tx.output_addresses) >= 2 else 0.0),
    )

    return [
        f_excess,
        f_lve,
        f_ftr,
        f_sweep,
        f_wash,
        f_peel,
        f_dust_att,
        f_dust_link,
        has_change,
        sender_size,
        mean_rec_size,
        internal_ratio,
        float(risk_score),
    ]


def extract_hybrid_dataset_from_raw(
    transactions: List[Transaction],
    results: Dict[int, HeuristicResult],
    ds: DisjointSet,
    clusters: Dict[int, Set[str]],
) -> Dict[str, Any]:
    """
    Extracts the 29-D feature matrix and graph edges from raw Bitcoin transactions.
    """
    cluster_sizes: Dict[str, int] = {}
    for cl_id, addrs in clusters.items():
        if addrs:
            first_addr = next(iter(addrs))
            root = ds.find_root(first_addr)
            cluster_sizes[root] = len(addrs)

    x_raw_list: List[List[float]] = []
    x_forensic_list: List[List[float]] = []
    x_hybrid_list: List[List[float]] = []

    for tx in transactions:
        res = results[tx.id]
        raw_feat = compute_raw_features(tx)
        forensic_feat = compute_forensic_features(tx, res, ds, cluster_sizes)
        hybrid_feat = raw_feat + forensic_feat

        x_raw_list.append(raw_feat)
        x_forensic_list.append(forensic_feat)
        x_hybrid_list.append(hybrid_feat)

    x_raw = np.array(x_raw_list, dtype=np.float32)
    x_forensic = np.array(x_forensic_list, dtype=np.float32)
    x_hybrid = np.array(x_hybrid_list, dtype=np.float32)

    # Validate against NaN / Inf
    assert not np.isnan(x_hybrid).any(), "NaN found in extracted hybrid features!"
    assert not np.isinf(x_hybrid).any(), "Inf found in extracted hybrid features!"
    assert x_hybrid.shape[1] == 29, f"Feature dimension mismatch: expected 29, got {x_hybrid.shape[1]}"

    # Build edge index
    id_to_idx = {tx.id: idx for idx, tx in enumerate(transactions)}
    src_nodes: List[int] = []
    dst_nodes: List[int] = []
    for tx in transactions:
        dst_idx = id_to_idx[tx.id]
        for parent_id in tx.parents:
            if parent_id in id_to_idx:
                src_nodes.append(id_to_idx[parent_id])
                dst_nodes.append(dst_idx)

    edge_index = np.array([src_nodes, dst_nodes], dtype=np.int64) if src_nodes else np.zeros((2, 0), dtype=np.int64)

    return {
        "x_raw": x_raw,
        "x_forensic": x_forensic,
        "x_hybrid": x_hybrid,
        "edge_index": edge_index,
        "raw_features": RAW_FEATURE_NAMES,
        "forensic_features": FORENSIC_FEATURE_NAMES,
        "all_features": ALL_FEATURE_NAMES,
        "feature_dictionary": FEATURE_DICTIONARY,
        "num_nodes": len(transactions),
        "num_edges": edge_index.shape[1],
    }
