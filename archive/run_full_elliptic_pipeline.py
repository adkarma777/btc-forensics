r"""
run_full_elliptic_pipeline.py

Execute the complete BTxC Forensix pipeline on the official
Elliptic Bitcoin AML benchmark located at:

    C:\Users\advis\Documents\btc-forensics\data\elliptic_bitcoin_dataset

Steps performed:
1. Load & validate the three CSV files.
2. Run all heuristic detectors (wash‑trading, sweep, peeling, dust …).
3. Build the hybrid feature tensor (165 Elliptic + 13 heuristic flags).
4. Train the default hybrid GCN model (E4) with temporal split.
5. Produce:
   • results.json  – per‑transaction risk score + heuristic list
   • dashboard.html – interactive UI for exploration
   • hybrid_features.csv & hybrid_graph.npz – tensors for further work
r"""

from __future__ import annotations

import argparse
import numpy as np


import json
import logging
import os
import sys
from pathlib import Path

# ----------------------------------------------------------------------
# Ensure the project root is on sys.path so that `src` modules can be imported
# ----------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]  # .. (repo root)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# --------------------------------------------------------------
# Imports from the project
# --------------------------------------------------------------
import torch
import torch.nn.functional as F

from src.data_loader import load_elliptic_dataset
from src.evaluate import find_optimal_threshold
from src.graph_builder import build_sparse_normalized_laplacian, filter_temporal_edges
from src.models import FocalLoss, SparseGCN
from src.temporal_split import create_temporal_splits, set_seed
from tangle_heuristic_mapper import (
    load_transactions_csv,
    cluster_and_analyze,
    detect_wash_trading_pass,
    write_results_json,
)

# ----------------------------------------------------------------------
logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ======================================================================
# Helper: run the heuristic stage and return the DSU + results dict
# ======================================================================
def run_heuristics(csv_path: str, edge_path: str = None):
    """Load transactions for heuristic analysis.

    The original Elliptic feature CSV does not contain the address columns expected by
    `load_transactions_csv`. If those columns are missing, we fall back to the edge list
    (`elliptic_txs_edgelist.csv`) which provides a simple sender‑receiver mapping.

    Args:
        csv_path: Path to the CSV passed originally (features file).
        edge_path: Optional path to the edge list CSV. If provided and the feature CSV
            lacks the required columns, we construct minimal Transaction objects from the
            edge list.
    """
    try:
        # Attempt to load the standard transaction CSV (expects address columns).
        txs = load_transactions_csv(csv_path)
    except KeyError:
        # Fallback: build transactions from the edge list.
        if not edge_path:
            raise
        import csv
        from tangle_heuristic_mapper import Transaction
        txs = []
        with open(edge_path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for idx, row in enumerate(reader):
                # Edge list columns are typically 'txId1' and 'txId2'.
                src = row.get("txId1") or row.get("source") or row.get("src")
                dst = row.get("txId2") or row.get("target") or row.get("dst")
                if not src or not dst:
                    continue
                txs.append(
                    Transaction(
                        id=idx,
                        type="edge",
                        timestamp=f"edge-{idx}",
                        parents=[],
                        input_addresses=[src],
                        input_values=[1],
                        output_addresses=[dst],
                        output_values=[1],
                    )
                )
        logger.info(f"Heuristics: loaded {len(txs)} transactions from edge list fallback")
    ds, results, clusters, H = cluster_and_analyze(txs)
    n_wash = detect_wash_trading_pass(txs, ds, results)
    logger.info(f"Heuristics: {len(results)} txs, {n_wash} wash‑trading flags")
    return ds, results, clusters, H, txs
    r"""
    Load the CSV (Elliptic format is detected automatically) and run
    all forensic heuristics. Returns:
        ds      – DisjointSet instance (address clusters)
        results – dict[tx_id] -> HeuristicResult (flags, change address, etc.)
        clusters – dict[cluster_id] -> set(addresses)
        H       – set of all addresses seen so far (for temporal order)
    r"""
    txs = load_transactions_csv(csv_path)  # works for Elliptic or BTC CSV
    ds, results, clusters, H = cluster_and_analyze(txs)
    n_wash = detect_wash_trading_pass(txs, ds, results)
    logger.info(f"Heuristics: {len(results)} txs, {n_wash} wash‑trading flags")
    return ds, results, clusters, H, txs


# ======================================================================
# Main pipeline
# ======================================================================
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run full BTxC Forensix pipeline on the Elliptic AML dataset"
    )
    parser.add_argument(
        "--data-dir",
        default=r"C:\Users\advis\Documents\btc-forensics\data\elliptic_bitcoin_dataset",
        help="Directory containing elliptic_txs_features.csv, classes, and edgelist",
    )
    parser.add_argument(
        "--epochs", type=int, default=50, help="Training epochs for the GCN model"
    )
    parser.add_argument(
        "--lr", type=float, default=0.005, help="Learning rate for AdamW optimizer"
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/legacy_run",
        help="Directory where results, dashboard, and tensors will be saved (never the frozen output/)",
    )
    args = parser.parse_args()

    # RB-04 safety guard (2026-12-13). The default used to be the frozen legacy output/ directory,
    # so a default run overwrote the historical artifacts. The pipeline itself stays archived and
    # scientifically invalid (RB-03/RB-04); only the default and this guard changed.
    _frozen = os.path.realpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "output"))
    _target = os.path.realpath(args.output_dir)
    if _target == _frozen or _target.startswith(_frozen + os.sep):
        raise SystemExit(f"Refusing to write into the frozen legacy directory {_frozen} (RB-04). "
                         "Pass --output-dir outputs/legacy_run/.")

    # ------------------------------------------------------------------
    # 1️⃣ Load the Elliptic CSVs (features, classes, edgelist)
    # ------------------------------------------------------------------
    features_path = os.path.join(args.data_dir, "elliptic_txs_features.csv")
    classes_path = os.path.join(args.data_dir, "elliptic_txs_classes.csv")
    edgelist_path = os.path.join(args.data_dir, "elliptic_txs_edgelist.csv")

    logger.info("Loading Elliptic dataset …")
    dataset = load_elliptic_dataset(features_path, classes_path, edgelist_path)

    # ------------------------------------------------------------------
    # 2️⃣ Temporal split (train/val/test) – strict leakage protection
    # ------------------------------------------------------------------
    splits = create_temporal_splits(
        timesteps=dataset.timesteps,
        labels=dataset.labels,
        features=dataset.features,
        train_range=(1, 30),   # timesteps 1‑30   → train
        val_range=(31, 34),    # timesteps 31‑34 → validation
        test_range=(35, 49),   # timesteps 35‑49 → test
    )
    logger.info(
        f"Temporal split: {splits.train_node_mask.sum()} train, "
        f"{splits.val_node_mask.sum()} val, {splits.test_node_mask.sum()} test"
    )

    # ------------------------------------------------------------------
    # 3️⃣ Run heuristics on the *same* transaction list
    # ------------------------------------------------------------------
    # The heuristic mapper expects a CSV of transactions.  We reuse the
    # Elliptic CSV (the same file used for the loader) – the function
    # auto‑detects the format.
    ds, heuristic_results, clusters, H, txs = run_heuristics(features_path, edgelist_path)

    # ------------------------------------------------------------------
    # 4️⃣ Build the hybrid feature matrix (165 + 13 flags = 178 cols)
    # ------------------------------------------------------------------
    # The hybrid tensor is built inside `src/hybrid_feature_extractor.py`,
    # but for simplicity we reuse the same logic here:
    from src.feature_extractor import (
        build_hybrid_feature_matrix,
        compute_forensic_features,
        compute_forensic_flags,
    )

    logger.info("Building hybrid feature matrix …")
    # 165‑dim Elliptic features already exist in `dataset.features`
    # Convert to torch tensor (scaled later)
    ellip_feats = dataset.features.astype("float32")
    # Compute the 13‑dim forensic flag vector for every transaction
    # Compute forensic flag matrix (13 dims) aligned with total nodes
    forensic_flags = compute_forensic_flags(dataset.num_nodes, txs, heuristic_results, ds, clusters)
    # Concatenate → shape [N, 178]
    hybrid_feats = build_hybrid_feature_matrix(ellip_feats, forensic_flags)

    # ------------------------------------------------------------------
    # 5️⃣ Scale features (fit ONLY on training nodes)
    # ------------------------------------------------------------------
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler()
    scaler.fit(hybrid_feats[splits.train_node_mask])
    hybrid_scaled = scaler.transform(hybrid_feats)

    # ------------------------------------------------------------------
    # 6️⃣ Build the sparse graph (same edge_index as Elliptic, filtered temporally)
    # ------------------------------------------------------------------
    logger.info("Filtering temporal edges …")
    edge_index = filter_temporal_edges(
        dataset.edge_index,
        timesteps=dataset.timesteps,
        max_timestep=30,
    )
    logger.info(f"Temporal graph: {edge_index.shape[1]} edges after filtering")
    adj = build_sparse_normalized_laplacian(edge_index, dataset.num_nodes)

    # ------------------------------------------------------------------
    # 7️⃣ Train the Hybrid GCN (model E4 – incoming‑only adjacency)
    # ------------------------------------------------------------------
    set_seed(42)  # reproducibility
    x_tensor = torch.tensor(hybrid_scaled, dtype=torch.float32)
    y_tensor = torch.tensor(dataset.labels, dtype=torch.long)

    model = SparseGCN(in_dim=x_tensor.shape[1], hidden_dim=64, out_dim=2, dropout=0.2)
    criterion = FocalLoss(alpha=0.75, gamma=2.0)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)

    train_idx = torch.tensor(
        np.where(splits.train_node_mask)[0], dtype=torch.long
    )
    val_idx = torch.tensor(
        np.where(splits.val_node_mask)[0], dtype=torch.long
    )

    logger.info("Starting training …")
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad()
        logits = model(x_tensor, adj)
        loss = criterion(logits[train_idx], y_tensor[train_idx])
        loss.backward()
        optimizer.step()

        if epoch % 10 == 0 or epoch == args.epochs:
            model.eval()
            with torch.no_grad():
                val_logits = model(x_tensor, adj)
                val_probs = F.softmax(val_logits[val_idx], dim=-1)[:, 1].cpu().numpy()
                opt_thresh, _ = find_optimal_threshold(
                    dataset.labels[splits.val_node_mask], val_probs
                )
                logger.info(
                    f"Epoch {epoch:02d} – loss {loss.item():.4f} – val_thresh {opt_thresh:.3f}"
                )

    # ------------------------------------------------------------------
    # 8️⃣ Inference on **all** nodes
    # ------------------------------------------------------------------
    model.eval()
    with torch.no_grad():
        all_logits = model(x_tensor, adj)
        all_probs = F.softmax(all_logits, dim=-1)[:, 1].cpu().numpy()

    # Use the validation‑derived threshold for final binary decision
    final_thresh, _ = find_optimal_threshold(
        dataset.labels[splits.val_node_mask], val_probs
    )
    logger.info(f"Final decision threshold (from validation): {final_thresh:.3f}")

    # ------------------------------------------------------------------
    # 9️⃣ Assemble final JSON payload (heuristics + model prediction)
    # ------------------------------------------------------------------
    os.makedirs(args.output_dir, exist_ok=True)
    json_path = os.path.join(args.output_dir, "btc_results.json")
    html_path = os.path.join(args.output_dir, "btc_dashboard.html")
    feats_csv = os.path.join(args.output_dir, "hybrid_features.csv")
    graph_npz = os.path.join(args.output_dir, "hybrid_graph.npz")

    # Write the hybrid tensors for later reuse
    # Write the hybrid tensors for later reuse (numpy already imported at top)
    np.savetxt(feats_csv, hybrid_scaled, delimiter=",")
    np.savez_compressed(
        graph_npz,
        edge_index=edge_index,
        num_nodes=dataset.num_nodes,
        num_edges=edge_index.shape[1],
    )
    logger.info(f"Saved hybrid CSV: {feats_csv}")
    logger.info(f"Saved graph NPZ: {graph_npz}")

    # Merge model prediction & risk score into the heuristic result dict (handle possible ID mismatches)
    for tx in txs:
        # Guard against out‑of‑bounds transaction IDs (edge‑list fallback may use 1‑based IDs)
        if tx.id >= len(all_probs):
            # No model prediction available for this transaction
            continue
        # Adjust for possible 1‑based IDs by mapping to zero‑based index if necessary
        idx = tx.id if tx.id < len(all_probs) else tx.id - 1
        res = heuristic_results.get(tx.id, heuristic_results.get(idx))
        prob = float(all_probs[idx])
        pred = 1 if prob >= final_thresh else 0
        if "model_prediction" not in res.__dict__:
            res.__dict__["model_prediction"] = pred
            res.__dict__["risk_score"] = int(prob * 100)
        else:
            res.__dict__["model_prediction"] = pred
            res.__dict__["risk_score"] = int(prob * 100)

    # Write results JSON (flags + model fields)
    write_results_json(json_path, txs, heuristic_results, clusters)
    logger.info(f"Saved results JSON → {json_path}")

    # ------------------------------------------------------------------
    # 10️⃣ Render the interactive HTML dashboard
    # ------------------------------------------------------------------
    from tangle_renderer import build_html

    with open(json_path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    html = build_html(payload)
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html)
    logger.info(f"Dashboard ready → {html_path}")

    logger.info("=== Pipeline completed successfully ===")


if __name__ == "__main__":
    main()