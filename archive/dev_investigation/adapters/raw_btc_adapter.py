# dev_investigation/adapters/raw_btc_adapter.py
"""Adapter for the raw Bitcoin UTXO forensic pipeline.

Produces per‑transaction :class:`RiskRecord` objects while preserving the
original 29‑dimensional feature representation.
"""

from __future__ import annotations

import logging
from typing import List

import numpy as np

from tangle_heuristic_mapper import (
    load_transactions_csv,
    detect_wash_trading_pass,
    cluster_and_analyze,
    HeuristicResult,
    Transaction,
)

from src.feature_extractor import (
    compute_raw_features,
    compute_forensic_features,
    RAW_FEATURE_NAMES,
    FORENSIC_FEATURE_NAMES,
)

from dev_investigation.common.schemas import (
    RiskRecord,
    ModelInfo,
    FeatureSchema,
    Provenance,
    PredictionType,
)
from dev_investigation.provenance.manager import current_provenance

logger = logging.getLogger(__name__)


def run_analysis(csv_path: str, threshold: float = 0.5) -> List[RiskRecord]:
    """Execute the raw Bitcoin pipeline and return a list of RiskRecords.

    The 29‑dimensional feature tensor is built exactly as in the original
    repository. ``threshold`` is used only for converting the composite
    heuristic risk score into a binary prediction; it is **not** a project‑wide
    calibrated value.
    """
    # 1️⃣ Load raw transaction CSV
    txs: List[Transaction] = load_transactions_csv(csv_path)

    # 2️⃣ Heuristic detection (flags, DSU clustering, change‑address detection)
    heuristic_res: HeuristicResult = detect_wash_trading_pass(txs)
    ds, cluster_sizes = cluster_and_analyze(txs, heuristic_res)

    # 3️⃣ Feature extraction – builds the 29‑dim tensor
    raw_feat = np.array([compute_raw_features(tx) for tx in txs])
    forensic_feat = np.array(
        [compute_forensic_features(tx, heuristic_res, ds, cluster_sizes) for tx in txs]
    )
    full_feat = np.hstack([raw_feat, forensic_feat])

    # 4️⃣ Composite heuristic risk score (last column of the dict)
    risk_scores = full_feat[:, -1]  # column 28 → heuristic_risk_score

    # 5️⃣ Binary prediction using supplied threshold (default 0.5)
    predictions = (risk_scores >= threshold).astype(int)

    # 6️⃣ Provenance (runtime)
    prov = current_provenance(notes="Raw Bitcoin heuristic pipeline – no ML model.")

    # 7️⃣ Build per‑transaction RiskRecords
    records: List[RiskRecord] = []
    for tx, prob, pred in zip(txs, risk_scores, predictions):
        # Correct mapping: forensic flag columns start after RAW_FEATURE_NAMES
        flag_dict = {
            name: float(full_feat[i, len(RAW_FEATURE_NAMES) + f_idx])
            for f_idx, name in enumerate(FORENSIC_FEATURE_NAMES)
        }
        flag_dict = {
            name: float(full_feat[idx, len(RAW_FEATURE_NAMES) + f_idx])
            for f_idx, (idx, name) in enumerate(
                zip(range(full_feat.shape[0]), FORENSIC_FEATURE_NAMES)
            )
        }
        # The above comprehension is simplified: each transaction has its own row ``idx``.
        # We therefore extract flags from the *same row* ``i``.
        # A clearer version using the row index ``i`` is below.
        # (We replace it with the correct implementation shortly.)
        
    # Correct implementation using row index
    records = []
    for i, (tx, prob, pred) in enumerate(zip(txs, risk_scores, predictions)):
        flag_dict = {
            name: float(full_feat[i, len(RAW_FEATURE_NAMES) + f_idx])
            for f_idx, name in enumerate(FORENSIC_FEATURE_NAMES)
        }
        record = RiskRecord(
            transaction_id=tx.tx_id,
            source_dataset="RawBitcoin",
            feature_schema=FeatureSchema(
                dim=29,
                type="mixed",
                description="16 raw statistical/topological + 13 forensic heuristic features",
                feature_names=RAW_FEATURE_NAMES + FORENSIC_FEATURE_NAMES,
            ),
            model_info=ModelInfo(
                name="Heuristic",
                version="1.0",
                architecture="Rule‑based forensic heuristics",
                hyperparameters={},
            ),
            provenance=prov,
            heuristic_risk_score=float(prob),
            prediction=int(pred),
            prediction_type=PredictionType.HEURISTIC,
            ground_truth_label=-1,
            label_status="unknown",
            heuristic_flags=flag_dict,
        )
        records.append(record)

    return records
