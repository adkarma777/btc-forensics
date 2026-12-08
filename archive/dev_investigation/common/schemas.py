# dev_investigation/common/schemas.py
"""Unified risk record schema for both Elliptic and raw Bitcoin pipelines.

All fields are optional where information may be unavailable.  The schema
does **not** fabricate any label or probability; it only records what the
underlying pipeline provides.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional


class PredictionType(str, enum.Enum):
    MODEL = "model"
    HEURISTIC = "heuristic"
    UNKNOWN = "unknown"


@dataclass
class ModelInfo:
    """Metadata describing the model that produced a probability.

    For heuristic pipelines ``name`` can be ``"Heuristic"`` and ``architecture``
    may be ``None``.
    """

    name: str  # e.g. "SparseGCN", "HybridGCN", "Heuristic"
    version: str  # e.g. "baseline", "v1.0"
    architecture: Optional[str] = None
    hyperparameters: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Provenance:
    """Reproducibility provenance.

    Captures the git branch and commit at the moment the adapter was run.
    """

    git_branch: str
    git_commit: str
    timestamp_iso: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    notes: Optional[str] = None


@dataclass
class FeatureSchema:
    """Description of the feature vector used for a transaction.
    """

    dim: int
    type: str  # "numeric", "categorical", "mixed"
    description: str
    feature_names: Optional[List[str]] = None


@dataclass
class RiskRecord:
    """Unified per‑transaction forensic record.

    Optional fields are left ``None`` when the underlying pipeline does not
    provide that information.
    """

    transaction_id: Any
    source_dataset: str  # "Elliptic" or "RawBitcoin"
    feature_schema: FeatureSchema
    model_info: ModelInfo
    provenance: Provenance

    # Scores / predictions -------------------------------------------------
    model_probability: Optional[float] = None  # probability of illicit class (if model)
    heuristic_risk_score: Optional[float] = None  # composite heuristic score (if heuristic)
    prediction: Optional[int] = None  # binary decision 0/1
    prediction_type: PredictionType = PredictionType.UNKNOWN

    # Ground‑truth labels ---------------------------------------------------
    ground_truth_label: Optional[int] = None  # -1 = unknown, 0 = licit, 1 = illicit
    label_status: Optional[str] = None  # "known", "unknown", "synthetic"

    # Explanations ----------------------------------------------------------
    heuristic_flags: Optional[Dict[str, float]] = None
    explanation: Optional[Any] = None  # can hold Integrated Gradients output etc.
    evidence_references: Optional[List[str]] = None

    additional_meta: Dict[str, Any] = field(default_factory=dict)

