"""
src/config.py
-------------
Configuration manager and schemas for BTxC Forensix.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

try:
    import yaml
    HAS_YAML = True
except ImportError:
    HAS_YAML = False


DEFAULT_ELLIPTIC_DIR = "data/elliptic_bitcoin_dataset" if os.path.exists("data/elliptic_bitcoin_dataset") else "data/elliptic"

@dataclass
class DatasetConfig:
    elliptic_dir: str = DEFAULT_ELLIPTIC_DIR
    features_csv: str = f"{DEFAULT_ELLIPTIC_DIR}/elliptic_txs_features.csv"
    classes_csv: str = f"{DEFAULT_ELLIPTIC_DIR}/elliptic_txs_classes.csv"
    edgelist_csv: str = f"{DEFAULT_ELLIPTIC_DIR}/elliptic_txs_edgelist.csv"
    # DEPRECATED (migration Phase 3): unused Mode B (raw BTC) paths. Nothing in the repository
    # reads them; Mode A never uses raw BTC data. They were removed from configs/default.yaml and
    # are kept here only so that older YAML files containing these keys still load.
    raw_btc_csv: str = "btc_transactions_1000.csv"
    presentation_btc_csv: str = "btc_transactions.csv"


@dataclass
class TemporalSplitConfig:
    train_min_ts: int = 1
    train_max_ts: int = 30
    val_min_ts: int = 31
    val_max_ts: int = 34
    test_min_ts: int = 35
    test_max_ts: int = 49
    evaluation_mode: str = "temporal"  # 'temporal' or 'transductive'


@dataclass
class ModelConfig:
    architecture: str = "GCN"
    in_dim: int = 165  # 93 local + 72 aggregated; informational only (runners infer the dimension from data; RB-08)
    hidden_dim: int = 64
    out_dim: int = 2
    num_layers: int = 2
    dropout: float = 0.2
    learning_rate: float = 0.005
    weight_decay: float = 1e-4
    epochs: int = 100
    patience: int = 15
    loss_type: str = "focal"  # 'focal', 'weighted_bce', 'ce'
    focal_alpha: float = 0.75
    focal_gamma: float = 2.0
    pos_weight: float = 5.0


@dataclass
class EvaluationConfig:
    seeds: List[int] = field(default_factory=lambda: [42, 123, 456, 789, 2026])
    decision_threshold_metric: str = "f1"
    top_k_capacities: List[int] = field(default_factory=lambda: [10, 20, 50, 100])


@dataclass
class PathsConfig:
    output_dir: str = "outputs/mode_a"
    experiments_dir: str = "outputs/mode_a"
    metrics_dir: str = "outputs/mode_a/metrics"
    predictions_dir: str = "outputs/mode_a/predictions"
    configs_dir: str = "outputs/mode_a/configs"
    ablations_dir: str = "outputs/mode_a/ablations"


@dataclass
class AppConfig:
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    temporal_split: TemporalSplitConfig = field(default_factory=TemporalSplitConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)

    @classmethod
    def from_yaml(cls, path: str) -> "AppConfig":
        if not os.path.exists(path):
            raise FileNotFoundError(f"Config file not found: {path}")
        if not HAS_YAML:
            raise ImportError("PyYAML is required to load YAML configs. Install with pip install pyyaml")
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}

        dataset = DatasetConfig(**data.get("dataset", {}))
        temporal_split = TemporalSplitConfig(**data.get("temporal_split", {}))
        model = ModelConfig(**data.get("model", {}))
        evaluation = EvaluationConfig(**data.get("evaluation", {}))
        paths = PathsConfig(**data.get("paths", {}))

        return cls(
            dataset=dataset,
            temporal_split=temporal_split,
            model=model,
            evaluation=evaluation,
            paths=paths,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "dataset": self.dataset.__dict__,
            "temporal_split": self.temporal_split.__dict__,
            "model": self.model.__dict__,
            "evaluation": self.evaluation.__dict__,
            "paths": self.paths.__dict__,
        }
