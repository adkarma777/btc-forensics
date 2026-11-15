"""
src/temporal_split.py
---------------------
Temporal splitting, leakage-free feature scaling, and label masking for Bitcoin forensics.
"""

from __future__ import annotations

import logging
import random

def set_seed(seed: int = 42) -> None:
    """Set deterministic seeds for reproducibility across numpy, torch, and Python's random.

    Args:
        seed: Integer seed value. Defaults to 42.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


@dataclass
class TemporalSplits:
    train_mask: np.ndarray       # boolean array of shape [N] (train timesteps & labeled)
    val_mask: np.ndarray         # boolean array of shape [N] (val timesteps & labeled)
    test_mask: np.ndarray        # boolean array of shape [N] (test timesteps & labeled)
    unlabeled_mask: np.ndarray   # boolean array of shape [N] (unknown label == -1)
    
    # Node timestep masks (regardless of label status)
    train_node_mask: np.ndarray  # shape [N] (timestep in train range)
    val_node_mask: np.ndarray    # shape [N] (timestep in val range)
    test_node_mask: np.ndarray   # shape [N] (timestep in test range)

    # Scaled feature matrices
    x_scaled: np.ndarray         # shape [N, D], fitted strictly on train_node_mask
    scaler: StandardScaler


def create_temporal_splits(
    timesteps: np.ndarray,
    labels: np.ndarray,
    features: np.ndarray,
    train_range: Tuple[int, int] = (1, 30),
    val_range: Tuple[int, int] = (31, 34),
    test_range: Tuple[int, int] = (35, 49),
    scale_features: bool = True,
) -> TemporalSplits:
    """
    Creates chronological train/val/test masks and fits feature scaler strictly on training nodes.

    Rules:
      1. Unknown labels (labels == -1) are excluded from training loss and evaluation metrics.
      2. Feature scalers are fit ONLY on train nodes to prevent preprocessing leakage.
      3. Validation period is isolated for threshold and hyperparameter selection.
      4. Test period is strictly evaluated without lookahead.
    """
    num_nodes = len(timesteps)
    labeled_mask = (labels != -1)
    unlabeled_mask = (labels == -1)

    train_node_mask = (timesteps >= train_range[0]) & (timesteps <= train_range[1])
    val_node_mask = (timesteps >= val_range[0]) & (timesteps <= val_range[1])
    test_node_mask = (timesteps >= test_range[0]) & (timesteps <= test_range[1])

    # Labeled masks for supervised training and evaluation
    train_mask = train_node_mask & labeled_mask
    val_mask = val_node_mask & labeled_mask
    test_mask = test_node_mask & labeled_mask

    # Anti-leakage feature scaling: fit on train_node_mask ONLY
    scaler = StandardScaler()
    if scale_features:
        # Fit on all observable training nodes (both labeled and unlabeled in train range)
        train_feats = features[train_node_mask]
        scaler.fit(train_feats)
        x_scaled = scaler.transform(features).astype(np.float32)
    else:
        x_scaled = features.copy().astype(np.float32)

    logger.info(
        f"Temporal Splits Created:\n"
        f"  Train Period (TS {train_range[0]}-{train_range[1]}): {train_node_mask.sum():,} nodes ({train_mask.sum():,} labeled: {np.sum(labels[train_mask] == 1)} illicit, {np.sum(labels[train_mask] == 0)} licit)\n"
        f"  Val Period   (TS {val_range[0]}-{val_range[1]}): {val_node_mask.sum():,} nodes ({val_mask.sum():,} labeled: {np.sum(labels[val_mask] == 1)} illicit, {np.sum(labels[val_mask] == 0)} licit)\n"
        f"  Test Period  (TS {test_range[0]}-{test_range[1]}): {test_node_mask.sum():,} nodes ({test_mask.sum():,} labeled: {np.sum(labels[test_mask] == 1)} illicit, {np.sum(labels[test_mask] == 0)} licit)\n"
        f"  Total Unknown Nodes Excluded from Evaluation: {unlabeled_mask.sum():,} ({unlabeled_mask.sum() / num_nodes * 100:.1f}%)"
    )

    return TemporalSplits(
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
        unlabeled_mask=unlabeled_mask,
        train_node_mask=train_node_mask,
        val_node_mask=val_node_mask,
        test_node_mask=test_node_mask,
        x_scaled=x_scaled,
        scaler=scaler,
    )
