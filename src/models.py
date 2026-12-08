"""COMPATIBILITY SHIM - architecture migration Phase 2 (2026-11-15).

src/models.py was split (code moved verbatim, not rewritten):
  shared/models.py            SparseGCNLayer, DirectedSparseGCNLayer, SparseGCN,
                              DirectedSparseGCN, TabularMLP, FocalLoss, create_loss_function
  mode_a_elliptic/models.py   HybridGCN, DirectedHybridGCN
This file only keeps the old import path `src.models` working (same class objects).
It contains no logic. Remove in Phase 5.
"""
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repository root
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from shared.models import (  # noqa: E402,F401
    DirectedSparseGCN,
    DirectedSparseGCNLayer,
    FocalLoss,
    SparseGCN,
    SparseGCNLayer,
    TabularMLP,
    create_loss_function,
)
from mode_a_elliptic.models import DirectedHybridGCN, HybridGCN  # noqa: E402,F401
