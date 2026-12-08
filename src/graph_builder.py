"""COMPATIBILITY SHIM - architecture migration Phase 2 (2026-11-15).

src/graph_builder.py was split (code moved verbatim, not rewritten):
  shared/graph_builder.py            build_sparse_normalized_laplacian,
                                     _normalize_sparse_adjacency, build_directed_sparse_laplacians
  mode_a_elliptic/graph_builder.py   filter_temporal_edges
This file only keeps the old import path `src.graph_builder` working (same function objects).
It contains no logic. Remove in Phase 5.
"""
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repository root
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from shared.graph_builder import (  # noqa: E402,F401
    _normalize_sparse_adjacency,
    build_directed_sparse_laplacians,
    build_sparse_normalized_laplacian,
)
from mode_a_elliptic.graph_builder import filter_temporal_edges  # noqa: E402,F401
