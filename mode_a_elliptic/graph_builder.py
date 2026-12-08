"""
mode_a_elliptic/graph_builder.py
--------------------------------
Mode A temporal graph restriction (Elliptic timesteps). Moved verbatim from
src/graph_builder.py in migration Phase 2; the generic sparse adjacency builders
live in shared/graph_builder.py.
"""

from __future__ import annotations

import numpy as np


def filter_temporal_edges(
    edge_index: np.ndarray,
    timesteps: np.ndarray,
    max_timestep: int,
) -> np.ndarray:
    """
    Constructs a temporally restricted edge index where both source and destination
    nodes must have timestep <= max_timestep.
    Enforces strict temporal boundary: eliminates graph lookahead leakage.
    """
    src_nodes = edge_index[0]
    dst_nodes = edge_index[1]

    src_ts = timesteps[src_nodes]
    dst_ts = timesteps[dst_nodes]

    # Valid edges only within the observable temporal window
    valid_mask = (src_ts <= max_timestep) & (dst_ts <= max_timestep)
    filtered_edge_index = edge_index[:, valid_mask]

    return filtered_edge_index
