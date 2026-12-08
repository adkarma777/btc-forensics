"""Tests for mode_a_elliptic/structural_features.py (Milestone M3)."""

import inspect

import numpy as np

from mode_a_elliptic.structural_features import STRUCTURAL_FEATURE_NAMES, compute_structural_features

COL = {n: i for i, n in enumerate(STRUCTURAL_FEATURE_NAMES)}


def _toy():
    """Hand-made graph, all in timestep 1 except node 11 (timestep 2).
         0,1,2 -> 3 -> 4              node 3: fan-in (3 in, 1 out)
         4 -> 5 -> 6 -> 7             nodes 5,6: chain hops (a run of length 2); 4 also 1-in/1-out
         8 -> 9, 8 -> 10, 9 -> 7, 10 -> 7   node 7: split-rejoin from 8 (two 2-step paths)
         12 -> 13, 12 -> 14, 12 -> 15       node 12: fan-out
         7 -> 11 is CROSS-TIMESTEP and must be dropped."""
    edges = [(0, 3), (1, 3), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (8, 9), (8, 10), (9, 7), (10, 7),
             (12, 13), (12, 14), (12, 15), (7, 11)]
    ts = np.ones(16, dtype=int)
    ts[11] = 2
    return np.array(edges).T, ts, 16


def test_hand_computed_values():
    ei, ts, n = _toy()
    X, info = compute_structural_features(ei, ts, n)
    assert info["edges_dropped_cross_timestep_or_self"] == 1
    indeg = np.expm1(X[:, COL["log_in_degree"]]).round()
    outdeg = np.expm1(X[:, COL["log_out_degree"]]).round()
    assert indeg[3] == 3 and outdeg[3] == 1
    assert outdeg[7] == 0 and indeg[11] == 0           # the cross-timestep edge is gone
    assert set(np.where(X[:, COL["fan_in"]] == 1)[0]) == {3, 7}   # 7: 3 in, 0 out after the drop
    assert X[12, COL["fan_out"]] == 1 and X[:, COL["fan_out"]].sum() == 1
    hops = set(np.where(X[:, COL["chain_hop"]] == 1)[0])
    assert hops == {4, 5, 6, 9, 10}
    chain = np.expm1(X[:, COL["log_chain_length"]]).round()
    assert chain[4] == chain[5] == chain[6] == 3       # 4 -> 5 -> 6 is one run of 3 hops
    assert chain[9] == 1 and chain[10] == 1 and chain[0] == 0
    assert set(np.where(X[:, COL["split_rejoin"]] == 1)[0]) == {7}
    two = np.expm1(X[:, COL["log_two_hop_sources"]]).round()
    assert two[4] == 3                                  # 0, 1, 2 are two steps upstream of 4
    assert two[7] == 2                                  # 5 (via 6) and 8 (via 9 and 10)


def test_row_alignment_under_permutation():
    """Relabelling the nodes must permute the rows identically (guards against RB-03 misalignment)."""
    ei, ts, n = _toy()
    X, _ = compute_structural_features(ei, ts, n)
    perm = np.random.default_rng(0).permutation(n)       # new index of old node i = perm[i]
    Xp, _ = compute_structural_features(perm[ei], ts[np.argsort(perm)], n)
    np.testing.assert_array_equal(Xp[perm], X)


def test_no_label_or_feature_input():
    params = set(inspect.signature(compute_structural_features).parameters)
    assert params == {"edge_index", "timesteps", "num_nodes"}


def test_later_timestep_cannot_change_earlier_features():
    ei, ts, n = _toy()
    X, _ = compute_structural_features(ei, ts, n)
    extra = np.array([[11, 13, 11], [13, 11, 11]])       # edges touching a timestep-2 node, and a self-loop
    X2, _ = compute_structural_features(np.concatenate([ei, extra], axis=1), ts, n)
    early = ts == 1
    np.testing.assert_array_equal(X[early], X2[early])


def test_shape_and_dtype():
    ei, ts, n = _toy()
    X, _ = compute_structural_features(ei, ts, n)
    assert X.shape == (n, 8) and X.dtype == np.float32
