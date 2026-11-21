"""Tests for mode_a_elliptic/motif_features.py (Milestone M8)."""

import inspect

import numpy as np

from mode_a_elliptic import motif_features as MF
from mode_a_elliptic.motif_features import MOTIF_FEATURE_NAMES, compute_motif_features

COL = {n: i for i, n in enumerate(MOTIF_FEATURE_NAMES)}


def _toy():
    """Hand-made graph, all in timestep 1 except node 9 (timestep 2).
         0 -> 1 -> 2 -> 3, 2 -> 4      nodes 1, 2 peel nodes (2 is 1-in/2-out); 0 has no parent
         5, 6, 7 -> 3                  node 3: fan-in (4 parents, 0 children)
         0 -> 8                        node 0: fan-out of 2 (not >= 3)
         3 -> 9                        CROSS-TIMESTEP, dropped"""
    edges = [(0, 1), (1, 2), (2, 3), (2, 4), (5, 3), (6, 3), (7, 3), (0, 8), (3, 9)]
    ts = np.ones(10, dtype=int)
    ts[9] = 2
    return np.array(edges).T, ts, 10


def _x(X, node, name):
    return float(X[node, COL[name]])


def test_cross_timestep_edge_dropped():
    ei, ts, n = _toy()
    X, info = compute_motif_features(ei, ts, n)
    assert info["edges_dropped_cross_timestep_or_self"] == 1
    assert X[9].sum() == 0                               # node 9 is isolated after the drop


def test_peel_definition_requires_an_output():
    ei, ts, n = _toy()
    X, _ = compute_motif_features(ei, ts, n)
    assert set(np.where(X[:, COL["peel_node"]] == 1)[0]) == {1, 2}


def test_peel_runs():
    ei, ts, n = _toy()
    X, _ = compute_motif_features(ei, ts, n)
    up = np.expm1(X[:, COL["log_peel_run_up"]]).round()
    down = np.expm1(X[:, COL["log_peel_run_down"]]).round()
    assert up[3] == 2 and up[4] == 2 and up[2] == 1 and up[1] == 0   # 1 -> 2 feeds 3 and 4
    assert down[0] == 2 and down[1] == 1 and down[2] == 0


def test_neighbour_fractions():
    ei, ts, n = _toy()
    X, _ = compute_motif_features(ei, ts, n)
    assert _x(X, 3, "frac_parents_peel") == 0.25          # parents 2, 5, 6, 7; only 2 is peel
    assert _x(X, 2, "frac_children_fan_in") == 0.5        # children 3 (fan-in), 4
    assert _x(X, 0, "frac_children_peel") == 0.5          # children 1 (peel), 8
    assert _x(X, 1, "frac_parents_fan_out") == 0.0        # parent 0 has out_degree 2
    assert _x(X, 9, "frac_parents_peel") == 0.0           # no parent after the cross-timestep drop


def test_reach():
    ei, ts, n = _toy()
    X, _ = compute_motif_features(ei, ts, n)
    up = np.expm1(X[:, COL["log_reach_up3"]]).round()
    down = np.expm1(X[:, COL["log_reach_down3"]]).round()
    assert up[3] == 6          # 2, 5, 6, 7 (1 step), 1 (2), 0 (3)
    assert down[0] == 5        # 1, 8, 2, 3, 4
    assert down[3] == 0


def test_hub_proximity_bfs():
    """A chain 0 -> 1 -> 2 -> ... -> 6 -> H with 10 parents of H: consolidation hub."""
    edges = [(i, i + 1) for i in range(6)] + [(6, 20)] + [(10 + k, 20) for k in range(9)]
    n = 21
    X, _ = compute_motif_features(np.array(edges).T, np.ones(n, dtype=int), n)
    prox = X[:, COL["consol_hub_proximity"]]
    np.testing.assert_allclose(prox[[6, 5, 4, 3]], [1.0, 0.5, 1 / 3, 0.25], rtol=1e-6)
    assert prox[2] == 0.0 and prox[20] == 0.0           # beyond HUB_MAX_DIST; the hub itself
    assert X[:, COL["dist_hub_proximity"]].sum() == 0   # no node has out_degree >= 10


def test_distribution_hub_proximity():
    edges = [(0, k) for k in range(1, 11)] + [(1, 11), (11, 12)]
    n = 13
    X, _ = compute_motif_features(np.array(edges).T, np.ones(n, dtype=int), n)
    prox = X[:, COL["dist_hub_proximity"]]
    assert prox[1] == 1.0 and prox[11] == 0.5 and np.isclose(prox[12], 1 / 3) and prox[0] == 0.0


def test_run_cap_bounds_long_chains():
    L = MF.RUN_CAP + 50
    edges = [(i, i + 1) for i in range(L)]
    X, _ = compute_motif_features(np.array(edges).T, np.ones(L + 1, dtype=int), L + 1)
    assert np.expm1(X[:, COL["log_peel_run_up"]]).max().round() == MF.RUN_CAP


def test_row_alignment_under_permutation():
    """Relabelling the nodes must permute the rows identically (guards against RB-03 misalignment)."""
    ei, ts, n = _toy()
    X, _ = compute_motif_features(ei, ts, n)
    perm = np.random.default_rng(0).permutation(n)
    Xp, _ = compute_motif_features(perm[ei], ts[np.argsort(perm)], n)
    np.testing.assert_array_equal(Xp[perm], X)


def test_no_label_or_feature_input():
    assert set(inspect.signature(compute_motif_features).parameters) == {"edge_index", "timesteps", "num_nodes"}


def test_later_timestep_cannot_change_earlier_features():
    ei, ts, n = _toy()
    X, _ = compute_motif_features(ei, ts, n)
    extra = np.array([[9, 3, 9, 1], [3, 9, 9, 9]])        # edges touching the timestep-2 node, a self-loop
    X2, _ = compute_motif_features(np.concatenate([ei, extra], axis=1), ts, n)
    early = ts == 1
    np.testing.assert_array_equal(X[early], X2[early])


def test_duplicate_edges_ignored():
    ei, ts, n = _toy()
    X, _ = compute_motif_features(ei, ts, n)
    X2, _ = compute_motif_features(np.concatenate([ei, ei], axis=1), ts, n)
    np.testing.assert_array_equal(X, X2)


def test_shape_and_dtype():
    ei, ts, n = _toy()
    X, _ = compute_motif_features(ei, ts, n)
    assert X.shape == (n, 11) and X.dtype == np.float32
