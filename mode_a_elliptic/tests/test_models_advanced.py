"""Unit tests for mode_a_elliptic/models_advanced.py (Milestone M5)."""

import itertools

import numpy as np
import torch
import torch.nn as nn

from mode_a_elliptic.graph_builder import filter_temporal_edges
from mode_a_elliptic.models import HybridGCN
from mode_a_elliptic.models_advanced import AdvancedHybridGCN, build_graph_bundle, neighbour_stats

N, D_IN, LOCAL = 12, 20, 11


def _toy(seed=0):
    rng = np.random.default_rng(seed)
    edges = np.array([(0, 1), (1, 2), (2, 3), (0, 3), (4, 5), (5, 6), (6, 4), (7, 8), (9, 10), (10, 11), (9, 11), (3, 1)]).T
    ts = np.array([1] * 7 + [2] * 5)                 # nodes 0-6 in timestep 1, 7-11 in timestep 2
    x = torch.tensor(rng.normal(size=(N, D_IN)), dtype=torch.float32)
    return edges, ts, x


ALL_VARIANTS = [dict(encoder=e, fusion=f, propagation=p, directed=dr, multiscale=m, head=h)
                for e, f, p, dr, m, h in itertools.product(AdvancedHybridGCN.ENCODERS, AdvancedHybridGCN.FUSIONS,
                                                           AdvancedHybridGCN.PROPAGATIONS, (False, True),
                                                           AdvancedHybridGCN.MULTISCALES, AdvancedHybridGCN.HEADS)
                if not (dr and p in ("gcn", "none"))]


def _model(**kw):
    torch.manual_seed(0)
    return AdvancedHybridGCN(in_dim=D_IN, local_dim=LOCAL, hidden_dim=16, dropout=0.1, **kw).eval()


def test_all_variants_shapes_and_finite():
    edges, ts, x = _toy()
    g = build_graph_bundle(edges, N)
    for kw in ALL_VARIANTS:
        out = _model(**kw)(x, g)
        assert out.shape == (N, 2), kw
        assert torch.isfinite(out).all(), kw


def test_defaults_equal_original_hybridgcn():
    """All switches at default: same parameters and identical output as HybridGCN."""
    edges, ts, x = _toy()
    g = build_graph_bundle(edges, N)
    torch.manual_seed(1)
    orig = HybridGCN(in_dim=D_IN, local_dim=LOCAL, hidden_dim=16, dropout=0.1).eval()
    adv = AdvancedHybridGCN(in_dim=D_IN, local_dim=LOCAL, hidden_dim=16, dropout=0.1).eval()
    adv.load_state_dict(orig.state_dict(), strict=True)
    torch.testing.assert_close(adv(x, g), orig(x, g.a_hat), rtol=0, atol=0)


def test_no_batchnorm_anywhere():
    for kw in ALL_VARIANTS:
        assert not any(isinstance(m, nn.modules.batchnorm._BatchNorm) for m in _model(**kw).modules())


def test_gates_and_scale_weights_in_unit_interval():
    edges, ts, x = _toy()
    g = build_graph_bundle(edges, N)
    for fusion in ("scalar", "channel", "node"):
        m = _model(fusion=fusion)
        h_l = m.local_encoder(x[:, :LOCAL])
        gate = m.fusion_gate(h_l, m.agg_proj(m.agg_encoder(x[:, LOCAL:])))
        assert gate.min() > 0 and gate.max() < 1
    for ms in ("global", "node"):
        m = _model(multiscale=ms)
        hs = [torch.randn(N, 16) for _ in range(3)]
        w = m.scale_weights(hs)
        torch.testing.assert_close(w.sum(1), torch.ones(N))
        assert w.min() >= 0


def test_no_graph_variant_ignores_the_graph():
    edges, ts, x = _toy()
    m = _model(propagation="none")
    other = np.array([(0, 11), (2, 9), (5, 7)]).T
    torch.testing.assert_close(m(x, build_graph_bundle(edges, N)), m(x, build_graph_bundle(other, N)), rtol=0, atol=0)


def test_temporal_causality_for_every_variant():
    """With the period-1 graph (edges filtered to ts <= 1), changing features of timestep-2 nodes or adding
    timestep-2 edges must not change any timestep-1 output."""
    edges, ts, x = _toy()
    cross = np.hstack([edges, np.array([(6, 7), (8, 0)]).T])          # cross-period edges are filtered out
    g1 = build_graph_bundle(filter_temporal_edges(cross, ts, max_timestep=1), N)
    x2 = x.clone()
    x2[ts == 2] += 5.0
    extra = np.hstack([cross, np.array([(7, 9), (8, 11)]).T])
    g1b = build_graph_bundle(filter_temporal_edges(extra, ts, max_timestep=1), N)
    early = torch.tensor(ts == 1)
    for kw in ALL_VARIANTS:
        m = _model(**kw)
        base = m(x, g1)[early]
        torch.testing.assert_close(m(x2, g1)[early], base, rtol=0, atol=1e-6, msg=str(kw))
        torch.testing.assert_close(m(x, g1b)[early], base, rtol=0, atol=1e-6, msg=str(kw))


def test_neighbour_stats_match_dense_reference():
    edges, ts, x = _toy()
    g = build_graph_bundle(edges, N)
    z = torch.randn(N, 4)
    got = neighbour_stats(z, g.a_row, g.und)
    nb = {i: set() for i in range(N)}
    for s, d in edges.T:
        if s != d:
            nb[s].add(d)
            nb[d].add(s)
    for i in range(N):
        zs = z[sorted(nb[i])]
        if len(zs) == 0:
            torch.testing.assert_close(got[i], torch.zeros(12), atol=1e-6, rtol=0)
            continue
        ref = torch.cat([zs.mean(0), zs.max(0).values, zs.std(0, unbiased=False)])
        torch.testing.assert_close(got[i], ref, atol=1e-3, rtol=1e-3)


def test_directed_operators_average_parents_and_children():
    edges, ts, x = _toy()
    g = build_graph_bundle(edges, N)
    z = torch.arange(N, dtype=torch.float32).unsqueeze(1)
    parents_of_3 = [2, 0]                              # edges 2->3 and 0->3
    children_of_3 = [1]                                # edge 3->1
    assert torch.sparse.mm(g.a_in, z)[3].item() == np.mean(parents_of_3)
    assert torch.sparse.mm(g.a_out, z)[3].item() == np.mean(children_of_3)


def test_deterministic_under_fixed_seed():
    edges, ts, x = _toy()
    g = build_graph_bundle(edges, N)
    kw = dict(encoder="resmlp", fusion="node", propagation="adaptive_multiagg", directed=True, multiscale="node", head="mlp")
    a, b = _model(**kw)(x, g), _model(**kw)(x, g)
    torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_backward_runs_for_every_variant():
    edges, ts, x = _toy()
    g = build_graph_bundle(edges, N)
    y = torch.tensor([0, 1] * (N // 2))
    for kw in ALL_VARIANTS:
        m = _model(**kw).train()
        loss = nn.functional.cross_entropy(m(x, g), y)
        loss.backward()
        assert all(p.grad is not None for p in m.parameters() if p.requires_grad), kw
