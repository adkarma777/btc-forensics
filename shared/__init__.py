"""
shared: infrastructure genuinely reused by BOTH modes (seeding, metrics, LaTeX reporting,
sparse adjacency builders, generic GCN/MLP layers and losses).

Boundary rule (enforced by tests/test_architecture.py): shared/ never imports
mode_a_elliptic, mode_b_bitcoin or any legacy module (src, root-level shims).
"""
