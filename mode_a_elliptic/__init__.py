"""
mode_a_elliptic: Mode A, Elliptic AML graph machine learning (LR, RF, MLP, SparseGCN,
HybridGCN, DirectedHybridGCN; temporal train/val/test evaluation; explainability).

Mode A works on the Elliptic dataset only and has no raw-UTXO concepts.
Boundary rule (enforced by tests/test_architecture.py): may import shared/ only;
never mode_b_bitcoin or legacy modules.
"""
