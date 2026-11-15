"""
mode_b_bitcoin: Mode B, rule-based raw Bitcoin UTXO forensics (heuristics, DSU address
clustering, sweep/peel/wash/dust indicators, 29-D features, D3.js visualization).

Mode B never uses Elliptic data or labels. Experimental, unvalidated GNN code lives in
mode_b_bitcoin.experimental. Boundary rule (enforced by tests/test_architecture.py):
may import shared/ only; never mode_a_elliptic or legacy modules.
"""
