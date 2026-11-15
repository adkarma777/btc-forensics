"""COMPATIBILITY SHIM - architecture migration Phase 1 (2026-11-15).

This module moved to mode_b_bitcoin/tangle_heuristic_mapper.py (git mv, content unchanged).
This file only keeps the old import path `tangle_heuristic_mapper` and the old command
`python tangle_heuristic_mapper.py` working. It contains no logic. Remove in Phase 5.
"""
import importlib
import os
import runpy
import sys

_ROOT = os.path.dirname(os.path.abspath(__file__))  # repository root
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

_TARGET = "mode_b_bitcoin.tangle_heuristic_mapper"

if __name__ == "__main__":
    runpy.run_module(_TARGET, run_name="__main__", alter_sys=True)
else:
    sys.modules[__name__] = importlib.import_module(_TARGET)
