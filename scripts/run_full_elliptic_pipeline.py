"""COMPATIBILITY SHIM - architecture migration Phase 5 (2026-11-15).

The legacy cross-mode pipeline moved to archive/run_full_elliptic_pipeline.py (git mv, unchanged).
It is scientifically INVALID (RB-03/RB-04: Elliptic edges treated as UTXO transactions) and kept
only for provenance. WARNING: its default --output-dir is the FROZEN legacy output/ directory;
running it with defaults overwrites the historical artifacts. Use --output-dir outputs/legacy_run/.
This file only keeps the old command `python scripts/run_full_elliptic_pipeline.py` working.
It contains no logic.
"""
import os
import runpy

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repository root
runpy.run_path(os.path.join(_ROOT, "archive", "run_full_elliptic_pipeline.py"), run_name="__main__")
