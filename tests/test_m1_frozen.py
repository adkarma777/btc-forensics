"""
tests/test_m1_frozen.py
-----------------------
Milestone M2: the M1 baseline run is frozen. Every file of outputs/mode_a/runs/m1_baseline_20261115/
must match docs/research/M1_RUN_MANIFEST.sha256 (recorded at the start of M2, before any M2 run), and
no file may be added or removed. The run directory is gitignored, so the test is skipped on machines
that do not have it.
"""

from __future__ import annotations

import hashlib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "outputs" / "mode_a" / "runs" / "m1_baseline_20261115"
MANIFEST = ROOT / "docs" / "research" / "M1_RUN_MANIFEST.sha256"


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class TestM1RunFrozen(unittest.TestCase):

    def test_m1_run_matches_manifest(self):
        if not RUN.is_dir():
            self.skipTest("M1 run directory not present (outputs/ is gitignored)")
        recorded = {}
        for line in MANIFEST.read_text(encoding="utf-8").splitlines():
            if line.strip():
                digest, name = line.split(None, 1)
                recorded[name.strip()] = digest
        present = {p.relative_to(RUN).as_posix() for p in RUN.rglob("*") if p.is_file()}
        self.assertEqual(present, set(recorded), "files were added to or removed from the frozen M1 run")
        for name, digest in recorded.items():
            self.assertEqual(_sha256(RUN / name), digest, f"frozen M1 file changed: {name}")


if __name__ == "__main__":
    unittest.main()
