"""
tests/test_paths.py
-------------------
Data and artifact isolation tests (migration Phase 3).

  * No active code writes to (or defaults to) the frozen legacy `output/` or `experiments/` dirs.
  * Mode A output paths live under outputs/mode_a/, Mode B under outputs/mode_b/; shared/ has none.
  * Default data inputs resolve (Mode A config -> Elliptic CSVs; Mode B default CSV).
  * Historical E1-E6 checkpoints are present at checkpoints/mode_a/historical/, byte-identical
    to the Phase 0 manifest, and load strictly into the current model classes.
  * The frozen legacy output/ and the data files match their recorded SHA-256 manifests.

Path checks are static (AST); the checkpoint test loads weights with torch but runs no training.
"""

from __future__ import annotations

import ast
import hashlib
import os
import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SCOPES = {
    "mode_a_elliptic": sorted((ROOT / "mode_a_elliptic").rglob("*.py")),
    "mode_b_bitcoin": sorted((ROOT / "mode_b_bitcoin").rglob("*.py")),
    "shared": sorted((ROOT / "shared").rglob("*.py")),
    "legacy_cli": [ROOT / "train_hybrid_gnn.py"],
}
YAML = ROOT / "mode_a_elliptic" / "configs" / "default.yaml"
CKPT_DIR = ROOT / "checkpoints" / "mode_a" / "historical" / "run_20261103_121836"
OLD_CKPT_PREFIX = "dev_investigation/training_runs/run_20261103_121836/"


def _strings(path: pathlib.Path):
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            yield node.lineno, node.value


def _sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _manifest(rel: str):
    for line in (ROOT / rel).read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            digest, name = line.split(None, 1)
            yield digest, name.lstrip("*").strip()


class TestOutputPathIsolation(unittest.TestCase):

    def test_no_legacy_output_or_experiments_paths(self):
        hits = []
        for scope, files in SCOPES.items():
            for p in files:
                for lineno, s in _strings(p):
                    if s == "output" or s.startswith(("output/", "experiments/")) or s == "experiments":
                        hits.append(f"{p.relative_to(ROOT).as_posix()}:{lineno} {s!r}")
        yaml_text = YAML.read_text(encoding="utf-8")
        for bad in ('"output"', '"output/', '"experiments'):
            if bad in yaml_text:
                hits.append(f"{YAML.relative_to(ROOT).as_posix()} contains {bad}")
        self.assertEqual(hits, [], "Legacy output paths still referenced:\n" + "\n".join(hits))

    def test_outputs_are_namespaced_per_mode(self):
        allowed = {"mode_a_elliptic": ("outputs/mode_a",), "mode_b_bitcoin": ("outputs/mode_b",),
                   "shared": (), "legacy_cli": ("outputs/mode_a", "outputs/mode_b")}
        hits = []
        for scope, files in SCOPES.items():
            for p in files:
                for lineno, s in _strings(p):
                    if s.startswith("outputs/") and not s.startswith(allowed[scope]):
                        hits.append(f"{p.relative_to(ROOT).as_posix()}:{lineno} {s!r} (scope {scope})")
                    if scope == "mode_a_elliptic" and s.startswith("data/mode_b"):
                        hits.append(f"{p.relative_to(ROOT).as_posix()}:{lineno} {s!r} (Mode A -> Mode B data)")
        self.assertEqual(hits, [], "\n".join(hits))


class TestDataPathsResolve(unittest.TestCase):

    def test_mode_a_config_dataset_files_resolve(self):
        from mode_a_elliptic.config import AppConfig
        from mode_a_elliptic.data_loader import resolve_elliptic_path
        cfg = AppConfig.from_yaml(str(YAML))
        paths = [cfg.dataset.features_csv, cfg.dataset.classes_csv, cfg.dataset.edgelist_csv]
        if not all(os.path.exists(ROOT / resolve_elliptic_path(p)) for p in paths):
            self.skipTest("Elliptic dataset not present (gitignored, large); see data/README.md")
        for p in paths:
            self.assertTrue(p.startswith("data/elliptic_bitcoin_dataset/"), p)

    def test_mode_b_default_input_exists(self):
        import mode_b_bitcoin.main as mb
        self.assertTrue(mb.DEFAULT_INPUT.startswith("data/mode_b/"), mb.DEFAULT_INPUT)
        self.assertTrue((ROOT / mb.DEFAULT_INPUT).is_file(), mb.DEFAULT_INPUT)


class TestHistoricalArtifacts(unittest.TestCase):

    def test_checkpoints_relocated_unchanged_and_loadable(self):
        import torch
        from mode_a_elliptic.models import HybridGCN
        from shared.models import TabularMLP
        self.assertTrue((CKPT_DIR / "VALIDITY.md").is_file(), "VALIDITY.md must accompany the checkpoints")
        recorded = {name: digest for digest, name in _manifest("docs/migration/phase0/checkpoints_manifest.sha256")}
        builders = {"E1": lambda: TabularMLP(93, 64, 2, 0.2), "E2": lambda: HybridGCN(93, 93, 64, 2, 0.2),
                    "E3": lambda: TabularMLP(165, 64, 2, 0.2), "E4": lambda: HybridGCN(165, 93, 64, 2, 0.2),
                    "E5": lambda: HybridGCN(165, 93, 64, 2, 0.2), "E6": lambda: HybridGCN(93, 93, 64, 2, 0.2)}
        for exp, build in builders.items():
            path = CKPT_DIR / f"{exp}_best.ckpt"
            self.assertEqual(_sha256(path), recorded[OLD_CKPT_PREFIX + path.name], f"{path.name} changed")
            ckpt = torch.load(path, weights_only=False, map_location="cpu")
            build().load_state_dict(ckpt["state_dict"], strict=True)

    def test_frozen_legacy_output_unchanged(self):
        entries = list(_manifest("docs/migration/phase0/output_manifest.sha256"))
        present = [(d, n) for d, n in entries if (ROOT / n).exists()]
        if not present:
            self.skipTest("legacy output/ not present (gitignored)")
        for digest, name in present:
            self.assertEqual(_sha256(ROOT / name), digest, f"frozen legacy artifact changed: {name}")

    def test_data_files_match_manifest(self):
        checked = 0
        for digest, name in _manifest("data/MANIFEST.sha256"):
            p = ROOT / name
            if p.exists():
                self.assertEqual(_sha256(p), digest, f"data file changed: {name}")
                checked += 1
        self.assertGreater(checked, 0)


if __name__ == "__main__":
    unittest.main()
