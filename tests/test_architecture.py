"""
tests/test_architecture.py
--------------------------
Architecture (module-boundary) tests for the two-module layout (migration Phase 2).

Rules:
  * mode_a_elliptic/ may import shared/ (and third-party/stdlib), never mode_b_bitcoin/.
  * mode_b_bitcoin/  may import shared/ (and third-party/stdlib), never mode_a_elliptic/.
  * shared/          never imports either mode.
  * app/             statically imports neither mode (it dispatches via runpy at run time).
  * No package module imports legacy paths (src.*, root-level shims, train_hybrid_gnn,
    scripts, tests, dev_investigation, archive). Those exist only for backward compatibility.
  * Mode A contains no raw-UTXO concepts; Mode B references no Elliptic data files.
  * Compatibility shims contain no logic (no function or class definitions).

Static analysis only (AST); nothing is imported or executed.
"""

from __future__ import annotations

import ast
import pathlib
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
PACKAGES = ("mode_a_elliptic", "mode_b_bitcoin", "shared", "app")
FORBIDDEN = {
    "mode_a_elliptic": {"mode_b_bitcoin"},
    "mode_b_bitcoin": {"mode_a_elliptic"},
    "shared": {"mode_a_elliptic", "mode_b_bitcoin"},
    "app": {"mode_a_elliptic", "mode_b_bitcoin"},  # Phase 4: app dispatches via runpy at run time only
}
LEGACY = {
    "src", "tangle_heuristic_mapper", "dust_attack", "tangle_renderer", "hybrid_feature_extractor",
    "main", "generate_presentation_dataset", "train_hybrid_gnn", "elliptic_integration",
    "scripts", "tests", "dev_investigation", "archive", "test_project",
}
UTXO_IDENTIFIERS = {"input_addresses", "output_addresses", "DisjointSet", "Transaction"}
ELLIPTIC_DATA_MARKERS = ("elliptic_txs", "data/elliptic", "data/mode_a", "elliptic_bitcoin_dataset")


def _py_files(package: str):
    return sorted((ROOT / package).rglob("*.py"))


def _imported_modules(tree: ast.AST):
    """Yield (lineno, module) for static and constant-string dynamic imports."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node.lineno, alias.name
        elif isinstance(node, ast.ImportFrom):
            if node.level:  # relative import stays inside its own package
                continue
            if node.module:
                yield node.lineno, node.module
        elif isinstance(node, ast.Call):
            fn = node.func
            name = fn.attr if isinstance(fn, ast.Attribute) else fn.id if isinstance(fn, ast.Name) else ""
            if name in {"import_module", "__import__", "run_module"} and node.args:
                arg = node.args[0]
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    yield node.lineno, arg.value


def _rel(path: pathlib.Path) -> str:
    return path.relative_to(ROOT).as_posix()


class TestModuleBoundaries(unittest.TestCase):

    def test_packages_exist(self):
        for package in PACKAGES:
            self.assertTrue((ROOT / package / "__init__.py").is_file(), f"{package}/__init__.py missing")

    def test_no_forbidden_cross_mode_or_legacy_imports(self):
        violations = []
        for package in PACKAGES:
            for path in _py_files(package):
                tree = ast.parse(path.read_text(encoding="utf-8"))
                for lineno, module in _imported_modules(tree):
                    top = module.split(".")[0]
                    if top in FORBIDDEN[package]:
                        violations.append(f"{_rel(path)}:{lineno} imports {module} (cross-mode)")
                    elif top in LEGACY:
                        violations.append(f"{_rel(path)}:{lineno} imports {module} (legacy path)")
        self.assertEqual(violations, [], "Forbidden imports:\n" + "\n".join(violations))

    def test_mode_a_has_no_raw_utxo_concepts(self):
        hits = []
        for path in _py_files("mode_a_elliptic"):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                ident = node.id if isinstance(node, ast.Name) else node.attr if isinstance(node, ast.Attribute) else None
                if ident in UTXO_IDENTIFIERS:
                    hits.append(f"{_rel(path)}:{node.lineno} uses {ident}")
        self.assertEqual(hits, [], "Mode A must not use raw-UTXO concepts:\n" + "\n".join(hits))

    def test_mode_b_references_no_elliptic_data(self):
        hits = []
        for path in _py_files("mode_b_bitcoin"):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    low = node.value.lower()
                    hits += [f"{_rel(path)}:{node.lineno} contains {m!r}" for m in ELLIPTIC_DATA_MARKERS if m in low]
        self.assertEqual(hits, [], "Mode B must not reference Elliptic data:\n" + "\n".join(hits))

    def test_compatibility_shims_contain_no_logic(self):
        shims = []
        for path in sorted(ROOT.glob("*.py")) + sorted((ROOT / "src").glob("*.py")) + sorted((ROOT / "scripts").glob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            doc = ast.get_docstring(tree) or ""
            if doc.startswith("COMPATIBILITY SHIM"):
                shims.append(path)
                defs = [n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
                self.assertEqual(defs, [], f"shim {_rel(path)} defines {defs}")
        self.assertGreaterEqual(len(shims), 20, "expected the Phase 1 + Phase 2 compatibility shims")


if __name__ == "__main__":
    unittest.main()
