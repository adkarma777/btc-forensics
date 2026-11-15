# Inventory of repository files with SHA‑256 hashes
# This script walks the project root (..), skips binary PDFs and large datasets,
# and writes a Markdown table to 'repo_inventory.md'.

import os, hashlib
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]  # project root
OUTPUT = ROOT / "dev_investigation" / "repo_inventory.md"

EXCLUDE_EXT = {".pdf", ".pt", ".pth", ".csv", ".npy", ".zip"}

lines = ["# Repository Inventory (SHA‑256)\n", "| Relative Path | SHA‑256 |
|---|---|\n"]

for dirpath, _, filenames in os.walk(ROOT):
    for fname in filenames:
        fpath = pathlib.Path(dirpath) / fname
        rel = fpath.relative_to(ROOT).as_posix()
        if fpath.suffix.lower() in EXCLUDE_EXT:
            # skip large binary / data files
            continue
        # compute hash
        h = hashlib.sha256()
        with open(fpath, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                h.update(chunk)
        lines.append(f"| {rel} | {h.hexdigest()} |\n")

OUTPUT.write_text("".join(lines))
print(f"Inventory written to {OUTPUT}")

