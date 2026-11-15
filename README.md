# BTxC Forensix

**AI-powered Bitcoin forensics and leakage-resistant graph machine learning** (M.Tech thesis project).

One project, two independent modules:

| | **Mode A: Elliptic AML graph ML** (`mode_a_elliptic/`) | **Mode B: raw Bitcoin UTXO forensics** (`mode_b_bitcoin/`) |
|---|---|---|
| Task | Illicit / licit transaction classification | Rule-based forensic indicators and investigation dashboard |
| Data | Elliptic dataset: 203,769 txs, 234,355 edges (all intra-timestep), 49 timesteps, 165 features (93 local + 72 aggregated) | Raw tx CSV: `transaction_id, input_addresses, input_values, output_addresses, output_values` |
| Methods | LR, RF, Tabular MLP, SparseGCN, **HybridGCN** (dual encoder), DirectedHybridGCN; focal loss; temporal split (train 1–30 / val 31–34 / test 35–49); Integrated Gradients | Change-address heuristics (Alg. 1–3), DSU address clustering (Alg. 4), sweep, peeling, wash-trading, dust indicators, 29-D features, **D3.js** dashboard |
| Never uses | Raw UTXO data (addresses, values, outpoints) | Elliptic data or labels |

`shared/` holds only infrastructure that both modes use: seeding, metrics and threshold search, LaTeX/console reporting, sparse adjacency builders, generic GCN/MLP layers, focal loss. `app/` is the single entry point that selects a mode.

> **Research status. Read before citing anything.** No validated benchmark result exists in this repository yet. The E1–E6 checkpoints were trained with test labels (invalid as test results), and several older reports describe synthetic-fixture runs. The Mode B CSVs are synthetic. Details: `docs/CLAUDE_PROJECT_UNDERSTANDING.md` and `docs/RESEARCH_BUG_LOG.md`.

---

## Quick start

```bash
python -m pip install -r requirements.txt

python -m app.main                 # overview of both modes
python -m app.main mode-a          # list Mode A commands
python -m app.main mode-b          # list Mode B commands
```

### Mode A: Elliptic
Place the Kaggle Elliptic CSVs in `data/elliptic_bitcoin_dataset/`.

```bash
python -m app.main mode-a audit-data                              # dataset audit -> outputs/mode_a/
python -m app.main mode-a train --epochs 100 --seeds 42 123       # multi-seed benchmark (trains models; long)
python -m app.main mode-a integrate --help                        # benchmark + per-tx predictions/explanations
python -m app.main mode-a verify-leakage                          # adversarial leakage suite (synthetic data)
```
`mode-a ablate` is listed but **currently broken** (RB-16).

### Mode B: raw Bitcoin forensics
```bash
python -m app.main mode-b analyze --input data/mode_b/synthetic/btc_transactions.csv
#   -> outputs/mode_b/btc_results.json, btc_btxc_forensix.html (D3.js), hybrid_features.csv, hybrid_graph.npz
python -m app.main mode-b render --input outputs/mode_b/btc_results.json --output outputs/mode_b/dashboard.html
python -m app.main mode-b train-npz --npz outputs/mode_b/hybrid_graph.npz     # EXPERIMENTAL, not validated (RB-05)
```

### Tests
```bash
python -m pytest -q     # unit, leakage, architecture-boundary, path-isolation and CLI tests
```

---

## Repository layout

```
app/main.py                 unified CLI: python -m app.main {mode-a,mode-b} <command>
mode_a_elliptic/            Mode A (imports shared/ only)
  config.py, configs/default.yaml   typed config + YAML (dataset paths, split, model, outputs/mode_a)
  data_loader.py            165-feature loader; labels 1->1 illicit, 2->0 licit, unknown->-1
  temporal_split.py         chronological masks; StandardScaler fitted on train-period nodes only
  graph_builder.py          filter_temporal_edges (timestep restriction)
  models.py                 HybridGCN, DirectedHybridGCN (93 local / 72 aggregated encoders)
  baselines.py              multi-seed benchmark runner (LR, RF, MLP, GCN, Hybrid, Directed Hybrid)
  train.py                  Mode A training CLI;  elliptic_integration.py, ablations.py, explain.py
  audit_dataset.py, verify_adversarial_leakage.py, verify_deep_acceptance.py
  tests/
mode_b_bitcoin/             Mode B (imports shared/ only)
  tangle_heuristic_mapper.py  Alg. 1-4, DSU, sweep, peel, wash, double-spend proxy, CSV loader
  dust_attack.py            dust attack / dust linkage
  hybrid_feature_extractor.py, feature_extractor.py   29-D features (+ feature dictionary)
  tangle_renderer.py        D3.js dashboard;  main.py  full pipeline
  generate_presentation_dataset.py   synthetic demo data
  experimental/train_npz.py EXPERIMENTAL GNN on the heuristic tensor (not validated)
  tests/
shared/                     evaluate.py, models.py (generic layers, FocalLoss), graph_builder.py, reporting.py, seeding.py
tests/                      test_architecture.py, test_paths.py, test_app_cli.py
data/                       elliptic_bitcoin_dataset/ (gitignored), mode_a/fixtures/ (synthetic), mode_b/synthetic/
                            README.md (provenance), MANIFEST.sha256
checkpoints/mode_a/historical/run_20261103_121836/   E1-E6 (historical; see VALIDITY.md)
outputs/mode_a/, outputs/mode_b/   all new results (gitignored)
output/                     FROZEN legacy artifacts (gitignored; never written; SHA-256 checked by tests)
docs/                       overview/, mode_a/, mode_b/, generators/, migration/, RESEARCH_BUG_LOG.md
archive/                    preserved inactive material (see archive/README.md)
```

**Legacy commands still work** through logic-free compatibility shims at the old paths (`main.py`, `train_hybrid_gnn.py`, `elliptic_integration.py`, `tangle_*.py`, `src/*.py`, `scripts/*.py`), e.g. `python train_hybrid_gnn.py --elliptic …`. New code should import `mode_a_elliptic.*`, `mode_b_bitcoin.*` and `shared.*`.

---

## Methodological invariants (Mode A)

1. Chronological split: train 1–30, validation 31–34 (model selection and threshold only), test 35–49 at a fixed threshold.
2. The scaler is fitted on training-period nodes only.
3. LayerNorm, never full-graph BatchNorm.
4. Exactly 165 numerical features (columns 0–1 are `txId` and `timestep`).
5. Unknown labels (−1) never enter the loss, metrics or threshold selection.
6. Every Elliptic edge connects two nodes of the same timestep, so message passing never crosses timesteps. Same-timestep lookahead within a ~2-week window remains a dataset limitation.

---

## Documentation

- **Discovery audit (start here):** `docs/CLAUDE_PROJECT_UNDERSTANDING.md`
- **Open research issues:** `docs/RESEARCH_BUG_LOG.md`
- **Architecture and migration:** `docs/ARCHITECTURE_MIGRATION_PLAN.md`, `docs/migration/MIGRATION_LOG.md`
- **Mode A method notes:** `docs/mode_a/` (written before the audit; check against the bug log)
- **Mode B notes:** `docs/mode_b/`
- **Presentation and overview:** `docs/overview/`
- **Data provenance:** `data/README.md`

**Caution.** `docs/generators/generate_execution_gnn_pdf.py` writes its PDF into `output/` when run. `archive/run_full_elliptic_pipeline.py` overwrites `output/` with its defaults. Never run `archive/quarantine/cleanup_artifacts.py`.
