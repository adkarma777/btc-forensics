# BTxC Forensix

**Explainable, leakage-resistant graph learning for Bitcoin transaction forensics** (M.Tech thesis project, Department of Information Technology, IIIT Allahabad).

The project has two independent modules plus shared infrastructure:

| | **Mode A: Elliptic AML graph ML** (`mode_a_elliptic/`) | **Mode B: raw Bitcoin UTXO forensics** (`mode_b_bitcoin/`) |
|---|---|---|
| Task | Illicit / licit transaction classification | Rule-based forensic indicators and an interactive investigation dashboard |
| Data | Elliptic dataset: 203,769 txs, 234,355 edges (all within one timestep), 49 timesteps, 165 features (93 local + 72 aggregated) | Raw transaction CSV: `transaction_id, input_addresses, input_values, output_addresses, output_values` |
| Methods | LR, RF, MLP, SparseGCN, **HybridGCN** (dual encoder), DirectedHybridGCN, gradient boosting; focal loss; temporal split; Integrated Gradients | Change-address heuristics (Alg. 1–3), DSU address clustering (Alg. 4), sweep, peeling-chain, wash-trading, dust and double-spend indicators, 29-D features, **D3.js** dashboard |
| Never uses | Raw UTXO data (except the M9–M11 address extensions, see below) | Elliptic data or labels |

- `shared/` holds only infrastructure that both modes use: seeding, metrics and threshold search, reporting, sparse adjacency, generic GCN/MLP layers, FocalLoss.
- `app/main.py` is the single CLI that selects a mode.

> **Research status: read before citing.** The Elliptic features contain look-ahead address aggregates (Šafář et al., 2026), so results on the full 165 features are not leakage-free estimates. The E1–E6 checkpoints in `checkpoints/mode_a/historical/` were trained with test labels and are invalid as test results. The Mode B CSVs in `data/mode_b/synthetic/` are synthetic. Bug log: `docs/RESEARCH_BUG_LOG.md`; which documents are current: `docs/README.md`.

---

## Quick start

```bash
python -m pip install -r requirements.txt   # Python 3.12; numpy, pandas, scikit-learn, torch, PyYAML

python -m app.main            # overview of both modes
python -m app.main mode-a     # list Mode A commands
python -m app.main mode-b     # list Mode B commands
python -m pytest -q           # unit, leakage, architecture-boundary, path-isolation and CLI tests
```

### Mode A: Elliptic

Place the Kaggle Elliptic CSVs in `data/elliptic_bitcoin_dataset/`.

```bash
python -m app.main mode-a audit-data                          # dataset audit -> outputs/mode_a/
python -m app.main mode-a train --epochs 100 --seeds 42 123   # multi-seed benchmark (long-running)
python -m app.main mode-a verify-leakage                      # adversarial leakage suite (synthetic data)
```

`python -m app.main mode-a ablate` runs exploratory feature/graph ablations at untuned M1 defaults (repaired 2026-12-13, RB-16); its numbers are not benchmark results.

### Mode B: raw Bitcoin forensics

```bash
python -m app.main mode-b analyze --input data/mode_b/synthetic/btc_transactions.csv
#   -> outputs/mode_b/btc_results.json
#      outputs/mode_b/btc_btxc_forensix.html   (open in a browser; no server needed)
#      outputs/mode_b/hybrid_features.csv, hybrid_graph.npz
python -m app.main mode-b render --input outputs/mode_b/btc_results.json --output outputs/mode_b/dashboard.html
python -m app.main mode-b train-npz --npz outputs/mode_b/hybrid_graph.npz   # EXPERIMENTAL, not validated (RB-05)
```

---

## Mode A: HybridGCN architecture

1. **Split the input.** The 165 features are split into 93 local features (the transaction itself) and 72 aggregated features (neighbourhood statistics).
2. **Encode each group.** Each group has its own encoder: `Linear → d`, `LayerNorm`, `ReLU`, `Dropout`.
3. **Fuse.** The two encodings are concatenated (`2d`), passed through a fusion layer (`Linear 2d → d`), and the local encoding is added back as a residual.
4. **Pass messages over the graph.** Two GCN layers use the normalised adjacency `Â = D̃^-1/2 (A + I) D̃^-1/2`, with a skip connection between them to limit over-smoothing.
5. **Classify.** A `Linear d → 2` head with softmax gives P(illicit). A transaction is flagged when P(illicit) ≥ T\*, where T\* is fixed on validation only.

The tuned M2 model has d = 32 and 9,922 parameters. It uses LayerNorm throughout, because full-graph BatchNorm would leak statistics from future nodes.

### Methodological invariants

1. **Chronological split:** train on timesteps 1–30; validate on 31–34 (hyperparameters and threshold only); test on 35–49 at the fixed threshold.
2. `StandardScaler` is fitted on training-period nodes only.
3. LayerNorm, never full-graph BatchNorm.
4. Exactly 165 numerical inputs for the main benchmark; `txId` and `timestep` are never inputs. Extensions that add features (M3, M8–M11) are pre-registered, leakage-tested and reported separately.
5. Unknown labels (−1) never enter the loss, metrics or threshold selection.

### Milestones and leakage-screened results

Each milestone is pre-registered and locked in git before any test metric is computed (`mode_a_elliptic/m2/` … `m11/`).

| Experiment | Inputs | Test PR-AUC (illicit) |
|---|---|---|
| RF, published features | all 165 Elliptic features (contain look-ahead aggregates) | 0.79 |
| M9, RF | screened set C51 (look-ahead columns removed) | 0.60 |
| M9, RF + causal address features | C51 + 16 address heuristics (Elliptic++ edge lists) | 0.65 |
| M10, gradient boosting | C51 + 5 address flags + within-timestep neighbour aggregates | 0.69 |
| M11, + causal address taint | M10 inputs + label-derived taint (reads only past labels, never test labels) | **0.72** |

---

## Mode B: heuristic mapper

`mode_b_bitcoin/tangle_heuristic_mapper.py` implements:

- **Algorithm 1: excess-input filter.** `n > 1, m = 2, V_O < I_min`
- **Algorithm 2: large-value examiner.** `(O_max − O_others) / O_max > t`
- **Algorithm 3: first-time recipient.** `o' ∉ H ∧ o' ∉ I ∧ unique`
- **Algorithm 4: address clustering.** Disjoint Set Union with path compression. It merges addresses on common-input ownership and on detected change addresses.
- **Indicators:** `sweep`, `wash_trading` (post-clustering, uses `FindRoot`), `peeling_chain` (multi-hop chain detection, not single-tx shape), `dust_attack` / `dust_linkage` (`dust_attack.py`), and a double-spend proxy.

DAG edges come from UTXO flow: each input address is linked to the most recent earlier transaction that produced it, with at most 2 parents. Before the heuristics run, `unknown` addresses, `fee_*` placeholders and zero-value outputs are stripped.

### Heuristic corrections (vs. the original IOTA-derived rules)

The original rules were written for IOTA multi-output norms and gave many false positives on Bitcoin. The flag counts below come from a 200-transaction real Bitcoin sample used during development. That sample is not in the repository, so the counts cannot be reproduced from the bundled synthetic data.

| Fix | Change | Why | Effect (200 BTC txs) |
|---|---|---|---|
| 1. `is_wash_trading` | requires `len(outputs) >= 2` | A one-output self-send (a consolidation) trivially resolves to the sender's own cluster | wash_trading 58 → 19 |
| 2. `detect_wash_trading_pass` | skips transactions already flagged `sweep` | A sweep satisfies the wash predicate by construction; `sweep` is the more precise label | 13 double flags → 0 |
| 3. `large_value_examiner` | returns `(0, "")` if O_max is an input address | Address reuse gives no new change-address evidence | LVE 97 → 56 |
| 4. `_strip_placeholders` | drops outputs with `value == 0` | OP_RETURN / unspendable outputs inflate the input/output counts of Alg. 1–2 | — |

| Flag | Original | Corrected |
|---|---|---|
| `normal` | 45 | 78 |
| `sweep` | 17 | 17 |
| `wash_trading` | 58 | 19 |
| `excess_input_filter` | 12 | 12 |
| `large_value_examiner` | 97 | 56 |
| `first_time_recipient` | 61 | 61 |

On that sample (778 addresses), 411 of 520 clusters were singletons. Bitcoin addresses are normally single-use, so most recipients have no co-spend evidence within a 200-transaction window.

### Interactive dashboard (`tangle_renderer.py`)

The dashboard is a single self-contained D3.js v7 HTML file.

- **Transaction view:**
  - hover tooltips
  - flag-filter checkboxes (All / None)
  - address search
  - click-to-highlight neighbours
  - ID-range filter
  - live "Showing X / Y" count
- **Cluster view:**
  - hover tooltips
  - neighbour highlight
  - "Show fund flow" edges between clusters
  - ID-range filter
- **Both views:**
  - `+` / `−` zoom
  - `⊡` zoom-to-fit
  - `Esc` clears selection, search and highlights

### Schemas

**Input CSV**

| column | description |
|---|---|
| `transaction_id` | transaction hash |
| `input_addresses` / `input_values` | `;`-separated addresses / satoshi values |
| `output_addresses` / `output_values` | `;`-separated addresses / satoshi values |

**`outputs/mode_b/btc_results.json`**

```jsonc
{
  "transactions": [
    {
      "id": 17,
      "parents": [16, 14],
      "inputs":  [{"addr": "...", "val": 4321}],
      "outputs": [{"addr": "...", "val": 87}],
      "flags": ["excess_input_filter"],
      "change_address": "...",
      "detected_by": "excess_input_filter"
    }
  ],
  "clusters": [{ "id": 0, "addresses": ["...", "..."] }]
}
```

---

## Repository layout

```
app/main.py              unified CLI: python -m app.main {mode-a,mode-b} <command>
mode_a_elliptic/         data_loader, temporal_split, graph_builder, models (HybridGCN, DirectedHybridGCN),
                         baselines, train, explain, leakage verifiers, m2/ … m11/ milestones, tests/
mode_b_bitcoin/          tangle_heuristic_mapper, dust_attack, feature extractors, tangle_renderer (D3.js),
                         main (full pipeline), experimental/train_npz (not validated), tests/
shared/                  evaluate, models (generic layers, FocalLoss), graph_builder, reporting, seeding
tests/                   architecture boundaries, path isolation, CLI
data/                    elliptic_bitcoin_dataset/ (gitignored), ellipticpp/ (gitignored), synthetic fixtures
checkpoints/mode_a/historical/   E1–E6 (invalid as test results; see VALIDITY.md)
outputs/mode_a/, outputs/mode_b/ all new results (gitignored)
output/                  FROZEN legacy artifacts (never written; SHA-256 checked by tests)
docs/                    report, guide, presentations, method notes, RESEARCH_BUG_LOG.md
archive/                 preserved inactive material (never imported)
```

Module rules: each mode imports only `shared/`, and `shared/` and `app/` import neither mode (enforced by `tests/test_architecture.py`). Legacy commands (`python main.py`, `python train_hybrid_gnn.py --elliptic`, `python tangle_heuristic_mapper.py …`) still work through compatibility shims.

**Caution.** `docs/generators/generate_execution_gnn_pdf.py` writes its PDF into `output/` when run, and `archive/run_full_elliptic_pipeline.py` overwrites `output/` with its defaults. Never run `archive/quarantine/cleanup_artifacts.py`.

---

## Documentation

- Discovery audit: `docs/CLAUDE_PROJECT_UNDERSTANDING.md`
- Open research issues: `docs/RESEARCH_BUG_LOG.md`
- Project report and guide: `docs/BTxC_Forensix_Project_Report_revised.pdf`, `docs/BTxC_Forensix_Project_Guide.pdf`
- Presentations: `docs/presentation/`
- Architecture and migration: `docs/ARCHITECTURE_MIGRATION_PLAN.md`, `docs/migration/MIGRATION_LOG.md`
- Data provenance: `data/README.md`
