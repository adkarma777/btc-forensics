# Research Bugs Deferred During the Structural Migration

Per the migration rules, these are **recorded, not fixed**, during Phases 0–5. Evidence for each is in `docs/CLAUDE_PROJECT_UNDERSTANDING.md` (section noted). They are corrected later, in separately approved milestones.

| ID | Severity | Bug | Evidence | Found |
|---|---|---|---|---|
| RB-01 | CRITICAL | E1–E6 (`dev_investigation/full_training.py`) compute the loss, model selection, threshold and "test" metrics over **all** labeled nodes (test labels used in training) | Audit §J; every checkpoint has `num_labeled_test = 46,564` | Discovery |
| RB-02 | CRITICAL | `reports/experimental_results.md` reports synthetic-fixture results (346 test nodes) as the benchmark | Audit §J.3; fixture counts match exactly | Discovery |
| RB-03 | CRITICAL | `run_full_elliptic_pipeline.py` treats Elliptic edges as UTXO transactions; the 13 forensic columns are misaligned with nodes; 8 of 13 are constant | Audit §C, §E.2 | Discovery |
| RB-04 | HIGH | The same script: the ts ≤ 30 adjacency is used for all inference; unknown labels enter threshold selection; no test evaluation; predictions not exported; SparseGCN labelled "E4 HybridGCN" | Audit §G.2, §H.2 | Discovery |
| RB-05 | HIGH | Mode B GNN (`train_from_npz`) label = `risk_score > 0.15`, with `risk_score` also an input feature (circular); row-index split; SparseGCN labelled "Hybrid GCN" | Audit §G.3 | Discovery |
| RB-06 | HIGH | Production "Pure GCN" (93 features) vs HybridGCN (165) confounds features with architecture | Audit §G.1 | Discovery |
| RB-07 | MEDIUM | `detect_double_spending` checks duplicate addresses within one tx (not a double-spend); `detect_double_tagging` ignores its time window; the peeling implementation doesn't match its docstring (`PEELING_CHAIN_MIN_LEN` undefined) | Audit §I | Discovery |
| RB-08 | MEDIUM | Dimension constants and labels: `in_dim: 166`, "Local (94)", "Full (166)", external "179" | Audit §E.1 | Discovery |
| RB-09 | MEDIUM | Mode B features use whole-dataset (future-inclusive) DSU, peel, dust and double-tagging statistics | Audit §H.3 | Discovery |
| RB-10 | MEDIUM | No production-level leakage test for `run_all_baselines` | Audit §H.3, §K | Discovery |
| RB-11 | MEDIUM | Population std (ddof = 0); no checkpoints or provenance from `run_all_baselines` | Audit §G.1, §J.4 | Discovery |
| RB-12 | MEDIUM | Docs overclaim ("court-admissible", "0 failed tests", "strictly leakage-resistant") | Audit §M | Discovery |
| **RB-13** | **HIGH** | **All Mode B CSVs contain checksum-invalid Bitcoin addresses (0% valid Base58Check / Bech32), so they are synthetic, not "real BTC transaction data" as the code and docs state. `btc_transactions.csv` shares all 200 tx IDs with the generator's `btc_presentation.csv`** | `data/README.md` | **Phase 0** |
| RB-14 | LOW | The Mode B tests hard-code the root `btc_transactions.csv` (now a corrupted stub), so `test_mode_b_pipeline_execution` fails. This is a test-data *path* issue and will be repointed in Phase 3 (data isolation; a structural change, not a research fix). **RESOLVED in Phase 3:** the tests now use `data/mode_b/synthetic/btc_transactions.csv` and a temporary NPZ; both pass | `docs/migration/phase0/test_baseline_2026-11-15.txt` | Phase 0 |
| RB-15 | LOW | Mode B cluster IDs (and so the JSON/D3 cluster order) are **non-deterministic across runs**: `cluster_and_analyze` assigns IDs by iterating a Python `set` of addresses (string hash randomization). Flags, change addresses and cluster *membership* are deterministic; only the ID/order differ. Reproducible with `PYTHONHASHSEED=0` | `docs/migration/phase1/PHASE1_REPORT.md` §4 | Phase 1 |
| RB-16 | MEDIUM | `src/ablations.py` (now `mode_a_elliptic/ablations.py`) **cannot be imported**: it imports `train_eval_directed_sparse_gcn` from `baselines`, which does not exist. It fails identically at pre-move commit `ce1e5ca`, so it predates the migration. The ablation runner is therefore non-functional, and the ablation results cited in older docs cannot come from this code | `docs/migration/phase1/PHASE1_REPORT.md` §4 | Phase 1 |
| RB-17 | LOW | `generate_presentation_dataset.py` (now `mode_b_bitcoin/generate_presentation_dataset.py`) has no `__main__` guard: **importing it writes a CSV** (default `btc_presentation.csv` in the CWD). The behavior is unchanged by the migration | `docs/migration/phase1/PHASE1_REPORT.md` §4 | Phase 1 |
