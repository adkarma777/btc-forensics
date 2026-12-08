# VALIDITY NOTICE: E1–E6 checkpoints (run_20261103_121836)

**Status: HISTORICAL ARTIFACTS. SCIENTIFIC VALIDITY NOT ESTABLISHED. Do not report their metrics as test results.**

## What these files are (VERIFIED 2026-11-15)

- `E1_best.ckpt` … `E6_best.ckpt` were produced by `archive/dev_investigation/full_training.py` on the real Elliptic dataset. The stored `dataset_hash` `91a50dc868bd3d0788c45a632740a644` matches the MD5 of `data/elliptic_bitcoin_dataset/*.csv`.
- Each contains a `state_dict`, scaler mean and scale, config, `best_threshold`, `best_epoch` and the in-sample metrics. The pickles reference only `torch`, `numpy`, `collections` and `_codecs`; there are no project-class references.
- SHA-256 hashes: `docs/migration/phase0/checkpoints_manifest.sha256`.

## Why their metrics are invalid as test results

`full_training.py` defines train/val/test masks but never applies them:

- the training loss is computed over **all labeled nodes, including validation and test** (test labels were used for training);
- the model-selection F1 and the decision threshold are computed over all labeled nodes;
- the stored "test" metrics are computed over all labeled nodes: every checkpoint records `num_labeled_test = 46,564` (all labeled nodes), not the 16,670 labeled nodes in timesteps 35–49.

All runs ended at epoch 199–200, so early stopping never triggered. Model labels in the docs are also wrong: E2/E4 are `HybridGCN` with an incoming-only adjacency, not `DirectedHybridGCN`, and E2/E6 are single-encoder (`agg_dim = 0`).

Details: `docs/CLAUDE_PROJECT_UNDERSTANDING.md` §J (the audit predates the move; it describes the checkpoints at their original location `dev_investigation/training_runs/`); deferred bug RB-01 in `docs/RESEARCH_BUG_LOG.md`.

## Permitted uses

- Provenance and history of the project.
- Weight inspection, or as a loading and compatibility test fixture.

**Not permitted:** citing the stored F1, PR-AUC or ROC-AUC values as generalisation or test performance.
