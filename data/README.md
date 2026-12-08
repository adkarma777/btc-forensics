# data/: dataset provenance

Integrity: `data/MANIFEST.sha256` (SHA-256 of every file here plus `archive (1).zip`), recorded 2026-11-15.
Verify from the repo root with `grep -v '^#' data/MANIFEST.sha256 | sha256sum -c`.

| Path | Mode | Origin | Status |
|---|---|---|---|
| `elliptic_bitcoin_dataset/` | A | Kaggle Elliptic dataset; identical sizes to the contents of `archive (1).zip`. MD5 of the three files concatenated is `91a50dc868bd3d0788c45a632740a644` (matches the E1–E6 checkpoints) | **Real benchmark data.** Gitignored (≈697 MB). Location kept unchanged by decision (2026-11-15) |
| `ellipticpp/` | A (M9 only) | Elliptic++ (Elmougy & Liu, KDD 2023), official Google Drive folder linked from github.com/git-disl/EllipticPlusPlus, downloaded 2026-11-23: `AddrTx_edgelist.csv` (SHA-256 f5f903f7...), `TxAddr_edgelist.csv` (9f5afbdd...), `txs_classes.csv` (not used by M9). No licence is stated by the authors | **Real data** (address strings pass Base58Check; counts match Elliptic features 7 and 15 exactly). Gitignored. Elliptic++ labels and wallet features must never be used as inputs (RB-26, M9 pre-registration) |
| `mode_a/fixtures/elliptic_synthetic_1605/` | A (tests only) | Restored byte-for-byte on 2026-11-15 from git HEAD `2174024:data/elliptic/*.csv` (those were staged as deleted) | **SYNTHETIC fixture**: 1,605 nodes, 166 feature columns, txIds from 100001. Not the Elliptic dataset. It is the data behind `archive/historical_reports/reports/experimental_results.md` (moved there in migration Phase 5) |
| `mode_b/synthetic/btc_transactions.csv` | B | Restored from HEAD `2174024:btc_transactions.csv` (200 rows) | **Synthetic / not real Bitcoin data** (see below) |
| `mode_b/synthetic/btc_transactions_1000.csv` | B | Restored from HEAD `2174024:btc_transactions_1000.csv` (1,000 rows) | **Not real Bitcoin data** (see below). Origin otherwise UNKNOWN |
| `mode_b/synthetic/btc_presentation.csv`, `btc_presentation174.csv` | B | Restored from HEAD. Produced by `generate_presentation_dataset.py` (default output name `btc_presentation.csv`) | **Synthetic** |

## Evidence that the Mode B CSVs are not real Bitcoin transactions (VERIFIED 2026-11-15)

- **Address checksums.**
  - Legacy addresses fail Base58Check: 0/291 valid in `btc_transactions.csv`, 0/386 in `btc_transactions_1000.csv`, 0/279 in `btc_presentation174.csv`.
  - Bech32 addresses in `btc_transactions_1000.csv` fail the BIP-173/350 checksum: 0/2,965 valid.
  - The validators were checked against the genesis address and the BIP-173 test vector (both pass) and a one-character mutation (fails).
- **Shared IDs.** `btc_transactions.csv` and the generator output `btc_presentation.csv` have the same 200 `transaction_id` values, while their other columns differ.
- **Consequence.** Mode B has so far only been exercised on synthetic data. Any claim of results "on real BTC transaction data" is currently unsupported.

## Files deliberately left untouched

- The root `btc_transactions.csv` (112 bytes, a single line containing literal `\n` characters) is a **corrupted stub**. It is kept in place and unmodified. It is distinct from the HEAD version restored above.
- An older external copy of the repository exists at `C:\Users\advis\Desktop\btc-forensics-main (1)\` (not touched). Its `btc_transactions_1000.csv` is identical to HEAD; its `btc_presentation.csv` is an older, different version.
