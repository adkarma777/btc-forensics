# docs/: which document to trust

Added 2026-12-13 (closing RB-12). Several documents predate the leakage audit and the bug log. They are kept as records, but their numbers and claims must not be cited. When documents disagree, the **current** ones win.

## Current (cite these)

| Document | What it is |
|---|---|
| `research/MODE_A_RESULTS_DRAFT.md` | Source of truth for every Mode A result, M1–M13b, with the claims checklist (section 12) |
| `RESEARCH_BUG_LOG.md` | Every known research bug and its status |
| `BTxC_Forensix_Project_Report_revised.docx` / `.pdf` | Project report, up to M13b |
| `BTxC_Forensix_Project_Guide.pdf` | Plain-language guide (built by `generators/generate_project_guide_pdf.py` from saved stats files) |
| `presentation/BTxC_Forensix_Presentation.tex` | Beamer slides, up to M13b |
| `research/M*_PLAN.md`, `research/M1_INDEPENDENT_VERIFICATION_REPORT.md` | Milestone plans and the M1 audit |
| `migration/` | Architecture migration log and phase reports |

## Background (design descriptions, not results)

`mode_a/DATASET_AUDIT.md`, `mode_a/EXPERIMENT_PROTOCOL.md`, `mode_a/MODEL_ARCHITECTURE.md` and `mode_a/EXPLAINABILITY.md` describe the data, protocol, models and explanation tooling. Explanation reports are investigative leads, not evidence; the "court-admissible" label is withdrawn. Any metric in these files is superseded by the results draft.

## Superseded (historical records; do not cite)

| Document | Why |
|---|---|
| `overview/PRESENTATION_MASTER_GUIDE.md` | Pre-audit; presents synthetic Mode B numbers as real Bitcoin data (RB-13) and unvalidated GNN metrics (RB-01, RB-05). Has a banner |
| `overview/Hybrid_Graph_ML_Bitcoin_Forensics_Master_Guide.pdf` (`generators/generate_master_pdf.py`) | Pre-audit handbook; states a wrong split (t ≤ 34 training) and "zero leakage". The generator text was corrected, but the committed PDF was not rebuilt |
| `overview/BTxC_Forensix_Complete_Documentation.md` (`overview/create_complete_pdf.py`) | Pre-audit system description |
| `mode_b/TangleForensix_Documentation.md` / `.pdf` | Pre-audit Mode B description. The peeling-chain detector it describes was corrected on 2026-12-13 (now a value-linked walk of ≥ 3 hops, RB-07), and its data is synthetic (RB-13) |
| `BTxC_Forensix_Project_Report.pdf` | First report (2026-12-08), superseded by the revised report |
| `BTxC_Forensix_Diagrams.pdf` | Diagrams from the M5 stage (2026-11-17); the architecture figures still hold, the result panels do not include M6–M13 |
| `CLAUDE_PROJECT_UNDERSTANDING.md`, `ARCHITECTURE_MIGRATION_PLAN.md` | Discovery audit and migration plan; accurate for the code **as it was then** (old paths, bugs since fixed) |
| `../archive/historical_reports/` | Pre-audit reports (synthetic-fixture results, "0 failed tests", "court-admissible"; RB-02, RB-12) |
