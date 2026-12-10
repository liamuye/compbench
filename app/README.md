---
title: CompBench Bulk Signature Auditor
emoji: 🧬
colorFrom: blue
colorTo: indigo
sdk: streamlit
sdk_version: "1.40.0"
app_file: app.py
pinned: false
license: mit
short_description: Audit bulk transcriptomic gene signatures for cellular-composition confounding and random-null calibration
---

# CompBench: Interactive Bulk Transcriptomic Signature Auditor

Public Hugging Face Spaces companion application for CompBench.

- Tab 1 (Quick Panel Auditor): Paste any 3–20 HGNC gene symbols and audit them against built-in cross-organ cohorts (Oral Periodontitis `GSE16134`, Intestinal Ulcerative Colitis `GSE87466` microarray and single-biopsy `GSE193677` Rectum RNA-seq subset [$n = 369$], Cutaneous Psoriasis `GSE13355` / `GSE121212`) with `marker_proxy`, precomputed `NNLS`, or precomputed `nu-SVR` single-cell composition baselines.
- Tab 2 (Custom Cohort Upload): Upload a bulk expression matrix CSV/TSV (`samples × genes`), sample metadata CSV/TSV (`sample_id,label,patient`), and compartment markers JSON to run Step-1 hygiene checks and a dual-track composition-adjusted random-null audit.
- Tab 3 (Cross-Organ Benchmark Explorer & CEL Overlap Lookup): Search all 72 curated published signatures across 3 tissues and inspect the `GSE10334`/`GSE16134` raw CEL deduplication and 2008 batch ledger.

> Note on online preset: To maintain responsive turnaround (< 15 s) on standard 2-vCPU Spaces hardware, online audits default to `B=200` matched random panels and `5×5` patient-clustered CV. For publication-grade `B=1,000–20,000` runs, use the local `compbench` CLI or Docker container.
