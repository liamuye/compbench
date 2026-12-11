# CompBench

An open-source Python toolkit and benchmarking suite for auditing cellular-composition confounding, archive hygiene, and random-null calibration in bulk transcriptomic signatures using independent single-cell references.

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776ab.svg)](pyproject.toml)
[![Tests: 26 pytest checks](https://img.shields.io/badge/pytest-26%20passed-059669.svg)](tests/)

CompBench provides an installable Python package (`compbench==1.0.0`), a five-command CLI (`hygiene`, `deconv`/`baseline`, `benchmark`/`audit`, `report`, `demo`), a `Dockerfile`, self-contained offline HTML reports, a static GitHub Pages 72-panel portal (`docs/`), and a Streamlit web application (`app/`). It quantifies incremental predictive gain (pre-specified primary $\Delta\text{logLoss}$) and competitive ranking relative to single-cell composition proxies, specified evaluators, and dual-track random gene-set controls.

---

## Core Modules

1. **Cohort hygiene (`compbench hygiene`)**: uncompressed raw Affymetrix CEL whole-file MD5 matching across GEO accessions, pairwise Pearson duplicate fingerprinting ($r \ge 0.999$) within and across cohorts, batch-to-label Fisher/$\chi^2$ checks with single-class batch alerts, and patient-clustered cross-validation enforcement.
2. **Single-cell composition baselines (`compbench deconv` / `baseline`)**: ingests backed `.h5ad` AnnData atlases, precomputed linear CP10K signature matrices, curated marker lists, or external proportion tables (`--external-props` / `--proportions`); supports `marker_proxy` (default), dampened inverse-mean row-weighted linear-scale `nnls`, CIBERSORT-style global-*z* linear `nu_svr`, and built-in Empirical Bayes S-mode cross-platform location alignment (`--s-mode` / `nnls_smode` / `nu_svr_smode`, label-free ComBat `mean_only=True` shift into synthetic scRNA pseudo-bulk space with thread-safe multi-core `NuSVR`), decoupling `nnls`/`nu_svr` signature selection (`max_sig_genes=500`) from `ref_markers` and enforcing strict exact-symbol target-gene exclusion (assuming upstream HGNC canonicalization; raising `ValueError` if exclusion depletes markers, signature genes, or background pools).
3. **Evaluators and dual-track random nulls (`compbench benchmark` / `audit`)**: supports `equal_weight_l2`, gene-level `multivariate_l2`, `random_forest`, and zero-refit frozen cross-platform transfer (`run_frozen_external_transfer`) paired with **Track 1** (`unmatched` random null) and **Track 2** (`fixed` and zero-external-label `frozen_discovery` via `--discovery-abs-t`) |*t*|-matched random nulls, plus diagnostic fold-varying modes (`frozen_discovery_redraw`, `fold_adaptive`, `per_fold_redraw`), vectorized via BLAS `numpy.matmul` with deterministic multiprocessing (`--n-jobs`).
4. **Statistical inference and offline reporting (`compbench report`)**: pre-specified primary $\Delta\text{logLoss}$ (`positive_primary`), secondary $\Delta\text{AUC}$ with joint BH FDR (`q_joint_dll`, `q_joint_dauc`), both patient-clustered fixed-OOF bootstrap 95% CIs (`--ci-method fixed_oof`, strictly gating missing/`NaN` CIs) and Nadeau–Bengio training-overlap-corrected repeated-$K$-fold CV 95% intervals (`--ci-method nadeau_bengio`), exact Clopper–Pearson bounds, `sigQC`-style standalone metrics, and offline HTML reports with zero external CDN dependencies.

---

## Three-Tissue, 72-Signature Dual-Track Validation Summary (Primary $\Delta\text{logLoss}$)

External RNA-seq evidence derives from two independent GEO cohorts (`GSE193677`, including its nested single-site Rectum subset, and `GSE121212`). Deconvolution baselines (`marker_proxy`, `nnls`, `nu_svr`) were compared marginally under `equal_weight_l2`, and evaluators (`equal_weight_l2`, `multivariate_l2`, `random_forest`) were compared marginally under 5D `marker_proxy`.

| Tissue & Evaluation Cohort | Regime (Platform) | Panels | `sigQC`-style QC | Median Blind 5D Proxy AUC | Track 1 `unmatched` | Track 2 `fixed` | Zero-Label `frozen_discovery` | `nnls` / `nu_svr` (T2 Fixed) | `MV-L2` / `RF` (T2 Fixed) | `per_fold_redraw` Positives (SD Collapse) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Oral `GSE16134` | In-cohort (Array) | 42 | 38/42 (90.5%) | 0.9315 | 12/42 | 1/42 (`P38`) | N/A | 3/42 / 5/42 | 1/42 / 2/42 | 13/42 (5.89×) |
| Intestinal UC `GSE87466` | In-cohort (Array) | 20 | 20/20 (100%) | 0.9897 | 13/20 | 5/20 | N/A | 8/20 / 9/20 | 2/20 / 9/20 | 13/20 (6.61×) |
| Intestinal UC `GSE193677` Colon | External (RNA-seq) | 20 | 12/20 (60.0%) | 0.8523 | 14/20 | **0/20** | **0/20** | **0/20 / 0/20** | **0/20 / 0/20** | 4/20 (7.59×) |
| Intestinal UC `GSE193677` Rectum (Nested) | External (RNA-seq) | 20 | 15/20 (75.0%) | 0.8881 | 11/20 | **0/20** | **0/20** | **0/20 / 0/20** | **0/20 / 0/20** | 3/20 (7.06×) |
| Skin Psoriasis `GSE13355` | In-cohort (Array) | 10 | 10/10 (100%) | 1.0000 | 8/10 | 1/10 (`PS01`) | N/A | 4/10 / 5/10 | 3/10 / 5/10 | 7/10 (4.97×) |
| Skin Psoriasis `GSE121212` | External (RNA-seq) | 10 | 10/10 (100%) | 0.9992 | 1/10 | **0/10** | **0/10** | **0/10 / 0/10** | **0/10 / 0/10** | 1/10 (5.27×) |

Real biological positive controls (`experiments/05b_real_positive_controls.py`, `results/real_positive_controls.csv`) and cross-platform / CI-calibration checks (`experiments/10c_smode_oral_ext_and_ci_calibration.py`, `results/stage04_*.csv`):
- **Control A (`GSE193677` biological sex, $N = 633$, 467 patients)**: `POS_SEX_5G` passes **both Track 1 and Track 2** (*q* = 0.0030, AUC = 1.0000 over 5D base AUC = 0.4977); `REF_COMMON_5G` and `REF_NO_B2M_4G` fail all tracks.
- **Control B (`GSE121212` PSO vs. AD, complete $N = 55$ [28 PSO vs. 27 AD] & $N = 49$ sensitivity)**: `POS_IL17_IL13_6G` passes **Track 1 (`unmatched`)** under both `equal_weight_l2` (*q* = 0.0030) and `multivariate_l2` (*q* = 0.0150) (AUC = 0.9718–0.9748 over 5D base AUC = 0.8773), while failing Track 2 top-|*t*| competition; `REF_COMMON_5G` and `REF_NO_B2M_4G` fail all tracks.
- **Oral external bulk RNA-seq frozen transfer (`GSE173078` $n = 24$, `GSE223924` $n = 20$, cohort-standardized pooled $N = 44$)**: zero-refit transfer of all 42 discovery `GSE16134` oral panels yielded **0/42** Track 1 and **0/42** Track 2 positives on primary pooled $N = 44$ `marker_proxy` (base AUC = 0.8264) and **0/42** rank-invariant $\Delta\text{AUC}$ Track 2 positives across all 12 cohort × engine combinations (with discovery survivor `P38` and retracted `P06` failing all 12/12 runs).
- **Empirical Bayes S-mode (`nnls_smode`, `nu_svr_smode`) & Nadeau–Bengio CIs (`ci_method="nadeau_bengio"`)**: `nu_svr_smode` raised external RNA-seq composition baseline AUCs across UC Colon (0.8155), Rectum (0.8621), Skin (0.9883), `GSE173078` (0.7847), and `GSE223924` (0.9400) while keeping external UC/Skin Track 2 strictly **0/20, 0/20, 0/10**; 600 fixed-biology trials verified that `nadeau_bengio` restores unconditional own-biology coverage from 84.7%/86.7% to **100.0%/99.7%** (null/alternative) with invariant real-cohort Track 2 and positive-control verdicts.

---

## Installation

### Local Python Installation (Python ≥ 3.10)

```bash
pip install -e .
# Optional extras for backed .h5ad streaming, Streamlit app, and tests:
pip install -e ".[all]"
```

### Docker Container

```bash
docker build -t compbench:1.0.0 .
docker run --rm -v "$(pwd)/demo_out:/out" compbench:1.0.0 demo --outdir /out
```

---

## Quickstart CLI Usage

All subcommands below match `src/compbench/cli.py` (`benchmark` and `audit` are interchangeable aliases; `deconv` and `baseline` are interchangeable aliases). CSV/TSV expression tables default to `samples × genes` (first column = sample IDs, column headers = HGNC gene symbols); pass `--transpose` for `genes × samples` matrices:

```bash
# 1. Run built-in synthetic end-to-end demo (produces audit_report.html)
compbench demo --outdir results/demo_run

# 2. Step-1 cohort hygiene check (matrix duplicates, batch confounding, patient nesting)
compbench hygiene --expr bulk.csv --meta meta.csv --out results/hygiene.json

# 3. Step-2 single-cell composition estimation (marker_proxy | nnls | nu_svr | nnls_smode | nu_svr_smode; or add --s-mode)
compbench deconv --expr bulk.csv --ref sigmatrix.csv --method nu_svr_smode --max-sig-genes 500 --out results/props.csv

# 4. Step-3 dual-track composition-conditioned signature benchmarking (supports --s-mode, --ci-method nadeau_bengio, --discovery-abs-t, --orthogonalize-features, --deconv none)
compbench benchmark \
  --expr bulk.csv --meta meta.csv --panels panels.json --markers markers.csv \
  --deconv marker_proxy --model equal_weight_l2 --ci-method fixed_oof \
  --nulls unmatched,fixed,frozen_discovery,per_fold_redraw \
  --discovery-abs-t discovery_abs_t.csv \
  --B 500 --repeats 10 --lam 1.0 --n-bins 20 --n-jobs 1 --outdir results/audit

# 5. Step-4 render standalone offline HTML audit report
compbench report --results results/audit/benchmark_results.csv \
  --sigqc-csv results/audit/sigqc_results.csv \
  --summary results/audit/audit_summary.json \
  --out results/audit/audit_report.html
```

---

## Reproducing Manuscript Analyses (Tier 1 Standalone vs. Tier 2 Full GEO)

### Tier 1: Zero-External-Data Standalone Reproduction (Runs Out of the Box)
Requires only this repository (no external GEO raw downloads):
1. `pytest -v`: Runs all 26 unit, invariance, S-mode alignment, Nadeau–Bengio CI, zero-leakage frozen-transfer, exclusion, orthogonalization, bootstrap-alignment, RF parallel determinism, and CLI regression tests.
2. `experiments/00_calibration_simulation.py`: Re-runs the 900-trial Monte Carlo calibration suite.
3. `experiments/06_scalability_benchmark.py`: Re-runs synthetic runtime and peak RAM profiling (`results/scalability_benchmark.csv`).
4. `experiments/08_generate_paper_figures.py`: Regenerates publication Figures 1–6 and Supplementary Figures S1–S2 from bundled `results/` and `data/benchmark_inputs/`.

### Tier 2: Full In-Repo Cohort & Sensitivity Reproduction
Curated 72-panel catalogs (`oral_42_panels.json`, `uc_20_panels.json`, `psoriasis_panels.json`), platform gene-to-probe maps (`data/processed/*_gene2probe.json`), compact demo cohorts (`app/demo_data/*.npz`), the HGNC Approved symbol table (`data/refs/hgnc_complete_set.txt.gz`), and single-cell reference matrices (`data/refs/`) are bundled directly in the repository; the seven full-cohort processed bulk expression archives (five primary CV cohorts plus `gse173078_oral_rnaseq.npz` and `gse223924_oral_rnaseq.npz`, ~166 MB total) together with `data/processed/GSE193677_series_matrix.txt.gz` and `data/psoriasis_raw/GSE121212_*.txt.gz` (for Positive Controls A and B) are distributed in `compbench_processed_cohorts_v1.0.0.tar.gz` with the `v1.0.0` GitHub Release and Zenodo archive (psoriasis cohorts can also be rebuilt directly from NCBI GEO via `04_prepare_psoriasis_cohorts.py`, oral external RNA-seq cohorts via `10c_smode_oral_ext_and_ci_calibration.py`, and rebuilding raw CP10K matrices from multi-GB GEO scRNA-seq `.h5ad`/`.tar` archives via `01_build_scrna_signatures.py` accepts `COMPBENCH_RAW_SCRNA_DIR`):
1. `experiments/01_build_scrna_signatures.py`: Rebuild or verify linear CP10K single-cell signature matrices (`GSE164241`, `GSE214695`) and oral 42-panel metadata.
2. `experiments/02_deconv_and_model_comparisons.py`: Compare `marker_proxy`, `nnls`, and `nu_svr` across Oral (`GSE16134`) and UC (`GSE87466`, `GSE193677` Colon & nested Rectum).
3. `experiments/03_multimodel_and_frozen_null.py`: Run `multivariate_l2`, `random_forest`, dual-track `frozen_discovery`/`frozen_discovery_redraw` nulls, and `sigQC`-style comparisons.
4. `experiments/04_prepare_psoriasis_cohorts.py`, `experiments/04b_curate_psoriasis_panels.py`, and `experiments/04c_curate_uc_panels.py`: Prepare cutaneous psoriasis cohorts (`GSE13355`, `GSE121212`), skin scRNA-seq (`GSE162183`), and curated panels (`PS01`–`PS10`, `UC01`–`UC20`).
5. `experiments/05_run_psoriasis_benchmark.py` and `experiments/05b_real_positive_controls.py`: Execute the full psoriasis audit and the two real human biological positive controls (`GSE193677` sex and `GSE121212` PSO vs. AD $N = 55$ / $N = 49$).
6. `experiments/10_stage03_sensitivity_and_robustness.py`, `experiments/10b_methodological_ablations.py`, and `experiments/10c_smode_oral_ext_and_ci_calibration.py`: Run supplementary sensitivity, robustness (24 unique external / 29 unique total configurations across 30 / 36 sweep rows), methodological ablations (`deconv_method="none"`, `--orthogonalize-features`, marker decontamination, symmetric `nnls`/`nu_svr` background exclusion + cross-engine checks, symmetric top-6 in-cohort alternative power), Empirical Bayes S-mode cross-platform audits, oral external gingival RNA-seq frozen transfer (`GSE173078`, `GSE223924`, pooled $N = 44$), and 600-trial fixed-biology Nadeau–Bengio CI calibration.
7. `experiments/07_generate_html_reports_and_portals.py`: Rebuild the three offline HTML audit reports, `docs/index.html`, and compact `app/demo_data/` after all compute and sensitivity CSVs are generated.

---

## Web Interfaces

- **Static GitHub Pages portal (`docs/`)**: Serve `docs/` via GitHub Pages (zero external CDNs). Includes the searchable 72-panel cross-tissue dual-track catalog, 307-biopsy `GSE10334`/`GSE16134` CEL MD5 ledger, and three offline HTML audit reports (`docs/reports/*.html`).
- **Streamlit web app (`app/`)**: Run locally or deploy to Hugging Face Spaces (compact demo cohorts in `app/demo_data/`):

```bash
streamlit run app/app.py
```

---

## Repository Layout

```text
compbench/
├── src/compbench/        # Core Python package (io, hygiene, deconv, models, nulls, stats, benchmark, report, cli)
├── tests/                # 26 automated pytest regression and zero-leakage invariance tests
├── experiments/          # End-to-end self-contained reproduction and verification scripts (00..10c)
├── data/                 # Processed cohorts, curated 72-panel catalogs, and scRNA-seq reference matrices
├── results/              # Benchmark CSV/JSON outputs, positive controls, simulations, and scalability profiles
├── figures/              # Publication Figures 1-6 & FigS1-FigS2 (PNG, PDF, SVG)
├── docs/                 # Static GitHub Pages portal and 3 offline HTML audit reports
├── app/                  # Streamlit web app and compact demo cohorts
├── Dockerfile            # Reproducible container definition
└── pyproject.toml        # Package metadata and CLI entry point
```

Note: `pytest`, `compbench demo`, `docs/`, `app/`, and Tier 1 scripts (`00`, `06`, `08`) run out of the box from a fresh clone; unpack `compbench_processed_cohorts_v1.0.0.tar.gz` from the `v1.0.0` release / Zenodo record at the repository root (`tar -xzf compbench_processed_cohorts_v1.0.0.tar.gz`) before re-running full-cohort Tier 2 scripts.

---

## Citation and License

Released under the MIT License (see [LICENSE](LICENSE)).

> Liu M, Jiao M, Chen L, Ma Z, Zhou L, Kang Q. *CompBench: Auditing Cellular-Composition Confounding and Random-Null Calibration in Bulk Transcriptomic Signatures Using Single-Cell References.* (2026). Software release `v1.0.0`.
