#!/usr/bin/env python3
"""1. Generate 3 showcase self-contained offline interactive HTML audit reports under docs/reports/
  2. Export unified 72-panel audit catalog JSON & GSE10334/GSE16134 CEL deduplication ledger JSON
  3. Build zero-CDN GitHub Pages static interactive portal (docs/index.html)
  4. Package compact (<25 MB total) built-in cohorts with precomputed NNLS & nu-SVR proportions for HF Spaces (app/demo_data/)
"""

from __future__ import annotations

import json
import shutil
import os
from pathlib import Path

import numpy as np
import pandas as pd

from compbench.deconv import estimate_composition
from compbench.hygiene import run_hygiene_audit
from compbench.io import load_bulk_matrix, load_markers, load_panels, load_signature_matrix
from compbench.report import generate_html_report

OUT_ROOT = Path(__file__).resolve().parents[1]
REFS = OUT_ROOT / "data/refs"
PROC = OUT_ROOT / "data/processed"
BENCH_IN = OUT_ROOT / "data/benchmark_inputs"
RES = OUT_ROOT / "results"
DOCS = OUT_ROOT / "docs"
REPORTS = DOCS / "reports"
DOCS_DATA = DOCS / "data"
APP_DEMO = OUT_ROOT / "app/demo_data"

UC_BIB_MAP = {
    "UC01": ("[43] Zhang et al. (2024)", "10.1111/srt.13574"),
    "UC02": ("[44] Yao et al. (2024)", "10.1038/s41598-024-79607-5"),
    "UC03": ("[45] Jiang et al. (2024)", "10.1038/s41598-024-75797-0"),
    "UC04": ("[46] Li et al. (2022)", "10.1186/s41065-022-00259-4"),
    "UC05": ("[47] Tang et al. (2023)", "10.3389/fimmu.2023.1142215"),
    "UC06": ("[48] Lu et al. (2024)", "10.2147/JIR.S455862"),
    "UC07": ("[49] Qian et al. (2023)", "10.21037/atm-23-276"),
    "UC08": ("[50] Yang et al. (2025)", "10.1186/s40360-025-00939-7"),
    "UC09": ("[51] Zhao et al. (2023)", "10.2147/PGPM.S406644"),
    "UC10": ("[52] Wang et al. (2024)", "10.1038/s41598-024-65481-8"),
    "UC11": ("[53] Bai et al. (2024)", "10.1016/j.heliyon.2024.e24875"),
    "UC12": ("[54] Hong et al. (2023)", "10.1155/2023/4373840"),
    "UC13": ("[55] Hong et al. (2025)", "10.1038/s41598-025-89252-1"),
    "UC14": ("[56] Bu et al. (2022)", "10.1155/2022/5412627"),
    "UC15": ("[57] Yang et al. (2024)", "10.1016/j.heliyon.2024.e34516"),
    "UC16": ("[58] Han et al. (2026)", "10.3389/fgene.2026.1760869"),
    "UC17": ("[59] Liu et al. (2026)", "10.3389/fimmu.2026.1717232"),
    "UC18": ("[60] Zhang et al. (2025)", "10.3389/fmolb.2025.1554304"),
    "UC19": ("[61] Zhao et al. (2026)", "10.3389/fimmu.2026.1729942"),
    "UC20": ("[62] Chen et al. (2025)", "10.1038/s41598-025-27363-5"),
}

for d in (REPORTS, DOCS_DATA, APP_DEMO):
    d.mkdir(parents=True, exist_ok=True)


def build_showcase_html_reports():
    print("[1] Generating 3 Showcase Offline Interactive HTML Audit Reports")
    deconv_ou = pd.read_csv(RES / "deconv_comparison_oral_uc.csv")
    sigqc_ou = pd.read_csv(RES / "sigqc_vs_compbench_oral_uc.csv")
    frozen_uc = pd.read_csv(RES / "frozen_discovery_null_uc.csv")
    ps_all = pd.read_csv(RES / "psoriasis_benchmark_all.csv")
    ps_sq = pd.read_csv(RES / "psoriasis_sigqc_vs_compbench.csv")

    # Report 1: Oral Periodontitis GSE16134
    oral_bulk = load_bulk_matrix(
        PROC / "gse16134.npz",
        gene2probe_path=PROC / "gpl570_gene2probe.json",
    )
    scan_df = pd.read_csv(BENCH_IN / "GSE16134_scan_dates_and_patients.csv")
    gsm_to_year = dict(zip(scan_df["gsm"].astype(str), scan_df["year"].astype(str)))
    oral_batch = [gsm_to_year.get(s, "unknown") for s in oral_bulk["sample_ids"]]
    oral_hyg = run_hygiene_audit(
        oral_bulk["X"], oral_bulk["sample_ids"], oral_bulk["label"], oral_bulk["patient"], batch=oral_batch
    )
    oral_bench = deconv_ou[deconv_ou["cohort"] == "Oral_GSE16134"].copy()
    oral_sq = sigqc_ou[sigqc_ou["cohort"] == "Oral_GSE16134"].copy()
    sub_u = oral_bench[(oral_bench["deconv_method"] == "marker_proxy") & (oral_bench["baseline"] == "multi_d") & (oral_bench["null_design"] == "unmatched")]
    sub_fix = oral_bench[(oral_bench["deconv_method"] == "marker_proxy") & (oral_bench["baseline"] == "multi_d") & (oral_bench["null_design"] == "fixed")]
    sub_red = oral_bench[(oral_bench["deconv_method"] == "marker_proxy") & (oral_bench["baseline"] == "multi_d") & (oral_bench["null_design"] == "per_fold_redraw")]
    sd_col = float(np.median(sub_fix.set_index("panel_id")["null_sd_dll"] / np.maximum(sub_red.set_index("panel_id")["null_sd_dll"], 1e-9)))
    oral_audit = {
        "cohort_name": "Oral Mucosa: Periodontitis (GSE16134, 42 Published Panels)",
        "n_samples": len(oral_bulk["label"]),
        "n_cases": int(oral_bulk["label"].sum()),
        "n_controls": int((oral_bulk["label"] == 0).sum()),
        "n_patients": int(len(np.unique(oral_bulk["patient"]))),
        "n_genes": len(oral_bulk["gene_names"]),
        "n_panels": len(oral_sq),
        "hygiene": oral_hyg,
        "summary": {
            "primary_deconv_method": "marker_proxy",
            "primary_evaluator": "equal_weight_l2",
            "primary_null_design": "fixed",
            "median_baseline_5d_auc": float(sub_fix["base_auc"].median()),
            "median_panel_comp_abs_r": float(oral_sq["abs_corr_1d_comp"].median()),
            "traditional_qc_pass_count": int(oral_sq["passes_traditional_qc"].sum()),
            "primary_null_positive_count": int(sub_fix["positive_primary"].sum()),
            "unmatched_null_positive_count": int(sub_u["positive_primary"].sum()),
            "fixed_null_positive_count": int(sub_fix["positive_primary"].sum()),
            "redraw_null_positive_count": int(sub_red["positive_primary"].sum()),
            "median_sd_collapse_factor": sd_col,
        },
        "sigqc_df": oral_sq,
        "benchmark_df": oral_bench,
    }
    p1 = generate_html_report(
        oral_audit,
        REPORTS / "oral_periodontitis_gse16134_report.html",
        extra_notes=[
            "Raw Affymetrix CEL MD5 audit confirmed 244/247 arrays (98.8%) of GSE10334 are byte-identical to GSE16134 (241/307 analyzed biopsies = 78.5%).",
            "All 33 biopsies scanned in 2008 were diseased sites (0 controls), flagging a severe single-class scan-year batch confound.",
            f"Dual-track 5D primary endpoint (delta-logLoss): Track 1 unmatched random null = {int(sub_u['positive_primary'].sum())}/42; Track 2 fixed |t|-matched null = {int(sub_fix['positive_primary'].sum())}/42.",
        ],
    )
    print(f"  Generated {p1} ({p1.stat().st_size / 1024:.1f} KB)")

    # Report 2: Intestinal UC External RNA-seq GSE193677 Colon
    uc193 = load_bulk_matrix(PROC / "gse193677_colon.npz", gene2probe_path=PROC / "gse193677_gene2probe.json")
    uc_hyg = run_hygiene_audit(uc193["X"], uc193["sample_ids"], uc193["label"], uc193["patient"])
    # Combine primary deconv_comparison_oral_uc (fixed/unmatched/per_fold_redraw, matching Table 2: 7.59x)
    # with frozen_discovery / frozen_discovery_redraw (8.48x) from frozen_discovery_null_uc
    uc_primary = deconv_ou[(deconv_ou["cohort"] == "UC_GSE193677_rnaseq_colon") & (deconv_ou["deconv_method"] == "marker_proxy")].copy()
    uc_fz_only = frozen_uc[(frozen_uc["cohort"] == "UC_GSE193677_rnaseq_colon") & (frozen_uc["null_design"].isin(["frozen_discovery", "frozen_discovery_redraw"]))].copy()
    uc_bench = pd.concat([uc_primary, uc_fz_only], ignore_index=True)
    uc_sq = sigqc_ou[sigqc_ou["cohort"] == "UC_GSE193677_rnaseq_colon"].copy()
    uu = uc_primary[(uc_primary["baseline"] == "multi_d") & (uc_primary["null_design"] == "unmatched")]
    ufix = uc_primary[(uc_primary["baseline"] == "multi_d") & (uc_primary["null_design"] == "fixed")]
    ured = uc_primary[(uc_primary["baseline"] == "multi_d") & (uc_primary["null_design"] == "per_fold_redraw")]
    ufz = uc_fz_only[(uc_fz_only["baseline"] == "multi_d") & (uc_fz_only["null_design"] == "frozen_discovery")]
    ufzr = uc_fz_only[(uc_fz_only["baseline"] == "multi_d") & (uc_fz_only["null_design"] == "frozen_discovery_redraw")]
    uc_col = float(np.median(ufix.set_index("panel_id")["null_sd_dll"] / np.maximum(ured.set_index("panel_id")["null_sd_dll"], 1e-9)))
    uc_fz_col = float(np.median(ufz.set_index("panel_id")["null_sd_dll"] / np.maximum(ufzr.set_index("panel_id")["null_sd_dll"], 1e-9)))
    uc_audit = {
        "cohort_name": "Intestinal Mucosa: External Ulcerative Colitis RNA-seq (GSE193677 Colon, 20 Panels)",
        "n_samples": len(uc193["label"]),
        "n_cases": int(uc193["label"].sum()),
        "n_controls": int((uc193["label"] == 0).sum()),
        "n_patients": int(len(np.unique(uc193["patient"]))),
        "n_genes": len(uc193["gene_names"]),
        "n_panels": len(uc_sq),
        "hygiene": uc_hyg,
        "summary": {
            "primary_deconv_method": "marker_proxy",
            "primary_evaluator": "equal_weight_l2",
            "primary_null_design": "fixed",
            "median_baseline_5d_auc": float(ufix["base_auc"].median()),
            "median_panel_comp_abs_r": float(uc_sq["abs_corr_1d_comp"].median()),
            "traditional_qc_pass_count": int(uc_sq["passes_traditional_qc"].sum()),
            "primary_null_positive_count": int(ufix["positive_primary"].sum()),
            "unmatched_null_positive_count": int(uu["positive_primary"].sum()),
            "fixed_null_positive_count": int(ufix["positive_primary"].sum()),
            "frozen_discovery_positive_count": int(ufz["positive_primary"].sum()),
            "redraw_null_positive_count": int(ured["positive_primary"].sum()),
            "median_sd_collapse_factor": uc_col,
        },
        "sigqc_df": uc_sq,
        "benchmark_df": uc_bench,
    }
    p2 = generate_html_report(
        uc_audit,
        REPORTS / "intestinal_uc_gse193677_report.html",
        extra_notes=[
            "Strictly external modern RNA-seq cohort: 0 of 20 UC panels touched GSE193677 during discovery.",
            f"Dual-track 5D primary endpoint: Track 1 unmatched random null = {int(uu['positive_primary'].sum())}/20; Track 2 fixed = {int(ufix['positive_primary'].sum())}/20; frozen_discovery (GSE87466 bins) = {int(ufz['positive_primary'].sum())}/20.",
            f"Per-fold redraw collapsed null SD {uc_col:.2f}x ({int(ured['positive_primary'].sum())}/20 FPs); frozen_discovery_redraw collapsed SD {uc_fz_col:.2f}x ({int(ufzr['positive_primary'].sum())}/20 FPs).",
        ],
    )
    print(f"  Generated {p2} ({p2.stat().st_size / 1024:.1f} KB)")

    # Report 3: Cutaneous Psoriasis External RNA-seq GSE121212
    g121 = load_bulk_matrix(PROC / "gse121212_psoriasis_rnaseq.npz")
    ps_hyg = json.loads((RES / "psoriasis_hygiene_summary.json").read_text())
    ps_bench = ps_all[ps_all["cohort"] == "Psoriasis_GSE121212_rnaseq"].copy()
    ps_sq_ext = ps_sq[ps_sq["cohort"] == "Psoriasis_GSE121212_rnaseq"].copy()
    pu = ps_bench[(ps_bench["baseline"] == "multi_d") & (ps_bench["null_design"] == "unmatched")]
    pfix = ps_bench[(ps_bench["baseline"] == "multi_d") & (ps_bench["null_design"] == "fixed")]
    pred = ps_bench[(ps_bench["baseline"] == "multi_d") & (ps_bench["null_design"] == "per_fold_redraw")]
    pfz = ps_bench[(ps_bench["baseline"] == "multi_d") & (ps_bench["null_design"] == "frozen_discovery")]
    ps_col = float(np.median(pfix.set_index("panel_id")["null_sd_dll"] / np.maximum(pred.set_index("panel_id")["null_sd_dll"], 1e-9)))
    ps_audit = {
        "cohort_name": "Non-Mucosal Cutaneous Skin: External Psoriasis RNA-seq (GSE121212, 10 Panels)",
        "n_samples": len(g121["label"]),
        "n_cases": int(g121["label"].sum()),
        "n_controls": int((g121["label"] == 0).sum()),
        "n_patients": int(len(np.unique(g121["patient"]))),
        "n_genes": len(g121["gene_names"]),
        "n_panels": len(ps_sq_ext),
        "hygiene": ps_hyg,
        "summary": {
            "primary_deconv_method": "marker_proxy",
            "primary_evaluator": "equal_weight_l2",
            "primary_null_design": "fixed",
            "median_baseline_5d_auc": float(pfix["base_auc"].median()),
            "median_panel_comp_abs_r": float(ps_sq_ext["abs_corr_1d_comp"].median()),
            "traditional_qc_pass_count": int(ps_sq_ext["passes_traditional_qc"].sum()),
            "primary_null_positive_count": int(pfix["positive_primary"].sum()),
            "unmatched_null_positive_count": int(pu["positive_primary"].sum()),
            "fixed_null_positive_count": int(pfix["positive_primary"].sum()),
            "frozen_discovery_positive_count": int(pfz["positive_primary"].sum()),
            "redraw_null_positive_count": int(pred["positive_primary"].sum()),
            "median_sd_collapse_factor": ps_col,
        },
        "sigqc_df": ps_sq_ext,
        "benchmark_df": ps_bench,
    }
    p3 = generate_html_report(
        ps_audit,
        REPORTS / "cutaneous_psoriasis_gse121212_report.html",
        extra_notes=[
            "Non-mucosal keratinized skin verification: all 10 published panels were trained on GSE13355 and strictly never used GSE121212 or GSE162183.",
            f"Dual-track 5D primary endpoint: Track 1 unmatched = {int(pu['positive_primary'].sum())}/10; Track 2 fixed = {int(pfix['positive_primary'].sum())}/10; frozen_discovery (GSE13355 bins) = {int(pfz['positive_primary'].sum())}/10.",
            "Cross-cohort matrix duplicate fingerprint confirmed zero sample leakage (max Pearson r = 0.502).",
        ],
    )
    print(f"  Generated {p3} ({p3.stat().st_size / 1024:.1f} KB)")


def export_catalog_and_cel_ledgers():
    print("\n[2] Building Unified 72-Panel Catalog & CEL Deduplication Ledger")
    deconv_ou = pd.read_csv(RES / "deconv_comparison_oral_uc.csv")
    mm_ou = pd.read_csv(RES / "multimodel_comparison_oral_uc.csv")
    sq_ou = pd.read_csv(RES / "sigqc_vs_compbench_oral_uc.csv")
    ps_all = pd.read_csv(RES / "psoriasis_benchmark_all.csv")
    ps_dm = pd.read_csv(RES / "psoriasis_deconv_and_models.csv")
    ps_sq = pd.read_csv(RES / "psoriasis_sigqc_vs_compbench.csv")

    records = []

    # Oral 42
    oral_meta = pd.read_csv(PROC / "oral_42_panels_metadata.tsv", sep="\t")
    o_sq = sq_ou[sq_ou["cohort"] == "Oral_GSE16134"].set_index("panel_id")
    o_unm = deconv_ou[(deconv_ou["cohort"] == "Oral_GSE16134") & (deconv_ou["deconv_method"] == "marker_proxy") & (deconv_ou["baseline"] == "multi_d") & (deconv_ou["null_design"] == "unmatched")].set_index("panel_id")
    o_fix = deconv_ou[(deconv_ou["cohort"] == "Oral_GSE16134") & (deconv_ou["deconv_method"] == "marker_proxy") & (deconv_ou["baseline"] == "multi_d") & (deconv_ou["null_design"] == "fixed")].set_index("panel_id")
    o_red = deconv_ou[(deconv_ou["cohort"] == "Oral_GSE16134") & (deconv_ou["deconv_method"] == "marker_proxy") & (deconv_ou["baseline"] == "multi_d") & (deconv_ou["null_design"] == "per_fold_redraw")].set_index("panel_id")
    o_nnls = deconv_ou[(deconv_ou["cohort"] == "Oral_GSE16134") & (deconv_ou["deconv_method"] == "nnls") & (deconv_ou["baseline"] == "multi_d") & (deconv_ou["null_design"] == "fixed")].set_index("panel_id")
    o_svr = deconv_ou[(deconv_ou["cohort"] == "Oral_GSE16134") & (deconv_ou["deconv_method"] == "nu_svr") & (deconv_ou["baseline"] == "multi_d") & (deconv_ou["null_design"] == "fixed")].set_index("panel_id")
    o_mv = mm_ou[(mm_ou["cohort"] == "Oral_GSE16134") & (mm_ou["evaluator"] == "multivariate_l2") & (mm_ou["null_design"] == "fixed")].set_index("panel_id")
    o_rf = mm_ou[(mm_ou["cohort"] == "Oral_GSE16134") & (mm_ou["evaluator"] == "random_forest") & (mm_ou["null_design"] == "fixed")].set_index("panel_id")

    for _, r in oral_meta.iterrows():
        pid = r["panel_id"]
        records.append(
            {
                "panel_id": pid,
                "organ": "Oral (Periodontitis)",
                "eval_cohort": "GSE16134 (In-cohort Array)",
                "author_year": str(r["reference"]),
                "pmid": str(r["pmid"]),
                "doi": str(r["doi"]),
                "pathway_family": str(r["pathway_family"]),
                "pathway": str(r["pathway_short"]),
                "n_genes": int(r["n_genes"]),
                "genes": str(r["genes"]),
                "standalone_auc": round(float(o_sq.loc[pid, "standalone_cv_auc"]), 3),
                "comp_abs_r": round(float(o_sq.loc[pid, "abs_corr_1d_comp"]), 3),
                "trad_qc": "PASS" if bool(o_sq.loc[pid, "passes_traditional_qc"]) else "FAIL",
                "fixed_5d_dll": round(float(o_fix.loc[pid, "obs_dll"]), 4),
                "unmatched_5d_q": round(float(o_unm.loc[pid, "q_dll"]), 4),
                "unmatched_5d_verdict": "PASS" if bool(o_unm.loc[pid, "positive_primary"]) else "NULL",
                "fixed_5d_q": round(float(o_fix.loc[pid, "q_dll"]), 4),
                "fixed_5d_verdict": "PASS" if bool(o_fix.loc[pid, "positive_primary"]) else "NULL",
                "dual_track_class": f"T1{'+' if bool(o_unm.loc[pid, 'positive_primary']) else '-'} T2{'+' if bool(o_fix.loc[pid, 'positive_primary']) else '-'}",
                "nnls_verdict": "PASS" if bool(o_nnls.loc[pid, "positive_primary"]) else "NULL",
                "nusvr_verdict": "PASS" if bool(o_svr.loc[pid, "positive_primary"]) else "NULL",
                "mvl2_verdict": "PASS" if bool(o_mv.loc[pid, "positive_primary"]) else "NULL",
                "rf_verdict": "PASS" if bool(o_rf.loc[pid, "positive_primary"]) else "NULL",
                "redraw_verdict": "PASS" if bool(o_red.loc[pid, "positive_primary"]) else "NULL",
            }
        )

    # Intestinal UC 20 (primary external cohort GSE193677 colon)
    uc_meta = pd.read_csv(PROC / "uc_20_panels_metadata.tsv", sep="\t")
    uc_panels_dict, _ = load_panels(PROC / "uc_20_panels.json")
    u_sq = sq_ou[sq_ou["cohort"] == "UC_GSE193677_rnaseq_colon"].set_index("panel_id")
    u_unm = deconv_ou[(deconv_ou["cohort"] == "UC_GSE193677_rnaseq_colon") & (deconv_ou["deconv_method"] == "marker_proxy") & (deconv_ou["baseline"] == "multi_d") & (deconv_ou["null_design"] == "unmatched")].set_index("panel_id")
    u_fix = deconv_ou[(deconv_ou["cohort"] == "UC_GSE193677_rnaseq_colon") & (deconv_ou["deconv_method"] == "marker_proxy") & (deconv_ou["baseline"] == "multi_d") & (deconv_ou["null_design"] == "fixed")].set_index("panel_id")
    u_red = deconv_ou[(deconv_ou["cohort"] == "UC_GSE193677_rnaseq_colon") & (deconv_ou["deconv_method"] == "marker_proxy") & (deconv_ou["baseline"] == "multi_d") & (deconv_ou["null_design"] == "per_fold_redraw")].set_index("panel_id")
    u_nnls = deconv_ou[(deconv_ou["cohort"] == "UC_GSE193677_rnaseq_colon") & (deconv_ou["deconv_method"] == "nnls") & (deconv_ou["baseline"] == "multi_d") & (deconv_ou["null_design"] == "fixed")].set_index("panel_id")
    u_svr = deconv_ou[(deconv_ou["cohort"] == "UC_GSE193677_rnaseq_colon") & (deconv_ou["deconv_method"] == "nu_svr") & (deconv_ou["baseline"] == "multi_d") & (deconv_ou["null_design"] == "fixed")].set_index("panel_id")
    u_mv = mm_ou[(mm_ou["cohort"] == "UC_GSE193677_rnaseq_colon") & (mm_ou["evaluator"] == "multivariate_l2") & (mm_ou["null_design"] == "fixed")].set_index("panel_id")
    u_rf = mm_ou[(mm_ou["cohort"] == "UC_GSE193677_rnaseq_colon") & (mm_ou["evaluator"] == "random_forest") & (mm_ou["null_design"] == "fixed")].set_index("panel_id")

    for _, r in uc_meta.iterrows():
        pid = str(r["panel_id"])
        genes = uc_panels_dict.get(pid, [])
        ay, real_doi = UC_BIB_MAP.get(pid, (f"{r.get('journal', '')} ({r.get('year', '')})", str(r.get("pmcid", ""))))
        records.append(
            {
                "panel_id": pid,
                "organ": "Intestinal (UC)",
                "eval_cohort": "GSE193677 (External RNA-seq)",
                "author_year": ay,
                "pmid": str(r.get("pmid", "")),
                "doi": real_doi,
                "pathway_family": str(r.get("family", "")),
                "pathway": str(r.get("pathway_label", "")),
                "n_genes": len(genes),
                "genes": ";".join(genes),
                "standalone_auc": round(float(u_sq.loc[pid, "standalone_cv_auc"]), 3),
                "comp_abs_r": round(float(u_sq.loc[pid, "abs_corr_1d_comp"]), 3),
                "trad_qc": "PASS" if bool(u_sq.loc[pid, "passes_traditional_qc"]) else "FAIL",
                "fixed_5d_dll": round(float(u_fix.loc[pid, "obs_dll"]), 4),
                "unmatched_5d_q": round(float(u_unm.loc[pid, "q_dll"]), 4),
                "unmatched_5d_verdict": "PASS" if bool(u_unm.loc[pid, "positive_primary"]) else "NULL",
                "fixed_5d_q": round(float(u_fix.loc[pid, "q_dll"]), 4),
                "fixed_5d_verdict": "PASS" if bool(u_fix.loc[pid, "positive_primary"]) else "NULL",
                "dual_track_class": f"T1{'+' if bool(u_unm.loc[pid, 'positive_primary']) else '-'} T2{'+' if bool(u_fix.loc[pid, 'positive_primary']) else '-'}",
                "nnls_verdict": "PASS" if bool(u_nnls.loc[pid, "positive_primary"]) else "NULL",
                "nusvr_verdict": "PASS" if bool(u_svr.loc[pid, "positive_primary"]) else "NULL",
                "mvl2_verdict": "PASS" if bool(u_mv.loc[pid, "positive_primary"]) else "NULL",
                "rf_verdict": "PASS" if bool(u_rf.loc[pid, "positive_primary"]) else "NULL",
                "redraw_verdict": "PASS" if bool(u_red.loc[pid, "positive_primary"]) else "NULL",
            }
        )

    # Cutaneous Psoriasis 10 (primary external cohort GSE121212 RNA-seq)
    ps_meta = pd.read_csv(PROC / "psoriasis_panels_metadata.tsv", sep="\t")
    p_sq = ps_sq[ps_sq["cohort"] == "Psoriasis_GSE121212_rnaseq"].set_index("panel_id")
    p_unm = ps_all[(ps_all["cohort"] == "Psoriasis_GSE121212_rnaseq") & (ps_all["baseline"] == "multi_d") & (ps_all["null_design"] == "unmatched")].set_index("panel_id")
    p_fix = ps_all[(ps_all["cohort"] == "Psoriasis_GSE121212_rnaseq") & (ps_all["baseline"] == "multi_d") & (ps_all["null_design"] == "fixed")].set_index("panel_id")
    p_red = ps_all[(ps_all["cohort"] == "Psoriasis_GSE121212_rnaseq") & (ps_all["baseline"] == "multi_d") & (ps_all["null_design"] == "per_fold_redraw")].set_index("panel_id")
    p_nnls = ps_dm[(ps_dm["cohort"] == "Psoriasis_GSE121212_rnaseq") & (ps_dm["deconv_method"] == "nnls") & (ps_dm["null_design"] == "fixed")].set_index("panel_id")
    p_svr = ps_dm[(ps_dm["cohort"] == "Psoriasis_GSE121212_rnaseq") & (ps_dm["deconv_method"] == "nu_svr") & (ps_dm["null_design"] == "fixed")].set_index("panel_id")
    p_mv = ps_dm[(ps_dm["cohort"] == "Psoriasis_GSE121212_rnaseq") & (ps_dm["evaluator"] == "multivariate_l2") & (ps_dm["null_design"] == "fixed")].set_index("panel_id")
    p_rf = ps_dm[(ps_dm["cohort"] == "Psoriasis_GSE121212_rnaseq") & (ps_dm["evaluator"] == "random_forest") & (ps_dm["null_design"] == "fixed")].set_index("panel_id")

    for _, r in ps_meta.iterrows():
        pid = str(r["panel_id"])
        records.append(
            {
                "panel_id": pid,
                "organ": "Cutaneous (Psoriasis)",
                "eval_cohort": "GSE121212 (External RNA-seq)",
                "author_year": str(r["first_author_year"]),
                "pmid": str(r["pmid"]),
                "doi": str(r["doi"]),
                "pathway_family": str(r["pathway_family"]),
                "pathway": str(r["pathway_short"]),
                "n_genes": int(r["n_genes"]),
                "genes": str(r["genes"]),
                "standalone_auc": round(float(p_sq.loc[pid, "standalone_cv_auc"]), 3),
                "comp_abs_r": round(float(p_sq.loc[pid, "abs_corr_1d_comp"]), 3),
                "trad_qc": "PASS" if bool(p_sq.loc[pid, "passes_traditional_qc"]) else "FAIL",
                "fixed_5d_dll": round(float(p_fix.loc[pid, "obs_dll"]), 4),
                "unmatched_5d_q": round(float(p_unm.loc[pid, "q_dll"]), 4),
                "unmatched_5d_verdict": "PASS" if bool(p_unm.loc[pid, "positive_primary"]) else "NULL",
                "fixed_5d_q": round(float(p_fix.loc[pid, "q_dll"]), 4),
                "fixed_5d_verdict": "PASS" if bool(p_fix.loc[pid, "positive_primary"]) else "NULL",
                "dual_track_class": f"T1{'+' if bool(p_unm.loc[pid, 'positive_primary']) else '-'} T2{'+' if bool(p_fix.loc[pid, 'positive_primary']) else '-'}",
                "nnls_verdict": "PASS" if bool(p_nnls.loc[pid, "positive_primary"]) else "NULL",
                "nusvr_verdict": "PASS" if bool(p_svr.loc[pid, "positive_primary"]) else "NULL",
                "mvl2_verdict": "PASS" if bool(p_mv.loc[pid, "positive_primary"]) else "NULL",
                "rf_verdict": "PASS" if bool(p_rf.loc[pid, "positive_primary"]) else "NULL",
                "redraw_verdict": "PASS" if bool(p_red.loc[pid, "positive_primary"]) else "NULL",
            }
        )

    assert len(records) == 72, f"Expected 72 panels, got {len(records)}"
    (DOCS_DATA / "audit_catalog.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    shutil.copy2(DOCS_DATA / "audit_catalog.json", APP_DEMO / "audit_catalog.json")
    print(f"  Exported 72-panel audit_catalog.json")

    # CEL overlap & scan dates ledger
    id_df = pd.read_csv(BENCH_IN / "GSE10334_GSE16134_identical_arrays.tsv", sep="\t")
    sc_df = pd.read_csv(BENCH_IN / "GSE16134_scan_dates_and_patients.csv")
    # Merge cleanly by GSE16134 GSM
    gse16_col = next((c for c in id_df.columns if "16134" in c.lower()), id_df.columns[1])
    gse10_col = next((c for c in id_df.columns if "10334" in c.lower()), id_df.columns[0])
    m16_to_10 = dict(zip(id_df[gse16_col].astype(str), id_df[gse10_col].astype(str)))

    cel_records = []
    for _, r in sc_df.iterrows():
        gsm16 = str(r["gsm"])
        gsm10 = m16_to_10.get(gsm16, "")
        yr = str(r.get("year", ""))
        cel_records.append(
            {
                "gse16134_gsm": gsm16,
                "gse10334_identical_gsm": gsm10 if gsm10 else "Unique to GSE16134",
                "patient_id": str(r.get("patient", "")),
                "label": "Diseased" if int(r.get("label", 0)) == 1 else "Unaffected",
                "scan_year": yr,
                "batch_flag": "2008 Case-Only Batch" if yr == "2008" else ("Byte-Identical Overlap" if gsm10 else "Unique 2004-2007"),
            }
        )
    (DOCS_DATA / "cel_overlap_ledger.json").write_text(json.dumps(cel_records, indent=2), encoding="utf-8")
    shutil.copy2(DOCS_DATA / "cel_overlap_ledger.json", APP_DEMO / "cel_overlap_ledger.json")
    print(f"  Exported {len(cel_records)} CEL provenance records -> cel_overlap_ledger.json")
    return records, cel_records


def build_github_pages_portal(catalog: list[dict], cel_records: list[dict]):
    print("\n[3] Building Zero-CDN GitHub Pages Static Portal (docs/index.html)")
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>CompBench: Cross-Tissue Bulk Signature Audit Portal</title>
<style>
  :root {{ --bg:#f8fafc; --card:#fff; --ink:#0f172a; --muted:#475569; --border:#e2e8f0; --blue:#1d4ed8; --pass-bg:#dcfce7; --pass-ink:#166534; --fail-bg:#fee2e2; --fail-ink:#991b1b; --warn-bg:#fef3c7; --warn-ink:#92400e; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:var(--ink); line-height:1.55; }}
  header {{ background:linear-gradient(135deg,#0f172a,#1e3a8a); color:#fff; padding:36px 28px; }}
  .wrap {{ max-width:1280px; margin:0 auto; padding:0 20px; }}
  header h1 {{ margin:0 0 8px; font-size:28px; }}
  header p {{ margin:0; color:#cbd5e1; max-width:920px; }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(200px,1fr)); gap:14px; margin:24px 0; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:18px; box-shadow:0 1px 2px rgba(0,0,0,0.03); }}
  .kpi-val {{ font-size:26px; font-weight:800; color:var(--blue); }}
  .kpi-lbl {{ font-size:12.5px; color:var(--muted); text-transform:uppercase; letter-spacing:0.04em; }}
  h2 {{ font-size:20px; margin:28px 0 12px; border-bottom:2px solid var(--border); padding-bottom:6px; }}
  pre {{ background:#0f172a; color:#e2e8f0; padding:14px 16px; border-radius:8px; overflow-x:auto; font-size:13px; }}
  .rep-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(300px,1fr)); gap:16px; }}
  .rep-card a {{ display:inline-block; margin-top:10px; padding:8px 14px; background:var(--blue); color:#fff; text-decoration:none; border-radius:6px; font-size:13px; font-weight:600; }}
  .controls {{ display:flex; flex-wrap:wrap; gap:10px; margin-bottom:12px; }}
  .controls input, .controls select, .controls button {{ padding:8px 12px; border:1px solid var(--border); border-radius:6px; font-size:13px; background:#fff; }}
  .controls button {{ background:var(--blue); color:#fff; border-color:var(--blue); cursor:pointer; font-weight:600; }}
  .table-wrap {{ overflow-x:auto; background:#fff; border:1px solid var(--border); border-radius:10px; max-height:520px; }}
  table {{ width:100%; border-collapse:collapse; font-size:12.5px; }}
  th, td {{ padding:8px 10px; border-bottom:1px solid var(--border); text-align:left; white-space:nowrap; }}
  th {{ background:#f1f5f9; position:sticky; top:0; font-weight:600; }}
  .badge {{ display:inline-block; padding:2px 8px; border-radius:999px; font-size:11px; font-weight:700; }}
  .b-PASS {{ background:var(--pass-bg); color:var(--pass-ink); }}
  .b-NULL, .b-FAIL {{ background:var(--fail-bg); color:var(--fail-ink); }}
  .b-WARN {{ background:var(--warn-bg); color:var(--warn-ink); }}
  footer {{ text-align:center; padding:26px; font-size:12.5px; color:var(--muted); }}
</style>
</head>
<body>
<header>
  <div class="wrap">
    <h1>CompBench: Bulk Transcriptomic Signature Audit & Benchmark Portal</h1>
    <p>Open-source auditing framework for cellular-composition confounding, multi-algorithm deconvolution baselines (Marker Proxy, NNLS, CIBERSORT-style &nu;-SVR), multi-evaluator testing (Equal-weight L2, Multivariate L2, Random Forest), and calibrated matched random-null benchmarking across 72 published signatures in oral mucosa, colonic mucosa, and cutaneous skin.</p>
  </div>
</header>
<div class="wrap">
  <div class="kpis">
    <div class="card"><div class="kpi-lbl">Published Signatures Audited</div><div class="kpi-val">72</div><div>42 Oral · 20 Colonic UC · 10 Cutaneous Psoriasis</div></div>
    <div class="card"><div class="kpi-lbl">External RNA-seq Pass Rate (Track 2 |t|-Matched)</div><div class="kpi-val">0 / 30</div><div>0/20 UC (GSE193677) · 0/10 Psoriasis (GSE121212)</div></div>
    <div class="card"><div class="kpi-lbl">Single-Cell Reference Atlas</div><div class="kpi-val">178k+</div><div>GSE152042 · GSE164241 · GSE214695 · GSE162183</div></div>
    <div class="card"><div class="kpi-lbl">Controlled Simulations</div><div class="kpi-val">900</div><div>Strict Null, Competitive, Noisy-Proxy &amp; Frozen Calibration</div></div>
  </div>

  <h2>1. Quickstart (Python CLI &amp; Docker)</h2>
  <div class="card">
<pre>pip install -e ".[scrna]"
compbench demo --outdir compbench_demo
compbench benchmark --expr bulk.npz --panels panels.json --markers markers.json --nulls unmatched,fixed,per_fold_redraw --outdir audit_out
docker build -t compbench:1.0.0 . &amp;&amp; docker run --rm compbench:1.0.0 demo --outdir /tmp/demo</pre>
  </div>

  <h2>2. Interactive Self-Contained Offline Audit Reports</h2>
  <div class="rep-grid">
    <div class="card rep-card">
      <h3>Oral Mucosa · Periodontitis (GSE16134)</h3>
      <p>42 published periodontitis panels, CEL MD5 78.5% overlap audit, 2008 case-only scan batch check, and Panel 38 ablation.</p>
      <a href="reports/oral_periodontitis_gse16134_report.html">Open Oral HTML Report &rarr;</a>
    </div>
    <div class="card rep-card">
      <h3>Intestinal Mucosa · Ulcerative Colitis (GSE193677)</h3>
      <p>20 published UC panels evaluated on unseen 633-biopsy RNA-seq with strictly zero-external-label <code>frozen_discovery</code> null verification.</p>
      <a href="reports/intestinal_uc_gse193677_report.html">Open UC HTML Report &rarr;</a>
    </div>
    <div class="card rep-card">
      <h3>Non-Mucosal Skin · Psoriasis (GSE121212)</h3>
      <p>10 published psoriasis panels trained on GSE13355 and audited on unseen GSE121212 RNA-seq using blind GSE162183 skin scRNA-seq baselines.</p>
      <a href="reports/cutaneous_psoriasis_gse121212_report.html">Open Psoriasis HTML Report &rarr;</a>
    </div>
  </div>

  <h2>3. Interactive 72-Panel Cross-Organ Audit Explorer</h2>
  <div class="controls">
    <input id="panelSearch" type="text" placeholder="Search Panel ID, PMID, Pathway, Gene..." oninput="renderCatalog()">
    <select id="organSel" onchange="renderCatalog()">
      <option value="ALL">All 3 Tissues (72)</option>
      <option value="Oral (Periodontitis)">Oral Periodontitis (42)</option>
      <option value="Intestinal (UC)">Intestinal UC (20)</option>
      <option value="Cutaneous (Psoriasis)">Cutaneous Psoriasis (10)</option>
    </select>
    <button onclick="exportCatalogCSV()">Export Filtered CSV</button>
  </div>
  <div class="table-wrap">
    <table>
      <thead><tr>
        <th>ID</th><th>Tissue</th><th>Cohort</th><th>PMID</th><th>Pathway</th><th>Genes</th>
        <th>Standalone AUC</th><th>|r| 1D</th><th>Trad QC</th><th>Track 1 Unmatched</th><th>Track 2 Fixed 5D</th><th>NNLS</th><th>&nu;-SVR</th><th>MV-L2</th><th>RF</th><th>Redraw</th>
      </tr></thead>
      <tbody id="catBody"></tbody>
    </table>
  </div>

  <h2>4. GEO GSE10334 / GSE16134 Raw CEL Deduplication &amp; 2008 Batch Lookup</h2>
  <div class="controls">
    <input id="celSearch" type="text" placeholder="Search GSM ID, Patient ID, or 2008..." oninput="renderCEL()">
    <select id="celFlag" onchange="renderCEL()">
      <option value="ALL">All 307 Biopsies</option>
      <option value="Byte-Identical Overlap">Byte-Identical Overlap with GSE10334</option>
      <option value="2008 Case-Only Batch">2008 Case-Only Batch</option>
      <option value="Unique 2004-2007">Unique 2004-2007</option>
    </select>
    <span id="celCount" style="align-self:center;font-size:12.5px;color:#475569;"></span>
  </div>
  <div class="table-wrap">
    <table>
      <thead><tr><th>GSE16134 GSM</th><th>Identical GSE10334 GSM</th><th>Patient</th><th>Disease Label</th><th>Scan Year</th><th>Provenance Flag</th></tr></thead>
      <tbody id="celBody"></tbody>
    </table>
  </div>
</div>
<footer>CompBench · MIT License · Companion 72-Signature Audit Catalog &amp; Reproducibility Portal</footer>
<script>
const CATALOG = {json.dumps(catalog)};
const CEL = {json.dumps(cel_records)};
function badge(v) {{ return `<span class="badge b-${{v === 'PASS' ? 'PASS' : 'NULL'}}">${{v}}</span>`; }}
function getFilteredCatalog() {{
  const q = document.getElementById('panelSearch').value.toLowerCase();
  const org = document.getElementById('organSel').value;
  return CATALOG.filter(r => (org === 'ALL' || r.organ === org) && (!q || JSON.stringify(r).toLowerCase().includes(q)));
}}
function renderCatalog() {{
  const rows = getFilteredCatalog();
  document.getElementById('catBody').innerHTML = rows.map(r => `<tr>
    <td><strong>${{r.panel_id}}</strong></td><td>${{r.organ}}</td><td>${{r.eval_cohort}}</td><td>${{r.pmid}}</td>
    <td>${{r.pathway}}</td><td title="${{r.genes}}">${{r.n_genes}} genes</td>
    <td>${{r.standalone_auc.toFixed(3)}}</td><td>${{r.comp_abs_r.toFixed(3)}}</td>
    <td>${{badge(r.trad_qc)}}</td><td>${{badge(r.unmatched_5d_verdict)}}</td><td>${{badge(r.fixed_5d_verdict)}}</td><td>${{badge(r.nnls_verdict)}}</td>
    <td>${{badge(r.nusvr_verdict)}}</td><td>${{badge(r.mvl2_verdict)}}</td><td>${{badge(r.rf_verdict)}}</td><td>${{badge(r.redraw_verdict)}}</td>
  </tr>`).join('');
}}
function exportCatalogCSV() {{
  const rows = getFilteredCatalog();
  if (!rows.length) return;
  const cols = Object.keys(rows[0]);
  const lines = [cols.join(',')].concat(rows.map(r => cols.map(c => JSON.stringify(r[c] ?? '')).join(',')));
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([lines.join('\\n')], {{type:'text/csv'}}));
  a.download = 'compbench_72_panel_audit.csv'; a.click();
}}
function renderCEL() {{
  const q = document.getElementById('celSearch').value.toLowerCase();
  const fl = document.getElementById('celFlag').value;
  const rows = CEL.filter(r => (fl === 'ALL' || r.batch_flag === fl) && (!q || JSON.stringify(r).toLowerCase().includes(q)));
  document.getElementById('celCount').textContent = `Showing ${{rows.length}} of ${{CEL.length}} biopsies`;
  document.getElementById('celBody').innerHTML = rows.map(r => `<tr>
    <td><strong>${{r.gse16134_gsm}}</strong></td><td>${{r.gse10334_identical_gsm}}</td><td>${{r.patient_id}}</td>
    <td>${{r.label}}</td><td>${{r.scan_year}}</td>
    <td><span class="badge ${{r.batch_flag.includes('2008')||r.batch_flag.includes('Overlap')?'b-FAIL':'b-PASS'}}">${{r.batch_flag}}</span></td>
  </tr>`).join('');
}}
renderCatalog();
renderCEL();
</script>
</body>
</html>"""
    out_idx = DOCS / "index.html"
    out_idx.write_text(html, encoding="utf-8")
    print(f"  Generated {out_idx} ({out_idx.stat().st_size / 1024:.1f} KB)")


def package_hf_demo_cohorts():
    print("\n[4] Packaging Compact Built-in Cohorts (<25 MB total) for HF Spaces (app/demo_data/)")
    oral_panels, _ = load_panels(PROC / "oral_42_panels.json")
    uc_panels, _ = load_panels(PROC / "uc_20_panels.json")
    ps_panels, _ = load_panels(PROC / "psoriasis_panels.json")
    all_panel_genes = {g for d in (oral_panels, uc_panels, ps_panels) for gs in d.values() for g in gs}

    oral_bulk = load_bulk_matrix(
        PROC / "gse16134.npz",
        gene2probe_path=PROC / "gpl570_gene2probe.json",
    )
    uc87 = load_bulk_matrix(PROC / "gse87466.npz", gene2probe_path=PROC / "gpl13158_gene2probe.json")
    uc193 = load_bulk_matrix(PROC / "gse193677_colon.npz", gene2probe_path=PROC / "gse193677_gene2probe.json")
    rect = np.asarray(uc193["region"]) == "Rectum"
    uc193_rect = {
        "X": uc193["X"][rect],
        "gene_names": uc193["gene_names"],
        "sample_ids": [s for s, m in zip(uc193["sample_ids"], rect) if m],
        "label": uc193["label"][rect],
        "patient": uc193["patient"][rect],
    }
    g133 = load_bulk_matrix(
        PROC / "gse13355_psoriasis.npz",
        gene2probe_path=PROC / "gpl570_gene2probe.json",
    )
    g121 = load_bulk_matrix(PROC / "gse121212_psoriasis_rnaseq.npz")

    specs = [
        ("oral_gse16134", "Oral Periodontitis (GSE16134)", oral_bulk, load_markers(REFS / "oral_gse152042_150_markers.csv"), load_signature_matrix(REFS / "oral_gse164241_sigmatrix.csv")),
        ("uc_gse87466", "Intestinal UC Microarray (GSE87466)", uc87, load_markers(REFS / "colon_gse214695_150_markers.json"), load_signature_matrix(REFS / "colon_gse214695_sigmatrix.csv")),
        ("uc_gse193677_rectum", "Intestinal UC External RNA-seq Rectum (GSE193677)", uc193_rect, load_markers(REFS / "colon_gse214695_150_markers.json"), load_signature_matrix(REFS / "colon_gse214695_sigmatrix.csv")),
        ("psoriasis_gse13355", "Cutaneous Psoriasis Microarray (GSE13355)", g133, load_markers(REFS / "skin_gse162183_150_markers.json"), load_signature_matrix(REFS / "skin_gse162183_sigmatrix.csv")),
        ("psoriasis_gse121212", "Cutaneous Psoriasis External RNA-seq (GSE121212)", g121, load_markers(REFS / "skin_gse162183_150_markers.json"), load_signature_matrix(REFS / "skin_gse162183_sigmatrix.csv")),
    ]

    tot_bytes = 0
    for key, disp, bulk, markers, sig_df in specs:
        X, genes = bulk["X"], bulk["gene_names"]
        p_nnls, _ = estimate_composition(X, genes, method="nnls", ref_markers=markers, sig_matrix=sig_df, bulk_is_log2=True)
        p_svr, _ = estimate_composition(X, genes, method="nu_svr", ref_markers=markers, sig_matrix=sig_df, bulk_is_log2=True, nu_grid=(0.5,))

        # Compactly retain all marker genes + all curated panel genes + top 3,500 most variable background genes
        must_keep = {g for gs in markers.values() for g in gs} | all_panel_genes
        gvars = np.var(X, axis=0)
        top_idx = set(np.argsort(gvars)[-3500:].tolist())
        keep_idx = sorted([i for i, g in enumerate(genes) if (g in must_keep) or (i in top_idx)])
        X_sub = X[:, keep_idx].astype(np.float32)
        g_sub = np.asarray([genes[i] for i in keep_idx], dtype=object)

        out_npz = APP_DEMO / f"{key}.npz"
        np.savez_compressed(
            out_npz,
            X=X_sub,
            gene_names=g_sub,
            sample_ids=np.asarray(bulk["sample_ids"], dtype=object),
            label=np.asarray(bulk["label"], dtype=np.int8),
            patient=np.asarray(bulk["patient"], dtype=object),
            nnls_props=p_nnls.astype(np.float32),
            nusvr_props=p_svr.astype(np.float32),
        )
        (APP_DEMO / f"{key}_meta.json").write_text(
            json.dumps({"display_name": disp, "markers": markers}, indent=2), encoding="utf-8"
        )
        sz = out_npz.stat().st_size
        tot_bytes += sz
        print(f"  Packaged {key:22s}: X={X_sub.shape} | size={sz / 1e6:.2f} MB")
    print(f"  Total app/demo_data size: {tot_bytes / 1e6:.2f} MB")


if __name__ == "__main__":
    build_showcase_html_reports()
    cat, cel = export_catalog_and_cel_ledgers()
    build_github_pages_portal(cat, cel)
    package_hf_demo_cohorts()
