"""CompBench: Streamlit Web Application (Hugging Face Spaces Ready)."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

# Allow importing compbench directly from sibling src/ when deployed standalone or in-repo
APP_DIR = Path(__file__).resolve().parent
SRC_DIR = APP_DIR.parent / "src"
if SRC_DIR.exists() and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from compbench.benchmark import run_full_audit
from compbench.report import generate_html_report

DEMO_DIR = APP_DIR / "demo_data"
DOCS_DATA = APP_DIR.parent / "docs/data"


@st.cache_data(show_spinner=False)
def load_builtin_cohort(cohort_key: str) -> dict | None:
    npz_path = DEMO_DIR / f"{cohort_key}.npz"
    meta_path = DEMO_DIR / f"{cohort_key}_meta.json"
    if not npz_path.exists() or not meta_path.exists():
        return None
    d = np.load(npz_path, allow_pickle=True)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    out = {
        "X": d["X"].astype(np.float64),
        "gene_names": [str(g) for g in d["gene_names"]],
        "sample_ids": [str(s) for s in d["sample_ids"]],
        "label": d["label"].astype(int),
        "patient": d["patient"],
        "markers": meta["markers"],
        "display_name": meta["display_name"],
        "nnls_props": d["nnls_props"].astype(np.float64) if "nnls_props" in d else None,
        "nusvr_props": d["nusvr_props"].astype(np.float64) if "nusvr_props" in d else None,
    }
    return out


@st.cache_data(show_spinner=False)
def load_catalog_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    cat_path = DOCS_DATA / "audit_catalog.json"
    cel_path = DOCS_DATA / "cel_overlap_ledger.json"
    if not cat_path.exists():
        cat_path = DEMO_DIR / "audit_catalog.json"
    if not cel_path.exists():
        cel_path = DEMO_DIR / "cel_overlap_ledger.json"
    cat_df = pd.DataFrame(json.loads(cat_path.read_text(encoding="utf-8"))) if cat_path.exists() else pd.DataFrame()
    cel_df = pd.DataFrame(json.loads(cel_path.read_text(encoding="utf-8"))) if cel_path.exists() else pd.DataFrame()
    return cat_df, cel_df


def run_builtin_panel_audit(
    cohort_data: dict,
    genes: list[str],
    panel_name: str,
    baseline_mode: str,
    evaluator: str,
    B: int = 200,
    n_repeats: int = 5,
) -> dict:
    """Core testable helper executing an online panel audit on a built-in cohort."""
    ext_props = None
    deconv_method = "marker_proxy"
    if baseline_mode == "Precomputed NNLS" and cohort_data.get("nnls_props") is not None:
        deconv_method = "external"
        ext_props = cohort_data["nnls_props"]
    elif baseline_mode == "Precomputed nu-SVR" and cohort_data.get("nusvr_props") is not None:
        deconv_method = "external"
        ext_props = cohort_data["nusvr_props"]

    return run_full_audit(
        X=cohort_data["X"],
        gene_names=cohort_data["gene_names"],
        sample_ids=cohort_data["sample_ids"],
        label=cohort_data["label"],
        patient=cohort_data["patient"],
        panels={panel_name: genes},
        compartment_markers=cohort_data["markers"],
        external_proportions=ext_props,
        deconv_methods=(deconv_method,),
        evaluators=(evaluator,),
        null_designs=("unmatched", "fixed", "fold_adaptive", "per_fold_redraw"),
        cohort_name=cohort_data["display_name"],
        B=B,
        n_repeats=n_repeats,
        n_folds=5,
        n_boot=150,
        seed=42,
    )


def main():
    st.set_page_config(page_title="CompBench Auditor", layout="wide")
    st.title("CompBench: Bulk Transcriptomic Signature Auditor")
    st.caption(
        "Audit bulk gene panels against blind single-cell cellular composition baselines, "
        "calibrated fixed-identity matched random nulls, and cohort hygiene checks."
    )

    tab1, tab2, tab3 = st.tabs(
        ["1. Quick Panel Auditor", "2. Custom Cohort Upload", "3. 72-Panel Benchmark & CEL Lookup"]
    )

    with tab1:
        col_l, col_r = st.columns([1, 2])
        with col_l:
            available = {
                "oral_gse16134": "Oral Periodontitis (GSE16134, n=307)",
                "uc_gse87466": "Intestinal UC Microarray (GSE87466, n=108)",
                "uc_gse193677_rectum": "Intestinal UC External RNA-seq Rectum (GSE193677, n=369)",
                "psoriasis_gse13355": "Cutaneous Psoriasis Microarray (GSE13355, n=122)",
                "psoriasis_gse121212": "Cutaneous Psoriasis External RNA-seq (GSE121212, n=66)",
            }
            cohort_key = st.selectbox("Built-in Benchmark Cohort", list(available.keys()), format_func=lambda k: available[k])
            panel_name = st.text_input("Panel Name", value="Candidate_Signature")
            gene_input = st.text_area(
                "Paste 3–20 HGNC Gene Symbols (comma, semicolon, or newline separated)",
                value="BTG2, CXCL12, FABP4, CLDN10, PPBP, RGS1, LGALSL, RIF1",
                height=110,
            )
            baseline_mode = st.selectbox("Composition Baseline", ["Marker Proxy (5D)", "Precomputed NNLS", "Precomputed nu-SVR"])
            evaluator = st.selectbox("Incremental Evaluator", ["equal_weight_l2", "multivariate_l2"])
            B_val = st.slider("Matched Random Panels (B)", min_value=50, max_value=500, value=200, step=50)
            R_val = st.slider("CV Repeats (R × 5-fold)", min_value=3, max_value=10, value=5, step=1)
            run_btn = st.button("Run CompBench Audit", type="primary", use_container_width=True)

        with col_r:
            if run_btn:
                cohort_data = load_builtin_cohort(cohort_key)
                if cohort_data is None:
                    st.error(f"Built-in cohort archive `{cohort_key}.npz` not found in `app/demo_data/`.")
                else:
                    raw_tokens = gene_input.replace(";", ",").replace("\n", ",").split(",")
                    genes = [g.strip().upper() for g in raw_tokens if g.strip()]
                    if len(genes) < 2:
                        st.warning("Please enter at least 2 valid HGNC gene symbols.")
                    else:
                        with st.spinner("Running composition-adjusted CV and matched random-null audit..."):
                            res = run_builtin_panel_audit(
                                cohort_data, genes, panel_name, baseline_mode, evaluator, B=B_val, n_repeats=R_val
                            )
                        s = res["summary"]
                        m1, m2, m3, m4 = st.columns(4)
                        m1.metric("5D Base AUC", f"{s['median_baseline_5d_auc']:.3f}")
                        m2.metric("|r| vs 1D Comp", f"{s['median_panel_comp_abs_r']:.3f}")
                        t1_p = s.get("unmatched_null_positive_count", 0) > 0
                        t2_p = s["fixed_null_positive_count"] > 0
                        m3.metric("Dual-Track Class", f"T1{'+' if t1_p else '-'} T2{'+' if t2_p else '-'}")
                        m4.metric("Redraw SD Collapse", f"{s['median_sd_collapse_factor']:.2f}×")

                        st.subheader("Detailed Incremental Benchmark Output (Multi-D Composition)")
                        bdf = res["benchmark_df"]
                        st.dataframe(
                            bdf[bdf["baseline"] == "multi_d"][
                                ["null_design", "base_auc", "obs_dll", "ci_lo_dll", "null_p95_dll", "p_dll", "obs_dauc", "positive_primary", "dual_track_class"]
                            ],
                            use_container_width=True,
                        )
                        st.subheader("sigQC-Style Standalone QC vs. CompBench")
                        st.dataframe(res["sigqc_df"], use_container_width=True)

                        with tempfile.TemporaryDirectory() as tmpdir:
                            tmp_html = Path(tmpdir) / "report.html"
                            generate_html_report(res, tmp_html)
                            html_payload = tmp_html.read_text(encoding="utf-8")
                        st.download_button(
                            "Download Self-Contained HTML Audit Report",
                            data=html_payload,
                            file_name=f"compbench_{panel_name}_{cohort_key}.html",
                            mime="text/html",
                        )

    with tab2:
        st.markdown("Upload a **bulk expression CSV/TSV** (`samples × genes`, first column = sample IDs), **metadata CSV/TSV** (`sample_id,label,patient`), and **compartment markers JSON**.")
        f_expr = st.file_uploader("Bulk Expression CSV/TSV", type=["csv", "tsv"])
        f_meta = st.file_uploader("Sample Metadata CSV/TSV", type=["csv", "tsv"])
        f_mark = st.file_uploader("Compartment Markers JSON", type=["json"])
        custom_genes = st.text_input("Candidate Genes (comma-separated)", value="CD19,CXCR4,FABP4,FOS")
        if st.button("Audit Custom Cohort") and f_expr and f_meta and f_mark:
            sep_x = "\t" if str(f_expr.name).lower().endswith((".tsv", ".txt")) else ","
            sep_m = "\t" if str(f_meta.name).lower().endswith((".tsv", ".txt")) else ","
            df_x = pd.read_csv(f_expr, sep=sep_x, index_col=0)
            df_m_raw = pd.read_csv(f_meta, sep=sep_m)
            if "sample_id" not in df_m_raw.columns or "label" not in df_m_raw.columns:
                st.error("Metadata file must include `sample_id` and binary `label` columns.")
            else:
                df_m_raw["sample_id"] = df_m_raw["sample_id"].astype(str)
                df_x.index = df_x.index.astype(str)
                missing_ids = [sid for sid in df_x.index if sid not in set(df_m_raw["sample_id"])]
                if missing_ids:
                    st.error(f"Metadata missing {len(missing_ids)} sample ID(s) from expression matrix, e.g. {missing_ids[:5]}")
                else:
                    df_m = df_m_raw.set_index("sample_id").loc[df_x.index]
                    markers = json.loads(f_mark.read().decode("utf-8"))
                    genes = [g.strip() for g in custom_genes.split(",") if g.strip()]
                    pat = df_m["patient"].to_numpy() if "patient" in df_m.columns else df_x.index.to_numpy()
                    with st.spinner("Auditing uploaded cohort..."):
                        res = run_full_audit(
                            X=df_x.to_numpy(dtype=np.float64),
                            gene_names=list(df_x.columns),
                            sample_ids=list(df_x.index),
                            label=df_m["label"].astype(int).to_numpy(),
                            patient=pat,
                            panels={"Uploaded_Panel": genes},
                            compartment_markers=markers,
                            null_designs=("unmatched", "fixed", "fold_adaptive", "per_fold_redraw"),
                            cohort_name="Uploaded Custom Cohort",
                            B=100,
                            n_repeats=5,
                            n_boot=100,
                        )
                    st.success(f"Hygiene: {res['hygiene']['overall_status']} | 5D Base AUC: {res['summary']['median_baseline_5d_auc']:.3f}")
                    st.dataframe(res["benchmark_df"], use_container_width=True)

    with tab3:
        cat_df, cel_df = load_catalog_tables()
        if not cat_df.empty:
            st.subheader(f"Cross-Organ Curated Benchmark ({len(cat_df)} Published Signatures)")
            organ_f = st.multiselect("Filter Tissue / Organ", sorted(cat_df["organ"].unique()), default=sorted(cat_df["organ"].unique()))
            q_txt = st.text_input("Search by PMID, Panel ID, Pathway, or Gene Symbol", "")
            sub = cat_df[cat_df["organ"].isin(organ_f)]
            if q_txt.strip():
                mask = sub.astype(str).apply(lambda col: col.str.contains(q_txt.strip(), case=False, na=False)).any(axis=1)
                sub = sub[mask]
            st.dataframe(sub, use_container_width=True, height=340)
        if not cel_df.empty:
            st.subheader("GSE10334 / GSE16134 Raw CEL Deduplication & 2008 Batch Ledger")
            cel_q = st.text_input("Lookup GSM ID or Patient ID", "")
            csub = cel_df
            if cel_q.strip():
                cmask = csub.astype(str).apply(lambda col: col.str.contains(cel_q.strip(), case=False, na=False)).any(axis=1)
                csub = csub[cmask]
            st.dataframe(csub.head(100), use_container_width=True, height=280)


if __name__ == "__main__":
    main()
