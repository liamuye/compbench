#!/usr/bin/env python3
"""Dual-track real human RNA-seq biological positive controls for CompBench.

Evaluates both Track 1 (unmatched random panels) and Track 2 (|t|-matched fixed-identity panels)
under equal_weight_l2 and multivariate_l2 on two real human RNA-seq tasks:
  A. GSE193677 Colon RNA-seq: biological sex (Male vs. Female; N=633 biopsies, 467 patients)
     testing POS_SEX_5G vs. common reference controls REF_COMMON_5G and REF_NO_B2M_4G.
  B. GSE121212 Skin Lesional RNA-seq: inflamed-vs-inflamed Psoriasis (PSO) vs. Atopic Dermatitis (AD)
     - Primary full cohort (N=55 unique patients: 28 PSO_lesional vs. 27 AD [21 _lesional + 6 _chronic_lesion])
     - Sensitivity subset (N=49 unique patients: 28 PSO_lesional vs. 21 AD_lesional)
     testing POS_IL17_IL13_6G vs. REF_COMMON_5G and REF_NO_B2M_4G, alongside per-gene Welch t
     diagnostics documenting IFN-responsive B2M differential expression in inflamed skin.
"""

from __future__ import annotations

import gzip
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

from compbench.benchmark import run_composition_benchmark
from compbench.io import load_markers

OUT_ROOT = Path(__file__).resolve().parents[1]
REFS = OUT_ROOT / "data/refs"
PROC = OUT_ROOT / "data/processed"
RES = OUT_ROOT / "results"
RES.mkdir(parents=True, exist_ok=True)


def build_hgnc_mapper() -> dict[str, str]:
    hgnc_path = REFS / "hgnc_complete_set.txt.gz"
    alias_map: dict[str, str] = {}
    if not hgnc_path.exists():
        return alias_map
    df = pd.read_csv(hgnc_path, sep="\t", usecols=["symbol", "alias_symbol", "prev_symbol"], dtype=str)
    for _, row in df.iterrows():
        sym = str(row["symbol"]).strip().upper()
        if not sym or sym == "NAN":
            continue
        alias_map[sym] = sym
        for col in ("prev_symbol", "alias_symbol"):
            val = str(row[col])
            if val and val != "nan":
                for tok in val.replace('"', "").split("|"):
                    tok = tok.strip().upper()
                    if tok and tok not in alias_map:
                        alias_map[tok] = sym
    return alias_map


def gene_welch_diagnostics(
    cohort_name: str,
    X: np.ndarray,
    genes: list[str],
    y: np.ndarray,
    check_genes: list[str],
) -> list[dict]:
    g2i = {g: i for i, g in enumerate(genes)}
    rows = []
    for g in check_genes:
        if g not in g2i:
            continue
        v = X[:, g2i[g]]
        x1, x0 = v[y == 1], v[y == 0]
        t_stat, p_val = sp_stats.ttest_ind(x1, x0, equal_var=False)
        rows.append(
            {
                "cohort": cohort_name,
                "gene": g,
                "mean_class1": float(x1.mean()),
                "mean_class0": float(x0.mean()),
                "diff_log2cpm": float(x1.mean() - x0.mean()),
                "welch_t": float(t_stat),
                "abs_welch_t": float(abs(t_stat)),
                "p_value": float(p_val),
            }
        )
    return rows


def run_gse193677_sex_control() -> tuple[pd.DataFrame, list[dict]]:
    sm_path = PROC / "GSE193677_series_matrix.txt.gz"
    npz_path = PROC / "gse193677_colon.npz"
    mk_path = REFS / "colon_gse214695_150_markers.csv"

    gsms, genders = [], []
    with gzip.open(sm_path, "rt", errors="replace") as f:
        for line in f:
            if line.startswith("!Sample_geo_accession"):
                gsms = [x.strip().strip('"') for x in line.rstrip("\n").split("\t")[1:]]
            elif line.startswith("!Sample_characteristics_ch1") and "demographics_gender:" in line:
                genders = [x.strip().strip('"') for x in line.rstrip("\n").split("\t")[1:]]
            elif line.startswith("!series_matrix_table_begin"):
                break
    gsm2sex = {}
    for g, s in zip(gsms, genders):
        sl = s.lower()
        if "male" in sl and "female" not in sl:
            gsm2sex[g] = 1
        elif "female" in sl:
            gsm2sex[g] = 0

    d = np.load(npz_path, allow_pickle=True)
    X_all = d["X"].astype(np.float64)
    genes = [str(g).upper() for g in d["probe_ids"]]
    pats_all = [str(p) for p in d["patient"]]
    gsms_all = [str(g) for g in d["gsm"]]

    keep = [i for i, g in enumerate(gsms_all) if g in gsm2sex]
    X = X_all[keep]
    y = np.asarray([gsm2sex[gsms_all[i]] for i in keep], dtype=int)
    pats = np.asarray([pats_all[i] for i in keep], dtype=object)
    n_pts = len(set(pats))
    print(f"[Control A] GSE193677 Colon Biological Sex: N={len(y)} ({y.sum()} Male, {(1-y).sum()} Female), patients={n_pts}")

    diag = gene_welch_diagnostics("GSE193677_colon_sex", X, genes, y, ["ACTB", "GAPDH", "B2M", "RPLP0", "PPIA"])
    markers = load_markers(mk_path)
    panels = {
        "POS_SEX_5G": ["XIST", "RPS4Y1", "DDX3Y", "KDM5D", "UTY"],
        "REF_COMMON_5G": ["ACTB", "GAPDH", "B2M", "RPLP0", "PPIA"],
        "REF_NO_B2M_4G": ["ACTB", "GAPDH", "RPLP0", "PPIA"],
    }

    frames = []
    for ev in ("equal_weight_l2", "multivariate_l2"):
        df = run_composition_benchmark(
            X=X,
            gene_names=genes,
            label=y,
            patient=pats,
            panels=panels,
            compartment_markers=markers,
            deconv_method="marker_proxy",
            evaluator=ev,
            baselines=("multi_d",),
            null_designs=("unmatched", "fixed"),
            B=1000,
            n_repeats=20,
            n_folds=5,
            n_boot=300,
            seed=42,
        )
        df.insert(0, "cohort", "GSE193677_colon_sex")
        df["N"] = len(y)
        df["n_patients"] = n_pts
        df["full_auc"] = df["base_auc"] + df["obs_dauc"]
        frames.append(df)
    return pd.concat(frames, ignore_index=True), diag


def _run_gse121212_subset(
    df_rc: pd.DataFrame,
    alias_map: dict[str, str],
    markers: dict[str, list[str]],
    include_chronic_ad: bool,
    cohort_tag: str,
) -> tuple[pd.DataFrame, list[dict]]:
    keep_cols, labels, patients = [], [], []
    seen_pat = set()
    for col in df_rc.columns:
        c = str(col)
        is_pso = c.startswith("PSO_") and c.endswith("_lesional")
        is_ad = c.startswith("AD_") and (
            c.endswith("_lesional") or (include_chronic_ad and c.endswith("_chronic_lesion"))
        )
        if not (is_pso or is_ad):
            continue
        pat = "_".join(c.split("_")[:2])
        if pat in seen_pat:
            continue
        seen_pat.add(pat)
        keep_cols.append(col)
        labels.append(1 if is_pso else 0)
        patients.append(pat)

    sub = df_rc[keep_cols].copy()
    sub.index = [alias_map.get(str(g).strip().upper(), str(g).strip().upper()) for g in sub.index]
    sub = sub.groupby(level=0).sum()

    counts = sub.to_numpy(dtype=np.float64).T
    lib = counts.sum(axis=1, keepdims=True)
    cpm = counts / np.maximum(lib, 1.0) * 1e6
    X_log = np.log2(cpm + 1.0)
    expr_mask = (counts > 0).mean(axis=0) >= 0.05
    X = X_log[:, expr_mask]
    genes = [str(g) for g in sub.index[expr_mask]]
    y = np.asarray(labels, dtype=int)
    pats = np.asarray(patients, dtype=object)
    n_pts = len(set(pats))
    print(f"[Control B] {cohort_tag}: N={len(y)} ({y.sum()} PSO, {(1-y).sum()} AD), patients={n_pts}, G={len(genes)}")

    diag = gene_welch_diagnostics(cohort_tag, X, genes, y, ["ACTB", "GAPDH", "B2M", "RPLP0", "PPIA"])
    panels = {
        "POS_IL17_IL13_6G": ["IL17A", "IL17F", "IL36G", "NOS2", "IL13", "CCL26"],
        "REF_COMMON_5G": ["ACTB", "GAPDH", "B2M", "RPLP0", "PPIA"],
        "REF_NO_B2M_4G": ["ACTB", "GAPDH", "RPLP0", "PPIA"],
    }

    frames = []
    for ev in ("equal_weight_l2", "multivariate_l2"):
        df = run_composition_benchmark(
            X=X,
            gene_names=genes,
            label=y,
            patient=pats,
            panels=panels,
            compartment_markers=markers,
            deconv_method="marker_proxy",
            evaluator=ev,
            baselines=("multi_d",),
            null_designs=("unmatched", "fixed"),
            B=1000,
            n_repeats=20,
            n_folds=5,
            n_boot=300,
            seed=42,
        )
        df.insert(0, "cohort", cohort_tag)
        df["N"] = len(y)
        df["n_patients"] = n_pts
        df["full_auc"] = df["base_auc"] + df["obs_dauc"]
        frames.append(df)
    return pd.concat(frames, ignore_index=True), diag


def main():
    alias_map = build_hgnc_mapper()
    df_a, diag_a = run_gse193677_sex_control()

    rc_path = OUT_ROOT / "data/psoriasis_raw/GSE121212_readcount.txt.gz"
    mk_path = OUT_ROOT / "data/refs/skin_gse162183_150_markers.json"
    df_rc = pd.read_csv(rc_path, sep="\t", index_col=0)
    markers = json.loads(mk_path.read_text())

    df_b55, diag_b55 = _run_gse121212_subset(
        df_rc, alias_map, markers, include_chronic_ad=True, cohort_tag="GSE121212_skin_pso_vs_ad_n55"
    )
    df_b49, diag_b49 = _run_gse121212_subset(
        df_rc, alias_map, markers, include_chronic_ad=False, cohort_tag="GSE121212_skin_pso_vs_ad_n49"
    )

    out = pd.concat([df_a, df_b55, df_b49], ignore_index=True)
    out_path = RES / "real_positive_controls.csv"
    out.to_csv(out_path, index=False)

    diag_df = pd.DataFrame(diag_a + diag_b55 + diag_b49)
    diag_path = RES / "real_positive_controls_gene_diag.csv"
    diag_df.to_csv(diag_path, index=False)

    cols = [
        "cohort", "panel_id", "evaluator", "null_design", "N",
        "base_auc", "full_auc", "obs_dll", "ci_lo_dll", "null_p95_dll",
        "p_dll", "q_dll", "positive_primary",
    ]
    print("\nDual-Track Real Biological Positive Controls Summary:")
    print(out[cols].to_string(index=False))
    print("\nCommon Reference Gene Welch t Diagnostics (B2M check):")
    print(diag_df.to_string(index=False))
    print(f"\nSaved {out_path} ({len(out)} rows) and {diag_path} ({len(diag_df)} rows)")


if __name__ == "__main__":
    main()
