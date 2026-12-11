#!/usr/bin/env python3
"""Sensitivity 6: Built-In S-Mode Deconvolution, Oral External Bulk RNA-seq Frozen Transfer,
and Fixed-Biology Nadeau-Bengio Confidence Interval Calibration (Supplementary Tables S10f1-S10f3).

Outputs (all inside repository):
  - data/processed/gse173078_oral_rnaseq.npz (n=24: 12 Periodontitis vs 12 Healthy)
  - data/processed/gse223924_oral_rnaseq.npz (n=20: 10 Periodontitis vs 10 Healthy)
  - results/stage04_oral_external_rnaseq_transfer.csv
  - results/stage04_oral_external_panels_detail.csv
  - results/stage04_smode_deconv_audit.csv
  - results/stage04_ci_calibration_audit.csv
"""

from __future__ import annotations

import gzip
import json
import time
import urllib.request
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from compbench.benchmark import run_composition_benchmark, run_frozen_external_transfer
from compbench.hygiene import run_hygiene_audit
from compbench.io import load_bulk_matrix, load_markers, load_panels, load_signature_matrix
from compbench.models import fit_logistic, predict_logistic
from compbench.stats import (
    fast_auc,
    logloss,
    make_patient_folds,
    nadeau_bengio_cv_ci,
    patient_clustered_bootstrap_ci,
    scale_train,
    scale_train_batch,
    welch_t,
)

OUT_ROOT = Path(__file__).resolve().parents[1]
REFS = OUT_ROOT / "data/refs"
PROC = OUT_ROOT / "data/processed"
ORAL_RAW = OUT_ROOT / "data/oral_ext_raw"
RES = OUT_ROOT / "results"
ORAL_RAW.mkdir(parents=True, exist_ok=True)
RES.mkdir(parents=True, exist_ok=True)


def _download_if_missing(url: str, dest: Path, retries: int = 3) -> Path:
    if dest.exists() and dest.stat().st_size > 100:
        return dest
    for attempt in range(1, retries + 1):
        try:
            print(f"  Downloading {dest.name} (attempt {attempt})...")
            urllib.request.urlretrieve(url, dest)
            if dest.exists() and dest.stat().st_size > 100:
                return dest
        except Exception as exc:
            if attempt == retries:
                raise RuntimeError(f"Failed to download {url}: {exc}") from exc
            time.sleep(2.0 * attempt)
    return dest


def _build_hgnc_mapper() -> dict[str, str]:
    df = pd.read_csv(
        REFS / "hgnc_complete_set.txt.gz",
        sep="\t",
        usecols=["symbol", "alias_symbol", "prev_symbol"],
        dtype=str,
    )
    alias_map: dict[str, str] = {}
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


def _prepare_gse173078(alias_map: dict[str, str]) -> dict:
    rc_path = _download_if_missing(
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE173nnn/GSE173078/suppl/GSE173078_rnaseq_raw_counts.txt.gz",
        ORAL_RAW / "GSE173078_rnaseq_raw_counts.txt.gz",
    )
    sm_path = _download_if_missing(
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE173nnn/GSE173078/matrix/GSE173078_series_matrix.txt.gz",
        ORAL_RAW / "GSE173078_series_matrix.txt.gz",
    )
    titles, gsms, batches, phenos = [], [], [], []
    with gzip.open(sm_path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("!Sample_title\t"):
                titles = [x.strip().strip('"') for x in line.rstrip("\r\n").split("\t")[1:]]
            elif line.startswith("!Sample_geo_accession\t"):
                gsms = [x.strip().strip('"') for x in line.rstrip("\r\n").split("\t")[1:]]
            elif line.startswith("!Sample_characteristics_ch1\t"):
                vals = [x.strip().strip('"') for x in line.rstrip("\r\n").split("\t")[1:]]
                if vals and vals[0].lower().startswith("batch:"):
                    batches = [v.split(":", 1)[-1].strip() for v in vals]
                elif vals and vals[0].lower().startswith("phenotype:"):
                    phenos = [v.split(":", 1)[-1].strip() for v in vals]
            elif line.startswith("!series_matrix_table_begin"):
                break

    meta_by_id: dict[str, dict[str, str]] = {}
    for i, title in enumerate(titles):
        sid = title.split("_")[0].strip()
        meta_by_id[sid] = {
            "gsm": gsms[i] if i < len(gsms) else sid,
            "phenotype": phenos[i] if i < len(phenos) else "",
            "batch": batches[i] if i < len(batches) else "unknown",
        }

    df_rc = pd.read_csv(rc_path, sep="\t")
    df_rc.columns = [str(c).strip().strip('"') for c in df_rc.columns]
    df_rc.index = [str(g).strip().strip('"') for g in df_rc.index]

    keep_cols, labels, gsms_keep, batches_keep = [], [], [], []
    for col in df_rc.columns:
        info = meta_by_id.get(col)
        if not info:
            continue
        ph = info["phenotype"].lower()
        if ph == "periodontitis":
            keep_cols.append(col)
            labels.append(1)
            gsms_keep.append(info["gsm"])
            batches_keep.append(info["batch"])
        elif ph == "healthy":
            keep_cols.append(col)
            labels.append(0)
            gsms_keep.append(info["gsm"])
            batches_keep.append(info["batch"])

    assert len(keep_cols) == 24 and sum(labels) == 12, (
        f"Unexpected GSE173078 counts: total={len(keep_cols)}, cases={sum(labels)}"
    )
    sub = df_rc[keep_cols].copy()
    sub.index = [alias_map.get(str(g).strip().upper(), str(g).strip().upper()) for g in sub.index]
    sub = sub.groupby(level=0).sum()
    counts = sub.to_numpy(dtype=np.float64).T
    lib = counts.sum(axis=1, keepdims=True)
    X_log = np.log2(counts / np.maximum(lib, 1.0) * 1e6 + 1.0)
    expr_mask = (counts > 0).mean(axis=0) >= 0.05
    X_out = X_log[:, expr_mask].astype(np.float32)
    genes_out = np.asarray([str(g) for g in sub.index[expr_mask]], dtype=object)
    y_out = np.asarray(labels, dtype=np.int64)
    pat_out = np.asarray(keep_cols, dtype=object)
    gsm_out = np.asarray(gsms_keep, dtype=object)
    batch_out = np.asarray(batches_keep, dtype=object)

    out_npz = PROC / "gse173078_oral_rnaseq.npz"
    np.savez_compressed(
        out_npz,
        X=X_out,
        probe_ids=genes_out,
        label=y_out,
        patient=pat_out,
        gsm=gsm_out,
        batch=batch_out,
    )
    return {
        "X": X_out.astype(np.float64),
        "gene_names": [str(g) for g in genes_out],
        "label": y_out,
        "patient": pat_out,
        "sample_ids": gsm_out,
        "batch": batch_out,
    }


def _prepare_gse223924(alias_map: dict[str, str]) -> dict:
    rc_path = _download_if_missing(
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE223nnn/GSE223924/suppl/GSE223924_raw_count.csv.gz",
        ORAL_RAW / "GSE223924_raw_count.csv.gz",
    )
    _download_if_missing(
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE223nnn/GSE223924/matrix/GSE223924_series_matrix.txt.gz",
        ORAL_RAW / "GSE223924_series_matrix.txt.gz",
    )
    df_rc = pd.read_csv(rc_path, index_col=0)
    keep_cols, labels = [], []
    for col in df_rc.columns:
        c = str(col).strip()
        if c.startswith("PT"):
            keep_cols.append(col)
            labels.append(1)
        elif c.startswith("H"):
            keep_cols.append(col)
            labels.append(0)

    assert len(keep_cols) == 20 and sum(labels) == 10, (
        f"Unexpected GSE223924 counts: total={len(keep_cols)}, cases={sum(labels)}"
    )
    sub = df_rc[keep_cols].copy()
    sub.index = [alias_map.get(str(g).strip().upper(), str(g).strip().upper()) for g in sub.index]
    sub = sub.groupby(level=0).sum()
    counts = sub.to_numpy(dtype=np.float64).T
    lib = counts.sum(axis=1, keepdims=True)
    X_log = np.log2(counts / np.maximum(lib, 1.0) * 1e6 + 1.0)
    expr_mask = (counts > 0).mean(axis=0) >= 0.05
    X_out = X_log[:, expr_mask].astype(np.float32)
    genes_out = np.asarray([str(g) for g in sub.index[expr_mask]], dtype=object)
    y_out = np.asarray(labels, dtype=np.int64)
    pat_out = np.asarray([str(c) for c in keep_cols], dtype=object)

    out_npz = PROC / "gse223924_oral_rnaseq.npz"
    np.savez_compressed(
        out_npz,
        X=X_out,
        probe_ids=genes_out,
        label=y_out,
        patient=pat_out,
        gsm=pat_out,
    )
    return {
        "X": X_out.astype(np.float64),
        "gene_names": [str(g) for g in genes_out],
        "label": y_out,
        "patient": pat_out,
        "sample_ids": pat_out,
    }


def _load_control_a() -> dict:
    gsms, genders = [], []
    with gzip.open(PROC / "GSE193677_series_matrix.txt.gz", "rt", errors="replace") as f:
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
    d = np.load(PROC / "gse193677_colon.npz", allow_pickle=True)
    X_all = d["X"].astype(np.float64)
    genes = [str(g).upper() for g in d["probe_ids"]]
    pats_all = [str(p) for p in d["patient"]]
    gsms_all = [str(g) for g in d["gsm"]]
    keep = [i for i, g in enumerate(gsms_all) if g in gsm2sex]
    return {
        "X": X_all[keep],
        "gene_names": genes,
        "label": np.asarray([gsm2sex[gsms_all[i]] for i in keep], dtype=int),
        "patient": np.asarray([pats_all[i] for i in keep], dtype=object),
        "panels": {
            "POS_SEX_5G": ["XIST", "RPS4Y1", "DDX3Y", "KDM5D", "UTY"],
            "REF_COMMON_5G": ["ACTB", "GAPDH", "B2M", "RPLP0", "PPIA"],
            "REF_NO_B2M_4G": ["ACTB", "GAPDH", "RPLP0", "PPIA"],
        },
        "markers": load_markers(REFS / "colon_gse214695_150_markers.json"),
        "sig": load_signature_matrix(REFS / "colon_gse214695_sigmatrix.csv"),
    }


def _load_control_b(alias_map: dict[str, str]) -> dict:
    df_rc = pd.read_csv(OUT_ROOT / "data/psoriasis_raw/GSE121212_readcount.txt.gz", sep="\t", index_col=0)
    keep_cols, labels, patients = [], [], []
    seen_pat = set()
    for col in df_rc.columns:
        c = str(col)
        is_pso = c.startswith("PSO_") and c.endswith("_lesional")
        is_ad = c.startswith("AD_") and (c.endswith("_lesional") or c.endswith("_chronic_lesion"))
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
    X_log = np.log2(counts / np.maximum(lib, 1.0) * 1e6 + 1.0)
    expr_mask = (counts > 0).mean(axis=0) >= 0.05
    return {
        "X": X_log[:, expr_mask],
        "gene_names": [str(g) for g in sub.index[expr_mask]],
        "label": np.asarray(labels, dtype=int),
        "patient": np.asarray(patients, dtype=object),
        "panels": {
            "POS_IL17_IL13_6G": ["IL17A", "IL17F", "IL36G", "NOS2", "IL13", "CCL26"],
            "REF_COMMON_5G": ["ACTB", "GAPDH", "B2M", "RPLP0", "PPIA"],
            "REF_NO_B2M_4G": ["ACTB", "GAPDH", "RPLP0", "PPIA"],
        },
        "markers": load_markers(REFS / "skin_gse162183_150_markers.json"),
        "sig": load_signature_matrix(REFS / "skin_gse162183_sigmatrix.csv"),
    }


def _gen_fixed_biology_cohort(
    rng: np.random.Generator,
    W_c: np.ndarray,
    W_z: np.ndarray,
    n_patients: int = 120,
    intrinsic_effect: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_comp, n_genes = W_c.shape
    n_case = int(round(n_patients * 0.65))
    pat_y = np.array([1] * n_case + [0] * (n_patients - n_case))
    rng.shuffle(pat_y)
    pat = np.repeat(np.arange(n_patients), 2)
    y = np.repeat(pat_y, 2)
    N = len(y)

    mu_shift = np.array([1.15, 0.85, -1.05, 0.45, 0.35])
    C = y[:, None] * mu_shift[None, :] + rng.normal(0.0, 0.45, (n_patients, n_comp))[pat] + rng.normal(0.0, 0.75, (N, n_comp))
    C = (C - C.mean(axis=0)) / C.std(axis=0, ddof=1)
    Z_bg = y[:, None] * np.array([[0.60, -0.50, 0.40]]) + rng.normal(0.0, 0.40, (n_patients, 3))[pat] + rng.normal(0.0, 0.85, (N, 3))
    Z_bg = (Z_bg - Z_bg.mean(axis=0)) / Z_bg.std(axis=0, ddof=1)
    X = C @ W_c + Z_bg @ W_z + rng.normal(0.0, 1.0, (N, n_genes))

    if intrinsic_effect > 0.0:
        A = np.column_stack([np.ones(N), C])
        yo = y.astype(np.float64) - A @ np.linalg.lstsq(A, y.astype(np.float64), rcond=None)[0]
        yo = (yo - yo.mean()) / max(float(yo.std(ddof=1)), 1e-8)
        pu = rng.normal(0.0, 0.35, n_patients)[pat]
        for g in range(150, 156):
            X[:, g] += intrinsic_effect * yo + 0.30 * (pu + rng.normal(0.0, 0.85, N))
    return X, y, pat


def _eval_fixed_bio_batch(args: tuple[int, np.ndarray, np.ndarray, float, int, int, bool]) -> list[dict]:
    bio_id, W_c, W_z, eff, seed_base, n_trials, compute_ci = args
    t_idx = np.arange(150, 156)
    R, K = 10, 5
    out = []
    for ti in range(n_trials):
        X, y, pat = _gen_fixed_biology_cohort(
            np.random.default_rng(seed_base + ti), W_c, W_z, n_patients=120, intrinsic_effect=eff
        )
        N = len(y)
        repeats = make_patient_folds(pat, y, seed=seed_base + 10000 + ti, n_repeats=R, n_folds=K)
        pb = np.zeros((R, N), dtype=np.float64)
        pf = np.zeros((R, N), dtype=np.float64)
        fdll = np.zeros((R, K), dtype=np.float64)
        fdauc = np.zeros((R, K), dtype=np.float64)
        for r_i, folds in enumerate(repeats):
            for f_i, (tr, te) in enumerate(folds):
                mu = X[tr].mean(axis=0)
                sd = X[tr].std(axis=0, ddof=1)
                sd = np.where(~np.isfinite(sd) | (sd < 1e-8), 1.0, sd)
                Ztr = (X[tr] - mu) / sd
                Zte = (X[te] - mu) / sd
                Btr = np.column_stack([Ztr[:, k * 30 : (k + 1) * 30].mean(axis=1) for k in range(5)])
                Bte = np.column_stack([Zte[:, k * 30 : (k + 1) * 30].mean(axis=1) for k in range(5)])
                Btr, Bte = scale_train_batch(Btr, Bte)
                sgn = np.where(welch_t(X[tr][:, t_idx], y[tr]) >= 0.0, 1.0, -1.0)
                s_tr, s_te = scale_train((Ztr[:, t_idx] * sgn).mean(axis=1), (Zte[:, t_idx] * sgn).mean(axis=1))
                p0 = predict_logistic(fit_logistic(Btr, y[tr], lam=1.0), Bte)
                p1 = predict_logistic(
                    fit_logistic(np.column_stack([Btr, s_tr]), y[tr], lam=1.0),
                    np.column_stack([Bte, s_te]),
                )
                pb[r_i, te] = p0
                pf[r_i, te] = p1
                fdll[r_i, f_i] = logloss(y[te], p0) - logloss(y[te], p1)
                fdauc[r_i, f_i] = fast_auc(y[te], p1) - fast_auc(y[te], p0)
        obs_dll = float(np.mean([logloss(y, pb[r_i]) - logloss(y, pf[r_i]) for r_i in range(R)]))
        obs_dauc = float(np.mean([fast_auc(y, pf[r_i]) - fast_auc(y, pb[r_i]) for r_i in range(R)]))
        rec = {"bio_id": bio_id, "trial": ti, "obs_dll": obs_dll, "obs_dauc": obs_dauc}
        if compute_ci:
            b_oof = patient_clustered_bootstrap_ci(y, pat, pb, pf, n_boot=200, seed=seed_base + 20000 + ti)
            b_nb = nadeau_bengio_cv_ci(fdll, fdauc, obs_dll, obs_dauc)
            rec.update(
                {
                    "oof_lo": b_oof["ci_lo_dll"],
                    "oof_hi": b_oof["ci_hi_dll"],
                    "nb_lo": b_nb["ci_lo_dll"],
                    "nb_hi": b_nb["ci_hi_dll"],
                }
            )
        out.append(rec)
    return out


def run_module1_oral_external(alias_map: dict[str, str]) -> pd.DataFrame:
    print("\n=== MODULE 1: Oral External Bulk RNA-seq Frozen-Model Transfer (GSE173078 + GSE223924) ===")
    g173 = _prepare_gse173078(alias_map)
    g223 = _prepare_gse223924(alias_map)
    oral_disc = load_bulk_matrix(PROC / "gse16134.npz", gene2probe_path=PROC / "gpl570_gene2probe.json")
    oral_panels, oral_dirs = load_panels(PROC / "oral_42_panels.json")
    oral_markers = load_markers(REFS / "oral_gse152042_150_markers.csv")
    oral_sig = load_signature_matrix(REFS / "oral_gse164241_sigmatrix.csv")

    hyg_173 = run_hygiene_audit(
        g173["X"], g173["sample_ids"], g173["label"], g173["patient"], g173["gene_names"],
        batch=g173["batch"], X_other=oral_disc["X"], ids_other=oral_disc["sample_ids"], genes_other=oral_disc["gene_names"],
    )
    hyg_223 = run_hygiene_audit(
        g223["X"], g223["sample_ids"], g223["label"], g223["patient"], g223["gene_names"],
        X_other=g173["X"], ids_other=g173["sample_ids"], genes_other=g173["gene_names"],
    )
    print(f"  Hygiene GSE173078 (n=24): overall={hyg_173['overall_status']}, batch_p={hyg_173['batch_confounding']['p_value']:.4f}, cross_vs_GSE16134_max_r={hyg_173['cross_cohort_duplicates']['max_pairwise_r']:.4f}")
    print(f"  Hygiene GSE223924 (n=20): overall={hyg_223['overall_status']}, cross_vs_GSE173078_max_r={hyg_223['cross_cohort_duplicates']['max_pairwise_r']:.4f}")

    # Pooled external cohort (N=44) over shared genes between GSE173078 and GSE223924
    g223_map = {g: i for i, g in enumerate(g223["gene_names"])}
    sh_ext = [g for g in g173["gene_names"] if g in g223_map]
    i173 = [g173["gene_names"].index(g) for g in sh_ext]
    i223 = [g223_map[g] for g in sh_ext]
    X_pool = np.vstack([g173["X"][:, i173], g223["X"][:, i223]])
    y_pool = np.concatenate([g173["label"], g223["label"]])
    strata_pool = np.array(["GSE173078"] * len(g173["label"]) + ["GSE223924"] * len(g223["label"]), dtype=object)

    cohorts = [
        ("Oral_Ext_GSE173078_n24", g173["X"], g173["gene_names"], g173["label"], None),
        ("Oral_Ext_GSE223924_n20", g223["X"], g223["gene_names"], g223["label"], None),
        ("Oral_Ext_Pooled_N44", X_pool, sh_ext, y_pool, strata_pool),
    ]

    summary_rows = []
    detail_frames = []
    for cname, X_e, g_e, y_e, st_e in cohorts:
        for dm in ("marker_proxy", "nnls_smode", "nu_svr", "nu_svr_smode"):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                df_tr = run_frozen_external_transfer(
                    X_disc=oral_disc["X"],
                    gene_names_disc=oral_disc["gene_names"],
                    label_disc=oral_disc["label"],
                    X_ext=X_e,
                    gene_names_ext=g_e,
                    label_ext=y_e,
                    panels=oral_panels,
                    compartment_markers=oral_markers,
                    sig_matrix=oral_sig if dm != "marker_proxy" else None,
                    deconv_method=dm,
                    directions=oral_dirs if oral_dirs else None,
                    ext_strata=st_e,
                    B=1000,
                    n_bins=20,
                    lam=1.0,
                    n_boot=1000,
                    seed=42,
                    n_jobs=8,
                )
            df_tr.insert(0, "cohort", cname)
            detail_frames.append(df_tr)

            sub_u = df_tr[df_tr["null_design"] == "unmatched"].set_index("panel_id")
            sub_f = df_tr[df_tr["null_design"] == "frozen_discovery"].set_index("panel_id")
            p38_f = sub_f.loc["P38"] if "P38" in sub_f.index else None
            p06_f = sub_f.loc["P06"] if "P06" in sub_f.index else None
            row = {
                "cohort": cname,
                "n_samples": int(len(y_e)),
                "n_cases": int(y_e.sum()),
                "n_controls": int((1 - y_e).sum()),
                "deconv_method": dm,
                "n_panels": int(len(sub_f)),
                "med_standalone_ext_auc": round(float(sub_f["standalone_ext_auc"].median()), 4),
                "med_abs_corr_1d_comp": round(float(sub_f["abs_corr_1d_comp"].median()), 4),
                "med_base_auc": round(float(sub_f["base_auc"].median()), 4),
                "med_obs_dll": round(float(sub_f["obs_dll"].median()), 5),
                "med_obs_dauc": round(float(sub_f["obs_dauc"].median()), 5),
                "t1_pos_dll": int(sub_u["positive_primary"].sum()),
                "t1_min_q_dll": round(float(sub_u["q_dll"].min()), 4),
                "t2_pos_dll": int(sub_f["positive_primary"].sum()),
                "t2_min_q_dll": round(float(sub_f["q_dll"].min()), 4),
                "t2_pos_dauc": int(sub_f["positive_secondary_dauc"].sum()),
                "t2_min_q_dauc": round(float(sub_f["q_dauc"].min()), 4),
                "p38_obs_dll": round(float(p38_f["obs_dll"]), 5) if p38_f is not None else np.nan,
                "p38_t2_p_dll": round(float(p38_f["p_dll"]), 4) if p38_f is not None else np.nan,
                "p38_t2_q_dll": round(float(p38_f["q_dll"]), 4) if p38_f is not None else np.nan,
                "p38_t2_pos": bool(p38_f["positive_primary"]) if p38_f is not None else False,
                "p06_obs_dll": round(float(p06_f["obs_dll"]), 5) if p06_f is not None else np.nan,
                "p06_t2_q_dll": round(float(p06_f["q_dll"]), 4) if p06_f is not None else np.nan,
                "p06_t2_pos": bool(p06_f["positive_primary"]) if p06_f is not None else False,
                "hygiene_status": hyg_173["overall_status"] if "173078" in cname else (hyg_223["overall_status"] if "223924" in cname else "PASS"),
            }
            summary_rows.append(row)
            print(
                f"  [{cname} | {dm}] base_AUC={row['med_base_auc']:.4f} | standalone_AUC={row['med_standalone_ext_auc']:.4f} | "
                f"|r|_1D={row['med_abs_corr_1d_comp']:.3f} | T1={row['t1_pos_dll']}/42 | "
                f"T2(dLL)={row['t2_pos_dll']}/42 (min q={row['t2_min_q_dll']:.4f}) | T2(dAUC)={row['t2_pos_dauc']}/42 | "
                f"P38: dLL={row['p38_obs_dll']:.4f}, p={row['p38_t2_p_dll']:.4f}, q={row['p38_t2_q_dll']:.4f}, pos={row['p38_t2_pos']}"
            )

    df_sum = pd.DataFrame(summary_rows)
    df_det = pd.concat(detail_frames, ignore_index=True)
    df_sum.to_csv(RES / "stage04_oral_external_rnaseq_transfer.csv", index=False)
    df_det.to_csv(RES / "stage04_oral_external_panels_detail.csv", index=False)
    return df_sum


def run_module2_smode_deconv(alias_map: dict[str, str]) -> pd.DataFrame:
    print("\n=== MODULE 2: Built-In Empirical-Bayes S-Mode Deconvolution Audit ===")
    oral_disc = load_bulk_matrix(PROC / "gse16134.npz", gene2probe_path=PROC / "gpl570_gene2probe.json")
    oral_panels, _ = load_panels(PROC / "oral_42_panels.json")
    oral_markers = load_markers(REFS / "oral_gse152042_150_markers.csv")
    oral_sig = load_signature_matrix(REFS / "oral_gse164241_sigmatrix.csv")

    uc_disc = load_bulk_matrix(PROC / "gse87466.npz", gene2probe_path=PROC / "gpl13158_gene2probe.json")
    uc_ext_all = load_bulk_matrix(PROC / "gse193677_colon.npz", gene2probe_path=PROC / "gse193677_gene2probe.json")
    uc_d_raw = np.load(PROC / "gse193677_colon.npz", allow_pickle=True)
    rect_mask = np.asarray([str(r) == "Rectum" for r in uc_d_raw["region"]], dtype=bool)
    uc_panels, _ = load_panels(PROC / "uc_20_panels.json")
    uc_markers = load_markers(REFS / "colon_gse214695_150_markers.json")
    uc_sig = load_signature_matrix(REFS / "colon_gse214695_sigmatrix.csv")
    uc_disc_t = {g: float(abs(v)) for g, v in zip(uc_disc["gene_names"], welch_t(uc_disc["X"], uc_disc["label"]))}

    skin_disc = load_bulk_matrix(PROC / "gse13355_psoriasis.npz", gene2probe_path=PROC / "gpl570_gene2probe.json")
    skin_ext = load_bulk_matrix(PROC / "gse121212_psoriasis_rnaseq.npz")
    skin_panels, _ = load_panels(PROC / "psoriasis_panels.json")
    skin_markers = load_markers(REFS / "skin_gse162183_150_markers.json")
    skin_sig = load_signature_matrix(REFS / "skin_gse162183_sigmatrix.csv")
    skin_disc_t = {g: float(abs(v)) for g, v in zip(skin_disc["gene_names"], welch_t(skin_disc["X"], skin_disc["label"]))}

    ctrl_a = _load_control_a()
    ctrl_b = _load_control_b(alias_map)

    jobs = [
        ("Oral_GSE16134_array", oral_disc["X"], oral_disc["gene_names"], oral_disc["label"], oral_disc["patient"], oral_panels, oral_markers, oral_sig, None, 1000, ("unmatched", "fixed")),
        ("UC_GSE193677_rnaseq_colon", uc_ext_all["X"], uc_ext_all["gene_names"], uc_ext_all["label"], uc_ext_all["patient"], uc_panels, uc_markers, uc_sig, uc_disc_t, 500, ("unmatched", "fixed", "frozen_discovery")),
        ("UC_GSE193677_rnaseq_rectum", uc_ext_all["X"][rect_mask], uc_ext_all["gene_names"], uc_ext_all["label"][rect_mask], uc_ext_all["patient"][rect_mask], uc_panels, uc_markers, uc_sig, uc_disc_t, 500, ("unmatched", "fixed", "frozen_discovery")),
        ("Psoriasis_GSE121212_rnaseq", skin_ext["X"], skin_ext["gene_names"], skin_ext["label"], skin_ext["patient"], skin_panels, skin_markers, skin_sig, skin_disc_t, 500, ("unmatched", "fixed", "frozen_discovery")),
        ("ControlA_GSE193677_sex", ctrl_a["X"], ctrl_a["gene_names"], ctrl_a["label"], ctrl_a["patient"], ctrl_a["panels"], ctrl_a["markers"], ctrl_a["sig"], None, 500, ("unmatched", "fixed")),
        ("ControlB_GSE121212_pso_vs_ad", ctrl_b["X"], ctrl_b["gene_names"], ctrl_b["label"], ctrl_b["patient"], ctrl_b["panels"], ctrl_b["markers"], ctrl_b["sig"], None, 500, ("unmatched", "fixed")),
    ]

    rows = []
    for cname, X, genes, y, pat, panels, markers, sig, disc_t, B_val, nds in jobs:
        for dm in ("nnls_smode", "nu_svr_smode"):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                df = run_composition_benchmark(
                    X=X, gene_names=genes, label=y, patient=pat, panels=panels,
                    compartment_markers=markers, sig_matrix=sig, deconv_method=dm,
                    evaluator="equal_weight_l2", discovery_abs_t=disc_t,
                    B=B_val, n_repeats=10, n_folds=5, n_bins=20, lam=1.0, seed=42,
                    null_designs=nds, baselines=("multi_d",), n_boot=200,
                    exclude_sig_genes_from_bg=True, n_jobs=8,
                )
            sub_u = df[df["null_design"] == "unmatched"]
            sub_f = df[df["null_design"] == "fixed"]
            sub_fz = df[df["null_design"] == "frozen_discovery"]
            rec = {
                "cohort": cname,
                "deconv_method": dm,
                "n_panels": int(len(sub_f)),
                "med_base_auc": round(float(sub_f["base_auc"].median()), 4),
                "med_obs_dll": round(float(sub_f["obs_dll"].median()), 5),
                "t1_pos": int(sub_u["positive_primary"].sum()),
                "t1_min_q": round(float(sub_u["q_dll"].min()), 4),
                "t2_fixed_pos": int(sub_f["positive_primary"].sum()),
                "t2_fixed_min_q": round(float(sub_f["q_dll"].min()), 4),
                "t2_frozen_pos": int(sub_fz["positive_primary"].sum()) if len(sub_fz) else -1,
                "t2_frozen_min_q": round(float(sub_fz["q_dll"].min()), 4) if len(sub_fz) else np.nan,
            }
            rows.append(rec)
            print(
                f"  [{cname} | {dm}] base_AUC={rec['med_base_auc']:.4f} | T1={rec['t1_pos']}/{rec['n_panels']} | "
                f"T2_fixed={rec['t2_fixed_pos']}/{rec['n_panels']} (min q={rec['t2_fixed_min_q']:.4f}) | "
                f"T2_frozen={rec['t2_frozen_pos'] if rec['t2_frozen_pos'] >= 0 else 'N/A'}"
            )

    df_smode = pd.DataFrame(rows)
    df_smode.to_csv(RES / "stage04_smode_deconv_audit.csv", index=False)
    return df_smode


def run_module3_ci_calibration(alias_map: dict[str, str]) -> pd.DataFrame:
    print("\n=== MODULE 3: Fixed-Biology Unconditional CI Coverage & Nadeau-Bengio Verification ===")
    n_bios = 5
    n_oracle = 120
    n_eval = 60  # 5 * 60 = 300 null trials + 300 alt trials

    bio_params = []
    for b in range(n_bios):
        rng_b = np.random.default_rng(31000 + b)
        W_c = rng_b.normal(0.0, 0.70, size=(5, 2500)) * rng_b.uniform(0.2, 1.5, size=(1, 2500))
        for k in range(5):
            W_c[:, k * 30 : (k + 1) * 30] = 0.05
            W_c[k, k * 30 : (k + 1) * 30] = 2.0
        # Ensure coherent positive marginal alignment on target genes 150..155 (matching published case-enriched panels)
        W_c[0, 150:156] = np.abs(W_c[0, 150:156]) + 0.3
        W_c[1, 150:156] = np.abs(W_c[1, 150:156]) + 0.2
        W_z = rng_b.normal(0.0, 0.45, size=(3, 2500))
        bio_params.append((b, W_c, W_z))

    rows = []
    for mode_name, eff in (("FixedBio_NoisyProxy_Null", 0.0), ("FixedBio_NoisyProxy_Alt", 0.35)):
        oracle_tasks = [(b, W_c, W_z, eff, 40000 + b * 1000 + (50000 if eff > 0 else 0), n_oracle, False) for b, W_c, W_z in bio_params]
        eval_tasks = [(b, W_c, W_z, eff, 140000 + b * 1000 + (50000 if eff > 0 else 0), n_eval, True) for b, W_c, W_z in bio_params]
        with ProcessPoolExecutor(max_workers=8) as ex:
            oracle_res = list(ex.map(_eval_fixed_bio_batch, oracle_tasks))
            eval_res = list(ex.map(_eval_fixed_bio_batch, eval_tasks))

        mu_by_bio = {b: float(np.mean([r["obs_dll"] for r in res_b])) for (b, _, _), res_b in zip(bio_params, oracle_res)}
        flat_eval = [r for sub in eval_res for r in sub]
        grand_mu = float(np.mean([r["obs_dll"] for r in flat_eval]))

        cov_oof_own = float(np.mean([r["oof_lo"] <= mu_by_bio[r["bio_id"]] <= r["oof_hi"] for r in flat_eval]))
        cov_nb_own = float(np.mean([r["nb_lo"] <= mu_by_bio[r["bio_id"]] <= r["nb_hi"] for r in flat_eval]))
        cov_oof_grand = float(np.mean([r["oof_lo"] <= grand_mu <= r["oof_hi"] for r in flat_eval]))
        cov_nb_grand = float(np.mean([r["nb_lo"] <= grand_mu <= r["nb_hi"] for r in flat_eval]))
        w_oof = float(np.mean([r["oof_hi"] - r["oof_lo"] for r in flat_eval]))
        w_nb = float(np.mean([r["nb_hi"] - r["nb_lo"] for r in flat_eval]))
        pos_oof = float(np.mean([r["oof_lo"] > 0.0 for r in flat_eval]))
        pos_nb = float(np.mean([r["nb_lo"] > 0.0 for r in flat_eval]))

        rows.append(
            {
                "section": "Simulation_FixedBiology",
                "target": mode_name,
                "n_trials_or_panels": len(flat_eval),
                "mean_obs_dll": round(grand_mu, 5),
                "fixed_oof_cov_own_mu": round(cov_oof_own, 4),
                "nadeau_bengio_cov_own_mu": round(cov_nb_own, 4),
                "fixed_oof_cov_grand_mu": round(cov_oof_grand, 4),
                "nadeau_bengio_cov_grand_mu": round(cov_nb_grand, 4),
                "fixed_oof_mean_width": round(w_oof, 5),
                "nadeau_bengio_mean_width": round(w_nb, 5),
                "fixed_oof_lo_gt_0_rate": round(pos_oof, 4),
                "nadeau_bengio_lo_gt_0_rate": round(pos_nb, 4),
                "t1_pos_nb": -1,
                "t2_pos_nb": -1,
                "notes": f"5 fixed biologies x {n_eval} eval trials (oracle={n_oracle}/bio); mu_range=[{min(mu_by_bio.values()):.4f}, {max(mu_by_bio.values()):.4f}]",
            }
        )
        print(
            f"  [{mode_name}] mean_dLL={grand_mu:.4f} | own-mu cov: fixed_oof={cov_oof_own:.1%} -> nadeau_bengio={cov_nb_own:.1%} | "
            f"width: {w_oof:.4f} -> {w_nb:.4f} | lo>0: oof={pos_oof:.1%}, nb={pos_nb:.1%}"
        )

    # Real external cohorts under ci_method="nadeau_bengio" (20x5 CV, B=1000, marker_proxy, equal_weight_l2)
    uc_ext_all = load_bulk_matrix(PROC / "gse193677_colon.npz", gene2probe_path=PROC / "gse193677_gene2probe.json")
    uc_d_raw = np.load(PROC / "gse193677_colon.npz", allow_pickle=True)
    rect_mask = np.asarray([str(r) == "Rectum" for r in uc_d_raw["region"]], dtype=bool)
    uc_panels, _ = load_panels(PROC / "uc_20_panels.json")
    uc_markers = load_markers(REFS / "colon_gse214695_150_markers.json")

    skin_ext = load_bulk_matrix(PROC / "gse121212_psoriasis_rnaseq.npz")
    skin_panels, _ = load_panels(PROC / "psoriasis_panels.json")
    skin_markers = load_markers(REFS / "skin_gse162183_150_markers.json")

    ctrl_a = _load_control_a()
    ctrl_b = _load_control_b(alias_map)

    real_jobs = [
        ("UC_GSE193677_rnaseq_colon", uc_ext_all["X"], uc_ext_all["gene_names"], uc_ext_all["label"], uc_ext_all["patient"], uc_panels, uc_markers),
        ("UC_GSE193677_rnaseq_rectum", uc_ext_all["X"][rect_mask], uc_ext_all["gene_names"], uc_ext_all["label"][rect_mask], uc_ext_all["patient"][rect_mask], uc_panels, uc_markers),
        ("Psoriasis_GSE121212_rnaseq", skin_ext["X"], skin_ext["gene_names"], skin_ext["label"], skin_ext["patient"], skin_panels, skin_markers),
        ("ControlA_GSE193677_sex", ctrl_a["X"], ctrl_a["gene_names"], ctrl_a["label"], ctrl_a["patient"], ctrl_a["panels"], ctrl_a["markers"]),
        ("ControlB_GSE121212_pso_vs_ad", ctrl_b["X"], ctrl_b["gene_names"], ctrl_b["label"], ctrl_b["patient"], ctrl_b["panels"], ctrl_b["markers"]),
    ]
    for cname, X, genes, y, pat, panels, markers in real_jobs:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            df_nb = run_composition_benchmark(
                X=X, gene_names=genes, label=y, patient=pat, panels=panels,
                compartment_markers=markers, deconv_method="marker_proxy",
                evaluator="equal_weight_l2", B=1000, n_repeats=20, n_folds=5,
                n_bins=20, lam=1.0, seed=42, null_designs=("unmatched", "fixed"),
                baselines=("multi_d",), n_boot=0, ci_method="nadeau_bengio", n_jobs=8,
            )
        sub_u = df_nb[df_nb["null_design"] == "unmatched"]
        sub_f = df_nb[df_nb["null_design"] == "fixed"]
        rows.append(
            {
                "section": "RealCohort_NadeauBengio",
                "target": cname,
                "n_trials_or_panels": int(len(sub_f)),
                "mean_obs_dll": round(float(sub_f["obs_dll"].median()), 5),
                "fixed_oof_cov_own_mu": np.nan,
                "nadeau_bengio_cov_own_mu": np.nan,
                "fixed_oof_cov_grand_mu": np.nan,
                "nadeau_bengio_cov_grand_mu": np.nan,
                "fixed_oof_mean_width": np.nan,
                "nadeau_bengio_mean_width": round(float((sub_f["ci_hi_dll"] - sub_f["ci_lo_dll"]).median()), 5),
                "fixed_oof_lo_gt_0_rate": np.nan,
                "nadeau_bengio_lo_gt_0_rate": round(float((sub_f["ci_lo_dll"] > 0.0).mean()), 4),
                "t1_pos_nb": int(sub_u["positive_primary"].sum()),
                "t2_pos_nb": int(sub_f["positive_primary"].sum()),
                "notes": f"20x5 CV B=1000 marker_proxy equal_weight_l2; T1_min_q={sub_u['q_dll'].min():.4f}, T2_min_q={sub_f['q_dll'].min():.4f}",
            }
        )
        print(
            f"  [Real NB | {cname}] T1={int(sub_u['positive_primary'].sum())}/{len(sub_u)} | "
            f"T2={int(sub_f['positive_primary'].sum())}/{len(sub_f)} (min q={sub_f['q_dll'].min():.4f}) | "
            f"NB lo>0: {int((sub_f['ci_lo_dll'] > 0).sum())}/{len(sub_f)}"
        )

    df_ci = pd.DataFrame(rows)
    df_ci.to_csv(RES / "stage04_ci_calibration_audit.csv", index=False)
    return df_ci


def main() -> None:
    import sys

    only = set(sys.argv[1].split(",")) if len(sys.argv) > 1 else {"1", "2", "3"}
    t0 = time.time()
    alias_map = _build_hgnc_mapper()
    if "1" in only:
        run_module1_oral_external(alias_map)
    if "2" in only:
        run_module2_smode_deconv(alias_map)
    if "3" in only:
        run_module3_ci_calibration(alias_map)
    print(f"\nSelected Sensitivity 6 modules ({sorted(only)}) completed in {time.time() - t0:.1f} s.")


if __name__ == "__main__":
    main()
