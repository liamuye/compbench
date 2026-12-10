#!/usr/bin/env python3
"""Stage 03 Supplementary Sensitivity, Residual-Correlation, Cross-Atlas & Robustness Suite.

Pre-specified post-Stage 02 supplementary analyses (see review_stage03/ANALYSIS_PLAN.md):
  S3-A1: Conditional residual inter-gene correlation (rho_cond) diagnostics across all 6 arms + Controls A/B,
         plus greedy correlation-matched Track 2 sensitivity on external UC Colon, UC Rectum, Skin GSE121212,
         and Control B (PSO vs AD, N=55).
  S3-A2: Complete cohort hygiene persistence (UC GSE87466, GSE193677 within & cross-cohort, Skin GSE121212)
         + Oral GSE16134 non-2008 (N=274, 103 patients) sensitivity benchmark.
  S3-A3: Independent second gingival scRNA-seq atlas & 12-cell-type fine-resolution sensitivity
         (GSE164241 360 markers, 111,770 cells) vs GSE152042 5D baseline on Oral GSE16134.
  S3-A4: External robustness matrix (n_bins in {10,20,40}, lam in {0.1,1.0,10.0},
         nnls max_sig_genes in {150,300,500,1000}, seed in {42,101,2026}, and discovery-frozen gene directions).
"""

from __future__ import annotations

import gzip
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy import stats as sp_stats

import compbench
from compbench.benchmark import run_composition_benchmark
from compbench.hygiene import run_hygiene_audit
from compbench.io import load_bulk_matrix, load_markers, load_panels, load_signature_matrix
from compbench.models import fit_logistic, fit_logistic_batch, predict_logistic, predict_logistic_batch
from compbench.nulls import draw_distinct_by_bins
from compbench.stats import (
    bh_fdr,
    fast_auc,
    fast_auc_batch,
    logloss,
    logloss_batch,
    make_patient_folds,
    patient_clustered_bootstrap_ci,
    quantile_bins,
    scale_train,
    scale_train_batch,
    welch_t,
)

OUT_ROOT = Path(__file__).resolve().parents[1]
REFS = OUT_ROOT / "data/refs"
PROC = OUT_ROOT / "data/processed"
BENCH_IN = OUT_ROOT / "data/benchmark_inputs"
RES = OUT_ROOT / "results"
RES.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Shared data loaders (exact parity with experiments/02, 05, 05b)
# ---------------------------------------------------------------------------
def _build_hgnc_mapper() -> dict[str, str]:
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


def load_control_a_sex() -> dict:
    sm_path = PROC / "GSE193677_series_matrix.txt.gz"
    npz_path = PROC / "gse193677_colon.npz"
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
    return {
        "X": X_all[keep],
        "gene_names": genes,
        "label": np.asarray([gsm2sex[gsms_all[i]] for i in keep], dtype=int),
        "patient": np.asarray([pats_all[i] for i in keep], dtype=object),
        "sample_ids": [gsms_all[i] for i in keep],
        "panels": {
            "POS_SEX_5G": ["XIST", "RPS4Y1", "DDX3Y", "KDM5D", "UTY"],
            "REF_COMMON_5G": ["ACTB", "GAPDH", "B2M", "RPLP0", "PPIA"],
            "REF_NO_B2M_4G": ["ACTB", "GAPDH", "RPLP0", "PPIA"],
        },
        "markers": load_markers(REFS / "colon_gse214695_150_markers.json"),
    }


def load_control_b_pso_vs_ad_n55() -> dict:
    alias_map = _build_hgnc_mapper()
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
    cpm = counts / np.maximum(lib, 1.0) * 1e6
    X_log = np.log2(cpm + 1.0)
    expr_mask = (counts > 0).mean(axis=0) >= 0.05
    return {
        "X": X_log[:, expr_mask],
        "gene_names": [str(g) for g in sub.index[expr_mask]],
        "label": np.asarray(labels, dtype=int),
        "patient": np.asarray(patients, dtype=object),
        "sample_ids": [str(c) for c in keep_cols],
        "panels": {
            "POS_IL17_IL13_6G": ["IL17A", "IL17F", "IL36G", "NOS2", "IL13", "CCL26"],
            "REF_COMMON_5G": ["ACTB", "GAPDH", "B2M", "RPLP0", "PPIA"],
            "REF_NO_B2M_4G": ["ACTB", "GAPDH", "RPLP0", "PPIA"],
        },
        "markers": load_markers(REFS / "skin_gse162183_150_markers.json"),
    }


def load_all_cohorts() -> dict:
    v2_proc = PROC
    oral_bulk = load_bulk_matrix(
        PROC / "gse16134.npz",
        gene2probe_path=PROC / "gpl570_gene2probe.json",
    )
    oral_panels, _ = load_panels(PROC / "oral_42_panels.json")
    oral_markers_5d = load_markers(REFS / "oral_gse152042_150_markers.csv")
    oral_markers_12d = load_markers(REFS / "oral_gse164241_360_markers.csv")

    uc87 = load_bulk_matrix(v2_proc / "gse87466.npz", gene2probe_path=v2_proc / "gpl13158_gene2probe.json")
    uc193 = load_bulk_matrix(v2_proc / "gse193677_colon.npz", gene2probe_path=v2_proc / "gse193677_gene2probe.json")
    rect_mask = np.asarray(uc193["region"]) == "Rectum"
    uc193_rect = {
        "X": uc193["X"][rect_mask],
        "gene_names": uc193["gene_names"],
        "label": uc193["label"][rect_mask],
        "patient": uc193["patient"][rect_mask],
        "sample_ids": [s for s, m in zip(uc193["sample_ids"], rect_mask) if m],
    }
    uc_panels, _ = load_panels(v2_proc / "uc_20_panels.json")
    colon_markers = load_markers(REFS / "colon_gse214695_150_markers.json")
    colon_sig = load_signature_matrix(REFS / "colon_gse214695_sigmatrix.csv")

    g133 = load_bulk_matrix(
        PROC / "gse13355_psoriasis.npz",
        gene2probe_path=PROC / "gpl570_gene2probe.json",
    )
    g121 = load_bulk_matrix(PROC / "gse121212_psoriasis_rnaseq.npz")
    ps_panels, _ = load_panels(PROC / "psoriasis_panels.json")
    skin_markers = load_markers(REFS / "skin_gse162183_150_markers.json")
    skin_sig = load_signature_matrix(REFS / "skin_gse162183_sigmatrix.csv")

    return {
        "oral_bulk": oral_bulk,
        "oral_panels": oral_panels,
        "oral_markers_5d": oral_markers_5d,
        "oral_markers_12d": oral_markers_12d,
        "uc87": uc87,
        "uc193": uc193,
        "uc193_rect": uc193_rect,
        "uc_panels": uc_panels,
        "colon_markers": colon_markers,
        "colon_sig": colon_sig,
        "g133": g133,
        "g121": g121,
        "ps_panels": ps_panels,
        "skin_markers": skin_markers,
        "skin_sig": skin_sig,
        "ctrl_a": load_control_a_sex(),
        "ctrl_b": load_control_b_pso_vs_ad_n55(),
    }


# ---------------------------------------------------------------------------
# S3-A1: Conditional Residual Correlation (rho_cond) & Correlation-Matched Track 2
# ---------------------------------------------------------------------------
def _compute_signed_residual_unit_matrix(
    X: np.ndarray,
    genes: list[str],
    y: np.ndarray,
    markers: dict[str, list[str]],
) -> tuple[np.ndarray, np.ndarray]:
    """Return (U, abs_t) where U has unit-norm zero-mean columns of signed residuals after OLS on [1, y, C_5D]."""
    X_arr = np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    mu = X_arr.mean(axis=0)
    sd = X_arr.std(axis=0, ddof=1)
    sd = np.where(~np.isfinite(sd) | (sd < 1e-8), 1.0, sd)
    Z = (X_arr - mu) / sd

    g2i = {str(g).strip(): i for i, g in enumerate(genes)}
    c_cols = []
    for _, gs in markers.items():
        idx = [g2i[str(g).strip()] for g in gs if str(g).strip() in g2i]
        if idx:
            c_cols.append(Z[:, idx].mean(axis=1))
    C = np.column_stack(c_cols)
    C = (C - C.mean(axis=0)) / np.maximum(C.std(axis=0, ddof=1), 1e-8)

    design = np.column_stack([np.ones(len(y_arr)), y_arr, C])
    coef, _, _, _ = np.linalg.lstsq(design, Z, rcond=None)
    E = Z - design @ coef

    t_vals = welch_t(X_arr, y_arr.astype(int))
    sgn = np.where(t_vals >= 0, 1.0, -1.0)
    E_signed = E * sgn[None, :]
    E_signed = E_signed - E_signed.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(E_signed, axis=0, keepdims=True)
    norms = np.where(~np.isfinite(norms) | (norms < 1e-12), 1.0, norms)
    U = E_signed / norms
    return U, np.abs(t_vals)


def _panel_rho_stats(U: np.ndarray, idx: np.ndarray) -> tuple[float, float]:
    """Return (mean_signed_offdiag_rho, median_abs_offdiag_rho) for one gene set."""
    m = len(idx)
    if m < 2:
        return float("nan"), float("nan")
    U_sub = U[:, idx]
    R = U_sub.T @ U_sub
    iu = np.triu_indices(m, k=1)
    vals = R[iu]
    return float(np.mean(vals)), float(np.median(np.abs(vals)))


def _batch_rho_stats(U: np.ndarray, idx_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized (mean_signed_offdiag_rho, median_abs_offdiag_rho) for (B, m) panels."""
    B, m = idx_mat.shape
    if m < 2:
        return np.full(B, np.nan), np.full(B, np.nan)
    iu = np.triu_indices(m, k=1)
    means = np.empty(B, dtype=np.float64)
    med_abs = np.empty(B, dtype=np.float64)
    for b in range(B):
        U_sub = U[:, idx_mat[b]]
        vals = (U_sub.T @ U_sub)[iu]
        means[b] = float(np.mean(vals))
        med_abs[b] = float(np.median(np.abs(vals)))
    return means, med_abs


def _draw_corr_matched_panels(
    rng: np.random.Generator,
    U: np.ndarray,
    bg_by_bin: dict[int, np.ndarray],
    target_bins: np.ndarray,
    target_rho: float,
    B: int = 500,
    top_k: int = 15,
) -> np.ndarray:
    """Greedy correlation-targeted |t|-bin sampling building B fixed-identity panels matching target_rho."""
    m = len(target_bins)
    out = np.empty((B, m), dtype=np.int32)
    all_pool = np.concatenate([v for v in bg_by_bin.values() if len(v) > 0])
    bin_pools = {tb: (bg_by_bin[tb] if len(bg_by_bin.get(tb, [])) >= 1 else all_pool) for tb in set(int(x) for x in target_bins)}
    bin_U = {tb: U[:, pool] for tb, pool in bin_pools.items()}

    for b in range(B):
        order = rng.permutation(m)
        chosen: list[int] = []
        chosen_set: set[int] = set()
        sum_u = np.zeros(U.shape[0], dtype=np.float64)
        for step, slot in enumerate(order):
            tb = int(target_bins[slot])
            pool = bin_pools[tb]
            if step == 0:
                g = int(rng.choice(pool))
            else:
                mean_u = sum_u / step
                corrs = bin_U[tb].T @ mean_u  # mean signed correlation with already-selected genes
                if len(pool) <= top_k + len(chosen_set):
                    avail = np.array([i for i, gi in enumerate(pool) if int(gi) not in chosen_set], dtype=np.int32)
                    if len(avail) == 0:
                        avail_all = [int(gi) for gi in all_pool if int(gi) not in chosen_set]
                        g = int(rng.choice(avail_all))
                    else:
                        diffs = np.abs(corrs[avail] - target_rho)
                        k_eff = min(top_k, len(avail))
                        top_local = avail[np.argpartition(diffs, k_eff - 1)[:k_eff]]
                        g = int(pool[rng.choice(top_local)])
                else:
                    diffs = np.abs(corrs - target_rho)
                    # Mask already chosen genes in this bin
                    if chosen_set:
                        mask = np.isin(pool, list(chosen_set))
                        if mask.any():
                            diffs = diffs.copy()
                            diffs[mask] = np.inf
                    k_eff = min(top_k, int(np.isfinite(diffs).sum()))
                    if k_eff == 0:
                        avail_all = [int(gi) for gi in all_pool if int(gi) not in chosen_set]
                        g = int(rng.choice(avail_all))
                    else:
                        cand_pos = np.argpartition(diffs, k_eff - 1)[:k_eff]
                        g = int(pool[rng.choice(cand_pos)])
            out[b, slot] = g
            chosen.append(g)
            chosen_set.add(g)
            sum_u += U[:, g]
    return out


def _evaluate_custom_nulls_cv(
    cohort_name: str,
    X: np.ndarray,
    genes: list[str],
    label: np.ndarray,
    patient: np.ndarray,
    panels: dict[str, list[str]],
    markers: dict[str, list[str]],
    std_null_map: dict[str, np.ndarray],
    corr_null_map: dict[str, np.ndarray],
    rho_meta: dict[str, dict],
    n_repeats: int = 20,
    n_folds: int = 5,
    lam: float = 1.0,
    n_boot: int = 300,
    seed: int = 42,
) -> pd.DataFrame:
    """Evaluate observed panels against standard fixed and correlation-matched fixed nulls inside identical CV."""
    X_arr = np.asarray(X, dtype=np.float64)
    y = np.asarray(label, dtype=int)
    pat = np.asarray(patient)
    g2i = {str(g).strip(): i for i, g in enumerate(genes)}
    pids = [pid for pid, gs in panels.items() if any(str(g).strip() in g2i for g in gs)]
    target_idx = {pid: np.asarray([g2i[str(g).strip()] for g in panels[pid] if str(g).strip() in g2i], dtype=np.int32) for pid in pids}
    N = X_arr.shape[0]
    n_p = len(pids)
    B = std_null_map[pids[0]].shape[0]

    repeats = make_patient_folds(pat, y, seed=seed, n_repeats=n_repeats, n_folds=n_folds)
    pb_reps = np.zeros((n_p, n_repeats, N), dtype=np.float64)
    po_reps = np.zeros((n_p, n_repeats, N), dtype=np.float64)
    base_ll_acc = np.zeros(n_p, dtype=np.float64)
    obs_ll_acc = np.zeros(n_p, dtype=np.float64)
    base_auc_acc = np.zeros(n_p, dtype=np.float64)
    obs_auc_acc = np.zeros(n_p, dtype=np.float64)
    null_s_dll_acc = np.zeros((n_p, B), dtype=np.float64)
    null_c_dll_acc = np.zeros((n_p, B), dtype=np.float64)

    for r_i, folds in enumerate(repeats):
        pb_r = np.zeros((n_p, N), dtype=np.float64)
        po_r = np.zeros((n_p, N), dtype=np.float64)
        pns_r = np.zeros((n_p, N, B), dtype=np.float64)
        pnc_r = np.zeros((n_p, N, B), dtype=np.float64)
        for tr, te in folds:
            y_tr = y[tr]
            mu = X_arr[tr].mean(axis=0)
            sd = X_arr[tr].std(axis=0, ddof=1)
            sd = np.where(~np.isfinite(sd) | (sd < 1e-8), 1.0, sd)
            Z_tr = (X_arr[tr] - mu) / sd
            Z_te = (X_arr[te] - mu) / sd
            t_tr = welch_t(X_arr[tr], y_tr)
            sgn = np.where(t_tr >= 0, 1.0, -1.0)
            SZ_tr, SZ_te = Z_tr * sgn[None, :], Z_te * sgn[None, :]

            for pi, pid in enumerate(pids):
                p_set = set(panels[pid])
                cs_tr, cs_te = [], []
                for _, cgs in markers.items():
                    cidx = [g2i[g] for g in cgs if g not in p_set and g in g2i]
                    cs_tr.append(Z_tr[:, cidx].mean(axis=1))
                    cs_te.append(Z_te[:, cidx].mean(axis=1))
                B_tr, B_te = scale_train_batch(np.column_stack(cs_tr), np.column_stack(cs_te))

                t_idx = target_idx[pid]
                so_tr, so_te = scale_train(SZ_tr[:, t_idx].mean(axis=1), SZ_te[:, t_idx].mean(axis=1))
                pb_r[pi, te] = predict_logistic(fit_logistic(B_tr, y_tr, lam=lam), B_te)
                po_r[pi, te] = predict_logistic(
                    fit_logistic(np.column_stack([B_tr, so_tr]), y_tr, lam=lam),
                    np.column_stack([B_te, so_te]),
                )

                for ni, out_arr in ((std_null_map[pid], pns_r), (corr_null_map[pid], pnc_r)):
                    sn_tr = SZ_tr[:, ni].mean(axis=2)
                    sn_te = SZ_te[:, ni].mean(axis=2)
                    sn_tr, sn_te = scale_train_batch(sn_tr, sn_te)
                    coef = fit_logistic_batch(B_tr, sn_tr, y_tr, lam=lam)
                    out_arr[pi, te, :] = predict_logistic_batch(coef, B_te, sn_te)

        pb_reps[:, r_i, :] = pb_r
        po_reps[:, r_i, :] = po_r
        for pi in range(n_p):
            bl_r = logloss(y, pb_r[pi])
            base_ll_acc[pi] += bl_r
            obs_ll_acc[pi] += logloss(y, po_r[pi])
            base_auc_acc[pi] += fast_auc(y, pb_r[pi])
            obs_auc_acc[pi] += fast_auc(y, po_r[pi])
            null_s_dll_acc[pi] += bl_r - logloss_batch(y, pns_r[pi])
            null_c_dll_acc[pi] += bl_r - logloss_batch(y, pnc_r[pi])

    rows = []
    for pi, pid in enumerate(pids):
        obs_dll = float((base_ll_acc[pi] - obs_ll_acc[pi]) / n_repeats)
        base_auc = float(base_auc_acc[pi] / n_repeats)
        obs_dauc = float((obs_auc_acc[pi] - base_auc_acc[pi]) / n_repeats)

        ci = patient_clustered_bootstrap_ci(
            y, pat, pb_reps[pi], po_reps[pi], n_boot=n_boot, seed=seed + 1000 + pi
        )
        ci_lo_dll, ci_hi_dll = ci["ci_lo_dll"], ci["ci_hi_dll"]

        null_s_dll = null_s_dll_acc[pi] / n_repeats
        null_c_dll = null_c_dll_acc[pi] / n_repeats
        p_s = (1 + int(np.sum(null_s_dll >= obs_dll))) / (1 + B)
        p_c = (1 + int(np.sum(null_c_dll >= obs_dll))) / (1 + B)

        rm = rho_meta[pid]
        rows.append(
            {
                "cohort": cohort_name,
                "panel_id": pid,
                "n_genes": len(target_idx[pid]),
                "B": B,
                "base_auc": base_auc,
                "obs_dll": obs_dll,
                "obs_dauc": obs_dauc,
                "ci_lo_dll": ci_lo_dll,
                "ci_hi_dll": ci_hi_dll,
                "obs_rho_cond": rm["obs_rho_cond"],
                "std_null_rho_cond": rm["std_null_rho_cond"],
                "corr_matched_null_rho_cond": rm["corr_matched_null_rho_cond"],
                "corr_matched_unique_genes": rm["corr_matched_unique_genes"],
                "std_fixed_med_dll": float(np.median(null_s_dll)),
                "std_fixed_p95_dll": float(np.quantile(null_s_dll, 0.95)),
                "std_fixed_p_dll": p_s,
                "corr_matched_med_dll": float(np.median(null_c_dll)),
                "corr_matched_p95_dll": float(np.quantile(null_c_dll, 0.95)),
                "corr_matched_p_dll": p_c,
            }
        )

    df = pd.DataFrame(rows)
    df["std_fixed_q_dll"] = bh_fdr(df["std_fixed_p_dll"].to_numpy())
    df["corr_matched_q_dll"] = bh_fdr(df["corr_matched_p_dll"].to_numpy())
    df["std_fixed_pos"] = (
        (df["std_fixed_q_dll"] < 0.05)
        & np.isfinite(df["ci_lo_dll"])
        & (df["ci_lo_dll"] > 0.0)
        & (df["obs_dll"] > df["std_fixed_p95_dll"])
    )
    df["corr_matched_pos"] = (
        (df["corr_matched_q_dll"] < 0.05)
        & np.isfinite(df["ci_lo_dll"])
        & (df["ci_lo_dll"] > 0.0)
        & (df["obs_dll"] > df["corr_matched_p95_dll"])
    )
    return df


def run_s3_a1(data: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    print("\n================ [S3-A1] Conditional Residual Correlation (rho_cond) & Correlation-Matched Track 2 ================")
    t0 = time.time()

    # Load existing Stage 02 z_dll for correlation with delta_rho_cond
    dc = pd.read_csv(RES / "deconv_comparison_oral_uc.csv")
    pb = pd.read_csv(RES / "psoriasis_benchmark_all.csv")
    rpc = pd.read_csv(RES / "real_positive_controls.csv")

    def _get_z_map(cohort_id: str) -> dict[str, float]:
        if cohort_id in ("Oral_GSE16134", "UC_GSE87466_microarray", "UC_GSE193677_rnaseq_colon", "UC_GSE193677_rnaseq_rectum"):
            sub = dc[(dc["cohort"] == cohort_id) & (dc["deconv_method"] == "marker_proxy") & (dc["baseline"] == "multi_d") & (dc["null_design"] == "fixed")]
        elif cohort_id in ("Psoriasis_GSE13355_microarray", "Psoriasis_GSE121212_rnaseq"):
            sub = pb[(pb["cohort"] == cohort_id) & (pb["baseline"] == "multi_d") & (pb["null_design"] == "fixed")]
        else:
            sub = rpc[(rpc["cohort"] == cohort_id) & (rpc["evaluator"] == "equal_weight_l2") & (rpc["null_design"] == "fixed")]
        out = {}
        for _, r in sub.iterrows():
            sd_v = max(float(r["null_sd_dll"]), 1e-9)
            out[str(r["panel_id"])] = (float(r["obs_dll"]) - float(r["null_med_dll"])) / sd_v
        return out

    cohort_specs = [
        ("Oral_GSE16134", data["oral_bulk"]["X"], data["oral_bulk"]["gene_names"], data["oral_bulk"]["label"], data["oral_bulk"]["patient"], data["oral_panels"], data["oral_markers_5d"], False),
        ("UC_GSE87466_microarray", data["uc87"]["X"], data["uc87"]["gene_names"], data["uc87"]["label"], data["uc87"]["patient"], data["uc_panels"], data["colon_markers"], False),
        ("UC_GSE193677_rnaseq_colon", data["uc193"]["X"], data["uc193"]["gene_names"], data["uc193"]["label"], data["uc193"]["patient"], data["uc_panels"], data["colon_markers"], True),
        ("UC_GSE193677_rnaseq_rectum", data["uc193_rect"]["X"], data["uc193_rect"]["gene_names"], data["uc193_rect"]["label"], data["uc193_rect"]["patient"], data["uc_panels"], data["colon_markers"], True),
        ("Psoriasis_GSE13355_microarray", data["g133"]["X"], data["g133"]["gene_names"], data["g133"]["label"], data["g133"]["patient"], data["ps_panels"], data["skin_markers"], False),
        ("Psoriasis_GSE121212_rnaseq", data["g121"]["X"], data["g121"]["gene_names"], data["g121"]["label"], data["g121"]["patient"], data["ps_panels"], data["skin_markers"], True),
        ("GSE193677_colon_sex", data["ctrl_a"]["X"], data["ctrl_a"]["gene_names"], data["ctrl_a"]["label"], data["ctrl_a"]["patient"], data["ctrl_a"]["panels"], data["ctrl_a"]["markers"], False),
        ("GSE121212_skin_pso_vs_ad_n55", data["ctrl_b"]["X"], data["ctrl_b"]["gene_names"], data["ctrl_b"]["label"], data["ctrl_b"]["patient"], data["ctrl_b"]["panels"], data["ctrl_b"]["markers"], True),
    ]

    diag_rows = []
    cm_frames = []
    rng_diag = np.random.default_rng(202603)

    for cid, X, genes, y, pat, panels, markers, run_corr_matched in cohort_specs:
        U, abs_t = _compute_signed_residual_unit_matrix(X, genes, y, markers)
        g2i = {str(g).strip(): i for i, g in enumerate(genes)}
        excl = {str(g).strip() for gs in panels.values() for g in gs} | {str(g).strip() for gs in markers.values() for g in gs}
        bg_idx = np.asarray([g2i[str(g).strip()] for g in genes if str(g).strip() not in excl], dtype=np.int32)
        bins_full = quantile_bins(abs_t, n_bins=20)
        bg_by_bin = {b: bg_idx[bins_full[bg_idx] == b] for b in range(20)}
        z_map = _get_z_map(cid)

        std_null_map = {}
        corr_null_map = {}
        rho_meta = {}

        deltas, zs = [], []
        for pid, gs in panels.items():
            t_idx = np.asarray([g2i[str(g).strip()] for g in gs if str(g).strip() in g2i], dtype=np.int32)
            obs_mean, obs_med_abs = _panel_rho_stats(U, t_idx)
            null_1000 = draw_distinct_by_bins(rng_diag, bg_by_bin, bins_full[t_idx], B=1000)
            n_means, n_med_abs = _batch_rho_stats(U, null_1000)
            null_med_signed = float(np.median(n_means))
            null_med_abs_val = float(np.median(n_med_abs))
            delta_r = obs_mean - null_med_signed
            z_v = z_map.get(pid, float("nan"))
            deltas.append(delta_r)
            zs.append(z_v)
            diag_rows.append(
                {
                    "cohort": cid,
                    "panel_id": pid,
                    "n_genes": len(t_idx),
                    "obs_rho_cond_mean_signed": obs_mean,
                    "null_rho_cond_mean_signed": null_med_signed,
                    "delta_rho_cond_signed": delta_r,
                    "obs_rho_cond_med_abs": obs_med_abs,
                    "null_rho_cond_med_abs": null_med_abs_val,
                    "stage02_fixed_z_dll": z_v,
                }
            )
            if run_corr_matched:
                std_500 = null_1000[:500]
                cm_500 = _draw_corr_matched_panels(rng_diag, U, bg_by_bin, bins_full[t_idx], obs_mean, B=500, top_k=15)
                cm_means, _ = _batch_rho_stats(U, cm_500)
                std_null_map[pid] = std_500
                corr_null_map[pid] = cm_500
                rho_meta[pid] = {
                    "obs_rho_cond": obs_mean,
                    "std_null_rho_cond": float(np.median(n_means[:500])),
                    "corr_matched_null_rho_cond": float(np.median(cm_means)),
                    "corr_matched_unique_genes": int(len(np.unique(cm_500))),
                }

        d_arr = np.asarray(deltas, dtype=float)
        z_arr = np.asarray(zs, dtype=float)
        wilc_p = float(sp_stats.wilcoxon(d_arr).pvalue) if len(d_arr) >= 5 else float("nan")
        valid_z = np.isfinite(d_arr) & np.isfinite(z_arr)
        sp_r, sp_p = sp_stats.spearmanr(d_arr[valid_z], z_arr[valid_z]) if valid_z.sum() >= 5 else (float("nan"), float("nan"))
        print(
            f"  [Diag] {cid:30s} | med obs_rho={np.median([r['obs_rho_cond_mean_signed'] for r in diag_rows if r['cohort']==cid]):.3f} "
            f"vs null={np.median([r['null_rho_cond_mean_signed'] for r in diag_rows if r['cohort']==cid]):.3f} "
            f"| med delta={np.median(d_arr):+.3f} (Wilcoxon p={wilc_p:.3g}) | Spearman(delta,z)={sp_r:+.3f} (p={sp_p:.3g})"
        )

        if run_corr_matched:
            t_cm = time.time()
            df_cm = _evaluate_custom_nulls_cv(
                cid, X, genes, y, pat, panels, markers, std_null_map, corr_null_map, rho_meta,
                n_repeats=20, n_folds=5, lam=1.0, n_boot=300, seed=42,
            )
            cm_frames.append(df_cm)
            print(
                f"    [Corr-Matched Track 2, {time.time()-t_cm:.1f}s] std_fixed+={int(df_cm['std_fixed_pos'].sum())}/{len(df_cm)} "
                f"(min q={df_cm['std_fixed_q_dll'].min():.3f}) -> corr_matched+={int(df_cm['corr_matched_pos'].sum())}/{len(df_cm)} "
                f"(min q={df_cm['corr_matched_q_dll'].min():.3f}) | med matched_rho={df_cm['corr_matched_null_rho_cond'].median():.3f} "
                f"vs obs={df_cm['obs_rho_cond'].median():.3f}"
            )

    diag_df = pd.DataFrame(diag_rows)
    cm_df = pd.concat(cm_frames, ignore_index=True)
    diag_df.to_csv(RES / "stage03_rho_cond_diagnostics.csv", index=False)
    cm_df.to_csv(RES / "stage03_corr_matched_track2.csv", index=False)
    print(f"  [S3-A1] Saved diagnostics ({len(diag_df)} rows) & corr-matched ({len(cm_df)} rows) in {time.time()-t0:.1f}s")
    return diag_df, cm_df


# ---------------------------------------------------------------------------
# S3-A2: Full-Corpus Hygiene Persistence & Oral Non-2008 (N=274) Sensitivity
# ---------------------------------------------------------------------------
def run_s3_a2(data: dict) -> tuple[dict, pd.DataFrame]:
    print("\n================ [S3-A2] Full-Corpus Hygiene & Oral Non-2008 (N=274) Sensitivity ================")
    t0 = time.time()
    oral = data["oral_bulk"]
    scan_df = pd.read_csv(BENCH_IN / "GSE16134_scan_dates_and_patients.csv")
    gsm_to_year = dict(zip(scan_df["gsm"].astype(str), scan_df["year"].astype(int)))
    oral_years = np.asarray([gsm_to_year.get(str(s), -1) for s in oral["sample_ids"]], dtype=int)
    keep_non2008 = oral_years != 2008

    X_n08 = oral["X"][keep_non2008]
    y_n08 = oral["label"][keep_non2008]
    p_n08 = oral["patient"][keep_non2008]
    s_n08 = [s for s, m in zip(oral["sample_ids"], keep_non2008) if m]
    b_n08 = [str(yr) for yr in oral_years[keep_non2008]]
    print(f"  Oral non-2008 subset: N={len(y_n08)} (cases={int(y_n08.sum())}, ctrls={int((y_n08==0).sum())}, patients={len(set(p_n08))})")

    hygiene_all = {
        "Oral_GSE16134_full_N307": run_hygiene_audit(
            oral["X"], oral["sample_ids"], oral["label"], oral["patient"],
            batch=[str(yr) for yr in oral_years],
        ),
        "Oral_GSE16134_non2008_N274": run_hygiene_audit(
            X_n08, s_n08, y_n08, p_n08, batch=b_n08,
        ),
        "UC_GSE87466_microarray": run_hygiene_audit(
            data["uc87"]["X"], data["uc87"]["sample_ids"], data["uc87"]["label"], data["uc87"]["patient"],
        ),
        "UC_GSE193677_rnaseq_colon_vs_GSE87466": run_hygiene_audit(
            data["uc193"]["X"], data["uc193"]["sample_ids"], data["uc193"]["label"], data["uc193"]["patient"],
            gene_names=data["uc193"]["gene_names"],
            X_other=data["uc87"]["X"],
            ids_other=data["uc87"]["sample_ids"],
            genes_other=data["uc87"]["gene_names"],
        ),
        "UC_GSE193677_rnaseq_rectum": run_hygiene_audit(
            data["uc193_rect"]["X"], data["uc193_rect"]["sample_ids"], data["uc193_rect"]["label"], data["uc193_rect"]["patient"],
        ),
        "Skin_GSE121212_rnaseq": run_hygiene_audit(
            data["g121"]["X"], data["g121"]["sample_ids"], data["g121"]["label"], data["g121"]["patient"],
        ),
    }
    (RES / "stage03_hygiene_all_cohorts.json").write_text(json.dumps(hygiene_all, indent=2), encoding="utf-8")
    for k, v in hygiene_all.items():
        wd = v.get("within_cohort_duplicates", {})
        cd = v.get("cross_cohort_duplicates", {})
        bc = v.get("batch_confounding", {})
        print(
            f"  [Hygiene] {k:38s} | status={v['overall_status']} | within_dup={wd.get('n_flagged_pairs',0)} (max_r={wd.get('max_pairwise_r',0):.3f}) "
            + (f"| cross_dup={cd.get('n_flagged_pairs',0)} (max_r={cd.get('max_pairwise_r',0):.3f}) " if cd else "")
            + (f"| batch={bc.get('status','N/A')} (p={bc.get('p_value', float('nan')):.3g})" if bc else "")
        )

    df_n08 = run_composition_benchmark(
        X=X_n08,
        gene_names=oral["gene_names"],
        label=y_n08,
        patient=p_n08,
        panels=data["oral_panels"],
        compartment_markers=data["oral_markers_5d"],
        deconv_method="marker_proxy",
        evaluator="equal_weight_l2",
        baselines=("1d", "multi_d"),
        null_designs=("unmatched", "fixed", "fold_adaptive", "per_fold_redraw"),
        B=1000,
        n_repeats=20,
        n_folds=5,
        n_boot=300,
        seed=42,
        n_jobs=6,
    )
    df_n08.insert(0, "cohort", "Oral_GSE16134_non2008_N274")
    df_n08.to_csv(RES / "stage03_oral_non2008_sensitivity.csv", index=False)

    # Compare against full N=307
    dc = pd.read_csv(RES / "deconv_comparison_oral_uc.csv")
    full_fix = dc[(dc["cohort"] == "Oral_GSE16134") & (dc["deconv_method"] == "marker_proxy") & (dc["baseline"] == "multi_d") & (dc["null_design"] == "fixed")].set_index("panel_id")
    n08_unm = df_n08[(df_n08["baseline"] == "multi_d") & (df_n08["null_design"] == "unmatched")].set_index("panel_id")
    n08_fix = df_n08[(df_n08["baseline"] == "multi_d") & (df_n08["null_design"] == "fixed")].set_index("panel_id")
    n08_ada = df_n08[(df_n08["baseline"] == "multi_d") & (df_n08["null_design"] == "fold_adaptive")].set_index("panel_id")
    n08_red = df_n08[(df_n08["baseline"] == "multi_d") & (df_n08["null_design"] == "per_fold_redraw")].set_index("panel_id")
    r_dll = float(full_fix["obs_dll"].corr(n08_fix["obs_dll"]))
    sd_col = float(np.median(n08_fix["null_sd_dll"] / n08_red["null_sd_dll"]))
    print(
        f"  [Oral non-2008, {time.time()-t0:.1f}s] base_auc={n08_fix['base_auc'].median():.4f} | "
        f"T1={int(n08_unm['positive_primary'].sum())}/42 | T2={int(n08_fix['positive_primary'].sum())}/42 ({list(n08_fix[n08_fix['positive_primary']].index)}) | "
        f"ada={int(n08_ada['positive_primary'].sum())}/42 | red={int(n08_red['positive_primary'].sum())}/42 ({sd_col:.2f}x) | "
        f"r(obs_dll vs N307)={r_dll:.4f} | P06 T1 q={n08_unm.loc['P06','q_dll']:.4f}, T2 q={n08_fix.loc['P06','q_dll']:.4f}"
    )
    return hygiene_all, df_n08


# ---------------------------------------------------------------------------
# S3-A3: Independent Second Gingival Atlas & 12-Cell-Type Fine Resolution (GSE164241)
# ---------------------------------------------------------------------------
def run_s3_a3(data: dict) -> pd.DataFrame:
    print("\n================ [S3-A3] Independent 12-Lineage Gingival Atlas (GSE164241, 360 markers) ================")
    t0 = time.time()
    oral = data["oral_bulk"]
    df_12d = run_composition_benchmark(
        X=oral["X"],
        gene_names=oral["gene_names"],
        label=oral["label"],
        patient=oral["patient"],
        panels=data["oral_panels"],
        compartment_markers=data["oral_markers_12d"],
        deconv_method="marker_proxy",
        evaluator="equal_weight_l2",
        baselines=("1d", "multi_d"),
        null_designs=("unmatched", "fixed", "per_fold_redraw"),
        B=1000,
        n_repeats=20,
        n_folds=5,
        n_boot=300,
        seed=42,
        n_jobs=6,
    )
    df_12d.insert(0, "cohort", "Oral_GSE16134_atlasGSE164241_12D")
    df_12d.to_csv(RES / "stage03_oral_gse164241_12d_sensitivity.csv", index=False)

    dc = pd.read_csv(RES / "deconv_comparison_oral_uc.csv")
    full_5d = dc[(dc["cohort"] == "Oral_GSE16134") & (dc["deconv_method"] == "marker_proxy") & (dc["baseline"] == "multi_d") & (dc["null_design"] == "fixed")].set_index("panel_id")
    u12 = df_12d[(df_12d["baseline"] == "multi_d") & (df_12d["null_design"] == "unmatched")].set_index("panel_id")
    f12 = df_12d[(df_12d["baseline"] == "multi_d") & (df_12d["null_design"] == "fixed")].set_index("panel_id")
    r12 = df_12d[(df_12d["baseline"] == "multi_d") & (df_12d["null_design"] == "per_fold_redraw")].set_index("panel_id")
    r_dll = float(full_5d["obs_dll"].corr(f12["obs_dll"]))
    sd_col = float(np.median(f12["null_sd_dll"] / r12["null_sd_dll"]))
    print(
        f"  [Oral 12D GSE164241, {time.time()-t0:.1f}s] base_auc={f12['base_auc'].median():.4f} (vs 5D 0.9315) | "
        f"T1={int(u12['positive_primary'].sum())}/42 | T2={int(f12['positive_primary'].sum())}/42 ({list(f12[f12['positive_primary']].index)}) | "
        f"red={int(r12['positive_primary'].sum())}/42 ({sd_col:.2f}x) | r(obs_dll vs 5D)={r_dll:.4f} | "
        f"P38 obs_dll={f12.loc['P38','obs_dll']:.4f} q={f12.loc['P38','q_dll']:.4f} | P06 T2 q={f12.loc['P06','q_dll']:.4f}"
    )
    return df_12d


# ---------------------------------------------------------------------------
# S3-A4: External Hyperparameter, Signature-Size, Seed & Frozen-Direction Robustness Matrix
# ---------------------------------------------------------------------------
def _extract_discovery_directions(X_disc: np.ndarray, genes_disc: list[str], y_disc: np.ndarray, panels: dict[str, list[str]]) -> dict[str, dict[str, int]]:
    t_disc = welch_t(X_disc, y_disc)
    g2i = {str(g).strip(): i for i, g in enumerate(genes_disc)}
    out: dict[str, dict[str, int]] = {}
    for pid, gs in panels.items():
        d = {}
        for g in gs:
            gs_s = str(g).strip()
            if gs_s in g2i:
                d[gs_s] = 1 if float(t_disc[g2i[gs_s]]) >= 0 else -1
        out[pid] = d
    return out


def _direction_concordance(X_disc: np.ndarray, g_disc: list[str], y_disc: np.ndarray, X_ext: np.ndarray, g_ext: list[str], y_ext: np.ndarray, panels: dict[str, list[str]]) -> float:
    td = welch_t(X_disc, y_disc)
    te = welch_t(X_ext, y_ext)
    gd = {str(g).strip(): i for i, g in enumerate(g_disc)}
    ge = {str(g).strip(): i for i, g in enumerate(g_ext)}
    agree, total = 0, 0
    for gs in panels.values():
        for g in gs:
            gs_s = str(g).strip()
            if gs_s in gd and gs_s in ge:
                agree += int((td[gd[gs_s]] >= 0) == (te[ge[gs_s]] >= 0))
                total += 1
    return agree / max(total, 1)


def run_s3_a4(data: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    print("\n================ [S3-A4] External Hyperparameter, Signature-Size, Seed & Frozen-Direction Matrix ================")
    t0 = time.time()
    summary_rows = []
    panel_frames = []

    uc_dirs = _extract_discovery_directions(data["uc87"]["X"], data["uc87"]["gene_names"], data["uc87"]["label"], data["uc_panels"])
    ps_dirs = _extract_discovery_directions(data["g133"]["X"], data["g133"]["gene_names"], data["g133"]["label"], data["ps_panels"])
    uc_conc = _direction_concordance(data["uc87"]["X"], data["uc87"]["gene_names"], data["uc87"]["label"], data["uc193"]["X"], data["uc193"]["gene_names"], data["uc193"]["label"], data["uc_panels"])
    ps_conc = _direction_concordance(data["g133"]["X"], data["g133"]["gene_names"], data["g133"]["label"], data["g121"]["X"], data["g121"]["gene_names"], data["g121"]["label"], data["ps_panels"])
    print(f"  Discovery-vs-External gene sign concordance: UC={uc_conc*100:.1f}%, Psoriasis={ps_conc*100:.1f}%")

    ext_targets = [
        ("UC_GSE193677_rnaseq_colon", data["uc193"]["X"], data["uc193"]["gene_names"], data["uc193"]["label"], data["uc193"]["patient"], data["uc_panels"], data["colon_markers"], data["colon_sig"], uc_dirs),
        ("Psoriasis_GSE121212_rnaseq", data["g121"]["X"], data["g121"]["gene_names"], data["g121"]["label"], data["g121"]["patient"], data["ps_panels"], data["skin_markers"], data["skin_sig"], ps_dirs),
    ]

    def _run_cell(sweep_type: str, setting: str, cid: str, X, genes, y, pat, panels, markers, sig_df=None, deconv="marker_proxy", n_bins=20, lam=1.0, seed=42, max_sig_genes=500, directions=None):
        df = run_composition_benchmark(
            X=X,
            gene_names=genes,
            label=y,
            patient=pat,
            panels=panels,
            compartment_markers=markers,
            sig_matrix=sig_df,
            deconv_method=deconv,
            evaluator="equal_weight_l2",
            directions=directions,
            B=500,
            n_repeats=10,
            n_folds=5,
            n_bins=n_bins,
            lam=lam,
            seed=seed,
            max_sig_genes=max_sig_genes,
            baselines=("multi_d",),
            null_designs=("unmatched", "fixed"),
            n_boot=200,
            bulk_is_log2=True,
            n_jobs=6,
        )
        df.insert(0, "setting", setting)
        df.insert(0, "sweep_type", sweep_type)
        df.insert(0, "cohort", cid)
        panel_frames.append(df)
        u = df[df["null_design"] == "unmatched"]
        f = df[df["null_design"] == "fixed"]
        row = {
            "cohort": cid,
            "sweep_type": sweep_type,
            "setting": setting,
            "deconv_method": deconv,
            "n_panels": len(f),
            "base_auc": float(f["base_auc"].median()),
            "t1_pos": int(u["positive_primary"].sum()),
            "t2_pos": int(f["positive_primary"].sum()),
            "t1_min_q": float(u["q_dll"].min()),
            "t2_min_q": float(f["q_dll"].min()),
            "med_obs_dll": float(f["obs_dll"].median()),
        }
        summary_rows.append(row)
        print(
            f"  [{sweep_type:16s} | {setting:26s}] {cid:28s} | base_auc={row['base_auc']:.4f} | "
            f"T1={row['t1_pos']}/{row['n_panels']} (min_q={row['t1_min_q']:.3f}) | "
            f"T2={row['t2_pos']}/{row['n_panels']} (min_q={row['t2_min_q']:.3f})"
        )

    for cid, X, genes, y, pat, panels, markers, sig_df, disc_dirs in ext_targets:
        for nb in (10, 20, 40):
            _run_cell("n_bins", f"n_bins={nb}", cid, X, genes, y, pat, panels, markers, n_bins=nb)
        for lm in (0.1, 1.0, 10.0):
            _run_cell("lam", f"lam={lm}", cid, X, genes, y, pat, panels, markers, lam=lm)
        for k_sig in (150, 300, 500, 1000):
            _run_cell("nnls_max_sig", f"max_sig_genes={k_sig}", cid, X, genes, y, pat, panels, markers, sig_df=sig_df, deconv="nnls", max_sig_genes=k_sig)
        for sd in (42, 101, 2026):
            _run_cell("seed", f"seed={sd}", cid, X, genes, y, pat, panels, markers, seed=sd)
        _run_cell("orientation", "fold_internal_welch_t", cid, X, genes, y, pat, panels, markers, directions=None)
        _run_cell("orientation", "frozen_discovery_directions", cid, X, genes, y, pat, panels, markers, directions=disc_dirs)

    # Control B (PSO vs AD N=55) n_bins & lam robustness
    cb = data["ctrl_b"]
    for nb in (10, 20, 40):
        _run_cell("n_bins", f"n_bins={nb}", "ControlB_PSO_vs_AD_n55", cb["X"], cb["gene_names"], cb["label"], cb["patient"], cb["panels"], cb["markers"], n_bins=nb)
    for lm in (0.1, 1.0, 10.0):
        _run_cell("lam", f"lam={lm}", "ControlB_PSO_vs_AD_n55", cb["X"], cb["gene_names"], cb["label"], cb["patient"], cb["panels"], cb["markers"], lam=lm)

    summ_df = pd.DataFrame(summary_rows)
    panels_df = pd.concat(panel_frames, ignore_index=True)
    summ_df.to_csv(RES / "stage03_robustness_grid.csv", index=False)
    panels_df.to_csv(RES / "stage03_robustness_grid_panels.csv", index=False)
    print(f"  [S3-A4] Saved robustness summary ({len(summ_df)} cells) & panel detail ({len(panels_df)} rows) in {time.time()-t0:.1f}s")
    return summ_df, panels_df


def main():
    t_all = time.time()
    print(
        f"CompBench Stage 03 Sensitivity & Robustness Suite | compbench={compbench.__version__} | "
        f"python={platform.python_version()} | numpy={np.__version__} | scipy={scipy.__version__} | "
        f"pandas={pd.__version__} | sklearn={sklearn.__version__}"
    )
    data = load_all_cohorts()
    run_s3_a1(data)
    run_s3_a2(data)
    run_s3_a3(data)
    run_s3_a4(data)
    print(f"\nALL STAGE 03 SENSITIVITY & ROBUSTNESS ANALYSES COMPLETED in {time.time() - t_all:.1f}s!")


if __name__ == "__main__":
    main()
