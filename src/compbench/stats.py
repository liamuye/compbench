"""Module 4A: Statistical Metrics, Bootstrap CIs, Power Calibration & Traditional QC.

Includes:
  - Fast exact vectorized ROC AUC and binary log-loss
  - Welch t-statistic, quantile binning, training-fold scaling, and 1D PCA
  - Stratified patient-clustered repeated K-fold cross-validation splits
  - Benjamini-Hochberg FDR and exact two-sided Clopper-Pearson binomial bounds
  - Conditional fixed-OOF patient-clustered bootstrap 95% confidence intervals
  - Orthogonal patient-structured spike-in 80% detectability calibration
  - Traditional sigQC-style standalone gene-signature quality metrics
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist
from scipy.stats import norm, rankdata, t as t_dist

warnings.filterwarnings("ignore", category=RuntimeWarning)
EPS = 1e-9


def bh_fdr(p: np.ndarray | list[float]) -> np.ndarray:
    p_arr = np.asarray(p, dtype=np.float64)
    m = len(p_arr)
    if m == 0:
        return p_arr
    order = np.argsort(p_arr)
    q = np.empty(m, dtype=np.float64)
    prev = 1.0
    for rank, idx in enumerate(order[::-1], start=1):
        prev = min(prev, p_arr[idx] * m / (m - rank + 1))
        q[idx] = prev
    return np.clip(q, 0.0, 1.0)


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact two-sided Clopper-Pearson confidence interval for binomial count k out of n."""
    if n <= 0:
        return (0.0, 1.0)
    lo = 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return (lo, hi)


def fast_auc(y: np.ndarray, s: np.ndarray) -> float:
    y_arr = np.asarray(y, dtype=int)
    n1 = int(y_arr.sum())
    n0 = len(y_arr) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s, method="average")
    return float((r[y_arr == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def fast_auc_batch(y: np.ndarray, S: np.ndarray) -> np.ndarray:
    y_arr = np.asarray(y, dtype=int)
    n1 = int(y_arr.sum())
    n0 = len(y_arr) - n1
    if n1 == 0 or n0 == 0:
        return np.full(S.shape[1], np.nan)
    r = rankdata(S, method="average", axis=0)
    return (r[y_arr == 1].sum(axis=0) - n1 * (n1 + 1) / 2.0) / (n1 * n0)


def logloss(y: np.ndarray, p: np.ndarray) -> float:
    p_arr = np.clip(np.asarray(p, dtype=np.float64), EPS, 1.0 - EPS)
    y_arr = np.asarray(y, dtype=np.float64)
    return float(-np.mean(y_arr * np.log(p_arr) + (1.0 - y_arr) * np.log(1.0 - p_arr)))


def logloss_batch(y: np.ndarray, P: np.ndarray) -> np.ndarray:
    P_arr = np.clip(np.asarray(P, dtype=np.float64), EPS, 1.0 - EPS)
    y_arr = np.asarray(y, dtype=np.float64)[:, None]
    return -np.mean(y_arr * np.log(P_arr) + (1.0 - y_arr) * np.log(1.0 - P_arr), axis=0)


def welch_t(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    ya = np.asarray(y, dtype=int) == 1
    yu = ~ya
    ma = X[ya].mean(axis=0, dtype=np.float64)
    mu = X[yu].mean(axis=0, dtype=np.float64)
    va = X[ya].var(axis=0, ddof=1, dtype=np.float64)
    vu = X[yu].var(axis=0, ddof=1, dtype=np.float64)
    se = np.sqrt(va / max(int(ya.sum()), 1) + vu / max(int(yu.sum()), 1))
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (ma - mu) / se
    t[~np.isfinite(t)] = 0.0
    return t


def quantile_bins(abs_t: np.ndarray, n_bins: int = 20) -> np.ndarray:
    edges = np.quantile(abs_t, np.linspace(0.0, 1.0, n_bins + 1))
    edges[0] -= 1e-9
    edges[-1] += 1e-9
    return np.searchsorted(edges[1:-1], abs_t, side="right")


def scale_train(x_tr: np.ndarray, x_te: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = float(np.mean(x_tr))
    sd = float(np.std(x_tr, ddof=1))
    if not np.isfinite(sd) or sd < 1e-8:
        sd = 1.0
    return (x_tr - mu) / sd, (x_te - mu) / sd


def scale_train_batch(M_tr: np.ndarray, M_te: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = M_tr.mean(axis=0, keepdims=True)
    sd = M_tr.std(axis=0, ddof=1, keepdims=True)
    sd = np.where(~np.isfinite(sd) | (sd < 1e-8), 1.0, sd)
    return (M_tr - mu) / sd, (M_te - mu) / sd


def pca1(M_tr: np.ndarray, M_te: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    center = M_tr.mean(axis=0, keepdims=True)
    U, S, Vt = np.linalg.svd(M_tr - center, full_matrices=False)
    pc_tr = U[:, 0] * S[0]
    pc_te = (M_te - center) @ Vt[0]
    tot = float(np.sum(S ** 2))
    var = float(S[0] ** 2 / tot) if tot > 0 else float("nan")
    return pc_tr, pc_te, var, Vt[0]


def make_patient_folds(
    patient: np.ndarray,
    label: np.ndarray,
    seed: int = 42,
    n_repeats: int = 20,
    n_folds: int = 5,
) -> list[list[tuple[np.ndarray, np.ndarray]]]:
    """Build stratified patient-clustered repeated K-fold CV splits."""
    pat = np.asarray(patient)
    y = np.asarray(label, dtype=int)
    patients = np.unique(pat)
    site_count = {p: int((pat == p).sum()) for p in patients}
    has_ctrl = {p: int((y[pat == p] == 0).sum() > 0) for p in patients}
    has_case = {p: int((y[pat == p] == 1).sum() > 0) for p in patients}

    repeats = []
    for r in range(n_repeats):
        rng = np.random.default_rng(seed + 1000 * r)
        strata: dict[tuple[int, int, int], list[Any]] = {}
        for p in patients:
            strata.setdefault((has_ctrl[p], has_case[p], min(site_count[p], 4)), []).append(p)
        fold_pats: list[list[Any]] = [[] for _ in range(n_folds)]
        for key in sorted(strata):
            arr = np.array(strata[key], dtype=object)
            rng.shuffle(arr)
            for p in arr:
                f = int(np.argmin([len(x) for x in fold_pats]))
                fold_pats[f].append(p)
        folds = []
        for f in range(n_folds):
            te = np.where(np.isin(pat, fold_pats[f]))[0]
            tr = np.where(~np.isin(pat, fold_pats[f]))[0]
            folds.append((tr, te))
        repeats.append(folds)
    return repeats


def patient_clustered_bootstrap_ci(
    y: np.ndarray,
    patient: np.ndarray,
    prob_base_repeats: np.ndarray,
    prob_full_repeats: np.ndarray,
    n_boot: int = 500,
    seed: int = 123,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Patient-clustered bootstrap 95% CI over fixed out-of-fold (OOF) repeat predictions.

    Resamples patients with replacement on the saved (R, N) OOF probability matrices
    and computes the exact repeat-averaged ΔlogLoss and repeat-averaged ΔAUC so that
    bootstrap resamples target the identical estimands as the reported point estimates.
    Note that resampling fixed OOF predictions quantifies finite-sample uncertainty
    conditional on the fitted CV models rather than outer CV refitting variance.

    Parameters
    ----------
    prob_base_repeats : ndarray (R, N)
    prob_full_repeats : ndarray (R, N)
    """
    y_arr = np.asarray(y, dtype=int)
    pat = np.asarray(patient)
    unique_pats = np.unique(pat)
    pat_to_idx = [np.where(pat == p)[0] for p in unique_pats]
    n_pats = len(unique_pats)

    # Precompute sample-level logloss diffs across repeats (R, N) -> mean over R gives (N,)
    pb = np.clip(prob_base_repeats, EPS, 1.0 - EPS)
    pf = np.clip(prob_full_repeats, EPS, 1.0 - EPS)
    y_row = y_arr[None, :].astype(np.float64)
    ll_b = -(y_row * np.log(pb) + (1.0 - y_row) * np.log(1.0 - pb))
    ll_f = -(y_row * np.log(pf) + (1.0 - y_row) * np.log(1.0 - pf))
    dll_per_sample = (ll_b - ll_f).mean(axis=0)  # exact mean over repeats

    rng = np.random.default_rng(seed)
    boot_dll = np.empty(n_boot, dtype=np.float64)
    boot_dauc = np.empty(n_boot, dtype=np.float64)

    for b in range(n_boot):
        drawn_pats = rng.integers(0, n_pats, size=n_pats)
        idx = np.concatenate([pat_to_idx[p] for p in drawn_pats])
        yb = y_arr[idx]
        boot_dll[b] = float(dll_per_sample[idx].mean())
        if yb.sum() == 0 or yb.sum() == len(yb):
            boot_dauc[b] = np.nan
        else:
            # Exact repeat-averaged ΔAUC matching the obs_dauc point estimate
            auc_f_rep = fast_auc_batch(yb, pf[:, idx].T)
            auc_b_rep = fast_auc_batch(yb, pb[:, idx].T)
            boot_dauc[b] = float((auc_f_rep - auc_b_rep).mean())

    valid_auc = boot_dauc[np.isfinite(boot_dauc)]
    lo_q, hi_q = alpha / 2.0, 1.0 - alpha / 2.0
    return {
        "ci_lo_dll": float(np.quantile(boot_dll, lo_q)),
        "ci_hi_dll": float(np.quantile(boot_dll, hi_q)),
        "ci_lo_dauc": float(np.quantile(valid_auc, lo_q)) if valid_auc.size else float("nan"),
        "ci_hi_dauc": float(np.quantile(valid_auc, hi_q)) if valid_auc.size else float("nan"),
    }


def nadeau_bengio_cv_ci(
    fold_dlls: np.ndarray,
    fold_daucs: np.ndarray,
    obs_dll: float,
    obs_dauc: float,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Training-overlap-corrected repeated K-fold CV confidence interval (Nadeau & Bengio 2003).

    Inflates repeat-averaged within-repeat fold variance by `(1/K + 1/(K - 1))` to account for
    shared training donors across CV folds and uses Student-t critical values with `df = K - 1`.
    """
    fdll = np.atleast_2d(np.asarray(fold_dlls, dtype=np.float64))
    fdauc = np.atleast_2d(np.asarray(fold_daucs, dtype=np.float64))
    k_folds = fdll.shape[1]
    if k_folds < 2:
        return {
            "ci_lo_dll": float("nan"),
            "ci_hi_dll": float("nan"),
            "ci_lo_dauc": float("nan"),
            "ci_hi_dauc": float("nan"),
        }

    def _mean_within_var(mat: np.ndarray) -> float:
        vs = []
        for row in mat:
            fin = row[np.isfinite(row)]
            if fin.size >= 2:
                vs.append(float(np.var(fin, ddof=1)))
        return float(np.mean(vs)) if vs else float("nan")

    s2_dll = _mean_within_var(fdll)
    s2_dauc = _mean_within_var(fdauc)
    factor = (1.0 / float(k_folds)) + (1.0 / float(k_folds - 1))
    crit = float(t_dist.ppf(1.0 - alpha / 2.0, df=k_folds - 1))

    if np.isfinite(s2_dll) and np.isfinite(obs_dll):
        se_dll = float(np.sqrt(max(factor * s2_dll, 0.0)))
        lo_dll, hi_dll = float(obs_dll - crit * se_dll), float(obs_dll + crit * se_dll)
    else:
        lo_dll, hi_dll = float("nan"), float("nan")

    if np.isfinite(s2_dauc) and np.isfinite(obs_dauc):
        se_dauc = float(np.sqrt(max(factor * s2_dauc, 0.0)))
        lo_dauc, hi_dauc = float(obs_dauc - crit * se_dauc), float(obs_dauc + crit * se_dauc)
    else:
        lo_dauc, hi_dauc = float("nan"), float("nan")

    return {
        "ci_lo_dll": lo_dll,
        "ci_hi_dll": hi_dll,
        "ci_lo_dauc": lo_dauc,
        "ci_hi_dauc": hi_dauc,
    }


def compute_traditional_sigqc(
    X: np.ndarray,
    gene_names: list[str],
    label: np.ndarray,
    patient: np.ndarray,
    panels: dict[str, list[str]],
    comp_axis_1d: np.ndarray | None = None,
    directions: dict[str, dict[str, int]] | None = None,
    n_repeats: int = 5,
    n_folds: int = 5,
    seed: int = 42,
) -> pd.DataFrame:
    """Compute traditional standalone gene-signature quality metrics (sigQC-style).

    Metrics per panel:
      - n_genes_total, n_genes_mapped, mapping_fraction
      - frac_expressed_nonzero (fraction of finite entries > 0 for non-negative matrices, or > global_min + 1e-6 for zero-centered microarrays)
      - median_gene_variance (relative to genome-wide median variance)
      - median_pairwise_abs_corr (intra-panel co-expression cohesion)
      - standalone_cv_auc (patient-clustered CV AUC without composition adjustment)
      - abs_corr_1d_comp (|r| with blind 1D composition proxy if provided)
      - passes_traditional_qc (all 5 criteria: mapping >= 0.80, frac_expressed_nonzero >= 0.75, var_ratio >= 1.0, median |r_intra| >= 0.20, standalone AUC >= 0.80)
    """
    X_arr = np.asarray(X, dtype=np.float64)
    y = np.asarray(label, dtype=int)
    g2i = {str(g): i for i, g in enumerate(gene_names)}
    finite_vals = X_arr[np.isfinite(X_arr)]
    global_min = float(np.min(finite_vals)) if finite_vals.size else 0.0
    is_centered = bool(global_min < -1e-6)
    genome_var = np.var(X_arr, axis=0, ddof=1)
    med_genome_var = float(np.median(genome_var[np.isfinite(genome_var)]))
    repeats = make_patient_folds(patient, y, seed=seed, n_repeats=n_repeats, n_folds=n_folds)

    rows = []
    for pid, genes in panels.items():
        mapped = [g for g in genes if g in g2i]
        idx = [g2i[g] for g in mapped]
        if not idx:
            rows.append(
                {
                    "panel_id": pid,
                    "n_genes_total": len(genes),
                    "n_genes_mapped": 0,
                    "mapping_fraction": 0.0,
                    "frac_expressed_nonzero": np.nan,
                    "median_gene_var": np.nan,
                    "var_ratio_vs_genome": np.nan,
                    "median_intra_abs_r": np.nan,
                    "standalone_cv_auc": np.nan,
                    "abs_corr_1d_comp": np.nan,
                    "passes_traditional_qc": False,
                }
            )
            continue

        Xp = X_arr[:, idx]
        if is_centered:
            frac_nz = float(np.mean(np.isfinite(Xp) & (Xp > global_min + 1e-6)))
        else:
            frac_nz = float(np.mean(np.isfinite(Xp) & (Xp > 0.0)))
        gvars = np.var(Xp, axis=0, ddof=1)
        med_var = float(np.median(gvars))
        var_ratio = med_var / max(med_genome_var, EPS)

        if Xp.shape[1] >= 2:
            C = np.corrcoef(Xp, rowvar=False)
            iu = np.triu_indices(Xp.shape[1], k=1)
            vals = np.abs(C[iu])
            vals = vals[np.isfinite(vals)]
            med_intra_r = float(np.median(vals)) if vals.size else 0.0
        else:
            med_intra_r = 1.0

        # Standalone patient-clustered CV AUC using equal-weight signed panel score
        dir_map = (directions or {}).get(pid, {})
        has_full_dirs = all(g in dir_map for g in mapped)
        aucs = []
        for folds in repeats:
            oof = np.zeros(len(y), dtype=np.float64)
            for tr, te in folds:
                mu = Xp[tr].mean(axis=0)
                sd = Xp[tr].std(axis=0, ddof=1)
                sd = np.where(~np.isfinite(sd) | (sd < 1e-8), 1.0, sd)
                Z_te = (Xp[te] - mu) / sd
                if has_full_dirs:
                    sgn = np.array([dir_map[g] for g in mapped], dtype=np.float64)
                else:
                    t_tr = welch_t(Xp[tr], y[tr])
                    sgn = np.where(t_tr >= 0, 1.0, -1.0)
                oof[te] = (Z_te * sgn[None, :]).mean(axis=1)
            aucs.append(fast_auc(y, oof))
        standalone_auc = float(np.nanmean(aucs))

        # Correlation with 1D composition axis
        abs_r_comp = float("nan")
        if comp_axis_1d is not None:
            Zp = (Xp - Xp.mean(axis=0)) / np.where(Xp.std(axis=0, ddof=1) < 1e-8, 1.0, Xp.std(axis=0, ddof=1))
            if has_full_dirs:
                sgn = np.array([dir_map[g] for g in mapped], dtype=np.float64)
            else:
                t_all = welch_t(Xp, y)
                sgn = np.where(t_all >= 0, 1.0, -1.0)
            score_all = (Zp * sgn[None, :]).mean(axis=1)
            r = np.corrcoef(score_all, comp_axis_1d)[0, 1]
            abs_r_comp = float(abs(r)) if np.isfinite(r) else float("nan")

        mapping_frac = len(mapped) / max(len(genes), 1)
        passes_trad = bool(
            (mapping_frac >= 0.80)
            and (frac_nz >= 0.75)
            and (var_ratio >= 1.0)
            and (med_intra_r >= 0.20)
            and (standalone_auc >= 0.80)
        )
        rows.append(
            {
                "panel_id": pid,
                "n_genes_total": len(genes),
                "n_genes_mapped": len(mapped),
                "mapping_fraction": mapping_frac,
                "frac_expressed_nonzero": frac_nz,
                "median_gene_var": med_var,
                "var_ratio_vs_genome": var_ratio,
                "median_intra_abs_r": med_intra_r,
                "standalone_cv_auc": standalone_auc,
                "abs_corr_1d_comp": abs_r_comp,
                "passes_traditional_qc": passes_trad,
            }
        )
    return pd.DataFrame(rows)


def orthogonal_spikein_calibration(
    B_mat: np.ndarray,
    y: np.ndarray,
    patient: np.ndarray,
    base_scores: np.ndarray,
    null_dll_ref: np.ndarray,
    null_dauc_ref: np.ndarray,
    strengths: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0),
    icc: float = 0.145,
    n_repeats: int = 5,
    n_folds: int = 5,
    alpha_thresholds: tuple[float, ...] = (0.05, 0.05 / 15.0, 0.05 / 27.0),
    lam: float = 1.0,
    seed: int = 2026,
) -> pd.DataFrame:
    """Estimate minimum orthogonal signal gain required for 80% power above a composition baseline.

    Injects a patient-clustered disease signal orthogonalized against `B_mat` into `base_scores`
    (shape N x M_bases) and evaluates detection rate against `null_dll_ref` / `null_dauc_ref`.
    """
    from .models import fit_logistic, fit_logistic_batch, predict_logistic, predict_logistic_batch

    B_arr = np.asarray(B_mat, dtype=np.float64)
    y_arr = np.asarray(y, dtype=int)
    pat = np.asarray(patient)
    S_base = np.asarray(base_scores, dtype=np.float64)
    N, M = S_base.shape
    repeats = make_patient_folds(pat, y_arr, seed=seed, n_repeats=n_repeats, n_folds=n_folds)

    # Generate unit-variance patient-clustered orthogonal disease vector
    rng = np.random.default_rng(seed + 99)
    unique_pats = np.unique(pat)
    pat_u = {p: float(rng.normal(0.0, np.sqrt(icc))) for p in unique_pats}
    noise = np.array([pat_u[p] for p in pat]) + rng.normal(0.0, np.sqrt(max(1.0 - icc, 1e-4)), size=N)
    raw_sig = (2.0 * y_arr - 1.0) + noise
    # Orthogonalize against [1, B_arr]
    Xd = np.column_stack([np.ones(N), B_arr])
    coef, *_ = np.linalg.lstsq(Xd, raw_sig, rcond=None)
    orth_sig = raw_sig - Xd @ coef
    orth_sig = (orth_sig - orth_sig.mean()) / max(float(orth_sig.std(ddof=1)), EPS)

    # Precompute baseline OOF
    ll0_r = np.zeros(n_repeats)
    auc0_r = np.zeros(n_repeats)
    for r_i, folds in enumerate(repeats):
        pb = np.zeros(N)
        for tr, te in folds:
            B_tr, B_te = scale_train_batch(B_arr[tr], B_arr[te])
            pb[te] = predict_logistic(fit_logistic(B_tr, y_arr[tr], lam=lam), B_te)
        ll0_r[r_i] = logloss(y_arr, pb)
        auc0_r[r_i] = fast_auc(y_arr, pb)

    null_med_ll = float(np.median(null_dll_ref))
    null_med_auc = float(np.median(null_dauc_ref))

    rows = []
    for gamma in strengths:
        S_spiked = S_base + gamma * orth_sig[:, None]
        dll_m = np.zeros((n_repeats, M))
        dauc_m = np.zeros((n_repeats, M))
        for r_i, folds in enumerate(repeats):
            pf = np.zeros((N, M))
            for tr, te in folds:
                B_tr, B_te = scale_train_batch(B_arr[tr], B_arr[te])
                S_tr, S_te = scale_train_batch(S_spiked[tr], S_spiked[te])
                coef_b = fit_logistic_batch(B_tr, S_tr, y_arr[tr], lam=lam)
                pf[te] = predict_logistic_batch(coef_b, B_te, S_te)
            dll_m[r_i] = ll0_r[r_i] - logloss_batch(y_arr, pf)
            dauc_m[r_i] = fast_auc_batch(y_arr, pf) - auc0_r[r_i]

        obs_ll = dll_m.mean(axis=0)
        obs_auc = dauc_m.mean(axis=0)
        row: dict[str, Any] = {
            "gamma": float(gamma),
            "median_paired_dll_above_null": float(np.median(obs_ll - null_med_ll)),
            "median_paired_dauc_above_null": float(np.median(obs_auc - null_med_auc)),
        }
        B_ref = len(null_dll_ref)
        for alpha in alpha_thresholds:
            tag = f"a{alpha:.4g}".replace(".", "p")
            p_ll = (1.0 + (null_dll_ref[None, :] >= obs_ll[:, None]).sum(axis=1)) / (1.0 + B_ref)
            p_auc = (1.0 + (null_dauc_ref[None, :] >= obs_auc[:, None]).sum(axis=1)) / (1.0 + B_ref)
            row[f"det_rate_dll_{tag}"] = float(np.mean(p_ll <= alpha))
            row[f"det_rate_dauc_{tag}"] = float(np.mean(p_auc <= alpha))
        rows.append(row)
    return pd.DataFrame(rows)


def compute_spikein_80pct_crossings(
    B_mat: np.ndarray,
    y: np.ndarray,
    patient: np.ndarray,
    base_scores: np.ndarray,
    null_dll_ref: np.ndarray,
    null_dauc_ref: np.ndarray,
    sig_aucs: tuple[float, ...] = (0.80, 0.90, 0.95),
    w_grid: tuple[float, ...] = (0.0, 0.1, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.8, 1.0),
    icc: float = 0.145,
    n_repeats: int = 5,
    n_folds: int = 5,
    baseline_name: str = "compFull",
    thresholds: dict[str, float] | None = None,
    lam: float = 1.0,
    seed: int = 2026,
) -> pd.DataFrame:
    """Compute 80% detectability crossings (w80, delta80, inc80, maxdet) across target standalone signal AUCs.

    Matches the schema of `calibration_spikein_80pct_crossings.csv`:
      - `sig`: target pre-orthogonalization standalone signal ROC AUC (e.g., 0.80, 0.90, 0.95)
      - `w80`: minimum additive weight w achieving >= 80% detection power across base panels
      - `delta80`: median observed metric gain at w80
      - `inc80`: median paired gain above the matched-null median (obs - null_med) at w80
      - `maxdet`: maximum achieved detection rate across `w_grid`
    """
    from .models import fit_logistic, fit_logistic_batch, predict_logistic, predict_logistic_batch

    thr_map = thresholds or {"fam15": 0.05 / 15.0, "fam27": 0.05 / 27.0}
    B_arr = np.asarray(B_mat, dtype=np.float64)
    if B_arr.ndim == 1:
        B_arr = B_arr[:, None]
    y_arr = np.asarray(y, dtype=int)
    pat = np.asarray(patient)
    S_base = np.asarray(base_scores, dtype=np.float64)
    N, M = S_base.shape
    repeats = make_patient_folds(pat, y_arr, seed=seed, n_repeats=n_repeats, n_folds=n_folds)

    ll0_r = np.zeros(n_repeats)
    auc0_r = np.zeros(n_repeats)
    for r_i, folds in enumerate(repeats):
        pb = np.zeros(N)
        for tr, te in folds:
            B_tr, B_te = scale_train_batch(B_arr[tr], B_arr[te])
            pb[te] = predict_logistic(fit_logistic(B_tr, y_arr[tr], lam=lam), B_te)
        ll0_r[r_i] = logloss(y_arr, pb)
        auc0_r[r_i] = fast_auc(y_arr, pb)

    null_med_ll = float(np.median(null_dll_ref))
    null_med_auc = float(np.median(null_dauc_ref))
    B_ref = len(null_dll_ref)
    Xd = np.column_stack([np.ones(N), B_arr])
    yc = y_arr.astype(np.float64) - float(np.mean(y_arr))
    gap = max(float(yc[y_arr == 1].mean() - yc[y_arr == 0].mean()), EPS)

    out_rows: list[dict[str, Any]] = []
    for s_idx, sig_auc in enumerate(sig_aucs):
        rng = np.random.default_rng(seed + 100 + s_idx)
        unique_pats = np.unique(pat)
        pat_u = {p: float(rng.normal(0.0, np.sqrt(icc))) for p in unique_pats}
        noise = np.array([pat_u[p] for p in pat]) + rng.normal(0.0, np.sqrt(max(1.0 - icc, 1e-4)), size=N)
        d_sig = float(np.sqrt(2.0) * norm.ppf(np.clip(sig_auc, 0.51, 0.999)) / gap)
        raw_sig = d_sig * yc + noise
        coef, *_ = np.linalg.lstsq(Xd, raw_sig, rcond=None)
        orth_sig = raw_sig - Xd @ coef
        orth_sig = (orth_sig - orth_sig.mean()) / max(float(orth_sig.std(ddof=1)), EPS)

        grid_stats: dict[str, list[dict[str, float]]] = {"auc": [], "logloss": []}
        for w in w_grid:
            S_spiked = S_base + float(w) * orth_sig[:, None]
            dll_m = np.zeros((n_repeats, M))
            dauc_m = np.zeros((n_repeats, M))
            for r_i, folds in enumerate(repeats):
                pf = np.zeros((N, M))
                for tr, te in folds:
                    B_tr, B_te = scale_train_batch(B_arr[tr], B_arr[te])
                    S_tr, S_te = scale_train_batch(S_spiked[tr], S_spiked[te])
                    coef_b = fit_logistic_batch(B_tr, S_tr, y_arr[tr], lam=lam)
                    pf[te] = predict_logistic_batch(coef_b, B_te, S_te)
                dll_m[r_i] = ll0_r[r_i] - logloss_batch(y_arr, pf)
                dauc_m[r_i] = fast_auc_batch(y_arr, pf) - auc0_r[r_i]
            obs_ll = dll_m.mean(axis=0)
            obs_auc = dauc_m.mean(axis=0)
            p_ll = (1.0 + (null_dll_ref[None, :] >= obs_ll[:, None]).sum(axis=1)) / (1.0 + B_ref)
            p_auc = (1.0 + (null_dauc_ref[None, :] >= obs_auc[:, None]).sum(axis=1)) / (1.0 + B_ref)
            rec_ll = {"w": float(w), "delta": float(np.median(obs_ll)), "inc": float(np.median(obs_ll - null_med_ll))}
            rec_auc = {"w": float(w), "delta": float(np.median(obs_auc)), "inc": float(np.median(obs_auc - null_med_auc))}
            for tname, alpha in thr_map.items():
                rec_ll[tname] = float(np.mean(p_ll <= alpha))
                rec_auc[tname] = float(np.mean(p_auc <= alpha))
            grid_stats["logloss"].append(rec_ll)
            grid_stats["auc"].append(rec_auc)

        for metric in ("auc", "logloss"):
            gs = grid_stats[metric]
            for tname in thr_map:
                dets = [r[tname] for r in gs]
                maxdet = float(max(dets))
                hit = next((r for r in gs if r[tname] >= 0.80), None)
                out_rows.append(
                    {
                        "sig": float(sig_auc),
                        "baseline": baseline_name,
                        "metric": metric,
                        "thr": tname,
                        "w80": float(hit["w"]) if hit else np.nan,
                        "delta80": float(hit["delta"]) if hit else np.nan,
                        "inc80": float(hit["inc"]) if hit else np.nan,
                        "maxdet": maxdet,
                    }
                )
    return pd.DataFrame(out_rows)
