#!/usr/bin/env python3
"""Controlled 900-trial calibration simulation using the CompBench API.

Evaluates six random-null constructions directly via `compbench.benchmark.run_composition_benchmark`:
  1. unmatched                : Track 1 fixed-identity random panels (no |t| matching)
  2. fixed                    : Track 2 fixed-identity eval-cohort |t|-matched
  3. frozen_discovery         : Track 2 strictly zero-external-label fixed-identity discovery |t|-matched
  4. frozen_discovery_redraw  : Diagnostic anti-pattern redrawing per fold from frozen discovery |t| bins
  5. fold_adaptive            : Diagnostic training-fold-only |t|-matched via label-free permutations
  6. per_fold_redraw          : Diagnostic anti-pattern redrawing per fold from eval-cohort |t| bins

Covers seven scenarios (900 Monte Carlo trials total):
  - external_strict_null (150)       : zero residual latent covariance (latent_cov_sd = 0.0), oracle external C
  - external_competitive_null (150)  : residual latent covariance (latent_cov_sd = 0.45), oracle external C
  - in_cohort_competitive_null (150) : discovery-selected candidate panel, latent_cov_sd = 0.45, oracle external C
  - external_alt (100)               : true 6-gene composition-orthogonal signal (intrinsic_effect = 0.35), external
  - in_cohort_alt (100)              : true 6-gene composition-orthogonal signal (intrinsic_effect = 0.35), in-cohort
  - external_noisy_proxy_null (150)  : realistic estimated 5D marker_proxy baseline + patient-clustered bootstrap (n_boot = 200)
  - external_noisy_proxy_alt (100)   : realistic estimated 5D marker_proxy baseline + n_boot = 200 under true signal (0.35)

Reports nominal (p < 0.05) rates, calibrated power at matched ~5% empirical FPR, full-gate
`positive_primary` rates, and empirical fixed-OOF 95% bootstrap CI coverage on noisy-proxy arms.
"""

from __future__ import annotations

import shutil
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from compbench.benchmark import run_composition_benchmark
from compbench.stats import fast_auc, welch_t

OUT_ROOT = Path(__file__).resolve().parents[1]
RES = OUT_ROOT / "results"
BENCH_IN = OUT_ROOT / "data/benchmark_inputs"
RES.mkdir(parents=True, exist_ok=True)
BENCH_IN.mkdir(parents=True, exist_ok=True)


def generate_cohort(
    rng: np.random.Generator,
    n_patients: int = 120,
    n_genes: int = 2500,
    n_comp: int = 5,
    comp_signal: float = 2.2,
    latent_cov_sd: float = 0.45,
    intrinsic_genes: np.ndarray | None = None,
    intrinsic_effect: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_case_pat = int(round(n_patients * 0.65))
    pat_y = np.array([1] * n_case_pat + [0] * (n_patients - n_case_pat))
    rng.shuffle(pat_y)
    patient = np.repeat(np.arange(n_patients), 2)
    y = np.repeat(pat_y, 2)
    N = len(y)

    pat_shift = rng.normal(0.0, 0.45, size=(n_patients, n_comp))
    mu_shift = np.array([1.15, 0.85, -1.05, 0.45, 0.35]) * (comp_signal / 2.2)
    C = y[:, None] * mu_shift[None, :] + pat_shift[patient] + rng.normal(0.0, 0.75, size=(N, n_comp))
    C = (C - C.mean(axis=0)) / C.std(axis=0, ddof=1)

    W_c = rng.normal(0.0, 0.70, size=(n_comp, n_genes)) * rng.uniform(0.2, 1.5, size=(1, n_genes))
    # Assign genes 0..149 as realistic noisy compartment markers (30 per compartment), disjoint from candidate catalog (150..299)
    for k in range(n_comp):
        W_c[:, k * 30 : (k + 1) * 30] = 0.05
        W_c[k, k * 30 : (k + 1) * 30] = 2.0
    X = C @ W_c + rng.normal(0.0, 1.0, size=(N, n_genes))

    if latent_cov_sd > 0.0:
        pat_z = rng.normal(0.0, 0.4, size=(n_patients, 3))
        Z_bg = y[:, None] * np.array([[0.60, -0.50, 0.40]]) + pat_z[patient] + rng.normal(0.0, 0.85, size=(N, 3))
        Z_bg = (Z_bg - Z_bg.mean(axis=0)) / Z_bg.std(axis=0, ddof=1)
        W_z = rng.normal(0.0, latent_cov_sd, size=(3, n_genes))
        X = X + Z_bg @ W_z

    if intrinsic_genes is not None and intrinsic_effect > 0.0:
        # Pure composition-orthogonal disease component scaled by intrinsic_effect + realistic clustered noise
        A = np.column_stack([np.ones(N), C])
        y_f = y.astype(np.float64)
        y_orth = y_f - A @ np.linalg.lstsq(A, y_f, rcond=None)[0]
        y_orth = (y_orth - y_orth.mean()) / max(float(y_orth.std(ddof=1)), 1e-8)
        pat_u = rng.normal(0.0, 0.35, size=n_patients)[patient]
        for g in intrinsic_genes:
            X[:, g] += intrinsic_effect * y_orth + 0.30 * (pat_u + rng.normal(0.0, 0.85, size=N))

    return X.astype(np.float64), C.astype(np.float64), y.astype(int), patient.astype(int)


def run_one_trial(args: tuple[str, str, str, float, float, int, int, int]) -> list[dict]:
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    scenario, regime, deconv_mode, latent_cov_sd, intrinsic_effect, n_boot, trial_id, seed = args
    rng = np.random.default_rng(seed)

    panel_size = 6
    n_genes = 2500
    n_repeats = 10
    B = 250
    gene_names = [f"G{i}" for i in range(n_genes)]
    markers = {f"c{k}": gene_names[k * 30 : (k + 1) * 30] for k in range(5)}
    catalog = np.arange(150, 300)
    intr_genes = np.arange(150, 150 + panel_size) if intrinsic_effect > 0.0 else None

    X_eval, C_eval, y_eval, pat_eval = generate_cohort(
        rng,
        n_patients=120,
        n_genes=n_genes,
        latent_cov_sd=latent_cov_sd,
        intrinsic_genes=intr_genes,
        intrinsic_effect=intrinsic_effect,
    )

    discovery_abs_t = None
    if regime == "in_cohort":
        if intrinsic_effect > 0.0:
            sel_idx = intr_genes
        else:
            t_sel = np.abs(welch_t(X_eval[:, catalog], y_eval))
            sel_idx = catalog[np.argsort(-t_sel)[:panel_size]]
        null_designs = ("unmatched", "fixed", "fold_adaptive", "per_fold_redraw")
    else:
        X_disc, _, y_disc, _ = generate_cohort(
            rng,
            n_patients=80,
            n_genes=n_genes,
            latent_cov_sd=latent_cov_sd,
            intrinsic_genes=intr_genes,
            intrinsic_effect=intrinsic_effect,
        )
        t_disc_all = np.abs(welch_t(X_disc, y_disc))
        discovery_abs_t = {gene_names[i]: float(t_disc_all[i]) for i in range(n_genes)}
        if intrinsic_effect > 0.0:
            sel_idx = intr_genes
        else:
            sel_idx = catalog[np.argsort(-t_disc_all[catalog])[:panel_size]]
        null_designs = (
            "unmatched",
            "fixed",
            "frozen_discovery",
            "frozen_discovery_redraw",
            "fold_adaptive",
            "per_fold_redraw",
        )

    panels = {"SimPanel": [gene_names[int(i)] for i in sel_idx]}
    df = run_composition_benchmark(
        X=X_eval,
        gene_names=gene_names,
        label=y_eval,
        patient=pat_eval,
        panels=panels,
        compartment_markers=markers,
        external_proportions=C_eval if deconv_mode == "external" else None,
        deconv_method=deconv_mode,
        evaluator="equal_weight_l2",
        discovery_abs_t=discovery_abs_t,
        B=B,
        n_repeats=n_repeats,
        n_folds=5,
        n_bins=20,
        lam=1.0,
        seed=seed + 500,
        null_designs=null_designs,
        baselines=("multi_d",),
        n_boot=n_boot,
        n_jobs=1,
    )

    rows = []
    for _, r in df.iterrows():
        rows.append(
            {
                "scenario": scenario,
                "trial": trial_id,
                "regime": regime,
                "deconv_method": deconv_mode,
                "latent_cov_sd": latent_cov_sd,
                "intrinsic_effect": intrinsic_effect,
                "n_boot": n_boot,
                "null_design": str(r["null_design"]),
                "base_auc": float(r["base_auc"]),
                "obs_dll": float(r["obs_dll"]),
                "ci_lo_dll": float(r["ci_lo_dll"]) if pd.notna(r["ci_lo_dll"]) else np.nan,
                "ci_hi_dll": float(r["ci_hi_dll"]) if pd.notna(r["ci_hi_dll"]) else np.nan,
                "obs_dauc": float(r["obs_dauc"]),
                "p_dll": float(r["p_dll"]),
                "p_dauc": float(r["p_dauc"]),
                "med_dll": float(r["null_med_dll"]),
                "sd_dll": float(r["null_sd_dll"]),
                "p95_dll": float(r["null_p95_dll"]),
                "med_dauc": float(r["null_med_dauc"]),
                "sd_dauc": float(r["null_sd_dauc"]),
                "p95_dauc": float(r["null_p95_dauc"]),
                "positive_primary": bool(r["positive_primary"]),
            }
        )
    return rows


def summarize_trials(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["z_dll"] = (df["obs_dll"] - df["med_dll"]) / np.maximum(df["sd_dll"], 1e-12)
    df["z_dauc"] = (df["obs_dauc"] - df["med_dauc"]) / np.maximum(df["sd_dauc"], 1e-12)

    # Compute empirical coverage of fixed-OOF 95% bootstrap CI around the scenario's Monte Carlo mean obs_dll
    mean_obs_by_scen = df.groupby("scenario")["obs_dll"].transform("mean")
    has_ci = df["ci_lo_dll"].notna() & df["ci_hi_dll"].notna()
    df["ci_covers_mean"] = np.where(
        has_ci,
        ((df["ci_lo_dll"] <= mean_obs_by_scen) & (mean_obs_by_scen <= df["ci_hi_dll"])).astype(float),
        np.nan,
    )
    df["ci_lo_gt_0"] = np.where(has_ci, (df["ci_lo_dll"] > 0.0).astype(float), np.nan)

    summary = (
        df.groupby(["scenario", "null_design"], sort=False)
        .agg(
            n_trials=("trial", "count"),
            mean_base_auc=("base_auc", "mean"),
            rate_dll_005=("p_dll", lambda s: float((s < 0.05).mean())),
            rate_dauc_005=("p_dauc", lambda s: float((s < 0.05).mean())),
            rate_positive_primary=("positive_primary", lambda s: float(s.mean())),
            ci_covers_mean_obs_dll=("ci_covers_mean", lambda s: float(s.mean()) if s.notna().any() else np.nan),
            rate_ci_lo_gt_0=("ci_lo_gt_0", lambda s: float(s.mean()) if s.notna().any() else np.nan),
            mean_obs_dll=("obs_dll", "mean"),
            mean_null_med_dll=("med_dll", "mean"),
            mean_null_sd_dll=("sd_dll", "mean"),
            mean_null_p95_dll=("p95_dll", "mean"),
            mean_obs_dauc=("obs_dauc", "mean"),
            mean_null_med_dauc=("med_dauc", "mean"),
            mean_null_sd_dauc=("sd_dauc", "mean"),
            mean_null_p95_dauc=("p95_dauc", "mean"),
        )
        .reset_index()
    )

    # Matched-5%-empirical-FPR calibrated power & alt-vs-null discrimination ROC AUC
    pair_map = {
        "external_alt": "external_competitive_null",
        "in_cohort_alt": "in_cohort_competitive_null",
        "external_noisy_proxy_alt": "external_noisy_proxy_null",
    }
    cal_z5_dll, cal_fpr_dll, cal_pow_dll, cal_auc_dll = [], [], [], []
    cal_z5_dauc, cal_pow_dauc = [], []
    for _, row in summary.iterrows():
        sc, nd = row["scenario"], row["null_design"]
        if sc in pair_map:
            null_sc = pair_map[sc]
            null_sub = df[(df["scenario"] == null_sc) & (df["null_design"] == nd)]
            alt_sub = df[(df["scenario"] == sc) & (df["null_design"] == nd)]
            z_null = null_sub["z_dll"].to_numpy()
            z_alt = alt_sub["z_dll"].to_numpy()
            thr_dll = float(np.quantile(z_null, 0.95))
            emp_fpr = float((z_null > thr_dll).mean())
            pow_dll = float((z_alt > thr_dll).mean())
            y_bin = np.concatenate([np.ones(len(z_alt), dtype=int), np.zeros(len(z_null), dtype=int)])
            auc_sep = fast_auc(y_bin, np.concatenate([z_alt, z_null]))

            za_null = null_sub["z_dauc"].to_numpy()
            za_alt = alt_sub["z_dauc"].to_numpy()
            thr_dauc = float(np.quantile(za_null, 0.95))
            pow_dauc = float((za_alt > thr_dauc).mean())

            cal_z5_dll.append(thr_dll)
            cal_fpr_dll.append(emp_fpr)
            cal_pow_dll.append(pow_dll)
            cal_auc_dll.append(auc_sep)
            cal_z5_dauc.append(thr_dauc)
            cal_pow_dauc.append(pow_dauc)
        else:
            cal_z5_dll.append(np.nan)
            cal_fpr_dll.append(np.nan)
            cal_pow_dll.append(np.nan)
            cal_auc_dll.append(np.nan)
            cal_z5_dauc.append(np.nan)
            cal_pow_dauc.append(np.nan)

    summary["matched_fpr05_z_thr_dll"] = cal_z5_dll
    summary["matched_emp_fpr_dll"] = cal_fpr_dll
    summary["calibrated_power_fpr05_dll"] = cal_pow_dll
    summary["alt_vs_null_roc_auc_dll"] = cal_auc_dll
    summary["matched_fpr05_z_thr_dauc"] = cal_z5_dauc
    summary["calibrated_power_fpr05_dauc"] = cal_pow_dauc
    return summary


def main():
    import sys

    t0 = time.time()
    trials_path = RES / "sim_calibration_v2_trials.csv"
    if "--summarize-only" in sys.argv and trials_path.exists():
        df = pd.read_csv(trials_path)
    else:
        configs = [
            # (scenario, regime, deconv_mode, latent_cov_sd, intrinsic_effect, n_boot, n_trials)
            ("external_strict_null", "external", "external", 0.0, 0.0, 0, 150),
            ("external_competitive_null", "external", "external", 0.45, 0.0, 0, 150),
            ("in_cohort_competitive_null", "in_cohort", "external", 0.45, 0.0, 0, 150),
            ("external_alt", "external", "external", 0.45, 0.35, 0, 100),
            ("in_cohort_alt", "in_cohort", "external", 0.45, 0.35, 0, 100),
            ("external_noisy_proxy_null", "external", "marker_proxy", 0.45, 0.0, 200, 150),
            ("external_noisy_proxy_alt", "external", "marker_proxy", 0.45, 0.35, 200, 100),
        ]
        tasks = []
        seed_i = 20000
        for scen, reg, dm, lat_sd, eff, nb, n_trials in configs:
            for tr_i in range(n_trials):
                seed_i += 1
                tasks.append((scen, reg, dm, lat_sd, eff, nb, tr_i, seed_i))

        print(f"Dispatching {len(tasks)} API-native Monte Carlo trials across 6 workers...", flush=True)
        all_rows = []
        with ProcessPoolExecutor(max_workers=6) as ex:
            for res in ex.map(run_one_trial, tasks):
                all_rows.extend(res)

        df = pd.DataFrame(all_rows)
        df.to_csv(trials_path, index=False)

    summary = summarize_trials(df)
    summ_path = RES / "sim_calibration_v2_summary.csv"
    summary.to_csv(summ_path, index=False)
    shutil.copy2(trials_path, BENCH_IN / trials_path.name)
    shutil.copy2(summ_path, BENCH_IN / summ_path.name)

    print(summary.to_string(index=False))
    print(f"\nCompleted 900-trial summary in {time.time() - t0:.1f}s -> {summ_path}")


if __name__ == "__main__":
    main()
