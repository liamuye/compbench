#!/usr/bin/env python3
"""1. Multi-model evaluation (multivariate_l2 [B=1000, 20x5] + regularized random_forest [Oral B=1000, UC B=500, 5x5, shared CV & corpus exclusion])
     across Oral GSE16134 and UC (GSE87466, GSE193677 Colon & Rectum).
  2. Strictly zero-external-label frozen_discovery_bins null (GSE87466 -> GSE193677 Colon & Rectum).
  3. Traditional sigQC-style metrics vs CompBench across all 42 Oral + 20 UC panels.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from compbench.benchmark import run_composition_benchmark
from compbench.deconv import estimate_composition
from compbench.io import load_bulk_matrix, load_markers, load_panels
from compbench.stats import compute_traditional_sigqc, pca1, welch_t

OUT_ROOT = Path(__file__).resolve().parents[1]
REFS = OUT_ROOT / "data/refs"
PROC = OUT_ROOT / "data/processed"
RES = OUT_ROOT / "results"
RES.mkdir(parents=True, exist_ok=True)


def run_rf_parallel(cohort_id, X, genes, label, patient, panels, markers, B=500, n_repeats=5, seed=42):
    t0 = time.time()
    n_workers = min(os.cpu_count() or 8, 12)
    print(f"  [{cohort_id}] random_forest (panels={len(panels)}, B={B}, R={n_repeats}, n_jobs={n_workers}, shared seed={seed})...", flush=True)
    df = run_composition_benchmark(
        X=X,
        gene_names=genes,
        label=label,
        patient=patient,
        panels=panels,
        compartment_markers=markers,
        deconv_method="marker_proxy",
        evaluator="random_forest",
        B=B,
        n_repeats=n_repeats,
        n_folds=5,
        n_boot=200,
        seed=seed,
        null_designs=("unmatched", "fixed"),
        baselines=("multi_d",),
        rf_n_estimators=50,
        rf_max_depth=4,
        rf_min_samples_leaf=5,
        rf_n_jobs=1,
        n_jobs=n_workers,
    )
    df.insert(0, "cohort", cohort_id)
    sub_u = df[df["null_design"] == "unmatched"]
    sub_f = df[df["null_design"] == "fixed"]
    print(
        f"    RF done in {time.time()-t0:.1f}s | base_auc={sub_f['base_auc'].median():.4f} | "
        f"unmatched+={int(sub_u['positive_primary'].sum())}/{len(sub_u)} | "
        f"fixed+={int(sub_f['positive_primary'].sum())}/{len(sub_f)} | med_dll={sub_f['obs_dll'].median():.4f}",
        flush=True,
    )
    return df


def run_multivar_l2(cohort_id, X, genes, label, patient, panels, markers, B=1000, n_repeats=20, seed=42):
    t0 = time.time()
    print(f"  [{cohort_id}] multivariate_l2 (panels={len(panels)}, B={B}, R={n_repeats})...", flush=True)
    df = run_composition_benchmark(
        X=X,
        gene_names=genes,
        label=label,
        patient=patient,
        panels=panels,
        compartment_markers=markers,
        deconv_method="marker_proxy",
        evaluator="multivariate_l2",
        B=B,
        n_repeats=n_repeats,
        n_folds=5,
        n_boot=300,
        seed=seed,
        null_designs=("unmatched", "fixed", "per_fold_redraw"),
        baselines=("multi_d",),
        n_jobs=6,
    )
    df.insert(0, "cohort", cohort_id)
    sub_u = df[df["null_design"] == "unmatched"]
    sub = df[df["null_design"] == "fixed"]
    print(
        f"    MV-L2 done in {time.time()-t0:.1f}s | base_auc={sub['base_auc'].median():.4f} | "
        f"unmatched+={int(sub_u['positive_primary'].sum())}/{len(sub_u)} | "
        f"fixed+={int(sub['positive_primary'].sum())}/{len(sub)} | med_dll={sub['obs_dll'].median():.4f}",
        flush=True,
    )
    return df


def main():
    v2_proc = PROC

    oral_bulk = load_bulk_matrix(
        PROC / "gse16134.npz",
        gene2probe_path=PROC / "gpl570_gene2probe.json",
    )
    oral_panels, _ = load_panels(PROC / "oral_42_panels.json")
    oral_markers = load_markers(REFS / "oral_gse152042_150_markers.csv")

    uc_panels, _ = load_panels(v2_proc / "uc_20_panels.json")
    colon_markers = load_markers(REFS / "colon_gse214695_150_markers.json")
    uc87 = load_bulk_matrix(v2_proc / "gse87466.npz", gene2probe_path=v2_proc / "gpl13158_gene2probe.json")
    uc193 = load_bulk_matrix(v2_proc / "gse193677_colon.npz", gene2probe_path=v2_proc / "gse193677_gene2probe.json")
    rect_mask = np.asarray(uc193["region"]) == "Rectum"

    cohorts = [
        ("Oral_GSE16134", oral_bulk["X"], oral_bulk["gene_names"], oral_bulk["label"], oral_bulk["patient"], oral_panels, oral_markers),
        ("UC_GSE87466_microarray", uc87["X"], uc87["gene_names"], uc87["label"], uc87["patient"], uc_panels, colon_markers),
        ("UC_GSE193677_rnaseq_colon", uc193["X"], uc193["gene_names"], uc193["label"], uc193["patient"], uc_panels, colon_markers),
        ("UC_GSE193677_rnaseq_rectum", uc193["X"][rect_mask], uc193["gene_names"], uc193["label"][rect_mask], uc193["patient"][rect_mask], uc_panels, colon_markers),
    ]

    # 1. Multi-model comparison (Multivariate L2 + Random Forest with cohort-level checkpoints)
    # B is sized strictly above 20*m - 1 so a single panel can clear BH q < 0.05: Oral m=42 -> B=1000; UC m=20 -> B=500.
    print("Running Multi-Model Comparisons (Multivariate L2 + Random Forest)")
    mm_frames = []
    ckpt_files = []
    for cid, X, genes, y, pat, pans, mk in cohorts:
        ckpt_mv = RES / f"_ckpt_03_{cid}_multivariate_l2.csv"
        if ckpt_mv.exists():
            print(f"  [{cid}] Resuming cached {ckpt_mv.name}", flush=True)
            df_mv = pd.read_csv(ckpt_mv)
        else:
            df_mv = run_multivar_l2(cid, X, genes, y, pat, pans, mk, B=1000, n_repeats=20, seed=42)
            df_mv.to_csv(ckpt_mv, index=False)
        mm_frames.append(df_mv)
        ckpt_files.append(ckpt_mv)

        rf_B = 1000 if len(pans) > 25 else 500
        ckpt_rf = RES / f"_ckpt_03_{cid}_random_forest_B{rf_B}.csv"
        if ckpt_rf.exists():
            print(f"  [{cid}] Resuming cached {ckpt_rf.name}", flush=True)
            df_rf = pd.read_csv(ckpt_rf)
        else:
            df_rf = run_rf_parallel(cid, X, genes, y, pat, pans, mk, B=rf_B, n_repeats=5, seed=42)
            df_rf.to_csv(ckpt_rf, index=False)
        mm_frames.append(df_rf)
        ckpt_files.append(ckpt_rf)

    mm_df = pd.concat(mm_frames, ignore_index=True)
    mm_df.to_csv(RES / "multimodel_comparison_oral_uc.csv", index=False)
    print(f"Saved {RES / 'multimodel_comparison_oral_uc.csv'} ({len(mm_df)} rows)")
    for cf in ckpt_files:
        cf.unlink(missing_ok=True)

    # 2. Strictly zero-external-label frozen_discovery_bins (GSE87466 -> GSE193677 Colon & Rectum)
    print("\nRunning Zero-External-Label frozen_discovery_bins Null (GSE87466 -> GSE193677)")
    disc_t_vec = np.abs(welch_t(uc87["X"], uc87["label"]))
    disc_abs_t = {g: float(t) for g, t in zip(uc87["gene_names"], disc_t_vec)}
    frozen_frames = []
    for cid, X_ext, y_ext, pat_ext in [
        ("UC_GSE193677_rnaseq_colon", uc193["X"], uc193["label"], uc193["patient"]),
        ("UC_GSE193677_rnaseq_rectum", uc193["X"][rect_mask], uc193["label"][rect_mask], uc193["patient"][rect_mask]),
    ]:
        df_fz = run_composition_benchmark(
            X=X_ext,
            gene_names=uc193["gene_names"],
            label=y_ext,
            patient=pat_ext,
            panels=uc_panels,
            compartment_markers=colon_markers,
            deconv_method="marker_proxy",
            evaluator="equal_weight_l2",
            discovery_abs_t=disc_abs_t,
            B=1000,
            n_repeats=20,
            n_folds=5,
            n_boot=300,
            seed=42,
            null_designs=("unmatched", "fixed", "fold_adaptive", "frozen_discovery", "frozen_discovery_redraw", "per_fold_redraw"),
            baselines=("1d", "multi_d"),
            n_jobs=6,
        )
        df_fz.insert(0, "cohort", cid)
        frozen_frames.append(df_fz)
        for nm in ("unmatched", "fixed", "fold_adaptive", "frozen_discovery", "frozen_discovery_redraw", "per_fold_redraw"):
            s = df_fz[(df_fz["baseline"] == "multi_d") & (df_fz["null_design"] == nm)]
            print(
                f"  {cid:28s} | {nm:23s} | pos={int(s['positive_primary'].sum()):2d}/{len(s)} | "
                f"null_med={s['null_med_dll'].median():.4f} | null_sd={s['null_sd_dll'].median():.4f} | min_q={s['q_dll'].min():.4f}"
            )
    fz_df = pd.concat(frozen_frames, ignore_index=True)
    fz_df.to_csv(RES / "frozen_discovery_null_uc.csv", index=False)
    print(f"Saved {RES / 'frozen_discovery_null_uc.csv'} ({len(fz_df)} rows)")

    # 3. Traditional sigQC-style standalone QC vs CompBench
    print("\nComputing sigQC-Style Traditional Metrics (Oral + UC)")
    sq_frames = []
    for cid, X, genes, y, pat, pans, mk in cohorts:
        props_p, _ = estimate_composition(X, genes, method="marker_proxy", ref_markers=mk)
        pc1_all, _, _, _ = pca1(props_p, props_p)
        sq = compute_traditional_sigqc(X, genes, y, pat, pans, comp_axis_1d=pc1_all, n_repeats=10, n_folds=5, seed=42)
        sq.insert(0, "cohort", cid)
        sq_frames.append(sq)
        print(
            f"  {cid:28s} | Trad QC pass={int(sq['passes_traditional_qc'].sum())}/{len(sq)} | "
            f"med_standalone_AUC={sq['standalone_cv_auc'].median():.3f} | med_|r|_1D={sq['abs_corr_1d_comp'].median():.3f}"
        )
    sq_df = pd.concat(sq_frames, ignore_index=True)
    sq_df.to_csv(RES / "sigqc_vs_compbench_oral_uc.csv", index=False)
    print(f"Saved {RES / 'sigqc_vs_compbench_oral_uc.csv'} ({len(sq_df)} rows)")


if __name__ == "__main__":
    main()
