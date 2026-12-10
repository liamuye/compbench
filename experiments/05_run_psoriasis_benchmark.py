#!/usr/bin/env python3
"""Complete CompBench audit on non-mucosal cutaneous psoriasis cohorts:
  - In-cohort microarray: GSE13355 (GPL570, 58 PP vs 64 NN, 122 unique patients)
  - Strictly external RNA-seq: GSE121212 (28 PSO lesional vs 38 healthy CTRL, 66 unique patients)
Runs:
  - Cohort hygiene (within & cross-cohort matrix duplicate check, patient clustering)
  - All 3 composition baselines (marker_proxy, nnls, nu_svr)
  - All 3 evaluators (equal_weight_l2, multivariate_l2, random_forest)
  - All 4 random nulls (fixed, fold_adaptive, per_fold_redraw, frozen_discovery GSE13355 -> GSE121212)
  - Traditional sigQC-style standalone metrics
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from compbench.benchmark import run_composition_benchmark
from compbench.deconv import estimate_composition
from compbench.hygiene import run_hygiene_audit
from compbench.io import load_bulk_matrix, load_markers, load_panels, load_signature_matrix
from compbench.stats import compute_traditional_sigqc, pca1, welch_t

OUT_ROOT = Path(__file__).resolve().parents[1]
REFS = OUT_ROOT / "data/refs"
PROC = OUT_ROOT / "data/processed"
RES = OUT_ROOT / "results"
RES.mkdir(parents=True, exist_ok=True)


def main():
    g133 = load_bulk_matrix(
        PROC / "gse13355_psoriasis.npz",
        gene2probe_path=PROC / "gpl570_gene2probe.json",
    )
    g121 = load_bulk_matrix(PROC / "gse121212_psoriasis_rnaseq.npz")
    panels, _ = load_panels(PROC / "psoriasis_panels.json")
    markers = load_markers(REFS / "skin_gse162183_150_markers.json")
    sig_df = load_signature_matrix(REFS / "skin_gse162183_sigmatrix.csv")

    # 1. Hygiene audit (within & cross-cohort matrix duplicate fingerprint)
    print("Psoriasis Hygiene Audit")
    hyg_133 = run_hygiene_audit(
        g133["X"], g133["sample_ids"], g133["label"], g133["patient"],
        gene_names=g133["gene_names"],
        X_other=g121["X"], ids_other=g121["sample_ids"], genes_other=g121["gene_names"],
    )
    (RES / "psoriasis_hygiene_summary.json").write_text(json.dumps(hyg_133, indent=2), encoding="utf-8")
    print("  Hygiene status:", hyg_133["overall_status"], "| cross max r:", hyg_133["cross_cohort_duplicates"]["max_pairwise_r"])

    # Discovery |Welch t| from GSE13355 for strictly zero-external-label frozen_discovery_bins on GSE121212
    disc_t = {g: float(abs(t)) for g, t in zip(g133["gene_names"], welch_t(g133["X"], g133["label"]))}

    all_primary = []
    all_deconv_models = []
    all_sigqc = []

    cohort_specs = [
        ("Psoriasis_GSE13355_microarray", g133, ("unmatched", "fixed", "fold_adaptive", "per_fold_redraw"), None),
        ("Psoriasis_GSE121212_rnaseq", g121, ("unmatched", "fixed", "fold_adaptive", "per_fold_redraw", "frozen_discovery", "frozen_discovery_redraw"), disc_t),
    ]

    for cid, bulk, nulls, d_t in cohort_specs:
        X, genes, y, pat = bulk["X"], bulk["gene_names"], bulk["label"], bulk["patient"]
        print(f"\n Benchmarking {cid} (N={len(y)}, panels={len(panels)})", flush=True)

        # Traditional sigQC
        props_p, _ = estimate_composition(X, genes, method="marker_proxy", ref_markers=markers)
        pc1_all, _, _, _ = pca1(props_p, props_p)
        sq = compute_traditional_sigqc(X, genes, y, pat, panels, comp_axis_1d=pc1_all, n_repeats=10, n_folds=5, seed=42)
        sq.insert(0, "cohort", cid)
        all_sigqc.append(sq)
        print(f"  Trad QC pass={int(sq['passes_traditional_qc'].sum())}/{len(sq)} | med_AUC={sq['standalone_cv_auc'].median():.3f} | med_|r|={sq['abs_corr_1d_comp'].median():.3f}")

        # Deconvolution baselines (marker_proxy, nnls, nu_svr)
        for dm in ("marker_proxy", "nnls", "nu_svr"):
            t0 = time.time()
            df = run_composition_benchmark(
                X=X, gene_names=genes, label=y, patient=pat, panels=panels,
                compartment_markers=markers, sig_matrix=sig_df,
                deconv_method=dm, evaluator="equal_weight_l2",
                discovery_abs_t=d_t, B=1000, n_repeats=20, n_folds=5, n_boot=300, seed=42,
                null_designs=nulls if dm == "marker_proxy" else ("unmatched", "fixed", "per_fold_redraw"),
                baselines=("1d", "multi_d") if dm == "marker_proxy" else ("multi_d",),
                bulk_is_log2=True, n_jobs=6,
            )
            df.insert(0, "cohort", cid)
            if dm == "marker_proxy":
                all_primary.append(df)
            all_deconv_models.append(df)
            su = df[(df["baseline"] == "multi_d") & (df["null_design"] == "unmatched")]
            sf = df[(df["baseline"] == "multi_d") & (df["null_design"] == "fixed")]
            print(
                f"  deconv={dm:12s} ({time.time()-t0:.1f}s) | base_auc={sf['base_auc'].median():.4f} | "
                f"unmatched+={int(su['positive_primary'].sum())}/{len(su)} | fixed+={int(sf['positive_primary'].sum())}/{len(sf)}",
                flush=True,
            )
            if dm == "marker_proxy":
                for nm in nulls:
                    sn = df[(df["baseline"] == "multi_d") & (df["null_design"] == nm)]
                    print(f"    null={nm:23s} | pos={int(sn['positive_primary'].sum()):2d}/{len(sn)} | null_med={sn['null_med_dll'].median():.4f} | null_sd={sn['null_sd_dll'].median():.4f}")

        # Multivariate L2
        t0 = time.time()
        df_mv = run_composition_benchmark(
            X=X, gene_names=genes, label=y, patient=pat, panels=panels,
            compartment_markers=markers, deconv_method="marker_proxy", evaluator="multivariate_l2",
            B=1000, n_repeats=20, n_folds=5, n_boot=300, seed=42,
            null_designs=("unmatched", "fixed", "per_fold_redraw"), baselines=("multi_d",), n_jobs=6,
        )
        df_mv.insert(0, "cohort", cid)
        all_deconv_models.append(df_mv)
        su_mv = df_mv[df_mv["null_design"] == "unmatched"]
        sf_mv = df_mv[df_mv["null_design"] == "fixed"]
        print(
            f"  eval=multivariate_l2 ({time.time()-t0:.1f}s) | unmatched+={int(su_mv['positive_primary'].sum())}/{len(su_mv)} | fixed+={int(sf_mv['positive_primary'].sum())}/{len(sf_mv)}",
            flush=True,
        )

        # Random Forest (API-native (repeat, panel) parallel: B=500, 5x5 CV, 50 regularized trees, shared seed & corpus exclusion)
        t0 = time.time()
        n_workers = min(max((os.cpu_count() or 6) - 2, 2), 10)
        df_rf = run_composition_benchmark(
            X=X, gene_names=genes, label=y, patient=pat, panels=panels,
            compartment_markers=markers, deconv_method="marker_proxy", evaluator="random_forest",
            B=500, n_repeats=5, n_folds=5, n_boot=200, seed=42,
            null_designs=("unmatched", "fixed"), baselines=("multi_d",),
            rf_n_estimators=50, rf_max_depth=4, rf_min_samples_leaf=5, rf_n_jobs=1, n_jobs=n_workers,
        )
        df_rf.insert(0, "cohort", cid)
        all_deconv_models.append(df_rf)
        su_rf = df_rf[df_rf["null_design"] == "unmatched"]
        sf_rf = df_rf[df_rf["null_design"] == "fixed"]
        print(
            f"  eval=random_forest   ({time.time()-t0:.1f}s) | base_auc={sf_rf['base_auc'].median():.4f} | unmatched+={int(su_rf['positive_primary'].sum())}/{len(su_rf)} | fixed+={int(sf_rf['positive_primary'].sum())}/{len(sf_rf)}",
            flush=True,
        )

    pd.concat(all_primary, ignore_index=True).to_csv(RES / "psoriasis_benchmark_all.csv", index=False)
    pd.concat(all_deconv_models, ignore_index=True).to_csv(RES / "psoriasis_deconv_and_models.csv", index=False)
    pd.concat(all_sigqc, ignore_index=True).to_csv(RES / "psoriasis_sigqc_vs_compbench.csv", index=False)
    print("\nSaved all psoriasis benchmark results to results/psoriasis_*.csv")


if __name__ == "__main__":
    main()
