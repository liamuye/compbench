#!/usr/bin/env python3
"""Deconvolution Baseline Comparison (marker_proxy vs NNLS vs CIBERSORT-style nu-SVR)
across Oral (GSE16134: 42 panels) and Intestinal UC (GSE87466, GSE193677 Colon & Rectum: 20 panels).
"""

from __future__ import annotations

import json
import time
import os
from pathlib import Path

import numpy as np
import pandas as pd

from compbench.benchmark import run_composition_benchmark
from compbench.io import load_bulk_matrix, load_markers, load_panels, load_signature_matrix

OUT_ROOT = Path(__file__).resolve().parents[1]
REFS = OUT_ROOT / "data/refs"
PROC = OUT_ROOT / "data/processed"
RES = OUT_ROOT / "results"
RES.mkdir(parents=True, exist_ok=True)


def run_cohort_deconv(
    cohort_id: str,
    X: np.ndarray,
    genes: list[str],
    label: np.ndarray,
    patient: np.ndarray,
    panels: dict[str, list[str]],
    markers: dict[str, list[str]],
    sig_df: pd.DataFrame,
    B: int = 1000,
    n_repeats: int = 20,
    n_boot: int = 300,
    seed: int = 42,
) -> pd.DataFrame:
    frames = []
    for dm in ("marker_proxy", "nnls", "nu_svr"):
        t0 = time.time()
        print(f"  [{cohort_id}] deconv={dm} (N={len(label)}, panels={len(panels)}, B={B}, R={n_repeats})...", flush=True)
        df = run_composition_benchmark(
            X=X,
            gene_names=genes,
            label=label,
            patient=patient,
            panels=panels,
            compartment_markers=markers,
            sig_matrix=sig_df,
            deconv_method=dm,
            evaluator="equal_weight_l2",
            B=B,
            n_repeats=n_repeats,
            n_folds=5,
            n_boot=n_boot,
            seed=seed,
            null_designs=("unmatched", "fixed", "fold_adaptive", "per_fold_redraw") if dm == "marker_proxy" else ("unmatched", "fixed", "per_fold_redraw"),
            baselines=("1d", "multi_d") if dm == "marker_proxy" else ("multi_d",),
            bulk_is_log2=True,
            nu_grid=(0.25, 0.5, 0.75),
            n_jobs=6,
        )
        df.insert(0, "cohort", cohort_id)
        frames.append(df)
        sub_u = df[(df["baseline"] == "multi_d") & (df["null_design"] == "unmatched")]
        sub = df[(df["baseline"] == "multi_d") & (df["null_design"] == "fixed")]
        print(
            f"    done in {time.time()-t0:.1f}s | base_auc={sub['base_auc'].median():.4f} | "
            f"unmatched+={int(sub_u['positive_primary'].sum())}/{len(sub_u)} | "
            f"fixed+={int(sub['positive_primary'].sum())}/{len(sub)} | med_dll={sub['obs_dll'].median():.4f}",
            flush=True,
        )
    return pd.concat(frames, ignore_index=True)


def main():
    all_frames = []

    # 1. Oral Periodontitis GSE16134 (42 panels)
    print("Loading Oral GSE16134")
    oral_bulk = load_bulk_matrix(
        PROC / "gse16134.npz",
        gene2probe_path=PROC / "gpl570_gene2probe.json",
    )
    oral_panels, _ = load_panels(PROC / "oral_42_panels.json")
    oral_markers = load_markers(REFS / "oral_gse152042_150_markers.csv")
    oral_sig = load_signature_matrix(REFS / "oral_gse164241_sigmatrix.csv")

    all_frames.append(
        run_cohort_deconv(
            "Oral_GSE16134",
            oral_bulk["X"],
            oral_bulk["gene_names"],
            oral_bulk["label"],
            oral_bulk["patient"],
            oral_panels,
            oral_markers,
            oral_sig,
            B=1000,
            n_repeats=20,
            n_boot=300,
            seed=42,
        )
    )

    # 2. Intestinal UC cohorts (GSE87466, GSE193677 Colon, GSE193677 Rectum)
    v2_proc = PROC
    uc_panels, _ = load_panels(v2_proc / "uc_20_panels.json")
    colon_markers = load_markers(REFS / "colon_gse214695_150_markers.json")
    colon_sig = load_signature_matrix(REFS / "colon_gse214695_sigmatrix.csv")

    print("\nLoading Intestinal UC GSE87466")
    uc87 = load_bulk_matrix(v2_proc / "gse87466.npz", gene2probe_path=v2_proc / "gpl13158_gene2probe.json")
    all_frames.append(
        run_cohort_deconv(
            "UC_GSE87466_microarray",
            uc87["X"],
            uc87["gene_names"],
            uc87["label"],
            uc87["patient"],
            uc_panels,
            colon_markers,
            colon_sig,
            B=1000,
            n_repeats=20,
            n_boot=300,
            seed=42,
        )
    )

    print("\nLoading Intestinal UC GSE193677 (Colon & Rectum)")
    uc193 = load_bulk_matrix(v2_proc / "gse193677_colon.npz", gene2probe_path=v2_proc / "gse193677_gene2probe.json")
    all_frames.append(
        run_cohort_deconv(
            "UC_GSE193677_rnaseq_colon",
            uc193["X"],
            uc193["gene_names"],
            uc193["label"],
            uc193["patient"],
            uc_panels,
            colon_markers,
            colon_sig,
            B=1000,
            n_repeats=20,
            n_boot=300,
            seed=42,
        )
    )

    rect_mask = np.asarray(uc193["region"]) == "Rectum"
    all_frames.append(
        run_cohort_deconv(
            "UC_GSE193677_rnaseq_rectum",
            uc193["X"][rect_mask],
            uc193["gene_names"],
            uc193["label"][rect_mask],
            uc193["patient"][rect_mask],
            uc_panels,
            colon_markers,
            colon_sig,
            B=1000,
            n_repeats=20,
            n_boot=300,
            seed=42,
        )
    )

    out_df = pd.concat(all_frames, ignore_index=True)
    out_csv = RES / "deconv_comparison_oral_uc.csv"
    out_df.to_csv(out_csv, index=False)
    print(f"\nSaved {out_csv} ({len(out_df)} rows)")

    # Print concordance summary across deconvolution methods
    print("\nDeconvolution Concordance Summary (multi_d, dual-track unmatched & fixed)")
    m = out_df[(out_df["baseline"] == "multi_d") & (out_df["null_design"] == "fixed")]
    mu = out_df[(out_df["baseline"] == "multi_d") & (out_df["null_design"] == "unmatched")]
    for cohort, grp in m.groupby("cohort", sort=False):
        piv = grp.pivot(index="panel_id", columns="deconv_method", values="obs_dll")
        r_nnls = piv["marker_proxy"].corr(piv["nnls"])
        r_svr = piv["marker_proxy"].corr(piv["nu_svr"])
        pos_f = grp.groupby("deconv_method")["positive_primary"].sum().to_dict()
        pos_u = mu[mu["cohort"] == cohort].groupby("deconv_method")["positive_primary"].sum().to_dict()
        aucs = grp.groupby("deconv_method")["base_auc"].median().round(4).to_dict()
        print(f"  {cohort:28s} | r(proxy,nnls)={r_nnls:.3f} r(proxy,svr)={r_svr:.3f} | base_auc={aucs} | unmatched+={pos_u} | fixed+={pos_f}")


if __name__ == "__main__":
    main()
