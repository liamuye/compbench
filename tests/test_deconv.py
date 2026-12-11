"""Unit tests for Module 2 (deconv.py): .h5ad signature building, NNLS, nu-SVR, and marker_proxy."""

from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from compbench.deconv import build_signature_matrix_from_h5ad, estimate_composition


def test_h5ad_signature_and_deconvolution_recovery(tmp_path: Path):
    rng = np.random.default_rng(42)
    n_cells_per_ct = 40
    n_comp = 4
    n_genes = 160
    comp_names = ["epithelium", "immune", "fibroblast", "endothelial"]
    genes = [f"GENE{i}" for i in range(n_genes)]

    # Build sparse raw count scRNA-seq matrix with strong compartment-specific expression
    X_list = []
    ct_list = []
    for k, ct in enumerate(comp_names):
        base = rng.poisson(1.0, size=(n_cells_per_ct, n_genes)).astype(np.float32)
        base[:, k * 30 : (k + 1) * 30] += rng.poisson(40.0, size=(n_cells_per_ct, 30))
        X_list.append(base)
        ct_list.extend([ct] * n_cells_per_ct)

    adata = ad.AnnData(
        X=sparse.csr_matrix(np.vstack(X_list)),
        obs=pd.DataFrame({"celltype": ct_list}, index=[f"C{i}" for i in range(n_cells_per_ct * n_comp)]),
        var=pd.DataFrame(index=genes),
    )
    h5_path = tmp_path / "synth.h5ad"
    adata.write_h5ad(h5_path)

    sig_df, markers = build_signature_matrix_from_h5ad(
        h5_path, celltype_col="celltype", top_n_markers=15, is_log1p=False
    )
    assert sig_df.shape == (n_genes, n_comp)
    assert all(len(markers[c]) == 15 for c in comp_names)
    # Verify canonical compartment marker specificity
    assert sig_df.loc["GENE0", "epithelium"] > sig_df.loc["GENE0", "immune"] * 5

    # Generate bulk mixture with known proportions in log2(linear + 1)
    true_props = rng.dirichlet(np.ones(n_comp), size=25)
    S = sig_df[comp_names].to_numpy()
    Y_lin = true_props @ S.T + rng.uniform(0.0, 2.0, size=(25, n_genes))
    Y_log2 = np.log2(Y_lin + 1.0)

    p_nnls, names_n = estimate_composition(
        Y_log2, genes, method="nnls", ref_markers=markers, sig_matrix=sig_df[comp_names], bulk_is_log2=True
    )
    assert names_n == comp_names
    assert np.allclose(p_nnls.sum(axis=1), 1.0, atol=1e-6)
    corrs_nnls = [np.corrcoef(true_props[:, k], p_nnls[:, k])[0, 1] for k in range(n_comp)]
    assert min(corrs_nnls) > 0.90

    p_svr, _ = estimate_composition(
        Y_log2, genes, method="nu_svr", ref_markers=markers, sig_matrix=sig_df[comp_names],
        bulk_is_log2=True, nu_grid=(0.5,)
    )
    assert np.allclose(p_svr.sum(axis=1), 1.0, atol=1e-6)
    corrs_svr = [np.corrcoef(true_props[:, k], p_svr[:, k])[0, 1] for k in range(n_comp)]
    assert min(corrs_svr) > 0.85

    # Verify target-panel dynamic exclusion works cleanly
    p_proxy, _ = estimate_composition(
        Y_log2, genes, method="marker_proxy", ref_markers=markers, exclude_genes={"GENE0", "GENE1"}
    )
    assert p_proxy.shape == (25, n_comp)


def test_dynamic_exclusion_never_readds_target_genes_or_bypasses_fallback():
    import pytest
    from compbench.benchmark import run_composition_benchmark

    rng = np.random.default_rng(77)
    N, G = 40, 80
    genes = [f"G{i}" for i in range(G)]
    X = rng.normal(5.0, 1.0, size=(N, G))
    y = np.array([1] * 20 + [0] * 20)
    pat = np.arange(N)

    # 1. Exhausting all markers of compartment c0 MUST raise ValueError (never silently add target back)
    markers_small = {"c0": ["G0", "G1"], "c1": ["G2", "G3"], "c2": ["G4", "G5"]}
    with pytest.raises(ValueError, match="No usable marker genes"):
        estimate_composition(X, genes, method="marker_proxy", ref_markers=markers_small, exclude_genes={"G0", "G1"})

    with pytest.raises(ValueError, match="No usable marker genes"):
        run_composition_benchmark(
            X, genes, y, pat,
            panels={"ExhaustC0": ["G0", "G1"]},
            compartment_markers=markers_small,
            deconv_method="marker_proxy",
            baselines=("multi_d",),
            null_designs=("fixed",),
            B=10, n_repeats=2, n_folds=4, n_boot=0, seed=1,
        )

    # 2. NNLS / nu_svr fallback to full sig_matrix MUST still exclude target genes outside ref_markers
    comp_names = ["c0", "c1", "c2"]
    sig_df = pd.DataFrame(rng.uniform(1.0, 50.0, size=(20, 3)), index=genes[:20], columns=comp_names)
    tiny_markers = {"c0": ["G0"], "c1": ["G1"], "c2": ["G2"]}  # < K + 5 triggers fallback to full sig_matrix
    target_outside_markers = {"G10", "G11"}
    X_perturbed = X.copy()
    X_perturbed[:, 10] += 100.0
    X_perturbed[:, 11] += 100.0

    for m in ("nnls", "nu_svr"):
        p1, _ = estimate_composition(
            X, genes, method=m, ref_markers=tiny_markers, sig_matrix=sig_df,
            exclude_genes=target_outside_markers, bulk_is_log2=True, nu_grid=(0.5,),
        )
        p2, _ = estimate_composition(
            X_perturbed, genes, method=m, ref_markers=tiny_markers, sig_matrix=sig_df,
            exclude_genes=target_outside_markers, bulk_is_log2=True, nu_grid=(0.5,),
        )
        assert np.allclose(p1, p2, atol=1e-12), f"{m} leaked excluded target gene on fallback!"

    # 3. Excluding almost all sig_matrix genes leaving < K genes MUST raise ValueError
    with pytest.raises(ValueError, match="Insufficient non-target genes"):
        estimate_composition(
            X, genes, method="nnls", ref_markers=tiny_markers, sig_matrix=sig_df,
            exclude_genes=set(genes[:18]), bulk_is_log2=True,
        )


def test_nnls_row_weighting_mitigates_high_abundance_monopoly_and_nu_svr_global_std():
    """Verify row-weighted NNLS resists ultra-high-abundance gene leverage and decoupled sig_matrix works."""
    rng = np.random.default_rng(99)
    n_comp = 4
    n_genes = 200
    comp_names = ["plasma", "immune", "epithelium", "fibroblast"]
    genes = [f"G{i}" for i in range(n_genes)]

    S = rng.uniform(1.0, 5.0, size=(n_genes, n_comp))
    for k in range(n_comp):
        S[k * 40 : (k + 1) * 40, k] += rng.uniform(30.0, 60.0, size=40)
    # Inject 3 ultra-high-abundance Ig-like genes (10,000x scale) in plasma compartment
    S[0:3, 0] = 50000.0
    sig_df = pd.DataFrame(S, index=genes, columns=comp_names)

    true_props = rng.dirichlet(np.ones(n_comp), size=30)
    Y_lin = true_props @ S.T
    # Add realistic multiplicative measurement noise on the 3 ultra-abundant Ig genes (which breaks unweighted NNLS!)
    Y_lin[:, 0:3] *= rng.uniform(0.3, 2.5, size=(30, 3))
    Y_lin += rng.uniform(0.0, 1.5, size=(30, n_genes))
    Y_log2 = np.log2(np.clip(Y_lin, 0.0, None) + 1.0)

    # Pass a tiny ref_markers dict to prove nnls/nu_svr are NOT truncated to ref_markers
    tiny_markers = {c: [genes[k * 40]] for k, c in enumerate(comp_names)}
    p_nnls, _ = estimate_composition(
        Y_log2, genes, method="nnls", ref_markers=tiny_markers, sig_matrix=sig_df, bulk_is_log2=True
    )
    corrs_nnls = [np.corrcoef(true_props[:, k], p_nnls[:, k])[0, 1] for k in range(n_comp)]
    assert min(corrs_nnls) > 0.95, f"Row-weighted NNLS failed under Ig leverage: {corrs_nnls}"

    p_svr, _ = estimate_composition(
        Y_log2, genes, method="nu_svr", ref_markers=tiny_markers, sig_matrix=sig_df,
        bulk_is_log2=True, nu_grid=(0.25, 0.5, 0.75)
    )
    corrs_svr = [np.corrcoef(true_props[:, k], p_svr[:, k])[0, 1] for k in range(n_comp)]
    assert min(corrs_svr) > 0.75, f"Global-std linear-RMSE nu-SVR degraded under Ig noise: {corrs_svr}"

    # Under standard linear mixture without 1000x extreme outliers (still passing tiny_markers), nu-SVR recovers > 0.95
    S_clean = S.copy()
    S_clean[0:3, 0] = 50.0
    sig_clean_df = pd.DataFrame(S_clean, index=genes, columns=comp_names)
    Y_clean = np.log2(np.clip(true_props @ S_clean.T + rng.uniform(0.0, 1.5, size=(30, n_genes)), 0.0, None) + 1.0)
    p_svr_clean, _ = estimate_composition(
        Y_clean, genes, method="nu_svr", ref_markers=tiny_markers, sig_matrix=sig_clean_df,
        bulk_is_log2=True, nu_grid=(0.25, 0.5, 0.75)
    )
    corrs_svr_clean = [np.corrcoef(true_props[:, k], p_svr_clean[:, k])[0, 1] for k in range(n_comp)]
    assert min(corrs_svr_clean) > 0.95, f"Global-std linear-RMSE nu-SVR failed on clean mixture: {corrs_svr_clean}"


def test_h5ad_excludes_housekeeping_markers_and_nnls_warns_on_centered_matrix(tmp_path: Path):
    import warnings

    rng = np.random.default_rng(808)
    comp_names = ["epithelium", "immune", "fibroblast"]
    genes = ["RPS27A", "RPL39", "MT-CO1", "FAU", "UBA52"] + [f"LINEAGE{i}" for i in range(60)]
    X_list, ct_list = [], []
    for k, ct in enumerate(comp_names):
        base = rng.poisson(1.0, size=(30, len(genes))).astype(np.float32)
        # Make ribosomal/MT genes artificially enriched in immune compartment
        if ct == "immune":
            base[:, :5] += rng.poisson(80.0, size=(30, 5))
        base[:, 5 + k * 15 : 5 + (k + 1) * 15] += rng.poisson(35.0, size=(30, 15))
        X_list.append(base)
        ct_list.extend([ct] * 30)

    adata = ad.AnnData(
        X=sparse.csr_matrix(np.vstack(X_list)),
        obs=pd.DataFrame({"celltype": ct_list}, index=[f"C{i}" for i in range(90)]),
        var=pd.DataFrame(index=genes),
    )
    h5_path = tmp_path / "hk_test.h5ad"
    adata.write_h5ad(h5_path)

    sig_df, markers = build_signature_matrix_from_h5ad(
        h5_path, celltype_col="celltype", top_n_markers=10, is_log1p=False, exclude_housekeeping=True
    )
    all_mk = {g for gs in markers.values() for g in gs}
    assert all_mk.isdisjoint({"RPS27A", "RPL39", "MT-CO1", "FAU", "UBA52"})
    assert "RPS27A" in sig_df.index

    # Gene-centered negative log2 matrix must emit UserWarning under nnls
    X_centered = rng.normal(0.0, 1.5, size=(20, len(genes)))
    with warnings.catch_warnings(record=True) as w_rec:
        warnings.simplefilter("always")
        estimate_composition(X_centered, genes, method="nnls", sig_matrix=sig_df[comp_names], bulk_is_log2=True)
    assert any("Negative log2 bulk values" in str(w.message) for w in w_rec)


def test_smode_cross_platform_alignment_and_target_exclusion():
    rng = np.random.default_rng(909)
    n_genes, n_comp = 150, 3
    genes = [f"SG{i}" for i in range(n_genes)]
    comp_names = ["epithelium", "immune", "fibroblast"]
    S = rng.uniform(0.5, 2.0, size=(n_genes, n_comp))
    for k in range(n_comp):
        S[k * 50 : (k + 1) * 50, k] += rng.uniform(25.0, 50.0, size=50)
    sig_df = pd.DataFrame(S, index=genes, columns=comp_names)

    true_props = rng.dirichlet(np.ones(n_comp), size=60)
    Y_clean = true_props @ S.T + rng.uniform(0.0, 1.0, size=(60, n_genes))
    # Inject strong gene-specific cross-platform capture bias (up to ~16x multiplicative shift)
    platform_mult = np.power(2.0, rng.normal(0.0, 1.5, size=(1, n_genes)))
    Y_distorted_log2 = np.log2(np.clip(Y_clean * platform_mult, 0.0, None) + 1.0)

    p_raw, _ = estimate_composition(Y_distorted_log2, genes, method="nnls", sig_matrix=sig_df, bulk_is_log2=True)
    p_sm_nnls, _ = estimate_composition(
        Y_distorted_log2, genes, method="nnls_smode", sig_matrix=sig_df, bulk_is_log2=True, smode_seed=42
    )
    p_sm_svr, _ = estimate_composition(
        Y_distorted_log2, genes, method="nu_svr_smode", sig_matrix=sig_df, bulk_is_log2=True, smode_seed=42
    )
    corr_raw = np.median([np.corrcoef(true_props[:, k], p_raw[:, k])[0, 1] for k in range(n_comp)])
    corr_sm_nnls = np.median([np.corrcoef(true_props[:, k], p_sm_nnls[:, k])[0, 1] for k in range(n_comp)])
    corr_sm_svr = np.median([np.corrcoef(true_props[:, k], p_sm_svr[:, k])[0, 1] for k in range(n_comp)])
    assert corr_sm_nnls > 0.85 and corr_sm_nnls > corr_raw, f"S-mode NNLS did not improve: {corr_raw:.3f} -> {corr_sm_nnls:.3f}"
    assert corr_sm_svr > 0.85, f"S-mode nu-SVR failed recovery: {corr_sm_svr:.3f}"
    assert np.allclose(p_sm_nnls.sum(axis=1), 1.0, atol=1e-6)
    assert np.allclose(p_sm_svr.sum(axis=1), 1.0, atol=1e-6)

    # Target-gene exclusion invariance: corrupting excluded genes must have zero effect on S-mode output
    excl = {"SG0", "SG1", "SG50"}
    Y_corrupt = Y_distorted_log2.copy()
    Y_corrupt[:, [0, 1, 50]] = 25.0
    p_a, _ = estimate_composition(
        Y_distorted_log2, genes, method="nnls_smode", sig_matrix=sig_df, exclude_genes=excl, bulk_is_log2=True, smode_seed=42
    )
    p_b, _ = estimate_composition(
        Y_corrupt, genes, method="nnls_smode", sig_matrix=sig_df, exclude_genes=excl, bulk_is_log2=True, smode_seed=42
    )
    assert np.allclose(p_a, p_b, atol=1e-12)


