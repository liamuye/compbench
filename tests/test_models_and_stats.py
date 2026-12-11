"""Unit tests for models.py, stats.py, and benchmark.py (multi-evaluator, bootstrap, sigQC, spike-in)."""

import numpy as np

from compbench.benchmark import run_composition_benchmark
from compbench.stats import (
    bh_fdr,
    clopper_pearson_ci,
    compute_traditional_sigqc,
    orthogonal_spikein_calibration,
)


def _make_synth_data(seed=123):
    rng = np.random.default_rng(seed)
    N, G = 120, 400
    pat = np.repeat(np.arange(60), 2)
    y = np.repeat(np.array([1] * 35 + [0] * 25), 2)
    C = y[:, None] * np.array([[1.2, 0.9, -1.1, 0.5, 0.3]]) + rng.normal(0, 0.8, size=(N, 5))
    W = rng.normal(0, 0.6, size=(5, G))
    for k in range(5):
        W[:, k * 12 : (k + 1) * 12] = 0.05
        W[k, k * 12 : (k + 1) * 12] = 2.0
    X = C @ W + rng.normal(0, 0.9, size=(N, G))
    # Inject strong orthogonal signal into genes 80..85
    orth = (2.0 * y - 1.0) - C @ np.linalg.lstsq(C, 2.0 * y - 1.0, rcond=None)[0]
    orth /= max(float(orth.std()), 1e-8)
    X[:, 80:85] += 1.8 * orth[:, None]

    genes = [f"G{i}" for i in range(G)]
    markers = {f"c{k}": genes[k * 12 : (k + 1) * 12] for k in range(5)}
    panels = {"NullP": genes[65:70], "TrueP": genes[80:85]}
    return X, genes, y, pat, markers, panels, C


def test_evaluators_and_nulls():
    X, genes, y, pat, markers, panels, _ = _make_synth_data()
    disc_t = {g: float(abs(i % 20)) for i, g in enumerate(genes)}

    for ev in ("equal_weight_l2", "multivariate_l2", "random_forest"):
        B_val = 20 if ev == "random_forest" else 50
        df = run_composition_benchmark(
            X,
            genes,
            y,
            pat,
            panels,
            compartment_markers=markers,
            evaluator=ev,
            discovery_abs_t=disc_t,
            null_designs=("fixed", "frozen_discovery", "per_fold_redraw"),
            baselines=("multi_d",),
            B=B_val,
            n_repeats=3,
            n_folds=4,
            n_boot=50,
            rf_n_estimators=25,
            seed=7,
        )
        assert not df.empty
        assert df["obs_dll"].notna().all()
        assert df["ci_lo_dll"].notna().all()
        # True orthogonal panel must outperform null panel
        sub_fix = df[df["null_design"] == "fixed"].set_index("panel_id")
        assert sub_fix.loc["TrueP", "obs_dll"] > sub_fix.loc["NullP", "obs_dll"]


def test_sigqc_clopper_pearson_and_spikein():
    X, genes, y, pat, markers, panels, C = _make_synth_data()
    sq = compute_traditional_sigqc(X, genes, y, pat, panels, comp_axis_1d=C[:, 0], n_repeats=2, n_folds=4)
    assert len(sq) == 2
    assert sq["standalone_cv_auc"].between(0.0, 1.0).all()

    lo, hi = clopper_pearson_ci(0, 1000)
    assert lo == 0.0 and 0.0 < hi < 0.005
    q = bh_fdr([0.001, 0.04, 0.5])
    assert q[0] <= q[1] <= q[2]

    rng = np.random.default_rng(9)
    base_scores = rng.normal(0, 1, size=(len(y), 20))
    null_ref = rng.normal(0.0, 0.01, size=100)
    cal = orthogonal_spikein_calibration(
        C, y, pat, base_scores, null_ref, null_ref, strengths=(0.0, 1.5), n_repeats=2, n_folds=4
    )
    assert len(cal) == 2
    assert cal.iloc[1]["det_rate_dll_a0p05"] >= cal.iloc[0]["det_rate_dll_a0p05"]


def test_parallel_n_jobs_determinism():
    X, genes, y, pat, markers, panels, _ = _make_synth_data()
    df1 = run_composition_benchmark(
        X, genes, y, pat, panels, compartment_markers=markers,
        null_designs=("fixed", "fold_adaptive", "per_fold_redraw"),
        baselines=("multi_d",), B=40, n_repeats=4, n_folds=4, n_boot=50, seed=19, n_jobs=1,
    )
    df2 = run_composition_benchmark(
        X, genes, y, pat, panels, compartment_markers=markers,
        null_designs=("fixed", "fold_adaptive", "per_fold_redraw"),
        baselines=("multi_d",), B=40, n_repeats=4, n_folds=4, n_boot=50, seed=19, n_jobs=2,
    )
    for col in ("obs_dll", "null_med_dll", "null_sd_dll", "obs_dauc", "p_dll"):
        assert np.allclose(df1[col].to_numpy(), df2[col].to_numpy(), atol=1e-10)

    # Also verify random_forest (repeat, panel) parallelism is bitwise deterministic
    rf1 = run_composition_benchmark(
        X, genes, y, pat, panels, compartment_markers=markers,
        evaluator="random_forest", null_designs=("unmatched", "fixed"),
        baselines=("multi_d",), B=15, n_repeats=2, n_folds=4, n_boot=30,
        rf_n_estimators=20, seed=19, n_jobs=1,
    )
    rf2 = run_composition_benchmark(
        X, genes, y, pat, panels, compartment_markers=markers,
        evaluator="random_forest", null_designs=("unmatched", "fixed"),
        baselines=("multi_d",), B=15, n_repeats=2, n_folds=4, n_boot=30,
        rf_n_estimators=20, seed=19, n_jobs=2,
    )
    for col in ("base_auc", "obs_dll", "null_med_dll", "null_sd_dll", "p_dll"):
        assert np.allclose(rf1[col].to_numpy(), rf2[col].to_numpy(), atol=1e-12)


def test_bootstrap_dauc_estimand_and_missing_ci_gate_and_dual_track():
    from compbench.stats import fast_auc, patient_clustered_bootstrap_ci

    # 1. Verify bootstrap ΔAUC matches repeat-averaged ΔAUC (not AUC of averaged probs)
    rng = np.random.default_rng(101)
    y = np.array([1] * 25 + [0] * 25)
    pat = np.arange(50)
    # Construct two repeats with deliberately discordant probability scales where
    # mean(AUC(r)) differs noticeably from AUC(mean(p))
    pb = np.vstack([
        np.clip(0.5 + 0.1 * y + rng.normal(0, 0.15, 50), 0.05, 0.95),
        np.clip(0.5 + 0.1 * y + rng.normal(0, 0.15, 50), 0.05, 0.95),
    ])
    pf = np.vstack([
        np.where(y == 1, 0.85, 0.20) + rng.normal(0, 0.05, 50),
        np.where(y == 1, 0.25, 0.10) + rng.normal(0, 0.02, 50),
    ])
    pf = np.clip(pf, 0.01, 0.99)
    obs_repeat_avg = float(np.mean([fast_auc(y, pf[r]) - fast_auc(y, pb[r]) for r in range(2)]))
    ci = patient_clustered_bootstrap_ci(y, pat, pb, pf, n_boot=300, seed=5)
    assert ci["ci_lo_dauc"] <= obs_repeat_avg <= ci["ci_hi_dauc"]

    # 2. Verify n_boot=0 (missing CI -> NaN) NEVER marks any panel positive
    X, genes, y_s, pat_s, markers, panels, _ = _make_synth_data()
    disc_t = {g: float(abs(i % 20)) for i, g in enumerate(genes)}
    df_noboot = run_composition_benchmark(
        X, genes, y_s, pat_s, panels, compartment_markers=markers,
        discovery_abs_t=disc_t,
        null_designs=("unmatched", "fixed", "frozen_discovery", "frozen_discovery_redraw"),
        baselines=("multi_d",), B=40, n_repeats=3, n_folds=4, n_boot=0, seed=7,
    )
    assert set(df_noboot["null_design"].unique()) == {"unmatched", "fixed", "frozen_discovery", "frozen_discovery_redraw"}
    assert df_noboot["ci_lo_dll"].isna().all()
    assert not df_noboot["positive_primary"].any()
    assert not df_noboot["positive_dll"].any()
    assert not df_noboot["positive_dauc"].any()
    assert not df_noboot["positive_any"].any()


def test_sigqc_centered_matrix_and_five_criteria_gate():
    rng = np.random.default_rng(2026)
    N, G = 80, 120
    pat = np.arange(N)
    y = np.array([1] * 40 + [0] * 40)
    # Zero-centered microarray-like matrix (mean ~ 0, ~50% values < 0)
    X = rng.normal(0.0, 0.6, size=(N, G))
    # Strong, cohesive, high-variance signal panel (genes 0..4)
    sig = (2.0 * y - 1.0) * 1.4 + rng.normal(0.0, 0.3, size=N)
    for j in range(5):
        X[:, j] = sig + rng.normal(0.0, 0.25, size=N)
    # Low-variance panel (genes 5..9): should FAIL var_ratio >= 1.0 even if AUC >= 0.80
    for j in range(5, 10):
        X[:, j] = 0.08 * sig + rng.normal(0.0, 0.02, size=N)
    # Low-cohesion panel (genes 10..14): independent genes with high variance & decent AUC, low intra-|r|
    for j in range(10, 15):
        X[:, j] = rng.normal(0.0, 1.2, size=N) + (0.65 * (2.0 * y - 1.0) if j == 10 else 0.0)

    genes = [f"G{i}" for i in range(G)]
    panels = {
        "StrongCentered": genes[0:5],
        "LowVarPanel": genes[5:10],
        "LowCohesionPanel": genes[10:15],
    }
    sq = compute_traditional_sigqc(X, genes, y, pat, panels, n_repeats=2, n_folds=4, seed=7).set_index("panel_id")
    # Zero-centered strong panel must NOT fail due to negative log intensities
    assert sq.loc["StrongCentered", "frac_expressed_nonzero"] >= 0.95
    assert bool(sq.loc["StrongCentered", "passes_traditional_qc"]) is True
    # Low-variance panel must fail var_ratio >= 1.0 gate
    assert sq.loc["LowVarPanel", "var_ratio_vs_genome"] < 1.0
    assert bool(sq.loc["LowVarPanel", "passes_traditional_qc"]) is False
    # Low-cohesion panel must fail median_intra_abs_r >= 0.20 gate
    assert sq.loc["LowCohesionPanel", "median_intra_abs_r"] < 0.20
    assert bool(sq.loc["LowCohesionPanel", "passes_traditional_qc"]) is False


def test_background_pool_exhaustion_raises_value_error():
    import pytest

    rng = np.random.default_rng(31)
    N, G = 40, 20
    genes = [f"G{i}" for i in range(G)]
    X = rng.normal(5.0, 1.0, size=(N, G))
    y = np.array([1] * 20 + [0] * 20)
    pat = np.arange(N)
    # Markers (12 genes) + panel (6 genes) leave only 2 background genes < panel size 6
    markers = {"c0": genes[0:4], "c1": genes[4:8], "c2": genes[8:12]}
    panels = {"BigP": genes[12:18]}
    with pytest.raises(ValueError, match="Insufficient non-marker, non-panel background genes"):
        run_composition_benchmark(
            X, genes, y, pat, panels, compartment_markers=markers,
            baselines=("multi_d",), null_designs=("fixed",),
            B=10, n_repeats=2, n_folds=4, n_boot=0, seed=1,
        )


def test_orthogonalize_features_eliminates_collinear_l2_artifact_and_batch_irls_masking():
    from compbench.models import fit_logistic_batch

    rng = np.random.default_rng(404)
    N, G = 80, 120
    pat = np.arange(N)
    y = np.array([1] * 40 + [0] * 40)
    # Near-separable 3D composition baseline (AUC > 0.99)
    C = y[:, None] * np.array([[2.6, -2.4, 2.2]]) + rng.normal(0.0, 0.7, size=(N, 3))
    X = rng.normal(0.0, 1.0, size=(N, G))
    # Pure collinear panel: exact linear combination of baseline C
    collinear_vec = C.mean(axis=1)
    for j in range(4):
        X[:, j] = collinear_vec
    genes = [f"G{i}" for i in range(G)]
    panels = {"PureCollinear": genes[:4]}

    df_orth = run_composition_benchmark(
        X, genes, y, pat, panels,
        external_proportions=C,
        deconv_method="external",
        evaluator="equal_weight_l2",
        orthogonalize_features=True,
        lam=10.0,
        baselines=("multi_d",),
        null_designs=("unmatched",),
        B=40, n_repeats=3, n_folds=4, n_boot=0, seed=11,
    )
    assert float(df_orth["base_auc"].iloc[0]) > 0.98
    assert float(df_orth["obs_dll"].iloc[0]) <= 1e-6

    # Batch IRLS must isolate a non-finite column without aborting healthy columns
    S_bad = rng.normal(0.0, 1.0, size=(N, 4))
    S_bad[:, 1] = np.nan
    coefs = fit_logistic_batch(C, S_bad, y, lam=1.0)
    assert np.all(np.isfinite(coefs[0]))
    assert np.all(np.isfinite(coefs[2]))
    assert np.all(np.isfinite(coefs[3]))


def test_unconditional_deconv_none_mode():
    X, genes, y, pat, markers, panels, _ = _make_synth_data(seed=505)
    df = run_composition_benchmark(
        X, genes, y, pat, panels,
        compartment_markers=markers,
        deconv_method="none",
        evaluator="equal_weight_l2",
        null_designs=("unmatched", "fixed"),
        baselines=("multi_d",),
        B=40, n_repeats=3, n_folds=4, n_boot=50, seed=5,
    )
    assert not df.empty
    # Intercept-only prevalence baseline has pooled OOF AUC near 0.5 (slightly <= 0.5 under fold-rounding)
    assert df["base_auc"].between(0.40, 0.55).all()
    sub_u = df[df["null_design"] == "unmatched"].set_index("panel_id")
    assert sub_u.loc["TrueP", "obs_dll"] > 0.1


def test_bh_budget_warning_and_spikein_80pct_crossings():
    import warnings
    from compbench.stats import compute_spikein_80pct_crossings

    X, genes, y, pat, markers, panels, C = _make_synth_data(seed=606)
    with warnings.catch_warnings(record=True) as w_rec:
        warnings.simplefilter("always")
        run_composition_benchmark(
            X, genes, y, pat, panels,
            compartment_markers=markers,
            baselines=("multi_d",), null_designs=("fixed",),
            B=20, n_repeats=2, n_folds=4, n_boot=0, seed=3,
        )
    assert any("minimum achievable BH q-value" in str(w.message) for w in w_rec)

    rng = np.random.default_rng(707)
    base_scores = rng.normal(0.0, 1.0, size=(len(y), 12))
    null_ref = rng.normal(0.0, 0.01, size=80)
    cross_df = compute_spikein_80pct_crossings(
        C, y, pat, base_scores, null_ref, null_ref,
        sig_aucs=(0.90,), w_grid=(0.0, 0.5, 1.0), n_repeats=2, n_folds=4,
    )
    assert list(cross_df.columns) == ["sig", "baseline", "metric", "thr", "w80", "delta80", "inc80", "maxdet"]
    assert len(cross_df) == 4
    assert cross_df["maxdet"].between(0.0, 1.0).all()


def test_nadeau_bengio_ci_method_in_benchmark():
    X, genes, y, pat, markers, panels, _ = _make_synth_data(seed=707)
    df_oof = run_composition_benchmark(
        X, genes, y, pat, panels,
        compartment_markers=markers,
        deconv_method="marker_proxy",
        evaluator="equal_weight_l2",
        null_designs=("fixed",),
        baselines=("multi_d",),
        B=40, n_repeats=5, n_folds=5, n_boot=150, ci_method="fixed_oof", seed=17,
    ).set_index("panel_id")
    df_nb1 = run_composition_benchmark(
        X, genes, y, pat, panels,
        compartment_markers=markers,
        deconv_method="marker_proxy",
        evaluator="equal_weight_l2",
        null_designs=("fixed",),
        baselines=("multi_d",),
        B=40, n_repeats=5, n_folds=5, n_boot=0, ci_method="nadeau_bengio", seed=17,
    ).set_index("panel_id")
    df_nb2 = run_composition_benchmark(
        X, genes, y, pat, panels,
        compartment_markers=markers,
        deconv_method="marker_proxy",
        evaluator="equal_weight_l2",
        null_designs=("fixed",),
        baselines=("multi_d",),
        B=40, n_repeats=5, n_folds=5, n_boot=0, ci_method="nadeau_bengio", seed=17,
    ).set_index("panel_id")
    assert np.allclose(df_oof["obs_dll"], df_nb1["obs_dll"], atol=1e-12)
    assert np.allclose(df_nb1["ci_lo_dll"], df_nb2["ci_lo_dll"], atol=1e-12)
    assert np.all(np.isfinite(df_nb1["ci_lo_dll"])) and np.all(np.isfinite(df_nb1["ci_hi_dll"]))
    w_oof = (df_oof["ci_hi_dll"] - df_oof["ci_lo_dll"]).mean()
    w_nb = (df_nb1["ci_hi_dll"] - df_nb1["ci_lo_dll"]).mean()
    assert w_nb > w_oof, f"Expected Nadeau-Bengio CI to widen over fixed_oof: {w_nb:.4f} vs {w_oof:.4f}"


def test_frozen_external_transfer_zero_leakage_and_power():
    from compbench.benchmark import run_frozen_external_transfer

    def _gen_pair(rng: np.random.Generator, W_c: np.ndarray, N: int, shift_platform: float = 0.0):
        y = np.array([1] * (N // 2) + [0] * (N - N // 2))
        rng.shuffle(y)
        C = y[:, None] * np.array([[1.2, 0.9, -1.0, 0.4, 0.3]]) + rng.normal(0.0, 0.8, size=(N, 5))
        X = C @ W_c + rng.normal(0.0, 1.0, size=(N, W_c.shape[1])) + shift_platform
        # Inject strong composition-orthogonal signal in genes 60..65 (TrueP)
        A = np.column_stack([np.ones(N), C])
        yo = y.astype(float) - A @ np.linalg.lstsq(A, y.astype(float), rcond=None)[0]
        yo = (yo - yo.mean()) / max(float(yo.std(ddof=1)), 1e-8)
        X[:, 60:66] += 1.4 * yo[:, None]
        return X, y

    rng0 = np.random.default_rng(818)
    G = 260
    W_c = rng0.normal(0.0, 0.65, size=(5, G))
    for k in range(5):
        W_c[:, k * 10 : (k + 1) * 10] = 0.05
        W_c[k, k * 10 : (k + 1) * 10] = 2.5
    genes = [f"G{i}" for i in range(G)]
    markers = {f"c{k}": genes[k * 10 : (k + 1) * 10] for k in range(5)}
    panels = {"NullP": genes[50:56], "TrueP": genes[60:66]}

    X_d, y_d = _gen_pair(np.random.default_rng(101), W_c, N=180, shift_platform=0.0)
    X_e, y_e = _gen_pair(np.random.default_rng(202), W_c, N=60, shift_platform=3.5)

    df = run_frozen_external_transfer(
        X_d, genes, y_d, X_e, genes, y_e, panels,
        compartment_markers=markers, deconv_method="marker_proxy",
        B=120, n_bins=10, lam=1.0, n_boot=200, seed=42,
    )
    sub_f = df[df["null_design"] == "frozen_discovery"].set_index("panel_id")
    assert bool(sub_f.loc["TrueP", "positive_primary"]) is True
    assert bool(sub_f.loc["NullP", "positive_primary"]) is False

    # Rank-order symmetry check: flipping y_e -> 1 - y_e inverts external ROC AUC exactly (1 - AUC)
    df_flip = run_frozen_external_transfer(
        X_d, genes, y_d, X_e, genes, 1 - y_e, panels,
        compartment_markers=markers, deconv_method="marker_proxy",
        B=120, n_bins=10, lam=1.0, n_boot=50, seed=42,
    )
    sub_ff = df_flip[df_flip["null_design"] == "frozen_discovery"].set_index("panel_id")
    assert np.allclose(sub_f["base_auc"], 1.0 - sub_ff["base_auc"], atol=1e-12)
    assert np.allclose(sub_f["standalone_ext_auc"], 1.0 - sub_ff["standalone_ext_auc"], atol=1e-12)



