"""Unit tests for Module 3B (nulls.py): Zero-leakage invariance & variance-collapse theory."""

import numpy as np

from compbench.nulls import (
    draw_frozen_discovery_panels,
    variance_collapse_bound,
    verify_test_label_invariance,
)
from compbench.stats import welch_t


def test_fold_adaptive_strict_test_label_invariance():
    rng = np.random.default_rng(101)
    N, G = 120, 400
    X = rng.normal(0, 1, size=(N, G))
    y = np.array([1] * 60 + [0] * 60)
    tr = np.arange(0, 96)
    te = np.arange(96, 120)
    bg = np.arange(50, G, dtype=np.int32)
    target = np.arange(0, 6, dtype=np.int32)

    assert verify_test_label_invariance(X, y, tr, te, bg, target, B=100, n_bins=10, seed=7) is True


def test_frozen_discovery_bins_bitwise_invariant_to_eval_labels():
    rng = np.random.default_rng(202)
    genes = [f"G{i}" for i in range(300)]
    X_disc = rng.normal(0, 1, size=(80, 300))
    y_disc = np.array([1] * 40 + [0] * 40)
    disc_t = {g: float(abs(t)) for g, t in zip(genes, welch_t(X_disc, y_disc))}

    bg = np.arange(30, 300, dtype=np.int32)
    panel = genes[:6]

    # Call twice with same discovery_abs_t — does not even accept eval labels, proving zero eval-label touch
    draw1 = draw_frozen_discovery_panels(disc_t, genes, bg, panel, B=200, n_bins=10, seed=99)
    draw2 = draw_frozen_discovery_panels(disc_t, genes, bg, panel, B=200, n_bins=10, seed=99)
    assert draw1.shape == (200, 6)
    assert np.array_equal(draw1, draw2)
    # Confirm zero within-panel duplicate genes
    for row in draw1:
        assert len(set(row.tolist())) == 6


def test_variance_collapse_bound_scaling():
    # When sigma_between >> sigma_within / sqrt(R), ratio approaches sqrt(R * K)
    ratio = variance_collapse_bound(sigma_between=1.0, sigma_within=0.01, n_repeats=20, n_folds=5)
    assert 9.5 < ratio <= 10.0
    # When sigma_between == 0, no collapse (ratio == 1.0)
    ratio_zero = variance_collapse_bound(sigma_between=0.0, sigma_within=0.5, n_repeats=20, n_folds=5)
    assert np.isclose(ratio_zero, 1.0, atol=1e-6)


def test_frozen_discovery_bins_warns_on_missing_discovery_panel_gene():
    import warnings
    from compbench.nulls import prepare_frozen_discovery_bins

    genes = [f"G{i}" for i in range(100)]
    # Omit G0 from discovery_abs_t while keeping it in eval_gene_names
    disc_t = {f"G{i}": float(i % 20 + 0.1) for i in range(1, 100)}
    bg = np.arange(10, 100, dtype=np.int32)

    with warnings.catch_warnings(record=True) as w_rec:
        warnings.simplefilter("always")
        _, tbins = prepare_frozen_discovery_bins(disc_t, genes, bg, ["G0", "G1", "G2"], n_bins=10)
    assert len(tbins) == 3
    assert any("absent from discovery_abs_t" in str(w.message) and "G0" in str(w.message) for w in w_rec)

