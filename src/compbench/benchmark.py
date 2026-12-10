"""High-level orchestration API for CompBench.

Provides:
  - `run_composition_benchmark(...)`: Clean, backward-compatible core API supporting
    multiple composition baselines (`marker_proxy`, `nnls`, `nu_svr`, `external`),
    multiple evaluators (`equal_weight_l2`, `multivariate_l2`, `random_forest`),
    all 4 matched random-null designs (`fixed`, `fold_adaptive`, `per_fold_redraw`,
    `frozen_discovery`), deterministic multi-process parallelism (`n_jobs`),
    patient-clustered bootstrap 95% CIs, and Clopper-Pearson bounds.
  - `run_full_audit(...)`: End-to-end 4-step audit combining hygiene, composition baselines,
    traditional sigQC-style metrics, incremental benchmark, and verdict synthesis.
"""

from __future__ import annotations

import concurrent.futures
import warnings
from typing import Any

import numpy as np
import pandas as pd

from .deconv import estimate_composition
from .hygiene import run_hygiene_audit
from .models import (
    fit_logistic,
    fit_logistic_batch,
    fit_multivariate_logistic_batch,
    fit_predict_rf_single,
    orthogonalize_against_baseline,
    predict_logistic,
    predict_logistic_batch,
    predict_multivariate_logistic_batch,
)
from .nulls import (
    draw_distinct_by_bins,
    draw_frozen_discovery_panels,
    draw_unmatched_random_panels,
    prepare_frozen_discovery_bins,
    select_genes_from_perm,
)
from .stats import (
    EPS,
    bh_fdr,
    clopper_pearson_ci,
    compute_traditional_sigqc,
    fast_auc,
    fast_auc_batch,
    logloss,
    logloss_batch,
    make_patient_folds,
    patient_clustered_bootstrap_ci,
    pca1,
    quantile_bins,
    scale_train,
    scale_train_batch,
    welch_t,
)

# Shared read-only context for forked/spawned repeat workers
_REPEAT_CTX: dict[str, Any] = {}


def _compute_baseline_features_for_panel(
    tr: np.ndarray,
    te: np.ndarray,
    p_set: set[str],
    deconv_method: str,
    compartment_markers: dict[str, list[str]] | None,
    external_props: np.ndarray | None,
    precomputed_deconv: dict[str, np.ndarray] | None,
    pid: str,
    Z_tr: np.ndarray,
    Z_te: np.ndarray,
    g2i: dict[str, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return scaled (1D_tr, 1D_te, multiD_tr, multiD_te) baseline features for one panel and fold."""
    if deconv_method == "none":
        e_tr = np.empty((len(tr), 0), dtype=np.float64)
        e_te = np.empty((len(te), 0), dtype=np.float64)
        return e_tr, e_te, e_tr, e_te
    if deconv_method == "marker_proxy":
        assert compartment_markers is not None
        cs_tr, cs_te = [], []
        for comp_name, genes in compartment_markers.items():
            cidx = [g2i[g] for g in genes if g not in p_set and g in g2i]
            if not cidx:
                raise ValueError(
                    f"No usable marker genes remaining for compartment '{comp_name}' "
                    f"after excluding target panel '{pid}'."
                )
            cs_tr.append(Z_tr[:, cidx].mean(axis=1))
            cs_te.append(Z_te[:, cidx].mean(axis=1))
        M_tr, M_te = scale_train_batch(np.column_stack(cs_tr), np.column_stack(cs_te))
    elif deconv_method == "external":
        assert external_props is not None
        M_tr, M_te = scale_train_batch(external_props[tr], external_props[te])
    else:
        assert precomputed_deconv is not None
        props = precomputed_deconv[pid]
        M_tr, M_te = scale_train_batch(props[tr], props[te])

    pc_tr, pc_te, _, _ = pca1(M_tr, M_te)
    pc_tr, pc_te = scale_train(pc_tr, pc_te)
    return pc_tr[:, None], pc_te[:, None], M_tr, M_te


def _run_single_repeat_worker(args: tuple[int, list[tuple[np.ndarray, np.ndarray]], dict[str, Any] | None]):
    r_i, folds, ctx_override = args
    ctx = ctx_override if ctx_override is not None else _REPEAT_CTX
    X_arr = ctx["X_arr"]
    y = ctx["y"]
    N = ctx["N"]
    pids = ctx["pids"]
    n_p = len(pids)
    panels = ctx["panels"]
    target_idx = ctx["target_idx"]
    target_genes_mapped = ctx["target_genes_mapped"]
    directions = ctx["directions"]
    g2i = ctx["g2i"]
    deconv_method = ctx["deconv_method"]
    compartment_markers = ctx["compartment_markers"]
    external_props_arr = ctx["external_props_arr"]
    precomputed_deconv = ctx["precomputed_deconv"]
    evaluator = ctx["evaluator"]
    baselines = ctx["baselines"]
    null_designs = ctx["null_designs"]
    fixed_map = ctx["fixed_map"]
    unmatched_map = ctx["unmatched_map"]
    frozen_map = ctx["frozen_map"]
    frozen_bins_map = ctx["frozen_bins_map"]
    perm_bg = ctx["perm_bg"]
    bg_by_bin_full = ctx["bg_by_bin_full"]
    bins_full = ctx["bins_full"]
    B = ctx["B"]
    n_bins = ctx["n_bins"]
    lam = ctx["lam"]
    seed = ctx["seed"]
    orthogonalize_features = ctx.get("orthogonalize_features", False)
    rf_n_estimators = ctx["rf_n_estimators"]
    rf_max_depth = ctx["rf_max_depth"]
    rf_min_samples_leaf = ctx["rf_min_samples_leaf"]
    rf_n_jobs = ctx["rf_n_jobs"]

    # Deterministic per-repeat RNG so n_jobs=1 and n_jobs>1 produce identical outputs!
    rng_r = np.random.default_rng(seed + 7700 + r_i)

    pb = {bl: np.zeros((n_p, N), dtype=np.float64) for bl in baselines}
    po = {bl: np.zeros((n_p, N), dtype=np.float64) for bl in baselines}
    pn = {bl: {nm: np.zeros((n_p, N, B), dtype=np.float64) for nm in null_designs} for bl in baselines}

    for f_i, (tr, te) in enumerate(folds):
        y_tr = y[tr]
        mu = X_arr[tr].mean(axis=0)
        sd = X_arr[tr].std(axis=0, ddof=1)
        sd = np.where(~np.isfinite(sd) | (sd < 1e-8), 1.0, sd)
        Z_tr = (X_arr[tr] - mu) / sd
        Z_te = (X_arr[te] - mu) / sd
        t_tr = welch_t(X_arr[tr], y_tr)
        sgn = np.where(t_tr >= 0, 1.0, -1.0)
        SZ_tr, SZ_te = Z_tr * sgn[None, :], Z_te * sgn[None, :]
        bins_tr = quantile_bins(np.abs(t_tr), n_bins=n_bins) if "fold_adaptive" in null_designs else None

        for pi, pid in enumerate(pids):
            p_set = set(panels[pid])
            b1_tr, b1_te, bm_tr, bm_te = _compute_baseline_features_for_panel(
                tr,
                te,
                p_set,
                deconv_method,
                compartment_markers,
                external_props_arr,
                precomputed_deconv,
                pid,
                Z_tr,
                Z_te,
                g2i,
            )
            bl_map = {"1d": (b1_tr, b1_te), "multi_d": (bm_tr, bm_te)}
            t_idx = target_idx[pid]

            dir_map = (directions or {}).get(pid, {})
            mapped_g = target_genes_mapped[pid]
            if dir_map and all(g in dir_map for g in mapped_g):
                p_sgn = np.array([dir_map[g] for g in mapped_g], dtype=np.float64)
                obs_tr_raw = (Z_tr[:, t_idx] * p_sgn[None, :]).mean(axis=1)
                obs_te_raw = (Z_te[:, t_idx] * p_sgn[None, :]).mean(axis=1)
            else:
                obs_tr_raw = SZ_tr[:, t_idx].mean(axis=1)
                obs_te_raw = SZ_te[:, t_idx].mean(axis=1)
            so_tr, so_te = scale_train(obs_tr_raw, obs_te_raw)

            null_idx_map: dict[str, np.ndarray] = {}
            if "unmatched" in null_designs:
                null_idx_map["unmatched"] = unmatched_map[pid]
            if "fixed" in null_designs:
                null_idx_map["fixed"] = fixed_map[pid]
            if "fold_adaptive" in null_designs:
                assert perm_bg is not None and bins_tr is not None
                null_idx_map["fold_adaptive"] = select_genes_from_perm(perm_bg, bins_tr, bins_tr[t_idx], B)
            if "per_fold_redraw" in null_designs:
                null_idx_map["per_fold_redraw"] = draw_distinct_by_bins(rng_r, bg_by_bin_full, bins_full[t_idx], B)
            if "frozen_discovery" in null_designs:
                null_idx_map["frozen_discovery"] = frozen_map[pid]
            if "frozen_discovery_redraw" in null_designs:
                f_bg, f_tb = frozen_bins_map[pid]
                null_idx_map["frozen_discovery_redraw"] = draw_distinct_by_bins(rng_r, f_bg, f_tb, B)

            for bl in baselines:
                B_tr, B_te = bl_map[bl]
                has_base = B_tr.shape[1] > 0
                p_prev = float(np.clip(np.mean(y_tr), EPS, 1.0 - EPS))

                if evaluator == "equal_weight_l2":
                    if has_base:
                        pb[bl][pi, te] = predict_logistic(fit_logistic(B_tr, y_tr, lam=lam), B_te)
                        if orthogonalize_features:
                            so_tr_use, so_te_use = orthogonalize_against_baseline(B_tr, B_te, obs_tr_raw, obs_te_raw)
                        else:
                            so_tr_use, so_te_use = so_tr, so_te
                        po[bl][pi, te] = predict_logistic(
                            fit_logistic(np.column_stack([B_tr, so_tr_use]), y_tr, lam=lam),
                            np.column_stack([B_te, so_te_use]),
                        )
                    else:
                        pb[bl][pi, te] = p_prev
                        po[bl][pi, te] = predict_logistic(fit_logistic(so_tr, y_tr, lam=lam), so_te)
                    for nm, ni in null_idx_map.items():
                        raw_n_tr, raw_n_te = SZ_tr[:, ni].mean(axis=2), SZ_te[:, ni].mean(axis=2)
                        if has_base and orthogonalize_features:
                            S_tr, S_te = orthogonalize_against_baseline(B_tr, B_te, raw_n_tr, raw_n_te)
                        else:
                            S_tr, S_te = scale_train_batch(raw_n_tr, raw_n_te)
                        pn[bl][nm][pi, te] = predict_logistic_batch(
                            fit_logistic_batch(B_tr, S_tr, y_tr, lam=lam), B_te, S_te
                        )

                elif evaluator == "multivariate_l2":
                    if has_base:
                        pb[bl][pi, te] = predict_logistic(fit_logistic(B_tr, y_tr, lam=lam), B_te)
                        if orthogonalize_features:
                            Zo_tr, Zo_te = orthogonalize_against_baseline(B_tr, B_te, Z_tr[:, t_idx], Z_te[:, t_idx])
                        else:
                            Zo_tr, Zo_te = Z_tr[:, t_idx], Z_te[:, t_idx]
                        po[bl][pi, te] = predict_logistic(
                            fit_logistic(np.column_stack([B_tr, Zo_tr]), y_tr, lam=lam),
                            np.column_stack([B_te, Zo_te]),
                        )
                    else:
                        pb[bl][pi, te] = p_prev
                        po[bl][pi, te] = predict_logistic(
                            fit_logistic(Z_tr[:, t_idx], y_tr, lam=lam),
                            Z_te[:, t_idx],
                        )
                    for nm, ni in null_idx_map.items():
                        G_tr = np.transpose(Z_tr[:, ni], (1, 0, 2))
                        G_te = np.transpose(Z_te[:, ni], (1, 0, 2))
                        if has_base and orthogonalize_features:
                            G_tr, G_te = orthogonalize_against_baseline(B_tr, B_te, G_tr, G_te)
                        coefs = fit_multivariate_logistic_batch(B_tr, G_tr, y_tr, lam=lam)
                        pn[bl][nm][pi, te] = predict_multivariate_logistic_batch(coefs, B_te, G_te)

                elif evaluator == "random_forest":
                    rf_seed = seed + 1000 * r_i + 17 * f_i + pi
                    if has_base:
                        pb[bl][pi, te] = fit_predict_rf_single(
                            B_tr, y_tr, B_te, seed=rf_seed,
                            n_estimators=rf_n_estimators, max_depth=rf_max_depth,
                            min_samples_leaf=rf_min_samples_leaf, n_jobs=rf_n_jobs,
                        )
                        po[bl][pi, te] = fit_predict_rf_single(
                            np.column_stack([B_tr, Z_tr[:, t_idx]]), y_tr,
                            np.column_stack([B_te, Z_te[:, t_idx]]), seed=rf_seed,
                            n_estimators=rf_n_estimators, max_depth=rf_max_depth,
                            min_samples_leaf=rf_min_samples_leaf, n_jobs=rf_n_jobs,
                        )
                    else:
                        pb[bl][pi, te] = p_prev
                        po[bl][pi, te] = fit_predict_rf_single(
                            Z_tr[:, t_idx], y_tr, Z_te[:, t_idx], seed=rf_seed,
                            n_estimators=rf_n_estimators, max_depth=rf_max_depth,
                            min_samples_leaf=rf_min_samples_leaf, n_jobs=rf_n_jobs,
                        )
                    for nm, ni in null_idx_map.items():
                        preds_b = np.empty((len(te), B), dtype=np.float64)
                        for b_i in range(B):
                            g_idx_b = ni[b_i]
                            F_tr_b = np.column_stack([B_tr, Z_tr[:, g_idx_b]]) if has_base else Z_tr[:, g_idx_b]
                            F_te_b = np.column_stack([B_te, Z_te[:, g_idx_b]]) if has_base else Z_te[:, g_idx_b]
                            preds_b[:, b_i] = fit_predict_rf_single(
                                F_tr_b, y_tr, F_te_b, seed=rf_seed + b_i + 1,
                                n_estimators=rf_n_estimators, max_depth=rf_max_depth,
                                min_samples_leaf=rf_min_samples_leaf, n_jobs=rf_n_jobs,
                            )
                        pn[bl][nm][pi, te] = preds_b
                else:
                    raise ValueError(f"Unknown evaluator '{evaluator}'.")

    # Compute per-repeat metrics immediately to keep IPC payloads tiny
    r_base_auc = {bl: np.zeros(n_p) for bl in baselines}
    r_base_ll = {bl: np.zeros(n_p) for bl in baselines}
    r_obs_dll = {bl: np.zeros(n_p) for bl in baselines}
    r_obs_dauc = {bl: np.zeros(n_p) for bl in baselines}
    r_null_dll = {bl: {nm: np.zeros((n_p, B)) for nm in null_designs} for bl in baselines}
    r_null_dauc = {bl: {nm: np.zeros((n_p, B)) for nm in null_designs} for bl in baselines}

    for bl in baselines:
        for pi in range(n_p):
            ll0, auc0 = logloss(y, pb[bl][pi]), fast_auc(y, pb[bl][pi])
            r_base_auc[bl][pi] = auc0
            r_base_ll[bl][pi] = ll0
            r_obs_dll[bl][pi] = ll0 - logloss(y, po[bl][pi])
            r_obs_dauc[bl][pi] = fast_auc(y, po[bl][pi]) - auc0
            for nm in null_designs:
                r_null_dll[bl][nm][pi] = ll0 - logloss_batch(y, pn[bl][nm][pi])
                r_null_dauc[bl][nm][pi] = fast_auc_batch(y, pn[bl][nm][pi]) - auc0

    return r_i, pb, po, r_base_auc, r_base_ll, r_obs_dll, r_obs_dauc, r_null_dll, r_null_dauc


def _run_single_rf_panel_repeat_worker(
    args: tuple[int, int, list[tuple[np.ndarray, np.ndarray]], dict[str, Any] | None],
):
    """Deterministic (repeat, panel) worker for random_forest enabling full multi-core scaling.

    Guarantees identical CV folds, full-corpus background exclusion, and bitwise-identical output
    for n_jobs=1 and n_jobs>1 across all panels.
    """
    r_i, pi, folds, ctx_override = args
    ctx = ctx_override if ctx_override is not None else _REPEAT_CTX
    X_arr = ctx["X_arr"]
    y = ctx["y"]
    N = ctx["N"]
    pid = ctx["pids"][pi]
    panels = ctx["panels"]
    t_idx = ctx["target_idx"][pid]
    g2i = ctx["g2i"]
    deconv_method = ctx["deconv_method"]
    compartment_markers = ctx["compartment_markers"]
    external_props_arr = ctx["external_props_arr"]
    precomputed_deconv = ctx["precomputed_deconv"]
    baselines = ctx["baselines"]
    null_designs = ctx["null_designs"]
    fixed_map = ctx["fixed_map"]
    unmatched_map = ctx["unmatched_map"]
    frozen_map = ctx["frozen_map"]
    frozen_bins_map = ctx["frozen_bins_map"]
    perm_bg = ctx["perm_bg"]
    bg_by_bin_full = ctx["bg_by_bin_full"]
    bins_full = ctx["bins_full"]
    B = ctx["B"]
    n_bins = ctx["n_bins"]
    seed = ctx["seed"]
    rf_n_estimators = ctx["rf_n_estimators"]
    rf_max_depth = ctx["rf_max_depth"]
    rf_min_samples_leaf = ctx["rf_min_samples_leaf"]
    rf_n_jobs = ctx["rf_n_jobs"]

    rng_rp_red = np.random.default_rng(seed + 7700 + r_i * 10007 + pi * 97 + 1)
    rng_rp_fzr = np.random.default_rng(seed + 7700 + r_i * 10007 + pi * 97 + 2)

    pb = {bl: np.zeros(N, dtype=np.float64) for bl in baselines}
    po = {bl: np.zeros(N, dtype=np.float64) for bl in baselines}
    pn = {bl: {nm: np.zeros((N, B), dtype=np.float64) for nm in null_designs} for bl in baselines}
    p_set = {str(g).strip() for g in panels[pid]}

    for f_i, (tr, te) in enumerate(folds):
        y_tr = y[tr]
        mu = X_arr[tr].mean(axis=0)
        sd = X_arr[tr].std(axis=0, ddof=1)
        sd = np.where(~np.isfinite(sd) | (sd < 1e-8), 1.0, sd)
        Z_tr = (X_arr[tr] - mu) / sd
        Z_te = (X_arr[te] - mu) / sd
        bins_tr = (
            quantile_bins(np.abs(welch_t(X_arr[tr], y_tr)), n_bins=n_bins)
            if "fold_adaptive" in null_designs
            else None
        )

        b1_tr, b1_te, bm_tr, bm_te = _compute_baseline_features_for_panel(
            tr,
            te,
            p_set,
            deconv_method,
            compartment_markers,
            external_props_arr,
            precomputed_deconv,
            pid,
            Z_tr,
            Z_te,
            g2i,
        )
        bl_map = {"1d": (b1_tr, b1_te), "multi_d": (bm_tr, bm_te)}

        null_idx_map: dict[str, np.ndarray] = {}
        if "unmatched" in null_designs:
            null_idx_map["unmatched"] = unmatched_map[pid]
        if "fixed" in null_designs:
            null_idx_map["fixed"] = fixed_map[pid]
        if "fold_adaptive" in null_designs:
            assert perm_bg is not None and bins_tr is not None
            null_idx_map["fold_adaptive"] = select_genes_from_perm(perm_bg, bins_tr, bins_tr[t_idx], B)
        if "per_fold_redraw" in null_designs:
            null_idx_map["per_fold_redraw"] = draw_distinct_by_bins(rng_rp_red, bg_by_bin_full, bins_full[t_idx], B)
        if "frozen_discovery" in null_designs:
            null_idx_map["frozen_discovery"] = frozen_map[pid]
        if "frozen_discovery_redraw" in null_designs:
            f_bg, f_tb = frozen_bins_map[pid]
            null_idx_map["frozen_discovery_redraw"] = draw_distinct_by_bins(rng_rp_fzr, f_bg, f_tb, B)

        rf_seed = seed + 1000 * r_i + 17 * f_i + pi
        p_prev = float(np.clip(np.mean(y_tr), EPS, 1.0 - EPS))
        for bl in baselines:
            B_tr, B_te = bl_map[bl]
            has_base = B_tr.shape[1] > 0
            if has_base:
                pb[bl][te] = fit_predict_rf_single(
                    B_tr, y_tr, B_te, seed=rf_seed,
                    n_estimators=rf_n_estimators, max_depth=rf_max_depth,
                    min_samples_leaf=rf_min_samples_leaf, n_jobs=rf_n_jobs,
                )
                po[bl][te] = fit_predict_rf_single(
                    np.column_stack([B_tr, Z_tr[:, t_idx]]), y_tr,
                    np.column_stack([B_te, Z_te[:, t_idx]]), seed=rf_seed,
                    n_estimators=rf_n_estimators, max_depth=rf_max_depth,
                    min_samples_leaf=rf_min_samples_leaf, n_jobs=rf_n_jobs,
                )
            else:
                pb[bl][te] = p_prev
                po[bl][te] = fit_predict_rf_single(
                    Z_tr[:, t_idx], y_tr, Z_te[:, t_idx], seed=rf_seed,
                    n_estimators=rf_n_estimators, max_depth=rf_max_depth,
                    min_samples_leaf=rf_min_samples_leaf, n_jobs=rf_n_jobs,
                )
            for nm, ni in null_idx_map.items():
                preds_b = np.empty((len(te), B), dtype=np.float64)
                for b_i in range(B):
                    g_idx_b = ni[b_i]
                    F_tr_b = np.column_stack([B_tr, Z_tr[:, g_idx_b]]) if has_base else Z_tr[:, g_idx_b]
                    F_te_b = np.column_stack([B_te, Z_te[:, g_idx_b]]) if has_base else Z_te[:, g_idx_b]
                    preds_b[:, b_i] = fit_predict_rf_single(
                        F_tr_b, y_tr, F_te_b, seed=rf_seed + b_i + 1,
                        n_estimators=rf_n_estimators, max_depth=rf_max_depth,
                        min_samples_leaf=rf_min_samples_leaf, n_jobs=rf_n_jobs,
                    )
                pn[bl][nm][te] = preds_b

    r_base_auc = {}
    r_base_ll = {}
    r_obs_dll = {}
    r_obs_dauc = {}
    r_null_dll = {bl: {} for bl in baselines}
    r_null_dauc = {bl: {} for bl in baselines}
    for bl in baselines:
        ll0, auc0 = logloss(y, pb[bl]), fast_auc(y, pb[bl])
        r_base_auc[bl] = auc0
        r_base_ll[bl] = ll0
        r_obs_dll[bl] = ll0 - logloss(y, po[bl])
        r_obs_dauc[bl] = fast_auc(y, po[bl]) - auc0
        for nm in null_designs:
            r_null_dll[bl][nm] = ll0 - logloss_batch(y, pn[bl][nm])
            r_null_dauc[bl][nm] = fast_auc_batch(y, pn[bl][nm]) - auc0

    return r_i, pi, pb, po, r_base_auc, r_base_ll, r_obs_dll, r_obs_dauc, r_null_dll, r_null_dauc


def _init_worker(ctx: dict[str, Any]):
    global _REPEAT_CTX
    _REPEAT_CTX = ctx


def run_composition_benchmark(
    X: np.ndarray,
    gene_names: list[str],
    label: np.ndarray,
    patient: np.ndarray,
    panels: dict[str, list[str]],
    compartment_markers: dict[str, list[str]] | None = None,
    sig_matrix: pd.DataFrame | None = None,
    external_proportions: pd.DataFrame | np.ndarray | None = None,
    deconv_method: str = "marker_proxy",
    evaluator: str = "equal_weight_l2",
    directions: dict[str, dict[str, int]] | None = None,
    discovery_abs_t: dict[str, float] | None = None,
    B: int = 500,
    n_repeats: int = 10,
    n_folds: int = 5,
    n_bins: int = 20,
    lam: float = 1.0,
    seed: int = 42,
    null_designs: tuple[str, ...] = ("unmatched", "fixed", "fold_adaptive", "per_fold_redraw"),
    baselines: tuple[str, ...] = ("1d", "multi_d"),
    n_boot: int = 300,
    bulk_is_log2: bool = True,
    nu_grid: tuple[float, ...] = (0.25, 0.5, 0.75),
    max_sig_genes: int = 500,
    orthogonalize_features: bool = False,
    exclude_sig_genes_from_bg: bool = True,
    rf_n_estimators: int = 100,
    rf_max_depth: int = 4,
    rf_min_samples_leaf: int = 5,
    rf_n_jobs: int = 1,
    n_jobs: int = 1,
) -> pd.DataFrame:
    """End-to-end disease-agnostic composition-adjusted & random-null benchmark.

    Parameters
    ----------
    deconv_method : {"marker_proxy", "nnls", "nu_svr", "external", "none"}
    evaluator : {"equal_weight_l2", "multivariate_l2", "random_forest"}
    null_designs : subset of ("unmatched", "fixed", "fold_adaptive", "per_fold_redraw", "frozen_discovery", "frozen_discovery_redraw")
    orthogonalize_features : bool, default False
        If True, residualize candidate and null panel features against [1, B_tr] within each training
        fold before fitting L2 evaluators to eliminate fixed-lambda penalty sharing on near-separable cohorts.
    exclude_sig_genes_from_bg : bool, default True
        If True and `deconv_method` is `nnls` or `nu_svr`, exclude the spread-ranked top `max_sig_genes`
        signature genes from the random-null background pool whenever sufficient background genes remain.
    n_jobs : int
        Number of parallel worker processes across CV repeats (1 = sequential).
        Deterministic per-repeat seeds guarantee identical output for n_jobs=1 and n_jobs>1.
    """
    X_arr = np.asarray(X, dtype=np.float64)
    y = np.asarray(label, dtype=int)
    pat = np.asarray(patient)
    genes_list = [str(g).strip() for g in gene_names]
    g2i = {g: i for i, g in enumerate(genes_list)}
    N = X_arr.shape[0]

    pids = [pid for pid, gs in panels.items() if any(str(g).strip() in g2i for g in gs)]
    target_idx = {pid: np.asarray([g2i[str(g).strip()] for g in panels[pid] if str(g).strip() in g2i], dtype=np.int32) for pid in pids}
    target_genes_mapped = {pid: [str(g).strip() for g in panels[pid] if str(g).strip() in g2i] for pid in pids}

    if len(pids) > 0 and (len(pids) / (B + 1)) >= 0.05:
        warnings.warn(
            f"Panel batch size m={len(pids)} with B={B} has minimum achievable BH q-value "
            f"m/(B+1)={len(pids)/(B+1):.4f} >= 0.05; increase B (recommended >= {20 * len(pids)}) "
            f"for BH FDR < 0.05 detectability.",
            UserWarning,
            stacklevel=2,
        )

    excl: set[str] = {str(g).strip() for gs in panels.values() for g in gs}
    if compartment_markers:
        excl |= {str(g).strip() for gs in compartment_markers.values() for g in gs}
    max_panel_size = max((len(target_idx[pid]) for pid in pids), default=1)
    min_bg = max(max_panel_size, 2)

    if deconv_method in ("nnls", "nu_svr") and sig_matrix is not None and exclude_sig_genes_from_bg:
        cand_sig = [str(g).strip() for g in sig_matrix.index if str(g).strip() in g2i]
        if len(cand_sig) > max_sig_genes:
            S_sub = sig_matrix.loc[[g for g in sig_matrix.index if str(g).strip() in g2i]]
            spread = S_sub.std(axis=1) / (S_sub.mean(axis=1) + 1.0)
            sig_top_set = {str(g).strip() for g in spread.nlargest(max_sig_genes).index}
        else:
            sig_top_set = set(cand_sig)
        if len([g for g in genes_list if g not in (excl | sig_top_set)]) >= max(min_bg, n_bins * 2):
            excl |= sig_top_set

    bg_gidx = np.asarray([g2i[g] for g in genes_list if g not in excl], dtype=np.int32)
    if len(bg_gidx) < min_bg:
        raise ValueError(
            f"Insufficient non-marker, non-panel background genes ({len(bg_gidx)}) "
            f"remaining after exclusion (need >= {min_bg})."
        )

    t_full = np.abs(welch_t(X_arr, y))
    bins_full = quantile_bins(t_full, n_bins=n_bins)
    bg_by_bin_full = {b: bg_gidx[bins_full[bg_gidx] == b] for b in range(n_bins)}

    repeats = make_patient_folds(pat, y, seed=seed, n_repeats=n_repeats, n_folds=n_folds)
    rng = np.random.default_rng(seed + 77)
    perm_bg = np.vstack([rng.permutation(bg_gidx) for _ in range(B)]) if "fold_adaptive" in null_designs else None

    unmatched_map = (
        {
            pid: draw_unmatched_random_panels(
                np.random.default_rng(seed + 4100 + pi), bg_gidx, len(target_idx[pid]), B
            )
            for pi, pid in enumerate(pids)
        }
        if "unmatched" in null_designs
        else {}
    )
    fixed_map = (
        {pid: draw_distinct_by_bins(rng, bg_by_bin_full, bins_full[target_idx[pid]], B) for pid in pids}
        if "fixed" in null_designs
        else {}
    )
    frozen_map: dict[str, np.ndarray] = {}
    frozen_bins_map: dict[str, tuple[dict[int, np.ndarray], np.ndarray]] = {}
    if "frozen_discovery" in null_designs or "frozen_discovery_redraw" in null_designs:
        if discovery_abs_t is None:
            raise ValueError(
                "null_design='frozen_discovery' or 'frozen_discovery_redraw' requires `discovery_abs_t`."
            )
        for pi, pid in enumerate(pids):
            f_bg, f_tb = prepare_frozen_discovery_bins(
                discovery_abs_t=discovery_abs_t,
                eval_gene_names=genes_list,
                eval_bg_indices=bg_gidx,
                panel_genes=target_genes_mapped[pid],
                n_bins=n_bins,
            )
            frozen_bins_map[pid] = (f_bg, f_tb)
            if "frozen_discovery" in null_designs:
                frozen_map[pid] = draw_distinct_by_bins(
                    np.random.default_rng(seed + 5000 + pi), f_bg, f_tb, B=B
                )

    external_props_arr: np.ndarray | None = None
    precomputed_deconv: dict[str, np.ndarray] | None = None
    if deconv_method == "external":
        warnings.warn(
            "deconv_method='external' uses externally precomputed proportions and cannot automatically "
            "re-exclude candidate panel genes P; verify upstream target-gene exclusion to avoid circularity.",
            UserWarning,
            stacklevel=2,
        )
        external_props_arr, _ = estimate_composition(
            X_arr, genes_list, method="external", external_proportions=external_proportions
        )
    elif deconv_method in ("nnls", "nu_svr"):
        precomputed_deconv = {}
        full_sig_genes = set(sig_matrix.index) if sig_matrix is not None else set()
        cache: dict[frozenset[str], np.ndarray] = {}
        for pid in pids:
            # Always exclude every target gene present anywhere in sig_matrix (never bypassed on fallback)
            ov = frozenset(set(panels[pid]) & full_sig_genes) if full_sig_genes else frozenset(panels[pid])
            if ov not in cache:
                props, _ = estimate_composition(
                    X_arr,
                    genes_list,
                    method=deconv_method,
                    sig_matrix=sig_matrix,
                    exclude_genes=set(panels[pid]),
                    bulk_is_log2=bulk_is_log2,
                    nu_grid=nu_grid,
                    max_sig_genes=max_sig_genes,
                )
                cache[ov] = props
            precomputed_deconv[pid] = cache[ov]

    ctx = {
        "X_arr": X_arr,
        "y": y,
        "N": N,
        "pids": pids,
        "panels": panels,
        "target_idx": target_idx,
        "target_genes_mapped": target_genes_mapped,
        "directions": directions,
        "g2i": g2i,
        "deconv_method": deconv_method,
        "compartment_markers": compartment_markers,
        "external_props_arr": external_props_arr,
        "precomputed_deconv": precomputed_deconv,
        "evaluator": evaluator,
        "baselines": baselines,
        "null_designs": null_designs,
        "fixed_map": fixed_map,
        "unmatched_map": unmatched_map,
        "frozen_map": frozen_map,
        "frozen_bins_map": frozen_bins_map,
        "perm_bg": perm_bg,
        "bg_by_bin_full": bg_by_bin_full,
        "bins_full": bins_full,
        "B": B,
        "n_bins": n_bins,
        "lam": lam,
        "seed": seed,
        "orthogonalize_features": orthogonalize_features,
        "rf_n_estimators": rf_n_estimators,
        "rf_max_depth": rf_max_depth,
        "rf_min_samples_leaf": rf_min_samples_leaf,
        "rf_n_jobs": rf_n_jobs,
    }

    n_p = len(pids)
    obs_dll = {bl: np.zeros((n_p, n_repeats)) for bl in baselines}
    obs_dauc = {bl: np.zeros((n_p, n_repeats)) for bl in baselines}
    base_auc = {bl: np.zeros((n_p, n_repeats)) for bl in baselines}
    base_ll = {bl: np.zeros((n_p, n_repeats)) for bl in baselines}
    prob_base_all = {bl: np.zeros((n_p, n_repeats, N)) for bl in baselines}
    prob_obs_all = {bl: np.zeros((n_p, n_repeats, N)) for bl in baselines}
    null_dll = {bl: {nm: np.zeros((n_p, n_repeats, B)) for nm in null_designs} for bl in baselines}
    null_dauc = {bl: {nm: np.zeros((n_p, n_repeats, B)) for nm in null_designs} for bl in baselines}

    if evaluator == "random_forest":
        rf_tasks = [
            (r_i, pi, folds, None if (n_jobs and n_jobs > 1) else ctx)
            for r_i, folds in enumerate(repeats)
            for pi in range(n_p)
        ]
        eff_jobs = min(int(n_jobs), len(rf_tasks)) if n_jobs and n_jobs > 1 and len(rf_tasks) > 1 else 1
        if eff_jobs > 1:
            with concurrent.futures.ProcessPoolExecutor(
                max_workers=eff_jobs, initializer=_init_worker, initargs=(ctx,)
            ) as ex:
                rf_results = list(ex.map(_run_single_rf_panel_repeat_worker, rf_tasks))
        else:
            rf_results = [_run_single_rf_panel_repeat_worker(t) for t in rf_tasks]

        for r_i, pi, pb, po, r_bauc, r_bll, r_odll, r_odauc, r_ndll, r_ndauc in rf_results:
            for bl in baselines:
                prob_base_all[bl][pi, r_i, :] = pb[bl]
                prob_obs_all[bl][pi, r_i, :] = po[bl]
                base_auc[bl][pi, r_i] = r_bauc[bl]
                base_ll[bl][pi, r_i] = r_bll[bl]
                obs_dll[bl][pi, r_i] = r_odll[bl]
                obs_dauc[bl][pi, r_i] = r_odauc[bl]
                for nm in null_designs:
                    null_dll[bl][nm][pi, r_i, :] = r_ndll[bl][nm]
                    null_dauc[bl][nm][pi, r_i, :] = r_ndauc[bl][nm]
    else:
        eff_jobs = min(int(n_jobs), n_repeats) if n_jobs and n_jobs > 1 and n_repeats > 1 else 1
        if eff_jobs > 1:
            tasks = [(r_i, folds, None) for r_i, folds in enumerate(repeats)]
            with concurrent.futures.ProcessPoolExecutor(
                max_workers=eff_jobs, initializer=_init_worker, initargs=(ctx,)
            ) as ex:
                results = list(ex.map(_run_single_repeat_worker, tasks))
        else:
            results = [_run_single_repeat_worker((r_i, folds, ctx)) for r_i, folds in enumerate(repeats)]

        for r_i, pb, po, r_bauc, r_bll, r_odll, r_odauc, r_ndll, r_ndauc in results:
            for bl in baselines:
                prob_base_all[bl][:, r_i, :] = pb[bl]
                prob_obs_all[bl][:, r_i, :] = po[bl]
                base_auc[bl][:, r_i] = r_bauc[bl]
                base_ll[bl][:, r_i] = r_bll[bl]
                obs_dll[bl][:, r_i] = r_odll[bl]
                obs_dauc[bl][:, r_i] = r_odauc[bl]
                for nm in null_designs:
                    null_dll[bl][nm][:, r_i, :] = r_ndll[bl][nm]
                    null_dauc[bl][nm][:, r_i, :] = r_ndauc[bl][nm]

    boot_cache: dict[tuple[str, int], dict[str, float]] = {}
    for bl in baselines:
        for pi in range(n_p):
            if n_boot > 0:
                boot_cache[(bl, pi)] = patient_clustered_bootstrap_ci(
                    y, pat, prob_base_all[bl][pi], prob_obs_all[bl][pi], n_boot=n_boot, seed=seed + 300 + pi
                )
            else:
                boot_cache[(bl, pi)] = {
                    "ci_lo_dll": np.nan,
                    "ci_hi_dll": np.nan,
                    "ci_lo_dauc": np.nan,
                    "ci_hi_dauc": np.nan,
                }

    rows = []
    for bl in baselines:
        for nm in null_designs:
            p_ll_v, p_auc_v, tmp = [], [], []
            for pi, pid in enumerate(pids):
                oll = float(obs_dll[bl][pi].mean())
                oauc = float(obs_dauc[bl][pi].mean())
                nll = null_dll[bl][nm][pi].mean(axis=0)
                nauc = null_dauc[bl][nm][pi].mean(axis=0)
                k_ll = int((nll >= oll).sum())
                k_auc = int((nauc >= oauc).sum())
                pll = float((1 + k_ll) / (1 + B))
                pauc = float((1 + k_auc) / (1 + B))
                _, cp_ll_hi = clopper_pearson_ci(k_ll, B)
                _, cp_auc_hi = clopper_pearson_ci(k_auc, B)
                bci = boot_cache[(bl, pi)]

                p_ll_v.append(pll)
                p_auc_v.append(pauc)
                tmp.append(
                    {
                        "panel_id": pid,
                        "n_genes_total": len(panels[pid]),
                        "n_genes_mapped": len(target_idx[pid]),
                        "deconv_method": deconv_method,
                        "evaluator": evaluator,
                        "baseline": bl,
                        "null_design": nm,
                        "B": B,
                        "base_auc": float(base_auc[bl][pi].mean()),
                        "base_logloss": float(base_ll[bl][pi].mean()),
                        "obs_dll": oll,
                        "ci_lo_dll": bci["ci_lo_dll"],
                        "ci_hi_dll": bci["ci_hi_dll"],
                        "null_med_dll": float(np.median(nll)),
                        "null_sd_dll": float(np.std(nll, ddof=1)),
                        "null_p95_dll": float(np.quantile(nll, 0.95)),
                        "k_dll": k_ll,
                        "p_dll": pll,
                        "cp_hi_dll": cp_ll_hi,
                        "obs_dauc": oauc,
                        "ci_lo_dauc": bci["ci_lo_dauc"],
                        "ci_hi_dauc": bci["ci_hi_dauc"],
                        "null_med_dauc": float(np.median(nauc)),
                        "null_sd_dauc": float(np.std(nauc, ddof=1)),
                        "null_p95_dauc": float(np.quantile(nauc, 0.95)),
                        "k_dauc": k_auc,
                        "p_dauc": pauc,
                        "cp_hi_dauc": cp_auc_hi,
                    }
                )
            q_ll_arr = bh_fdr(p_ll_v)
            q_auc_arr = bh_fdr(p_auc_v)
            q_joint_all = bh_fdr(p_ll_v + p_auc_v)
            q_joint_ll = q_joint_all[: len(p_ll_v)]
            q_joint_auc = q_joint_all[len(p_ll_v) :]
            for row, ql, qa, qjl, qja in zip(tmp, q_ll_arr, q_auc_arr, q_joint_ll, q_joint_auc):
                row["q_dll"] = float(ql)
                row["q_dauc"] = float(qa)
                row["q_joint_dll"] = float(qjl)
                row["q_joint_dauc"] = float(qja)
                # Missing/non-finite CI must NEVER pass the uncertainty gate
                ci_ok_ll = bool(np.isfinite(row["ci_lo_dll"]) and (row["ci_lo_dll"] > 0.0))
                ci_ok_auc = bool(np.isfinite(row["ci_lo_dauc"]) and (row["ci_lo_dauc"] > 0.0))
                # Pre-specified primary endpoint: ΔlogLoss (proper scoring rule); ΔAUC is secondary
                row["positive_dll"] = bool((ql < 0.05) and ci_ok_ll and (row["obs_dll"] > row["null_p95_dll"]))
                row["positive_dauc"] = bool((qa < 0.05) and ci_ok_auc and (row["obs_dauc"] > row["null_p95_dauc"]))
                row["positive_primary"] = row["positive_dll"]
                row["positive_secondary_dauc"] = row["positive_dauc"]
                row["positive_any_joint"] = bool(
                    ((qjl < 0.05) and ci_ok_ll and (row["obs_dll"] > row["null_p95_dll"]))
                    or ((qja < 0.05) and ci_ok_auc and (row["obs_dauc"] > row["null_p95_dauc"]))
                )
                # Backward-compatible alias aligned strictly to pre-specified primary endpoint (no unadjusted OR)
                row["positive_any"] = row["positive_primary"]
                rows.append(row)
    return pd.DataFrame(rows)


def run_full_audit(
    X: np.ndarray,
    gene_names: list[str],
    sample_ids: list[str] | np.ndarray,
    label: np.ndarray,
    patient: np.ndarray,
    panels: dict[str, list[str]],
    compartment_markers: dict[str, list[str]] | None = None,
    sig_matrix: pd.DataFrame | None = None,
    external_proportions: pd.DataFrame | np.ndarray | None = None,
    batch: np.ndarray | list[Any] | None = None,
    X_other: np.ndarray | None = None,
    ids_other: list[str] | np.ndarray | None = None,
    genes_other: list[str] | None = None,
    deconv_methods: tuple[str, ...] = ("marker_proxy",),
    evaluators: tuple[str, ...] = ("equal_weight_l2",),
    null_designs: tuple[str, ...] = ("unmatched", "fixed", "fold_adaptive", "per_fold_redraw"),
    discovery_abs_t: dict[str, float] | None = None,
    directions: dict[str, dict[str, int]] | None = None,
    cohort_name: str = "Bulk Cohort",
    B: int = 500,
    n_repeats: int = 10,
    n_folds: int = 5,
    n_bins: int = 20,
    lam: float = 1.0,
    n_boot: int = 300,
    seed: int = 42,
    bulk_is_log2: bool = True,
    max_sig_genes: int = 500,
    orthogonalize_features: bool = False,
    exclude_sig_genes_from_bg: bool = True,
    n_jobs: int = 1,
) -> dict[str, Any]:
    """Run complete 4-step CompBench audit and return structured JSON-ready summary + DataFrames."""
    hygiene = run_hygiene_audit(
        X=X,
        sample_ids=sample_ids,
        label=label,
        patient=patient,
        gene_names=gene_names,
        batch=batch,
        X_other=X_other,
        ids_other=ids_other,
        genes_other=genes_other,
    )

    comp_axis_1d = None
    if compartment_markers:
        props_proxy, _ = estimate_composition(
            X, gene_names, method="marker_proxy", ref_markers=compartment_markers
        )
        pc1_all, _, _, _ = pca1(props_proxy, props_proxy)
        comp_axis_1d = pc1_all

    sigqc_df = compute_traditional_sigqc(
        X,
        gene_names,
        label,
        patient,
        panels,
        comp_axis_1d=comp_axis_1d,
        directions=directions,
        n_repeats=n_repeats,
        n_folds=n_folds,
        seed=seed,
    )

    bench_frames = []
    for dm in deconv_methods:
        for ev in evaluators:
            df_run = run_composition_benchmark(
                X=X,
                gene_names=gene_names,
                label=label,
                patient=patient,
                panels=panels,
                compartment_markers=compartment_markers,
                sig_matrix=sig_matrix,
                external_proportions=external_proportions,
                deconv_method=dm,
                evaluator=ev,
                directions=directions,
                discovery_abs_t=discovery_abs_t,
                B=B,
                n_repeats=n_repeats,
                n_folds=n_folds,
                n_bins=n_bins,
                lam=lam,
                seed=seed,
                null_designs=null_designs,
                n_boot=n_boot,
                bulk_is_log2=bulk_is_log2,
                max_sig_genes=max_sig_genes,
                orthogonalize_features=orthogonalize_features,
                exclude_sig_genes_from_bg=exclude_sig_genes_from_bg,
                n_jobs=n_jobs,
            )
            bench_frames.append(df_run)

    benchmark_df = pd.concat(bench_frames, ignore_index=True)

    prim_dm = deconv_methods[0]
    prim_ev = evaluators[0]
    prim = benchmark_df[
        (benchmark_df["deconv_method"] == prim_dm)
        & (benchmark_df["evaluator"] == prim_ev)
        & (benchmark_df["baseline"] == "multi_d")
    ]
    fixed_sub = prim[prim["null_design"] == "fixed"].set_index("panel_id")
    frozen_sub = prim[prim["null_design"] == "frozen_discovery"].set_index("panel_id")
    unmatched_sub = prim[prim["null_design"] == "unmatched"].set_index("panel_id")
    per_fold_sub = prim[prim["null_design"] == "per_fold_redraw"].set_index("panel_id")
    frozen_redraw_sub = prim[prim["null_design"] == "frozen_discovery_redraw"].set_index("panel_id")

    # Select active primary reference null gracefully (supports frozen_discovery-only or fixed runs)
    if len(frozen_sub) and not len(fixed_sub):
        primary_null_name = "frozen_discovery"
        ref_sub = frozen_sub
    elif len(fixed_sub):
        primary_null_name = "fixed"
        ref_sub = fixed_sub
    elif len(frozen_sub):
        primary_null_name = "frozen_discovery"
        ref_sub = frozen_sub
    elif len(unmatched_sub):
        primary_null_name = "unmatched"
        ref_sub = unmatched_sub
    else:
        primary_null_name = str(prim["null_design"].iloc[0]) if len(prim) else "none"
        ref_sub = prim[prim["null_design"] == primary_null_name].set_index("panel_id") if len(prim) else fixed_sub

    # Pair redraw null accurately with the active primary reference null
    if primary_null_name == "frozen_discovery" and len(frozen_redraw_sub):
        redraw_sub = frozen_redraw_sub
    elif len(per_fold_sub):
        redraw_sub = per_fold_sub
    else:
        redraw_sub = frozen_redraw_sub

    collapse_ratio = float("nan")
    if len(ref_sub) and len(redraw_sub):
        common_p = ref_sub.index.intersection(redraw_sub.index)
        if len(common_p):
            ratios = ref_sub.loc[common_p, "null_sd_dll"] / np.maximum(redraw_sub.loc[common_p, "null_sd_dll"], 1e-9)
            collapse_ratio = float(np.median(ratios))

    # Synthesize per-panel dual-track classification when Track 1 and Track 2 are both available
    dual_track_map: dict[str, str] = {}
    dual_track_counts = {"T1+ T2+": 0, "T1+ T2-": 0, "T1- T2-": 0, "T1- T2+": 0}
    if len(unmatched_sub) and primary_null_name in ("fixed", "frozen_discovery") and len(ref_sub):
        for pid in ref_sub.index:
            t1_p = bool(unmatched_sub.loc[pid, "positive_primary"]) if pid in unmatched_sub.index else False
            t2_p = bool(ref_sub.loc[pid, "positive_primary"])
            cls = f"T1{'+' if t1_p else '-'} T2{'+' if t2_p else '-'}"
            dual_track_map[str(pid)] = cls
            dual_track_counts[cls] += 1
        benchmark_df["dual_track_class"] = benchmark_df["panel_id"].astype(str).map(dual_track_map).fillna("Single-track")
    else:
        benchmark_df["dual_track_class"] = "Single-track"

    n_panels = len(sigqc_df)
    n_trad_pass = int(sigqc_df["passes_traditional_qc"].sum()) if n_panels else 0
    n_primary_pos = int(ref_sub["positive_primary"].sum()) if len(ref_sub) else 0
    n_fixed_pos = int(fixed_sub["positive_primary"].sum()) if len(fixed_sub) else 0
    n_frozen_pos = int(frozen_sub["positive_primary"].sum()) if len(frozen_sub) else 0
    n_unmatched_pos = int(unmatched_sub["positive_primary"].sum()) if len(unmatched_sub) else 0
    n_redraw_pos = int(redraw_sub["positive_primary"].sum()) if len(redraw_sub) else 0
    med_base_auc = float(prim["base_auc"].median()) if len(prim) else float("nan")
    med_comp_r = float(sigqc_df["abs_corr_1d_comp"].median()) if n_panels else float("nan")

    return {
        "cohort_name": cohort_name,
        "n_samples": int(len(label)),
        "n_cases": int(np.sum(label == 1)),
        "n_controls": int(np.sum(label == 0)),
        "n_patients": int(len(np.unique(patient))),
        "n_genes": int(len(gene_names)),
        "n_panels": n_panels,
        "hygiene": hygiene,
        "summary": {
            "primary_deconv_method": prim_dm,
            "primary_evaluator": prim_ev,
            "primary_null_design": primary_null_name,
            "median_baseline_5d_auc": med_base_auc,
            "median_panel_comp_abs_r": med_comp_r,
            "traditional_qc_pass_count": n_trad_pass,
            "primary_null_positive_count": n_primary_pos,
            "fixed_null_positive_count": n_fixed_pos,
            "frozen_discovery_positive_count": n_frozen_pos,
            "unmatched_null_positive_count": n_unmatched_pos,
            "redraw_null_positive_count": n_redraw_pos,
            "median_sd_collapse_factor": collapse_ratio,
            "dual_track_counts": dual_track_counts,
        },
        "sigqc_df": sigqc_df,
        "benchmark_df": benchmark_df,
    }
