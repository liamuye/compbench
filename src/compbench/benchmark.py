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
    nadeau_bengio_cv_ci,
    patient_clustered_bootstrap_ci,
    pca1,
    quantile_bins,
    scale_train,
    scale_train_batch,
    welch_t,
)

# Shared read-only context for forked/spawned repeat workers
_REPEAT_CTX: dict[str, Any] = {}


def _top_sig_gene_set(sig_matrix: pd.DataFrame | None, valid_genes: set[str], max_sig_genes: int) -> set[str]:
    """Return the active top spread-ranked signature genes so disjoint panels reuse cached deconvolution bit-identically."""
    if sig_matrix is None:
        return set()
    cand = [g for g in sig_matrix.index if str(g).strip() in valid_genes]
    if len(cand) <= max_sig_genes:
        return {str(g).strip() for g in cand}
    S_sub = sig_matrix.loc[cand]
    spread = S_sub.std(axis=1) / (S_sub.mean(axis=1) + 1.0)
    return {str(g).strip() for g in spread.nlargest(max_sig_genes).index}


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
    r_fold_dll = {bl: np.full((n_p, len(folds)), np.nan, dtype=np.float64) for bl in baselines}
    r_fold_dauc = {bl: np.full((n_p, len(folds)), np.nan, dtype=np.float64) for bl in baselines}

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
                r_fold_dll[bl][pi, f_i] = logloss(y[te], pb[bl][pi, te]) - logloss(y[te], po[bl][pi, te])
                r_fold_dauc[bl][pi, f_i] = fast_auc(y[te], po[bl][pi, te]) - fast_auc(y[te], pb[bl][pi, te])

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

    return r_i, pb, po, r_base_auc, r_base_ll, r_obs_dll, r_obs_dauc, r_null_dll, r_null_dauc, r_fold_dll, r_fold_dauc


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
    r_fold_dll = {bl: np.full(len(folds), np.nan, dtype=np.float64) for bl in baselines}
    r_fold_dauc = {bl: np.full(len(folds), np.nan, dtype=np.float64) for bl in baselines}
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
            r_fold_dll[bl][f_i] = logloss(y[te], pb[bl][te]) - logloss(y[te], po[bl][te])
            r_fold_dauc[bl][f_i] = fast_auc(y[te], po[bl][te]) - fast_auc(y[te], pb[bl][te])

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

    return r_i, pi, pb, po, r_base_auc, r_base_ll, r_obs_dll, r_obs_dauc, r_null_dll, r_null_dauc, r_fold_dll, r_fold_dauc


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
    ci_method: str = "fixed_oof",
    bulk_is_log2: bool = True,
    nu_grid: tuple[float, ...] = (0.25, 0.5, 0.75),
    max_sig_genes: int = 500,
    s_mode: bool = False,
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
    deconv_method : {"marker_proxy", "nnls", "nu_svr", "nnls_smode", "nu_svr_smode", "external", "none"}
    evaluator : {"equal_weight_l2", "multivariate_l2", "random_forest"}
    null_designs : subset of ("unmatched", "fixed", "fold_adaptive", "per_fold_redraw", "frozen_discovery", "frozen_discovery_redraw")
    ci_method : {"fixed_oof", "nadeau_bengio"}, default "fixed_oof"
        Uncertainty interval method: conditional patient-clustered fixed-OOF bootstrap (`"fixed_oof"`)
        or Nadeau-Bengio training-overlap-corrected repeated K-fold CV t-interval (`"nadeau_bengio"`).
    s_mode : bool, default False
        Enable CIBERSORTx S-mode-inspired Empirical Bayes cross-platform alignment for `nnls`/`nu_svr`.
    orthogonalize_features : bool, default False
        If True, residualize candidate and null panel features against [1, B_tr] within each training
        fold before fitting L2 evaluators to eliminate fixed-lambda penalty sharing on near-separable cohorts.
    exclude_sig_genes_from_bg : bool, default True
        If True and `deconv_method` uses a signature matrix, exclude the spread-ranked top `max_sig_genes`
        signature genes from the random-null background pool whenever sufficient background genes remain.
    n_jobs : int
        Number of parallel worker processes across CV repeats (1 = sequential).
        Deterministic per-repeat seeds guarantee identical output for n_jobs=1 and n_jobs>1.
    """
    if ci_method not in ("fixed_oof", "nadeau_bengio"):
        raise ValueError(f"Unknown ci_method '{ci_method}'. Expected 'fixed_oof' or 'nadeau_bengio'.")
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

    if deconv_method in ("nnls", "nu_svr", "nnls_smode", "nu_svr_smode") and sig_matrix is not None and exclude_sig_genes_from_bg:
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
    elif deconv_method in ("nnls", "nu_svr", "nnls_smode", "nu_svr_smode"):
        precomputed_deconv = {}
        active_sig_genes = _top_sig_gene_set(sig_matrix, set(g2i.keys()), max_sig_genes)
        cache: dict[frozenset[str], np.ndarray] = {}
        for pid in pids:
            # Exact cache key over active top-max_sig_genes while still passing full panel exclusion
            p_set = {str(g).strip() for g in panels[pid]}
            ov = frozenset(p_set & active_sig_genes) if active_sig_genes else frozenset(p_set)
            if ov not in cache:
                props, _ = estimate_composition(
                    X_arr,
                    genes_list,
                    method=deconv_method,
                    sig_matrix=sig_matrix,
                    exclude_genes=p_set,
                    bulk_is_log2=bulk_is_log2,
                    nu_grid=nu_grid,
                    max_sig_genes=max_sig_genes,
                    s_mode=s_mode,
                    smode_seed=seed,
                    n_jobs=n_jobs,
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
    fold_dll_all = {bl: np.full((n_p, n_repeats, n_folds), np.nan) for bl in baselines}
    fold_dauc_all = {bl: np.full((n_p, n_repeats, n_folds), np.nan) for bl in baselines}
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

        for r_i, pi, pb, po, r_bauc, r_bll, r_odll, r_odauc, r_ndll, r_ndauc, r_fdll, r_fdauc in rf_results:
            for bl in baselines:
                prob_base_all[bl][pi, r_i, :] = pb[bl]
                prob_obs_all[bl][pi, r_i, :] = po[bl]
                base_auc[bl][pi, r_i] = r_bauc[bl]
                base_ll[bl][pi, r_i] = r_bll[bl]
                obs_dll[bl][pi, r_i] = r_odll[bl]
                obs_dauc[bl][pi, r_i] = r_odauc[bl]
                fold_dll_all[bl][pi, r_i, :] = r_fdll[bl]
                fold_dauc_all[bl][pi, r_i, :] = r_fdauc[bl]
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

        for r_i, pb, po, r_bauc, r_bll, r_odll, r_odauc, r_ndll, r_ndauc, r_fdll, r_fdauc in results:
            for bl in baselines:
                prob_base_all[bl][:, r_i, :] = pb[bl]
                prob_obs_all[bl][:, r_i, :] = po[bl]
                base_auc[bl][:, r_i] = r_bauc[bl]
                base_ll[bl][:, r_i] = r_bll[bl]
                obs_dll[bl][:, r_i] = r_odll[bl]
                obs_dauc[bl][:, r_i] = r_odauc[bl]
                fold_dll_all[bl][:, r_i, :] = r_fdll[bl]
                fold_dauc_all[bl][:, r_i, :] = r_fdauc[bl]
                for nm in null_designs:
                    null_dll[bl][nm][:, r_i, :] = r_ndll[bl][nm]
                    null_dauc[bl][nm][:, r_i, :] = r_ndauc[bl][nm]

    boot_cache: dict[tuple[str, int], dict[str, float]] = {}
    for bl in baselines:
        for pi in range(n_p):
            if ci_method == "nadeau_bengio":
                boot_cache[(bl, pi)] = nadeau_bengio_cv_ci(
                    fold_dll_all[bl][pi],
                    fold_dauc_all[bl][pi],
                    float(obs_dll[bl][pi].mean()),
                    float(obs_dauc[bl][pi].mean()),
                )
            elif n_boot > 0:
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
    ci_method: str = "fixed_oof",
    seed: int = 42,
    bulk_is_log2: bool = True,
    max_sig_genes: int = 500,
    s_mode: bool = False,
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
                ci_method=ci_method,
                bulk_is_log2=bulk_is_log2,
                max_sig_genes=max_sig_genes,
                s_mode=s_mode,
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


def _zscore_by_strata(M: np.ndarray, strata: np.ndarray | None) -> np.ndarray:
    """Unlabeled column-wise z-standardization overall or within each external cohort stratum."""
    arr = np.asarray(M, dtype=np.float64)
    is_1d = arr.ndim == 1
    if is_1d:
        arr = arr[:, None]
    out = np.empty_like(arr, dtype=np.float64)
    if strata is None:
        mu = arr.mean(axis=0, keepdims=True)
        sd = arr.std(axis=0, ddof=1, keepdims=True)
        sd = np.where(~np.isfinite(sd) | (sd < 1e-8), 1.0, sd)
        out = (arr - mu) / sd
    else:
        st_arr = np.asarray(strata)
        for st in pd.unique(st_arr):
            mask = st_arr == st
            sub = arr[mask]
            mu = sub.mean(axis=0, keepdims=True)
            sd = sub.std(axis=0, ddof=1, keepdims=True)
            sd = np.where(~np.isfinite(sd) | (sd < 1e-8), 1.0, sd)
            out[mask] = (sub - mu) / sd
    return out[:, 0] if is_1d else out


def run_frozen_external_transfer(
    X_disc: np.ndarray,
    gene_names_disc: list[str],
    label_disc: np.ndarray,
    X_ext: np.ndarray,
    gene_names_ext: list[str],
    label_ext: np.ndarray,
    panels: dict[str, list[str]],
    compartment_markers: dict[str, list[str]] | None = None,
    sig_matrix: pd.DataFrame | None = None,
    deconv_method: str = "marker_proxy",
    directions: dict[str, dict[str, int]] | None = None,
    ext_strata: np.ndarray | list[str] | None = None,
    B: int = 1000,
    n_bins: int = 20,
    lam: float = 1.0,
    n_boot: int = 1000,
    seed: int = 42,
    disc_is_log2: bool = True,
    ext_is_log2: bool = True,
    max_sig_genes: int = 500,
    n_jobs: int = 1,
) -> pd.DataFrame:
    """Zero-refit cross-platform frozen-model external transfer audit for small external cohorts.

    Fits 100% of logistic regression slopes, gene sign orientations, and Track 2 |t|-quantile bins
    strictly on the discovery cohort `(X_disc, label_disc)` with zero access to external labels
    during model training or null construction, then scores external cohort `(X_ext, label_ext)`
    using frozen slopes (applying only the known marginal log-prior-odds intercept offset for
    proper cross-entropy scaling alongside rank-invariant ΔAUC).
    """
    Xd_raw = np.asarray(X_disc, dtype=np.float64)
    Xe_raw = np.asarray(X_ext, dtype=np.float64)
    yd = np.asarray(label_disc, dtype=int)
    ye = np.asarray(label_ext, dtype=int)
    strata_arr = np.asarray(ext_strata) if ext_strata is not None else None

    g_disc = [str(g).strip() for g in gene_names_disc]
    g_ext = [str(g).strip() for g in gene_names_ext]
    ext_map = {g: i for i, g in enumerate(g_ext)}
    shared_genes: list[str] = []
    d_idx_list: list[int] = []
    e_idx_list: list[int] = []
    seen_sh: set[str] = set()
    for i, g in enumerate(g_disc):
        if g in ext_map and g not in seen_sh:
            seen_sh.add(g)
            shared_genes.append(g)
            d_idx_list.append(i)
            e_idx_list.append(ext_map[g])

    X_d = Xd_raw[:, d_idx_list]
    X_e = Xe_raw[:, e_idx_list]
    g2i = {g: i for i, g in enumerate(shared_genes)}

    Z_d = _zscore_by_strata(X_d, None)
    Z_e = _zscore_by_strata(X_e, strata_arr)

    # Strictly discovery-only Welch t signs and 20-bin |t| strata (zero external label access)
    t_disc = welch_t(X_d, yd)
    sgn_disc = np.where(t_disc >= 0.0, 1.0, -1.0)
    bins_disc = quantile_bins(np.abs(t_disc), n_bins=n_bins)
    SZ_d = Z_d * sgn_disc[None, :]
    SZ_e = Z_e * sgn_disc[None, :]

    pids = [pid for pid, gs in panels.items() if any(str(g).strip() in g2i for g in gs)]
    target_idx = {
        pid: np.asarray([g2i[str(g).strip()] for g in panels[pid] if str(g).strip() in g2i], dtype=np.int32)
        for pid in pids
    }
    target_genes_mapped = {
        pid: [str(g).strip() for g in panels[pid] if str(g).strip() in g2i]
        for pid in pids
    }

    excl: set[str] = {str(g).strip() for gs in panels.values() for g in gs}
    if compartment_markers:
        excl |= {str(g).strip() for gs in compartment_markers.values() for g in gs}
    max_p = max((len(target_idx[pid]) for pid in pids), default=1)
    min_bg = max(max_p, 2)
    if deconv_method in ("nnls", "nu_svr", "nnls_smode", "nu_svr_smode") and sig_matrix is not None:
        cand_sig = [str(g).strip() for g in sig_matrix.index if str(g).strip() in g2i]
        if len(cand_sig) > max_sig_genes:
            S_sub = sig_matrix.loc[[g for g in sig_matrix.index if str(g).strip() in g2i]]
            spread = S_sub.std(axis=1) / (S_sub.mean(axis=1) + 1.0)
            sig_top_set = {str(g).strip() for g in spread.nlargest(max_sig_genes).index}
        else:
            sig_top_set = set(cand_sig)
        if len([g for g in shared_genes if g not in (excl | sig_top_set)]) >= max(min_bg, n_bins * 2):
            excl |= sig_top_set

    bg_gidx = np.asarray([g2i[g] for g in shared_genes if g not in excl], dtype=np.int32)
    if len(bg_gidx) < min_bg:
        raise ValueError(f"Insufficient shared background genes ({len(bg_gidx)}) for frozen external transfer.")
    bg_by_bin_disc = {b: bg_gidx[bins_disc[bg_gidx] == b] for b in range(n_bins)}

    # Precompute target-excluded composition features on discovery and external cohorts separately
    comp_cache: dict[frozenset[str], tuple[np.ndarray, np.ndarray]] = {}
    active_sig_genes = _top_sig_gene_set(sig_matrix, set(g2i.keys()), max_sig_genes)
    all_mk_genes = {str(g).strip() for gs in (compartment_markers or {}).values() for g in gs}

    def _get_comp_pair(pid: str) -> tuple[np.ndarray, np.ndarray]:
        p_set = {str(g).strip() for g in panels[pid]}
        if deconv_method == "marker_proxy":
            assert compartment_markers is not None
            key = frozenset(p_set & all_mk_genes)
            if key not in comp_cache:
                cd_cols, ce_cols = [], []
                for comp_name, genes in compartment_markers.items():
                    cidx = [g2i[str(g).strip()] for g in genes if str(g).strip() in g2i and str(g).strip() not in p_set]
                    if not cidx:
                        raise ValueError(f"No markers left for '{comp_name}' after excluding '{pid}'.")
                    cd_cols.append(Z_d[:, cidx].mean(axis=1))
                    ce_cols.append(Z_e[:, cidx].mean(axis=1))
                comp_cache[key] = (
                    _zscore_by_strata(np.column_stack(cd_cols), None),
                    _zscore_by_strata(np.column_stack(ce_cols), strata_arr),
                )
            return comp_cache[key]
        if deconv_method in ("nnls", "nu_svr", "nnls_smode", "nu_svr_smode"):
            assert sig_matrix is not None
            key = frozenset(p_set & active_sig_genes) if active_sig_genes else frozenset(p_set)
            if key not in comp_cache:
                pd_arr, _ = estimate_composition(
                    X_d, shared_genes, method=deconv_method, sig_matrix=sig_matrix,
                    exclude_genes=p_set, bulk_is_log2=disc_is_log2, max_sig_genes=max_sig_genes, smode_seed=seed, n_jobs=n_jobs,
                )
                if strata_arr is None:
                    pe_arr, _ = estimate_composition(
                        X_e, shared_genes, method=deconv_method, sig_matrix=sig_matrix,
                        exclude_genes=p_set, bulk_is_log2=ext_is_log2, max_sig_genes=max_sig_genes, smode_seed=seed, n_jobs=n_jobs,
                    )
                else:
                    pe_arr = np.zeros((X_e.shape[0], pd_arr.shape[1]), dtype=np.float64)
                    for st in pd.unique(strata_arr):
                        mask = strata_arr == st
                        pe_sub, _ = estimate_composition(
                            X_e[mask], shared_genes, method=deconv_method, sig_matrix=sig_matrix,
                            exclude_genes=p_set, bulk_is_log2=ext_is_log2, max_sig_genes=max_sig_genes, smode_seed=seed, n_jobs=n_jobs,
                        )
                        pe_arr[mask] = pe_sub
                comp_cache[key] = (
                    _zscore_by_strata(pd_arr, None),
                    _zscore_by_strata(pe_arr, strata_arr),
                )
            return comp_cache[key]
        raise ValueError(f"Unsupported deconv_method '{deconv_method}' for run_frozen_external_transfer.")

    def _sigm(z: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))

    p_d_prev = float(np.clip(np.mean(yd), EPS, 1.0 - EPS))
    p_e_prev = float(np.clip(np.mean(ye), EPS, 1.0 - EPS))
    delta_b0 = float(np.log(p_e_prev / (1.0 - p_e_prev)) - np.log(p_d_prev / (1.0 - p_d_prev)))

    # Stratified bootstrap index groups on external cohort (preserves case/control and study strata)
    boot_groups: list[np.ndarray] = []
    if strata_arr is None:
        for cls in (0, 1):
            idx_g = np.where(ye == cls)[0]
            if idx_g.size > 0:
                boot_groups.append(idx_g)
    else:
        for st in pd.unique(strata_arr):
            for cls in (0, 1):
                idx_g = np.where((strata_arr == st) & (ye == cls))[0]
                if idx_g.size > 0:
                    boot_groups.append(idx_g)

    rows_by_null: dict[str, list[dict[str, Any]]] = {"unmatched": [], "frozen_discovery": []}

    for pi, pid in enumerate(pids):
        C_d, C_e = _get_comp_pair(pid)
        t_idx = target_idx[pid]
        mapped_g = target_genes_mapped[pid]
        dir_map = (directions or {}).get(pid, {})
        if dir_map and all(g in dir_map for g in mapped_g):
            p_sgn = np.array([dir_map[g] for g in mapped_g], dtype=np.float64)
            sd_raw = (Z_d[:, t_idx] * p_sgn[None, :]).mean(axis=1)
            se_raw = (Z_e[:, t_idx] * p_sgn[None, :]).mean(axis=1)
        else:
            sd_raw = SZ_d[:, t_idx].mean(axis=1)
            se_raw = SZ_e[:, t_idx].mean(axis=1)
        s_d = _zscore_by_strata(sd_raw, None)
        s_e = _zscore_by_strata(se_raw, strata_arr)

        pc1_e, _, _, _ = pca1(C_e, C_e)
        abs_corr_1d = float(abs(np.corrcoef(s_e, pc1_e)[0, 1])) if np.std(s_e) > 1e-8 and np.std(pc1_e) > 1e-8 else float("nan")
        standalone_ext_auc = fast_auc(ye, s_e)

        # Fit frozen discovery models strictly on (C_d, s_d, yd)
        beta_base = fit_logistic(C_d, yd, lam=lam)
        beta_obs = fit_logistic(np.column_stack([C_d, s_d]), yd, lam=lam)

        eta_base = beta_base[0] + C_e @ beta_base[1:]
        eta_obs = beta_obs[0] + C_e @ beta_obs[1:-1] + s_e * beta_obs[-1]

        pb_e = _sigm(eta_base + delta_b0)
        po_e = _sigm(eta_obs + delta_b0)
        ll0 = logloss(ye, pb_e)
        auc0 = fast_auc(ye, pb_e)
        obs_dll = float(ll0 - logloss(ye, po_e))
        obs_dauc = float(fast_auc(ye, po_e) - auc0)
        obs_dll_raw = float(logloss(ye, _sigm(eta_base)) - logloss(ye, _sigm(eta_obs)))

        # External stratified bootstrap 95% CI
        if n_boot > 0:
            rng_b = np.random.default_rng(seed + 300 + pi)
            pb_c = np.clip(pb_e, EPS, 1.0 - EPS)
            po_c = np.clip(po_e, EPS, 1.0 - EPS)
            sample_dll = -(ye * np.log(pb_c) + (1 - ye) * np.log(1 - pb_c)) + (ye * np.log(po_c) + (1 - ye) * np.log(1 - po_c))
            b_dll = np.empty(n_boot, dtype=np.float64)
            b_dauc = np.empty(n_boot, dtype=np.float64)
            for bi in range(n_boot):
                b_idx = np.concatenate([rng_b.choice(g, size=len(g), replace=True) for g in boot_groups])
                b_dll[bi] = float(sample_dll[b_idx].mean())
                b_dauc[bi] = fast_auc(ye[b_idx], po_e[b_idx]) - fast_auc(ye[b_idx], pb_e[b_idx])
            ci_lo_dll, ci_hi_dll = float(np.quantile(b_dll, 0.025)), float(np.quantile(b_dll, 0.975))
            fin_a = b_dauc[np.isfinite(b_dauc)]
            ci_lo_dauc = float(np.quantile(fin_a, 0.025)) if fin_a.size else float("nan")
            ci_hi_dauc = float(np.quantile(fin_a, 0.975)) if fin_a.size else float("nan")
        else:
            ci_lo_dll = ci_hi_dll = ci_lo_dauc = ci_hi_dauc = float("nan")

        null_panels_map = {
            "unmatched": draw_unmatched_random_panels(
                np.random.default_rng(seed + 4100 + pi), bg_gidx, len(t_idx), B
            ),
            "frozen_discovery": draw_distinct_by_bins(
                np.random.default_rng(seed + 5000 + pi), bg_by_bin_disc, bins_disc[t_idx], B
            ),
        }

        for nm, ni in null_panels_map.items():
            S_null_d = _zscore_by_strata(SZ_d[:, ni].mean(axis=2), None)
            S_null_e = _zscore_by_strata(SZ_e[:, ni].mean(axis=2), strata_arr)
            W_null = fit_logistic_batch(C_d, S_null_d, yd, lam=lam)
            eta_null = W_null[:, 0][None, :] + C_e @ W_null[:, 1:-1].T + S_null_e * W_null[:, -1][None, :]
            pn_e = _sigm(eta_null + delta_b0)
            nll = ll0 - logloss_batch(ye, pn_e)
            nauc = fast_auc_batch(ye, pn_e) - auc0
            k_ll = int((nll >= obs_dll).sum())
            k_auc = int((nauc >= obs_dauc).sum())
            pll = float((1 + k_ll) / (1 + B))
            pauc = float((1 + k_auc) / (1 + B))
            _, cp_ll_hi = clopper_pearson_ci(k_ll, B)
            _, cp_auc_hi = clopper_pearson_ci(k_auc, B)
            rows_by_null[nm].append(
                {
                    "panel_id": pid,
                    "n_genes_total": len(panels[pid]),
                    "n_genes_mapped": len(t_idx),
                    "deconv_method": deconv_method,
                    "null_design": nm,
                    "B": B,
                    "standalone_ext_auc": standalone_ext_auc,
                    "abs_corr_1d_comp": abs_corr_1d,
                    "base_auc": auc0,
                    "obs_dll": obs_dll,
                    "obs_dll_raw": obs_dll_raw,
                    "ci_lo_dll": ci_lo_dll,
                    "ci_hi_dll": ci_hi_dll,
                    "null_med_dll": float(np.median(nll)),
                    "null_sd_dll": float(np.std(nll, ddof=1)),
                    "null_p95_dll": float(np.quantile(nll, 0.95)),
                    "k_dll": k_ll,
                    "p_dll": pll,
                    "cp_hi_dll": cp_ll_hi,
                    "obs_dauc": obs_dauc,
                    "ci_lo_dauc": ci_lo_dauc,
                    "ci_hi_dauc": ci_hi_dauc,
                    "null_med_dauc": float(np.median(nauc)),
                    "null_sd_dauc": float(np.std(nauc, ddof=1)),
                    "null_p95_dauc": float(np.quantile(nauc, 0.95)),
                    "k_dauc": k_auc,
                    "p_dauc": pauc,
                    "cp_hi_dauc": cp_auc_hi,
                }
            )

    all_rows: list[dict[str, Any]] = []
    for nm, tmp in rows_by_null.items():
        q_ll = bh_fdr([r["p_dll"] for r in tmp])
        q_auc = bh_fdr([r["p_dauc"] for r in tmp])
        for row, ql, qa in zip(tmp, q_ll, q_auc):
            row["q_dll"] = float(ql)
            row["q_dauc"] = float(qa)
            ci_ok_ll = bool(np.isfinite(row["ci_lo_dll"]) and row["ci_lo_dll"] > 0.0)
            ci_ok_auc = bool(np.isfinite(row["ci_lo_dauc"]) and row["ci_lo_dauc"] > 0.0)
            row["positive_primary"] = bool((ql < 0.05) and ci_ok_ll and (row["obs_dll"] > row["null_p95_dll"]))
            row["positive_secondary_dauc"] = bool((qa < 0.05) and ci_ok_auc and (row["obs_dauc"] > row["null_p95_dauc"]))
            all_rows.append(row)
    return pd.DataFrame(all_rows)
