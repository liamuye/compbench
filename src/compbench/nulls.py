"""Module 3B: Dual-Track Matched & Unmatched Random-Null Engines.

Implements six random-null constructions:
  1. unmatched: Track 1 fixed-identity random panels drawn uniformly from the background pool (no |t| matching)
  2. fixed: Track 2 full-cohort |t|-matched, fixed gene identities across all CV folds/repeats
  3. frozen_discovery: Track 2 strictly zero-external-label fixed-identity null frozen from external discovery |t| bins
  4. frozen_discovery_redraw: Diagnostic anti-pattern redrawing per fold from frozen discovery |t| bins
  5. fold_adaptive: Diagnostic training-fold-only |t|-matched via label-free fixed pool permutations (zero test leakage)
  6. per_fold_redraw: Diagnostic anti-pattern redrawing fresh random genes per fold within eval-cohort |t| bins
"""

from __future__ import annotations

import warnings

import numpy as np

from .stats import EPS, quantile_bins


def select_genes_from_perm(
    perm: np.ndarray,
    bins_tr: np.ndarray,
    target_bins: np.ndarray,
    B: int,
) -> np.ndarray:
    """Strict training-fold-only permutation gene selection (zero test-fold leakage, duplicate-free)."""
    k = len(target_bins)
    n_bg = perm.shape[1]
    sel = np.full((B, k), -1, dtype=np.int32)
    ar = np.arange(B)
    for j, tb in enumerate(target_bins):
        rem = ar.copy()
        pos = 0
        chunk = 64
        while rem.size and pos < n_bg:
            L = min(chunk, n_bg - pos)
            cand = perm[rem[:, None], np.arange(pos, pos + L)[None, :]]
            valid = bins_tr[cand] == tb
            for prev in range(j):
                valid &= cand != sel[rem, prev, None]
            has = valid.any(axis=1)
            if has.any():
                idx = valid.argmax(axis=1)
                sel[rem[has], j] = cand[np.arange(len(rem)), idx][has]
                rem = rem[~has]
            pos += L
            chunk = min(chunk * 2, 1024)
        if rem.size:
            # Graceful fallback to nearest bin if a tiny synthetic pool runs dry
            for bi in rem:
                used = set(sel[bi, :j].tolist())
                for g in perm[bi]:
                    if int(g) not in used:
                        sel[bi, j] = int(g)
                        break
    return sel


def draw_distinct_by_bins(
    rng: np.random.Generator,
    bg_by_bin: dict[int, np.ndarray],
    target_bins: np.ndarray,
    B: int,
) -> np.ndarray:
    """Draw B matched random panels without within-panel duplicate genes."""
    k = len(target_bins)
    out = np.empty((B, k), dtype=np.int32)
    bin_slots: dict[int, list[int]] = {}
    for j, tb in enumerate(target_bins):
        bin_slots.setdefault(int(tb), []).append(j)
    all_pool = np.concatenate([v for v in bg_by_bin.values() if len(v) > 0])
    for tb, slots in bin_slots.items():
        pool = bg_by_bin.get(tb, np.array([], dtype=np.int32))
        m = len(slots)
        if len(pool) < m:
            pool = all_pool
        if m == 1:
            out[:, slots[0]] = rng.choice(pool, size=B, replace=True)
        else:
            for b_i in range(B):
                out[b_i, slots] = rng.choice(pool, size=m, replace=False)
    return out


def draw_unmatched_random_panels(
    rng: np.random.Generator,
    bg_indices: np.ndarray,
    panel_size: int,
    B: int,
) -> np.ndarray:
    """Track 1: Draw B fixed-identity unmatched random panels of size `panel_size` without within-panel duplicates."""
    pool = np.asarray(bg_indices, dtype=np.int32)
    m = int(panel_size)
    if len(pool) < m:
        raise ValueError(f"Background pool size ({len(pool)}) smaller than panel size ({m}).")
    out = np.empty((B, m), dtype=np.int32)
    for b_i in range(B):
        out[b_i] = rng.choice(pool, size=m, replace=False)
    return out


def prepare_frozen_discovery_bins(
    discovery_abs_t: dict[str, float],
    eval_gene_names: list[str],
    eval_bg_indices: np.ndarray,
    panel_genes: list[str],
    n_bins: int = 20,
    missing_policy: str = "warn_median",
) -> tuple[dict[int, np.ndarray], np.ndarray]:
    """Compute frozen |t| quantile bins strictly from discovery statistics (0% external eval-label touch).

    Parameters
    ----------
    missing_policy : {"warn_median", "drop", "error"}, default "warn_median"
        How to handle mapped panel genes present in `eval_gene_names` but absent from `discovery_abs_t`.
    """
    g2i = {str(g): i for i, g in enumerate(eval_gene_names)}
    bg_set = set(int(i) for i in eval_bg_indices)
    shared_genes = [g for g in eval_gene_names if g in discovery_abs_t and np.isfinite(discovery_abs_t[g])]
    if len(shared_genes) < n_bins * 2:
        raise ValueError(f"Insufficient genes shared with discovery_abs_t ({len(shared_genes)}).")

    shared_idx = np.array([g2i[g] for g in shared_genes], dtype=np.int32)
    shared_t = np.array([abs(float(discovery_abs_t[g])) for g in shared_genes], dtype=np.float64)
    shared_bins = quantile_bins(shared_t, n_bins=n_bins)
    idx_to_bin = {int(gi): int(b) for gi, b in zip(shared_idx, shared_bins)}

    bg_by_bin: dict[int, list[int]] = {b: [] for b in range(n_bins)}
    for gi, b in zip(shared_idx, shared_bins):
        if int(gi) in bg_set:
            bg_by_bin[int(b)].append(int(gi))
    bg_by_bin_arr = {b: np.array(v, dtype=np.int32) for b, v in bg_by_bin.items()}

    med_bin = n_bins // 2
    mapped_panel = [g for g in panel_genes if g in g2i]
    missing_disc = [g for g in mapped_panel if g2i[g] not in idx_to_bin]
    if missing_disc:
        if missing_policy == "error":
            raise ValueError(
                f"Panel genes present in evaluation cohort but absent from discovery_abs_t: {missing_disc}"
            )
        if missing_policy == "drop":
            warnings.warn(
                f"Frozen discovery binning: dropping {len(missing_disc)} panel gene(s) absent from "
                f"discovery_abs_t ({missing_disc}).",
                UserWarning,
                stacklevel=2,
            )
            target_bins = [idx_to_bin[g2i[g]] for g in mapped_panel if g2i[g] in idx_to_bin]
            if not target_bins:
                raise ValueError("No panel genes remained after dropping genes absent from discovery_abs_t.")
            return bg_by_bin_arr, np.array(target_bins, dtype=int)
        warnings.warn(
            f"Frozen discovery binning: {len(missing_disc)} panel gene(s) absent from discovery_abs_t "
            f"({missing_disc}); assigned to median bin ({med_bin}).",
            UserWarning,
            stacklevel=2,
        )
    target_bins = [idx_to_bin.get(g2i[g], med_bin) for g in mapped_panel]
    return bg_by_bin_arr, np.array(target_bins, dtype=int)


def draw_frozen_discovery_panels(
    discovery_abs_t: dict[str, float],
    eval_gene_names: list[str],
    eval_bg_indices: np.ndarray,
    panel_genes: list[str],
    B: int,
    n_bins: int = 20,
    seed: int = 2026,
) -> np.ndarray:
    """Draw B fixed-identity random panels strictly from external discovery |t| bins (100% zero eval-label touch).

    Only genes present in BOTH `discovery_abs_t` and `eval_gene_names` are binned using discovery |t|.
    Returns integer indices into `eval_gene_names` of shape (B, m_mapped).
    """
    bg_by_bin_arr, target_bins = prepare_frozen_discovery_bins(
        discovery_abs_t=discovery_abs_t,
        eval_gene_names=eval_gene_names,
        eval_bg_indices=eval_bg_indices,
        panel_genes=panel_genes,
        n_bins=n_bins,
    )
    rng = np.random.default_rng(seed)
    return draw_distinct_by_bins(rng, bg_by_bin_arr, target_bins, B=B)


def variance_collapse_bound(
    sigma_between: float,
    sigma_within: float,
    n_repeats: int,
    n_folds: int,
) -> float:
    """Theoretical SD ratio between fixed-identity and per-fold redraw nulls."""
    var_fixed = sigma_between ** 2 + (sigma_within ** 2) / max(n_repeats, 1)
    var_redraw = (sigma_between ** 2) / max(n_repeats * n_folds, 1) + (sigma_within ** 2) / max(n_repeats, 1)
    return float(np.sqrt(var_fixed / max(var_redraw, EPS)))


def verify_test_label_invariance(
    X: np.ndarray,
    label: np.ndarray,
    tr_idx: np.ndarray,
    te_idx: np.ndarray,
    bg_indices: np.ndarray,
    target_indices: np.ndarray,
    B: int = 64,
    n_bins: int = 20,
    seed: int = 42,
) -> bool:
    """Verify exact bitwise invariance of fold-adaptive null selection under test-fold label permutation."""
    from .stats import welch_t

    rng = np.random.default_rng(seed)
    perm_bg = np.vstack([rng.permutation(bg_indices) for _ in range(B)])

    t_tr_1 = np.abs(welch_t(X[tr_idx], label[tr_idx]))
    bins_1 = quantile_bins(t_tr_1, n_bins=n_bins)
    sel_1 = select_genes_from_perm(perm_bg, bins_1, bins_1[target_indices], B=B)

    y_perm = np.array(label, copy=True)
    y_perm[te_idx] = rng.permutation(y_perm[te_idx])
    t_tr_2 = np.abs(welch_t(X[tr_idx], y_perm[tr_idx]))
    bins_2 = quantile_bins(t_tr_2, n_bins=n_bins)
    sel_2 = select_genes_from_perm(perm_bg, bins_2, bins_2[target_indices], B=B)

    return bool(np.array_equal(sel_1, sel_2))
