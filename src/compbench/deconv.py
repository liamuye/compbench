"""Module 2: Multi-Algorithm Single-Cell Composition Baselines & Deconvolution.

Supports:
  - marker_proxy: Blind single-cell compartment marker z-score averages (1D PC1 and multi-D)
  - nnls: Row-weighted non-negative least squares deconvolution from linear-scale single-cell CP10K signature matrices
  - nu_svr: CIBERSORT-style linear nu-SVR deconvolution (global signature standardization + linear-space scaled RMSE selection)
  - external: User-provided external deconvolution proportion tables (e.g., MuSiC, BayesPrism, CIBERSORTx)
  - build_signature_matrix_from_h5ad: Memory-safe backed/chunked CP10K signature matrix & marker builder from .h5ad
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import nnls
from sklearn.exceptions import ConvergenceWarning
from sklearn.svm import NuSVR

_HOUSEKEEPING_RE = re.compile(r"^(?:RPS\d|RPL\d|RPLP\d|MT-|FAU$|UBA52$)", re.IGNORECASE)


def build_signature_matrix_from_h5ad(
    h5ad_path: str | Path,
    celltype_col: str,
    gene_col: str | None = None,
    layer: str | None = None,
    compartment_map: dict[str, str] | None = None,
    allowed_genes: set[str] | None = None,
    top_n_markers: int = 30,
    min_log2fc: float = 1.0,
    min_det_frac: float = 0.25,
    min_det_diff: float = 0.10,
    is_log1p: bool | None = None,
    exclude_housekeeping: bool = True,
    chunk_size: int = 5000,
) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Build a linear-scale CP10K (counts per 10,000 UMIs) signature matrix and mutually exclusive markers from an .h5ad file.

    Uses backed='r' chunked iteration so multi-GB atlases (e.g., >100k cells) never OOM.
    Note: when `is_log1p=None`, auto-detection assumes natural-log `log1p` normalized counts
    (not log2) when fractional values with max < 25 are detected.
    When `exclude_housekeeping=True` (default), ribosomal (`RPS*`/`RPL*`/`RPLP*`), mitochondrial (`MT-*`),
    and ubiquitin-ribosomal fusion (`FAU`, `UBA52`) genes are excluded from selected compartment markers
    while still retained in the full CP10K signature matrix.
    """
    try:
        import anndata as ad
    except ImportError as exc:
        raise ImportError("Install optional dependency `anndata` (pip install compbench[scrna]) to read .h5ad.") from exc

    adata = ad.read_h5ad(str(h5ad_path), backed="r")
    try:
        if celltype_col not in adata.obs.columns:
            raise ValueError(f"Column '{celltype_col}' not found in adata.obs: {list(adata.obs.columns)}")
        raw_ct = adata.obs[celltype_col].astype(str).to_numpy()
        if compartment_map is not None:
            cts = np.array([compartment_map.get(c, "unassigned") for c in raw_ct], dtype=object)
        else:
            cts = raw_ct

        keep_cell_mask = (cts != "unassigned") & (cts != "nan") & (cts != "None")
        compartments = sorted(set(cts[keep_cell_mask]))
        if len(compartments) < 2:
            raise ValueError(f"Need >= 2 valid compartments, found: {compartments}")

        if gene_col and gene_col in adata.var.columns:
            gene_names = adata.var[gene_col].astype(str).to_numpy()
        else:
            gene_names = adata.var_names.astype(str).to_numpy()

        # Deduplicate gene symbols by keeping first occurrence, optionally filter to allowed_genes
        seen: set[str] = set()
        gene_indices: list[int] = []
        clean_genes: list[str] = []
        for idx, g in enumerate(gene_names):
            if g in seen:
                continue
            if allowed_genes is not None and g not in allowed_genes:
                continue
            seen.add(g)
            gene_indices.append(idx)
            clean_genes.append(g)
        gene_idx_arr = np.asarray(gene_indices, dtype=np.int64)
        n_genes = len(clean_genes)

        # Auto-detect log1p vs raw counts on first 500 cells if is_log1p is None
        mat_source = adata.layers[layer] if layer else adata.X
        probe_block = mat_source[: min(500, adata.n_obs)]
        if sparse.issparse(probe_block):
            probe_vals = probe_block.data
        else:
            probe_vals = np.asarray(probe_block).ravel()
        if is_log1p is None:
            max_v = float(np.nanmax(probe_vals)) if probe_vals.size else 0.0
            has_frac = bool(np.any(np.abs(probe_vals - np.round(probe_vals)) > 1e-4)) if probe_vals.size else False
            is_log1p_eff = (max_v < 25.0) and has_frac
        else:
            is_log1p_eff = bool(is_log1p)

        comp_to_idx = {c: i for i, c in enumerate(compartments)}
        n_comp = len(compartments)
        sum_cpm = np.zeros((n_comp, n_genes), dtype=np.float64)
        det_cnt = np.zeros((n_comp, n_genes), dtype=np.float64)
        cell_cnt = np.zeros(n_comp, dtype=np.float64)

        n_obs = adata.n_obs
        for start in range(0, n_obs, chunk_size):
            end = min(start + chunk_size, n_obs)
            chunk_mask = keep_cell_mask[start:end]
            if not np.any(chunk_mask):
                continue
            block = mat_source[start:end]
            if sparse.issparse(block):
                block = block.tocsr()[chunk_mask]
                if is_log1p_eff:
                    block = block.copy()
                    block.data = np.expm1(np.clip(block.data, 0.0, 20.0))
                row_sums = np.asarray(block.sum(axis=1)).ravel()
                row_sums = np.where(row_sums <= 0, 1.0, row_sums)
                scale = 1e4 / row_sums
                block = sparse.diags(scale) @ block
                block_sub = block[:, gene_idx_arr]
                ct_chunk = cts[start:end][chunk_mask]
                for c_name, ci in comp_to_idx.items():
                    sel = np.where(ct_chunk == c_name)[0]
                    if sel.size == 0:
                        continue
                    sub_c = block_sub[sel]
                    sum_cpm[ci] += np.asarray(sub_c.sum(axis=0)).ravel()
                    det_cnt[ci] += np.asarray((sub_c > 0).sum(axis=0)).ravel()
                    cell_cnt[ci] += sel.size
            else:
                arr = np.asarray(block, dtype=np.float64)[chunk_mask]
                if is_log1p_eff:
                    arr = np.expm1(np.clip(arr, 0.0, 20.0))
                row_sums = arr.sum(axis=1, keepdims=True)
                row_sums = np.where(row_sums <= 0, 1.0, row_sums)
                arr = (arr / row_sums) * 1e4
                arr_sub = arr[:, gene_idx_arr]
                ct_chunk = cts[start:end][chunk_mask]
                for c_name, ci in comp_to_idx.items():
                    sel = ct_chunk == c_name
                    if not np.any(sel):
                        continue
                    sub_c = arr_sub[sel]
                    sum_cpm[ci] += sub_c.sum(axis=0)
                    det_cnt[ci] += (sub_c > 0).sum(axis=0)
                    cell_cnt[ci] += int(sel.sum())

        mean_cpm = sum_cpm / np.maximum(cell_cnt[:, None], 1.0)
        det_frac = det_cnt / np.maximum(cell_cnt[:, None], 1.0)
        tot_cells = float(cell_cnt.sum())

        # Select mutually exclusive top_n_markers per compartment using log2FC and detection diff
        markers: dict[str, list[str]] = {c: [] for c in compartments}
        candidates: list[tuple[float, str, str]] = []
        hk_mask = np.array(
            [bool(_HOUSEKEEPING_RE.match(g)) if exclude_housekeeping else False for g in clean_genes],
            dtype=bool,
        )
        for ci, c_name in enumerate(compartments):
            other_cells = max(tot_cells - cell_cnt[ci], 1.0)
            other_mean = (sum_cpm.sum(axis=0) - sum_cpm[ci]) / other_cells
            other_det = (det_cnt.sum(axis=0) - det_cnt[ci]) / other_cells
            lfc = np.log2((mean_cpm[ci] + 0.1) / (other_mean + 0.1))
            ddiff = det_frac[ci] - other_det
            ok = (~hk_mask) & (lfc >= min_log2fc) & (det_frac[ci] >= min_det_frac) & (ddiff >= min_det_diff)
            for gi in np.where(ok)[0]:
                score = float(lfc[gi] * (0.5 + ddiff[gi]))
                candidates.append((score, c_name, clean_genes[gi]))

        candidates.sort(key=lambda x: x[0], reverse=True)
        assigned: set[str] = set()
        for _, c_name, g_sym in candidates:
            if g_sym in assigned or len(markers[c_name]) >= top_n_markers:
                continue
            markers[c_name].append(g_sym)
            assigned.add(g_sym)

        # Fallback fill if any compartment had fewer than top_n_markers under strict thresholds
        for ci, c_name in enumerate(compartments):
            if len(markers[c_name]) < top_n_markers:
                other_cells = max(tot_cells - cell_cnt[ci], 1.0)
                other_mean = (sum_cpm.sum(axis=0) - sum_cpm[ci]) / other_cells
                lfc = np.log2((mean_cpm[ci] + 0.1) / (other_mean + 0.1))
                for gi in np.argsort(lfc)[::-1]:
                    if hk_mask[gi]:
                        continue
                    g_sym = clean_genes[gi]
                    if g_sym not in assigned:
                        markers[c_name].append(g_sym)
                        assigned.add(g_sym)
                        if len(markers[c_name]) >= top_n_markers:
                            break

        sig_df = pd.DataFrame(mean_cpm.T, index=clean_genes, columns=compartments)
        return sig_df, markers
    finally:
        if hasattr(adata, "file") and adata.file.is_open:
            adata.file.close()


def _to_linear(X: np.ndarray, bulk_is_log2: bool) -> np.ndarray:
    if not bulk_is_log2:
        return np.clip(X, 0.0, None)
    # If matrix is centered/normalized with negative log2 values (e.g., GSE13355), warn and apply 2**X
    if float(np.nanmin(X)) < -0.05:
        warnings.warn(
            "Negative log2 bulk values detected (likely gene-centered intensities); 2**X yields "
            "relative fold changes rather than absolute linear abundances. Prefer method='marker_proxy' "
            "or uncentered expression intensities for linear mixture deconvolution.",
            UserWarning,
            stacklevel=3,
        )
        return np.power(2.0, np.clip(X, -10.0, 30.0))
    return np.clip(np.power(2.0, np.clip(X, -5.0, 30.0)) - 1.0, 0.0, None)


def _solve_nu_svr_sample(
    S_std: np.ndarray,
    y_std: np.ndarray,
    S_lin: np.ndarray,
    y_lin: np.ndarray,
    S_w: np.ndarray,
    y_w: np.ndarray,
    nu_grid: tuple[float, ...],
) -> tuple[np.ndarray, bool, bool]:
    S_safe = np.clip(np.nan_to_num(S_std, nan=0.0, posinf=10.0, neginf=-10.0), -10.0, 10.0)
    y_safe = np.clip(np.nan_to_num(y_std, nan=0.0, posinf=10.0, neginf=-10.0), -10.0, 10.0)
    best_rmse = np.inf
    best_w = None
    had_conv_warn = False
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        for nu in nu_grid:
            try:
                model = NuSVR(kernel="linear", nu=float(nu), C=1.0, max_iter=10000)
                model.fit(S_safe, y_safe)
                w = np.clip(model.coef_.ravel(), 0.0, None)
                if not np.all(np.isfinite(w)):
                    continue
                s = float(w.sum())
                if s <= 1e-12:
                    continue
                w = w / s
                # Select optimal nu by true linear-space scale-aligned RMSE: min ||y_lin - alpha * (S_lin @ w)||_2
                pred_lin = S_lin @ w
                denom = float(np.dot(pred_lin, pred_lin))
                alpha = max(float(np.dot(y_lin, pred_lin) / denom), 0.0) if denom > 1e-12 else 1.0
                rmse = float(np.sqrt(np.mean((y_lin - alpha * pred_lin) ** 2)))
                if np.isfinite(rmse) and rmse < best_rmse:
                    best_rmse = rmse
                    best_w = w
            except ValueError:
                continue
        had_conv_warn = any(issubclass(w_item.category, ConvergenceWarning) for w_item in caught)
    fell_back = False
    if best_w is None:
        # Rare numerical fallback to row-weighted NNLS on linear coordinates
        fell_back = True
        w, _ = nnls(S_w, y_w)
        s = float(w.sum())
        best_w = w / s if s > 1e-12 else np.full(S_lin.shape[1], 1.0 / S_lin.shape[1])
    return best_w, fell_back, had_conv_warn


def estimate_composition(
    X_bulk: np.ndarray,
    gene_names: list[str],
    method: str = "marker_proxy",
    ref_markers: dict[str, list[str]] | None = None,
    sig_matrix: pd.DataFrame | None = None,
    external_proportions: pd.DataFrame | np.ndarray | None = None,
    exclude_genes: set[str] | None = None,
    bulk_is_log2: bool = True,
    fit_indices: np.ndarray | None = None,
    nu_grid: tuple[float, ...] = (0.25, 0.5, 0.75),
    max_sig_genes: int = 500,
) -> tuple[np.ndarray, list[str]]:
    """Estimate cellular composition features (N x K) for bulk transcriptomes.

    Parameters
    ----------
    method : {"marker_proxy", "nnls", "nu_svr", "external", "none"}
    exclude_genes : set[str], optional
        Target-panel gene symbols dynamically excluded by exact symbol match to prevent circularity
        (canonicalize HGNC symbols upstream prior to auditing).
    fit_indices : ndarray, optional
        Training sample indices used for z-standardization in marker_proxy mode.
    max_sig_genes : int, default 500
        Maximum informative signature genes retained for `nnls`/`nu_svr` via across-compartment spread.
    """
    X = np.asarray(X_bulk, dtype=np.float64)
    excl = {str(g).strip() for g in (exclude_genes or set())}
    g2i = {str(g).strip(): i for i, g in enumerate(gene_names)}

    if method == "none":
        return np.empty((X.shape[0], 0), dtype=np.float64), []

    if method == "external":
        if external_proportions is None:
            raise ValueError("method='external' requires external_proportions.")
        if isinstance(external_proportions, pd.DataFrame):
            return external_proportions.to_numpy(dtype=np.float64), list(external_proportions.columns)
        arr = np.asarray(external_proportions, dtype=np.float64)
        return arr, [f"comp_{k}" for k in range(arr.shape[1])]

    if method == "marker_proxy":
        if not ref_markers:
            raise ValueError("method='marker_proxy' requires ref_markers.")
        idx_fit = fit_indices if fit_indices is not None else np.arange(X.shape[0])
        mu = X[idx_fit].mean(axis=0)
        sd = X[idx_fit].std(axis=0, ddof=1)
        sd = np.where(~np.isfinite(sd) | (sd < 1e-8), 1.0, sd)
        Z = (X - mu) / sd
        comp_names = list(ref_markers.keys())
        cols = []
        for comp in comp_names:
            cidx = [g2i[str(g).strip()] for g in ref_markers[comp] if str(g).strip() in g2i and str(g).strip() not in excl]
            if not cidx:
                raise ValueError(f"No usable marker genes remaining for compartment '{comp}' after exclusion.")
            cols.append(Z[:, cidx].mean(axis=1))
        return np.column_stack(cols), comp_names

    if method in ("nnls", "nu_svr"):
        if sig_matrix is None:
            raise ValueError(f"method='{method}' requires sig_matrix (genes x compartments DataFrame).")
        comp_names = list(sig_matrix.columns)
        # Use full signature matrix decoupled from marker_proxy lists, enforcing target-gene exclusion unconditionally
        cand_genes = [g for g in sig_matrix.index if str(g).strip() in g2i and str(g).strip() not in excl]
        if len(cand_genes) < len(comp_names):
            raise ValueError(
                f"Insufficient non-target genes ({len(cand_genes)}) remaining in signature matrix "
                f"for '{method}' deconvolution after excluding target panel genes (need >= {len(comp_names)})."
            )

        S_df = sig_matrix.loc[cand_genes]
        if len(S_df) > max_sig_genes:
            # Keep genes with highest across-compartment dispersion relative to mean expression
            spread = S_df.std(axis=1) / (S_df.mean(axis=1) + 1.0)
            S_df = S_df.loc[spread.nlargest(max_sig_genes).index]
            cand_genes = list(S_df.index)

        S = np.clip(S_df.to_numpy(dtype=np.float64), 0.0, None)
        b_idx = np.asarray([g2i[str(g).strip()] for g in cand_genes], dtype=np.int64)
        Y_lin = _to_linear(X[:, b_idx], bulk_is_log2=bulk_is_log2)
        N, K = Y_lin.shape[0], S.shape[1]
        props = np.zeros((N, K), dtype=np.float64)

        # Dampened inverse-mean row weights preserve exact linear mixtures (w_g * y = (w_g * S) @ p)
        # while preventing a handful of ultra-abundant immunoglobulin genes from monopolizing L2 energy.
        row_mean = S.mean(axis=1)
        pos_rm = row_mean[row_mean > 0.0]
        damp = float(np.median(pos_rm)) if pos_rm.size else 1.0
        gene_w = 1.0 / (row_mean + max(damp, 1e-8))
        S_w = S * gene_w[:, None]
        Y_w = Y_lin * gene_w[None, :]

        if method == "nnls":
            for i in range(N):
                w, _ = nnls(S_w, Y_w[i])
                s = float(w.sum())
                props[i] = w / s if s > 1e-12 else np.full(K, 1.0 / K)
            return props, comp_names

        # method == "nu_svr" (CIBERSORT-style Newman et al. 2015)
        # Global z-standardization of the signature matrix S and per-sample z-standardization of bulk mixtures
        S_gmu = float(S.mean())
        S_gsd = float(S.std(ddof=1))
        if not np.isfinite(S_gsd) or S_gsd < 1e-8:
            S_gsd = 1.0
        S_std = (S - S_gmu) / S_gsd
        n_fallback = 0
        n_conv_warn = 0
        for i in range(N):
            yi = Y_lin[i]
            ymu = float(yi.mean())
            ysd = float(yi.std(ddof=1))
            if not np.isfinite(ysd) or ysd < 1e-8:
                props[i] = np.full(K, 1.0 / K)
                n_fallback += 1
                continue
            y_std = (yi - ymu) / ysd
            w_i, fell_back, had_cw = _solve_nu_svr_sample(
                S_std, y_std, S, yi, S_w, Y_w[i], nu_grid=nu_grid
            )
            props[i] = w_i
            if fell_back:
                n_fallback += 1
            if had_cw:
                n_conv_warn += 1
        if n_fallback > 0:
            warnings.warn(
                f"nu_svr fell back to row-weighted NNLS/uniform on {n_fallback}/{N} samples "
                f"({n_conv_warn}/{N} hit max_iter ConvergenceWarning).",
                UserWarning,
                stacklevel=2,
            )
        return props, comp_names

    raise ValueError(f"Unknown composition method: '{method}'. Expected marker_proxy, nnls, nu_svr, external, or none.")
