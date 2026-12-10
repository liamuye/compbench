"""Module 3A: Multi-Evaluator Incremental Modeling Engine.

Provides three fair, consistent incremental model families evaluated identically on
observed signatures and matched random controls:
  1. equal_weight_l2: Equal-weighted signed panel score + L2 logistic regression (batched Newton-IRLS)
  2. multivariate_l2: Joint gene-level L2 logistic regression [baseline, gene_1..gene_m] (batched tensor Newton-IRLS)
  3. random_forest: Regularized RandomForestClassifier [baseline, gene_1..gene_m] vs [baseline]
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from .stats import EPS


def fit_logistic(F: np.ndarray, y: np.ndarray, lam: float = 1.0, max_iter: int = 50) -> np.ndarray:
    F_arr = np.asarray(F, dtype=np.float64)
    if F_arr.ndim == 1:
        F_arr = F_arr[:, None]
    n, p = F_arr.shape
    Xd = np.column_stack([np.ones(n), F_arr])
    b = np.zeros(p + 1, dtype=np.float64)
    ym = float(np.mean(y))
    b[0] = np.log(max(ym, EPS) / max(1.0 - ym, EPS))
    for _ in range(max_iter):
        z = np.clip(Xd @ b, -30.0, 30.0)
        pr = 1.0 / (1.0 + np.exp(-z))
        w = np.clip(pr * (1.0 - pr), 1e-6, None)
        A = Xd.T @ (Xd * w[:, None]) + 2.0 * lam * np.eye(p + 1)
        A[0, 0] -= 2.0 * lam
        g = Xd.T @ (y - pr) - 2.0 * lam * np.r_[0.0, b[1:]]
        try:
            step = np.linalg.solve(A, g)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(A + 1e-6 * np.eye(p + 1), g, rcond=None)[0]
        if not np.all(np.isfinite(step)):
            break
        b += step
        if np.max(np.abs(step)) < 1e-8:
            break
    return b


def predict_logistic(b: np.ndarray, F: np.ndarray) -> np.ndarray:
    F_arr = np.asarray(F, dtype=np.float64)
    if F_arr.ndim == 1:
        F_arr = F_arr[:, None]
    z = np.clip(np.column_stack([np.ones(len(F_arr)), F_arr]) @ b, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def orthogonalize_against_baseline(
    B_tr: np.ndarray,
    B_te: np.ndarray,
    F_tr: np.ndarray,
    F_te: np.ndarray,
    std_floor: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray]:
    """Residualize candidate features F against [1, B_tr] within the training fold and z-standardize.

    Eliminates fixed-lambda L2 penalty sharing between baseline covariates and collinear candidate
    features on near-separable cohorts. Supports 1D (N,), 2D (N, P), and 3D (B, N, m) arrays.
    Purely collinear columns (residual SD < std_floor) are mapped to exact zeros.
    """
    Btr = np.asarray(B_tr, dtype=np.float64)
    Bte = np.asarray(B_te, dtype=np.float64)
    if Btr.ndim == 1:
        Btr = Btr[:, None]
        Bte = Bte[:, None]
    if Btr.shape[1] == 0:
        return np.asarray(F_tr, dtype=np.float64), np.asarray(F_te, dtype=np.float64)

    Xb_tr = np.column_stack([np.ones(Btr.shape[0], dtype=np.float64), Btr])
    Xb_te = np.column_stack([np.ones(Bte.shape[0], dtype=np.float64), Bte])
    Ftr = np.asarray(F_tr, dtype=np.float64)
    Fte = np.asarray(F_te, dtype=np.float64)

    if Ftr.ndim == 1:
        gamma = np.linalg.lstsq(Xb_tr, Ftr, rcond=None)[0]
        r_tr = Ftr - Xb_tr @ gamma
        r_te = Fte - Xb_te @ gamma
        sd = float(np.std(r_tr, ddof=1))
        if not np.isfinite(sd) or sd < std_floor:
            return np.zeros_like(r_tr), np.zeros_like(r_te)
        return r_tr / sd, r_te / sd

    if Ftr.ndim == 2:
        gamma = np.linalg.lstsq(Xb_tr, Ftr, rcond=None)[0]
        r_tr = Ftr - Xb_tr @ gamma
        r_te = Fte - Xb_te @ gamma
        sd = r_tr.std(axis=0, ddof=1)
        zero_mask = (~np.isfinite(sd)) | (sd < std_floor)
        safe_sd = np.where(zero_mask, 1.0, sd)
        out_tr = r_tr / safe_sd[None, :]
        out_te = r_te / safe_sd[None, :]
        if np.any(zero_mask):
            out_tr[:, zero_mask] = 0.0
            out_te[:, zero_mask] = 0.0
        return out_tr, out_te

    if Ftr.ndim == 3:
        nb, n_tr, m = Ftr.shape
        n_te = Fte.shape[1]
        flat_tr = np.transpose(Ftr, (1, 0, 2)).reshape(n_tr, nb * m)
        flat_te = np.transpose(Fte, (1, 0, 2)).reshape(n_te, nb * m)
        o_tr, o_te = orthogonalize_against_baseline(Btr, Bte, flat_tr, flat_te, std_floor=std_floor)
        return (
            np.transpose(o_tr.reshape(n_tr, nb, m), (1, 0, 2)),
            np.transpose(o_te.reshape(n_te, nb, m), (1, 0, 2)),
        )

    raise ValueError(f"Unsupported feature rank {Ftr.ndim}; expected 1D, 2D, or 3D.")


def fit_logistic_batch(
    B_mat: np.ndarray,
    S: np.ndarray,
    y: np.ndarray,
    lam: float = 1.0,
    max_iter: int = 50,
    tol: float = 1e-8,
) -> np.ndarray:
    """Vectorized L2 logistic regression adding 1 scalar score column S[:, b] to shared baseline B_mat."""
    B_arr = np.asarray(B_mat, dtype=np.float64)
    if B_arr.ndim == 1:
        B_arr = B_arr[:, None]
    S_arr = np.asarray(S, dtype=np.float64)
    n, q = B_arr.shape
    nb = S_arr.shape[1]
    Xb = np.column_stack([np.ones(n), B_arr]) if q > 0 else np.ones((n, 1), dtype=np.float64)
    k = q + 1
    Xb2 = (Xb[:, :, None] * Xb[:, None, :]).reshape(n, k * k)
    coef = np.zeros((nb, k + 1), dtype=np.float64)
    ym = float(np.mean(y))
    coef[:, 0] = np.log(max(ym, EPS) / max(1.0 - ym, EPS))
    XbT = Xb.T
    idx = np.arange(1, k + 1)
    active = np.ones(nb, dtype=bool)

    for _ in range(max_iter):
        base_eta = B_arr @ coef[:, 1:k].T if q > 0 else 0.0
        eta = np.clip(coef[:, 0][None, :] + base_eta + S_arr * coef[:, k][None, :], -30.0, 30.0)
        pr = 1.0 / (1.0 + np.exp(-eta))
        w = np.clip(pr * (1.0 - pr), 1e-6, None)
        r = y[:, None] - pr
        wS = w * S_arr
        A_bb = (Xb2.T @ w).reshape(k, k, nb).transpose(2, 0, 1)
        A_bs = np.empty((nb, k), dtype=np.float64)
        for j in range(k):
            A_bs[:, j] = (wS * Xb[:, j][:, None]).sum(axis=0)
        A_ss = (wS * S_arr).sum(axis=0)
        A = np.empty((nb, k + 1, k + 1), dtype=np.float64)
        A[:, :k, :k] = A_bb
        A[:, :k, k] = A_bs
        A[:, k, :k] = A_bs
        A[:, k, k] = A_ss
        A[:, idx, idx] += 2.0 * lam
        g = np.column_stack([(XbT @ r).T, (S_arr * r).sum(axis=0)])
        g[:, 1:] -= 2.0 * lam * coef[:, 1:]
        try:
            step = np.linalg.solve(A, g[..., None])[..., 0]
        except np.linalg.LinAlgError:
            step = np.array([np.linalg.lstsq(A[b] + 1e-6 * np.eye(k + 1), g[b], rcond=None)[0] for b in range(nb)])
        finite_ok = active & np.all(np.isfinite(step), axis=1)
        if not np.any(finite_ok):
            break
        coef[finite_ok] += step[finite_ok]
        max_step = np.max(np.abs(step[finite_ok]), axis=1)
        active &= finite_ok
        active[finite_ok] &= max_step >= tol
        if not np.any(active):
            break
    return coef


def predict_logistic_batch(coef: np.ndarray, B_mat: np.ndarray, S: np.ndarray) -> np.ndarray:
    B_arr = np.asarray(B_mat, dtype=np.float64)
    if B_arr.ndim == 1:
        B_arr = B_arr[:, None]
    q = B_arr.shape[1]
    k = q + 1
    base_eta = B_arr @ coef[:, 1:k].T if q > 0 else 0.0
    eta = np.clip(coef[:, 0][None, :] + base_eta + S * coef[:, k][None, :], -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-eta))


def fit_multivariate_logistic_batch(
    B_mat: np.ndarray,
    G_batch: np.ndarray,
    y: np.ndarray,
    lam: float = 1.0,
    max_iter: int = 50,
    tol: float = 1e-8,
    chunk_size: int = 128,
) -> np.ndarray:
    """Vectorized gene-level multivariate L2 logistic regression across B panels simultaneously.

    Parameters
    ----------
    B_mat : ndarray (N, q)
    G_batch : ndarray (B, N, m) - individual standardized panel gene matrices for B panels
    y : ndarray (N,)
    Returns coef of shape (B, 1 + q + m).
    """
    B_arr = np.asarray(B_mat, dtype=np.float64)
    if B_arr.ndim == 1:
        B_arr = B_arr[:, None]
    G_arr = np.asarray(G_batch, dtype=np.float64)
    n, q = B_arr.shape
    nb, _, m = G_arr.shape
    p_tot = 1 + q + m
    Xb = np.column_stack([np.ones(n), B_arr]) if q > 0 else np.ones((n, 1), dtype=np.float64)
    ym = float(np.mean(y))
    init_b0 = np.log(max(ym, EPS) / max(1.0 - ym, EPS))
    y_f = np.asarray(y, dtype=np.float64)
    diag_idx = np.arange(1, p_tot)

    coefs_out = np.zeros((nb, p_tot), dtype=np.float64)
    for start in range(0, nb, chunk_size):
        end = min(start + chunk_size, nb)
        bc = end - start
        X_chunk = np.empty((bc, n, p_tot), dtype=np.float64)
        X_chunk[:, :, : 1 + q] = Xb[None, :, :]
        X_chunk[:, :, 1 + q :] = G_arr[start:end]

        coef = np.zeros((bc, p_tot), dtype=np.float64)
        coef[:, 0] = init_b0
        active = np.ones(bc, dtype=bool)
        for _ in range(max_iter):
            eta = np.clip((X_chunk @ coef[..., None])[..., 0], -30.0, 30.0)
            pr = 1.0 / (1.0 + np.exp(-eta))
            w = np.clip(pr * (1.0 - pr), 1e-6, None)
            r = y_f[None, :] - pr
            Xw = X_chunk * w[:, :, None]
            A = np.matmul(Xw.transpose(0, 2, 1), X_chunk)
            A[:, diag_idx, diag_idx] += 2.0 * lam
            g = np.matmul(X_chunk.transpose(0, 2, 1), r[..., None])[..., 0]
            g[:, 1:] -= 2.0 * lam * coef[:, 1:]
            try:
                step = np.linalg.solve(A, g[..., None])[..., 0]
            except np.linalg.LinAlgError:
                step = np.array(
                    [np.linalg.lstsq(A[i] + 1e-6 * np.eye(p_tot), g[i], rcond=None)[0] for i in range(bc)]
                )
            finite_ok = active & np.all(np.isfinite(step), axis=1)
            if not np.any(finite_ok):
                break
            coef[finite_ok] += step[finite_ok]
            max_step = np.max(np.abs(step[finite_ok]), axis=1)
            active &= finite_ok
            active[finite_ok] &= max_step >= tol
            if not np.any(active):
                break
        coefs_out[start:end] = coef
    return coefs_out


def predict_multivariate_logistic_batch(
    coefs: np.ndarray,
    B_mat: np.ndarray,
    G_batch: np.ndarray,
) -> np.ndarray:
    """Predict probabilities (N, B) from multivariate L2 logistic regression coefficients."""
    B_arr = np.asarray(B_mat, dtype=np.float64)
    if B_arr.ndim == 1:
        B_arr = B_arr[:, None]
    n, q = B_arr.shape
    Xb = np.column_stack([np.ones(n), B_arr]) if q > 0 else np.ones((n, 1), dtype=np.float64)
    base_eta = Xb @ coefs[:, : 1 + q].T  # (N, B)
    gene_eta = np.matmul(G_batch, coefs[:, 1 + q :, None])[..., 0].T  # (N, B)
    eta = np.clip(base_eta + gene_eta, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-eta))


def fit_predict_rf_single(
    F_tr: np.ndarray,
    y_tr: np.ndarray,
    F_te: np.ndarray,
    seed: int = 42,
    n_estimators: int = 100,
    max_depth: int = 4,
    min_samples_leaf: int = 5,
    n_jobs: int = 1,
) -> np.ndarray:
    """Fit regularized RandomForestClassifier and return class-1 probabilities."""
    clf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        random_state=seed,
        n_jobs=n_jobs,
    )
    clf.fit(F_tr, y_tr)
    probs = clf.predict_proba(F_te)
    if probs.shape[1] == 2:
        return probs[:, 1]
    # Edge case: single class in training fold
    cls = int(clf.classes_[0])
    return np.full(len(F_te), 1.0 - EPS if cls == 1 else EPS, dtype=np.float64)
