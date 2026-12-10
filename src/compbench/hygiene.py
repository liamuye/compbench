"""Module 1: Cohort Hygiene & Provenance Auditing.

Detects:
  1. Raw CEL file MD5 duplicates across or within archives
  2. Expression-matrix near-duplicate sample fingerprints (works on both microarrays and RNA-seq)
  3. Batch-to-label confounding and single-class scan/sequencing batches
  4. Multi-biopsy patient clustering structures requiring patient-clustered CV
"""

from __future__ import annotations

import gzip
import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, fisher_exact


def _file_md5(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.md5()
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as fh:
        while True:
            buf = fh.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def check_cel_md5_duplicates(
    dir_a: str | Path,
    dir_b: str | Path | None = None,
) -> dict[str, Any]:
    """Audit raw CEL/CEL.gz files for byte-identical MD5 duplicates within or across directories."""
    pa = Path(dir_a)
    files_a = sorted([f for f in pa.iterdir() if f.is_file() and (".cel" in f.name.lower())])
    hash_a: dict[str, list[str]] = {}
    for f in files_a:
        md5 = _file_md5(f)
        hash_a.setdefault(md5, []).append(f.name)

    pairs: list[dict[str, Any]] = []
    if dir_b is None:
        for md5, names in hash_a.items():
            if len(names) > 1:
                for i in range(len(names)):
                    for j in range(i + 1, len(names)):
                        pairs.append({"file_a": names[i], "file_b": names[j], "md5": md5})
        n_dup_files = sum(len(v) for v in hash_a.values() if len(v) > 1)
        frac = n_dup_files / max(len(files_a), 1)
        status = "FAIL" if pairs else "PASS"
        return {
            "mode": "within_archive",
            "n_files_a": len(files_a),
            "n_duplicate_pairs": len(pairs),
            "duplicate_fraction": float(frac),
            "status": status,
            "pairs": pd.DataFrame(pairs),
        }

    pb = Path(dir_b)
    files_b = sorted([f for f in pb.iterdir() if f.is_file() and (".cel" in f.name.lower())])
    matched_b = 0
    for f in files_b:
        md5 = _file_md5(f)
        if md5 in hash_a:
            matched_b += 1
            for name_a in hash_a[md5]:
                pairs.append({"file_a": name_a, "file_b": f.name, "md5": md5})

    overlap_frac_b = matched_b / max(len(files_b), 1)
    status = "FAIL" if pairs else "PASS"
    return {
        "mode": "cross_archive",
        "n_files_a": len(files_a),
        "n_files_b": len(files_b),
        "n_matched_b": matched_b,
        "overlap_fraction_b": float(overlap_frac_b),
        "n_duplicate_pairs": len(pairs),
        "status": status,
        "pairs": pd.DataFrame(pairs),
    }


def check_matrix_duplicates(
    X1: np.ndarray,
    ids1: list[str] | np.ndarray,
    X2: np.ndarray | None = None,
    ids2: list[str] | np.ndarray | None = None,
    genes1: list[str] | None = None,
    genes2: list[str] | None = None,
    r_thresh: float = 0.999,
    mae_thresh: float = 0.05,
    max_genes: int = 5000,
) -> dict[str, Any]:
    """Detect exact or near-duplicate expression profiles within or across two cohorts.

    Works uniformly on both microarray and RNA-seq expression matrices by computing
    pairwise sample Pearson correlation and mean absolute difference (MAE) across
    the top high-variance shared genes.
    """
    A = np.asarray(X1, dtype=np.float64)
    ids1_arr = np.asarray([str(x) for x in ids1])
    cross = X2 is not None

    if cross:
        B = np.asarray(X2, dtype=np.float64)
        ids2_arr = np.asarray([str(x) for x in (ids2 if ids2 is not None else [f"B{i}" for i in range(len(B))])])
        if genes1 is not None and genes2 is not None:
            g2i1 = {g: i for i, g in enumerate(genes1)}
            common = [g for g in genes2 if g in g2i1]
            if len(common) < 20:
                raise ValueError(f"Too few shared genes ({len(common)}) for cross-cohort duplicate check.")
            idx1 = [g2i1[g] for g in common]
            g2i2 = {g: i for i, g in enumerate(genes2)}
            idx2 = [g2i2[g] for g in common]
            A = A[:, idx1]
            B = B[:, idx2]
        elif A.shape[1] != B.shape[1]:
            raise ValueError("Provide genes1 and genes2 when X1 and X2 have different column counts.")
    else:
        B = A
        ids2_arr = ids1_arr

    # Filter to finite columns with non-zero variance; cap at max_genes highest-variance genes for speed
    valid = np.all(np.isfinite(A), axis=0) & np.all(np.isfinite(B), axis=0)
    A = A[:, valid]
    B = B[:, valid]
    if A.shape[1] > max_genes:
        var_score = np.var(A, axis=0) + np.var(B, axis=0)
        top_idx = np.argsort(var_score)[-max_genes:]
        A = A[:, top_idx]
        B = B[:, top_idx]

    # Row-wise standardization for Pearson correlation across genes
    A_c = A - A.mean(axis=1, keepdims=True)
    A_sd = np.linalg.norm(A_c, axis=1, keepdims=True)
    A_sd = np.where(A_sd < 1e-12, 1.0, A_sd)
    A_n = A_c / A_sd

    B_c = B - B.mean(axis=1, keepdims=True)
    B_sd = np.linalg.norm(B_c, axis=1, keepdims=True)
    B_sd = np.where(B_sd < 1e-12, 1.0, B_sd)
    B_n = B_c / B_sd

    R = A_n @ B_n.T
    if not cross:
        # Only inspect upper triangle
        rows_i, cols_j = np.where(np.triu(R, k=1) >= r_thresh)
    else:
        rows_i, cols_j = np.where(R >= r_thresh)

    records: list[dict[str, Any]] = []
    for i, j in zip(rows_i, cols_j):
        mae = float(np.mean(np.abs(A[i] - B[j])))
        records.append(
            {
                "sample_1": str(ids1_arr[i]),
                "sample_2": str(ids2_arr[j]),
                "pearson_r": float(R[i, j]),
                "mae": mae,
                "near_identical_scale": bool(mae <= mae_thresh),
            }
        )

    pairs_df = pd.DataFrame(records)
    n_pairs = len(records)
    max_r = float(np.max(np.triu(R, k=1))) if (not cross and R.shape[0] > 1) else (float(np.max(R)) if R.size else 0.0)
    if cross:
        unique_flagged_2 = len({r["sample_2"] for r in records})
        frac = unique_flagged_2 / max(len(B), 1)
    else:
        unique_flagged = len({r["sample_1"] for r in records} | {r["sample_2"] for r in records})
        frac = unique_flagged / max(len(A), 1)

    if n_pairs > 0 and any(r["near_identical_scale"] for r in records):
        status = "FAIL"
    elif n_pairs > 0:
        status = "CAUTION"
    else:
        status = "PASS"

    return {
        "mode": "cross_cohort" if cross else "within_cohort",
        "n_samples_1": int(len(A)),
        "n_samples_2": int(len(B)),
        "n_genes_compared": int(A.shape[1]),
        "r_thresh": float(r_thresh),
        "max_pairwise_r": max_r,
        "n_flagged_pairs": n_pairs,
        "flagged_fraction": float(frac),
        "status": status,
        "pairs": pairs_df,
    }


def check_batch_label_confounding(
    batch: np.ndarray | list[Any],
    label: np.ndarray | list[int],
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Test whether scan/sequencing batches are confounded with binary disease labels."""
    b_ser = pd.Series([str(x) for x in batch], name="batch")
    y_ser = pd.Series(np.asarray(label, dtype=int), name="label")
    ct = pd.crosstab(b_ser, y_ser)

    single_class: list[dict[str, Any]] = []
    for b_name, row in ct.iterrows():
        n_pos = int(row.get(1, 0))
        n_neg = int(row.get(0, 0))
        if (n_pos == 0 and n_neg > 0) or (n_neg == 0 and n_pos > 0):
            single_class.append(
                {
                    "batch": str(b_name),
                    "n_cases": n_pos,
                    "n_controls": n_neg,
                    "class_only": "case_only" if n_neg == 0 else "control_only",
                }
            )

    if ct.shape[0] < 2 or ct.shape[1] < 2:
        p_val = 1.0
        cramers_v = 0.0
        test_name = "not_applicable"
    elif ct.shape == (2, 2):
        _, p_val = fisher_exact(ct.to_numpy())
        chi2, _, _, _ = chi2_contingency(ct.to_numpy(), correction=False)
        n = ct.to_numpy().sum()
        cramers_v = float(np.sqrt(chi2 / max(n, 1)))
        test_name = "fisher_exact"
    else:
        chi2, p_val, _, _ = chi2_contingency(ct.to_numpy())
        n = ct.to_numpy().sum()
        cramers_v = float(np.sqrt(chi2 / max(n * (min(ct.shape) - 1), 1)))
        test_name = "chi2_contingency"

    if single_class and p_val < alpha:
        status = "FAIL"
    elif single_class or p_val < alpha:
        status = "CAUTION"
    else:
        status = "PASS"

    return {
        "n_batches": int(ct.shape[0]),
        "test": test_name,
        "p_value": float(p_val),
        "cramers_v": float(cramers_v),
        "n_single_class_batches": len(single_class),
        "single_class_batches": single_class,
        "contingency_table": ct.to_dict(),
        "status": status,
    }


def check_patient_clustering(
    patient: np.ndarray | list[Any],
    label: np.ndarray | list[int],
) -> dict[str, Any]:
    """Inspect patient-level biopsy multiplicity and paired case/control structure."""
    pat = np.asarray([str(p) for p in patient])
    y = np.asarray(label, dtype=int)
    df = pd.DataFrame({"patient": pat, "label": y})
    grp = df.groupby("patient")["label"].agg(["count", "nunique", "mean"])
    n_samples = int(len(df))
    n_patients = int(len(grp))
    n_multi = int((grp["count"] > 1).sum())
    n_paired = int((grp["nunique"] > 1).sum())
    max_per_pat = int(grp["count"].max()) if n_patients else 0
    requires_clustered_cv = n_multi > 0
    status = "CAUTION" if requires_clustered_cv else "PASS"

    return {
        "n_samples": n_samples,
        "n_patients": n_patients,
        "n_multi_biopsy_patients": n_multi,
        "n_paired_case_control_patients": n_paired,
        "max_biopsies_per_patient": max_per_pat,
        "requires_patient_clustered_cv": requires_clustered_cv,
        "status": status,
    }


def run_hygiene_audit(
    X: np.ndarray,
    sample_ids: list[str] | np.ndarray,
    label: np.ndarray,
    patient: np.ndarray | list[Any],
    gene_names: list[str] | None = None,
    batch: np.ndarray | list[Any] | None = None,
    X_other: np.ndarray | None = None,
    ids_other: list[str] | np.ndarray | None = None,
    genes_other: list[str] | None = None,
    r_thresh: float = 0.999,
) -> dict[str, Any]:
    """Run all applicable Step-1 hygiene checks and synthesize an overall traffic-light verdict."""
    within_dup = check_matrix_duplicates(X, sample_ids, r_thresh=r_thresh)
    patient_check = check_patient_clustering(patient, label)
    results: dict[str, Any] = {
        "within_cohort_duplicates": {k: v for k, v in within_dup.items() if k != "pairs"},
        "within_cohort_duplicate_pairs": within_dup["pairs"].to_dict(orient="records"),
        "patient_clustering": patient_check,
    }
    statuses = [within_dup["status"], patient_check["status"]]

    if X_other is not None:
        cross_dup = check_matrix_duplicates(
            X, sample_ids, X_other, ids_other, genes1=gene_names, genes2=genes_other, r_thresh=r_thresh
        )
        results["cross_cohort_duplicates"] = {k: v for k, v in cross_dup.items() if k != "pairs"}
        results["cross_cohort_duplicate_pairs"] = cross_dup["pairs"].to_dict(orient="records")
        statuses.append(cross_dup["status"])

    if batch is not None:
        batch_check = check_batch_label_confounding(batch, label)
        results["batch_confounding"] = batch_check
        statuses.append(batch_check["status"])

    if "FAIL" in statuses:
        overall = "FAIL"
    elif "CAUTION" in statuses:
        overall = "CAUTION"
    else:
        overall = "PASS"
    results["overall_status"] = overall
    return results
