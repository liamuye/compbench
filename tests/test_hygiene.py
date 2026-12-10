"""Unit tests for Module 1 (hygiene.py)."""

from pathlib import Path

import numpy as np

from compbench.hygiene import (
    check_batch_label_confounding,
    check_cel_md5_duplicates,
    check_matrix_duplicates,
    check_patient_clustering,
    run_hygiene_audit,
)


def test_matrix_duplicates_within_and_cross():
    rng = np.random.default_rng(7)
    X1 = rng.normal(5.0, 1.5, size=(20, 80))
    X1[5] = X1[2]  # exact within-cohort duplicate
    ids1 = [f"A{i}" for i in range(20)]
    genes = [f"G{j}" for j in range(80)]

    w = check_matrix_duplicates(X1, ids1, r_thresh=0.999)
    assert w["n_flagged_pairs"] == 1
    assert w["status"] == "FAIL"

    X2 = rng.normal(5.0, 1.5, size=(15, 80))
    X2[3] = X1[0] + rng.normal(0, 1e-4, size=80)  # near-identical cross-cohort leakage
    ids2 = [f"B{i}" for i in range(15)]
    c = check_matrix_duplicates(X1, ids1, X2, ids2, genes1=genes, genes2=genes, r_thresh=0.999)
    assert c["n_flagged_pairs"] == 1
    assert c["status"] == "FAIL"


def test_batch_label_confounding_detects_single_class_batch():
    batch = ["2007"] * 40 + ["2008"] * 20
    label = [0] * 20 + [1] * 20 + [1] * 20
    res = check_batch_label_confounding(batch, label)
    assert res["n_single_class_batches"] == 1
    assert res["single_class_batches"][0]["batch"] == "2008"
    assert res["status"] == "FAIL"


def test_patient_clustering_and_cel_md5(tmp_path: Path):
    pat = ["P1", "P1", "P2", "P3"]
    lab = [1, 0, 1, 0]
    pc = check_patient_clustering(pat, lab)
    assert pc["requires_patient_clustered_cv"] is True
    assert pc["n_paired_case_control_patients"] == 1

    da = tmp_path / "a"
    db = tmp_path / "b"
    da.mkdir()
    db.mkdir()
    (da / "GSM1.CEL").write_bytes(b"identical-intensity-payload")
    (db / "GSM9.CEL").write_bytes(b"identical-intensity-payload")
    (db / "GSM10.CEL").write_bytes(b"unique-intensity-payload")
    cel = check_cel_md5_duplicates(da, db)
    assert cel["n_matched_b"] == 1
    assert cel["status"] == "FAIL"

    rng = np.random.default_rng(1)
    X = rng.normal(0, 1, size=(4, 30))
    full = run_hygiene_audit(X, ["S1", "S2", "S3", "S4"], np.array(lab), np.array(pat))
    assert full["overall_status"] == "CAUTION"
