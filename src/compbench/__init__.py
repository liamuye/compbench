"""CompBench: Open-source auditing and benchmarking framework for bulk transcriptomic signatures.

Provides four integrated modules:
  1. hygiene: Cross-cohort duplicate/fingerprint detection, CEL MD5 auditing, batch-label confounding, and patient clustering checks.
  2. deconv: Blind single-cell composition baselines (marker_proxy, NNLS, CIBERSORT-style nu-SVR, external proportions, and .h5ad signature construction).
  3. models & nulls: Multi-evaluator incremental benchmarking (equal_weight_l2, multivariate_l2, random_forest) and calibrated random-null diagnostics (fixed_identity, fold_adaptive, per_fold_redraw, frozen_discovery_bins).
  4. stats & report: Conditional fixed-OOF patient-clustered bootstrap CIs, BH FDR, Clopper-Pearson bounds, orthogonal spike-in power calibration, sigQC-style standalone metrics, and MultiQC-style self-contained HTML reports.
"""

__version__ = "1.0.0"

from .benchmark import run_composition_benchmark, run_frozen_external_transfer, run_full_audit
from .deconv import build_signature_matrix_from_h5ad, estimate_composition
from .hygiene import (
    check_batch_label_confounding,
    check_cel_md5_duplicates,
    check_matrix_duplicates,
    check_patient_clustering,
    run_hygiene_audit,
)
from .nulls import (
    draw_distinct_by_bins,
    draw_frozen_discovery_panels,
    select_genes_from_perm,
    variance_collapse_bound,
    verify_test_label_invariance,
)
from .report import generate_html_report
from .stats import (
    bh_fdr,
    clopper_pearson_ci,
    compute_spikein_80pct_crossings,
    compute_traditional_sigqc,
    fast_auc,
    fast_auc_batch,
    logloss,
    logloss_batch,
    nadeau_bengio_cv_ci,
    orthogonal_spikein_calibration,
    patient_clustered_bootstrap_ci,
)

__all__ = [
    "__version__",
    "run_composition_benchmark",
    "run_frozen_external_transfer",
    "run_full_audit",
    "nadeau_bengio_cv_ci",
    "build_signature_matrix_from_h5ad",
    "estimate_composition",
    "check_cel_md5_duplicates",
    "check_matrix_duplicates",
    "check_batch_label_confounding",
    "check_patient_clustering",
    "run_hygiene_audit",
    "draw_distinct_by_bins",
    "draw_frozen_discovery_panels",
    "select_genes_from_perm",
    "variance_collapse_bound",
    "verify_test_label_invariance",
    "bh_fdr",
    "clopper_pearson_ci",
    "compute_spikein_80pct_crossings",
    "compute_traditional_sigqc",
    "fast_auc",
    "fast_auc_batch",
    "logloss",
    "logloss_batch",
    "patient_clustered_bootstrap_ci",
    "orthogonal_spikein_calibration",
    "generate_html_report",
]
