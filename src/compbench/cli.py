"""Command-line interface for CompBench.

Subcommands:
  - compbench demo                 : Run self-contained synthetic benchmark and output HTML + JSON report
  - compbench hygiene              : Audit expression matrix / CEL archive for duplicates, batch confounding, and clustering
  - compbench baseline (deconv)    : Build single-cell signature matrix from .h5ad or estimate bulk cell proportions
  - compbench audit (benchmark)    : Run full 4-step composition & dual-track random-null audit on bulk matrices + panels
  - compbench report               : Render HTML audit report from saved audit JSON/CSV artifacts
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import __version__
from .benchmark import run_full_audit
from .deconv import build_signature_matrix_from_h5ad, estimate_composition
from .hygiene import check_cel_md5_duplicates, run_hygiene_audit
from .io import (
    load_bulk_matrix,
    load_discovery_abs_t,
    load_external_proportions,
    load_markers,
    load_metadata,
    load_panels,
    load_signature_matrix,
)
from .report import generate_html_report


def _cmd_demo(args: argparse.Namespace) -> int:
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    N, G = 160, 600
    patient = np.repeat(np.arange(80), 2)
    label = np.repeat(np.array([1] * 50 + [0] * 30), 2)
    batch = np.where((np.arange(N) < 20) & (label == 1), "batch_2008_case_only", "batch_2007")
    C = label[:, None] * np.array([[1.3, 1.0, -1.2, 0.5, 0.4]]) + rng.normal(0, 0.75, size=(N, 5))
    W = rng.normal(0, 0.65, size=(5, G))
    # Strongly align first 75 genes as compartment markers (15 per compartment)
    for k in range(5):
        W[:, k * 15 : (k + 1) * 15] = 0.05
        W[k, k * 15 : (k + 1) * 15] = 2.4
    X = C @ W + rng.normal(0, 0.9, size=(N, G))
    # Inject a genuine orthogonal signal into Panel_Orthogonal (genes 90..95)
    orth = (2.0 * label - 1.0) - C @ np.linalg.lstsq(C, 2.0 * label - 1.0, rcond=None)[0]
    orth = orth / max(float(orth.std()), 1e-8)
    X[:, 90:96] += 1.5 * orth[:, None]

    genes = [f"G{i}" for i in range(G)]
    sample_ids = [f"S{i:03d}" for i in range(N)]
    comp_names = ["plasma", "other_immune", "epithelium", "fibroblast", "endothelial"]
    markers = {comp_names[k]: genes[k * 15 : (k + 1) * 15] for k in range(5)}
    panels = {
        "NullPanel_A": genes[75:81],
        "NullPanel_B": genes[81:87],
        "OrthogonalPanel_TrueSignal": genes[90:96],
    }

    res = run_full_audit(
        X=X,
        gene_names=genes,
        sample_ids=sample_ids,
        label=label,
        patient=patient,
        panels=panels,
        compartment_markers=markers,
        batch=batch,
        deconv_methods=("marker_proxy",),
        evaluators=("equal_weight_l2",),
        null_designs=("unmatched", "fixed", "fold_adaptive", "per_fold_redraw"),
        cohort_name="Synthetic Mucosal Demo Cohort",
        B=args.B,
        n_repeats=args.repeats,
        n_folds=5,
        n_boot=100,
        seed=args.seed,
    )

    res["benchmark_df"].to_csv(outdir / "benchmark_results.csv", index=False)
    res["sigqc_df"].to_csv(outdir / "sigqc_results.csv", index=False)
    summary_payload = {k: v for k, v in res.items() if k not in ("benchmark_df", "sigqc_df")}
    (outdir / "audit_summary.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    html_path = generate_html_report(res, outdir / "audit_report.html")

    print(f"[compbench {__version__}] Demo complete.")
    print(f"  Summary JSON : {outdir / 'audit_summary.json'}")
    print(f"  Benchmark CSV: {outdir / 'benchmark_results.csv'}")
    print(f"  HTML Report  : {html_path}")
    print(f"  Hygiene      : {res['hygiene']['overall_status']}")
    print(f"  5D Base AUC  : {res['summary']['median_baseline_5d_auc']:.3f}")
    print(f"  Unmatched +  : {res['summary']['unmatched_null_positive_count']}/{res['n_panels']}")
    print(f"  Fixed Null + : {res['summary']['fixed_null_positive_count']}/{res['n_panels']}")
    return 0


def _cmd_hygiene(args: argparse.Namespace) -> int:
    if args.out and str(args.out).endswith(".json"):
        out_json = Path(args.out)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        outdir = out_json.parent
    else:
        outdir = Path(args.outdir or args.out)
        outdir.mkdir(parents=True, exist_ok=True)
        out_json = outdir / "hygiene_summary.json"
    if args.cel_dir_a:
        res = check_cel_md5_duplicates(args.cel_dir_a, args.cel_dir_b)
        pairs = res.pop("pairs")
        if len(pairs):
            pairs.to_csv(outdir / "cel_duplicate_pairs.csv", index=False)
        cel_json = out_json if (args.out and str(args.out).endswith(".json")) else (outdir / "hygiene_cel_summary.json")
        cel_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(json.dumps(res, indent=2))
        return 0

    matrix_path = args.matrix or args.expr
    if not matrix_path:
        raise ValueError("Provide --matrix/--expr or --cel-dir-a.")
    bulk = load_bulk_matrix(matrix_path, transpose=args.transpose, gene2probe_path=args.gene2probe)
    meta = load_metadata(args.meta, sample_ids=bulk["sample_ids"], batch_col=args.batch_col) if args.meta else None
    label = meta["label"] if meta else bulk.get("label")
    patient = meta["patient"] if meta else bulk.get("patient", np.asarray(bulk["sample_ids"]))
    batch = meta.get("batch") if meta else bulk.get("batch")
    if label is None:
        raise ValueError("Labels must be present in --matrix (.npz) or provided via --meta.")

    X_other, ids_other, genes_other = None, None, None
    if args.other_matrix:
        other = load_bulk_matrix(args.other_matrix, transpose=args.transpose)
        X_other, ids_other, genes_other = other["X"], other["sample_ids"], other["gene_names"]

    res = run_hygiene_audit(
        X=bulk["X"],
        sample_ids=bulk["sample_ids"],
        label=label,
        patient=patient,
        gene_names=bulk["gene_names"],
        batch=batch,
        X_other=X_other,
        ids_other=ids_other,
        genes_other=genes_other,
        r_thresh=args.r_thresh,
    )
    out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[compbench hygiene] Overall status: {res['overall_status']} -> {out_json}")
    return 0


def _cmd_baseline(args: argparse.Namespace) -> int:
    if args.out and str(args.out).endswith(".csv"):
        out_csv = Path(args.out)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        outdir = out_csv.parent
    else:
        outdir = Path(args.outdir or args.out)
        outdir.mkdir(parents=True, exist_ok=True)
        out_csv = outdir / f"composition_{args.method}.csv"
    if args.h5ad:
        sig_df, markers = build_signature_matrix_from_h5ad(
            args.h5ad,
            celltype_col=args.celltype_col,
            top_n_markers=args.top_n,
            exclude_housekeeping=not args.keep_housekeeping,
        )
        sig_df.to_csv(outdir / "signature_matrix.csv")
        (outdir / "compartment_markers.json").write_text(json.dumps(markers, indent=2), encoding="utf-8")
        print(f"[compbench baseline] Built signature matrix {sig_df.shape} -> {outdir}")
        return 0

    matrix_path = args.matrix or args.expr
    if not matrix_path:
        raise ValueError("Provide --matrix/--expr or --h5ad.")
    bulk = load_bulk_matrix(matrix_path, transpose=args.transpose, gene2probe_path=args.gene2probe)
    markers = load_markers(args.markers) if args.markers else None
    sig_path = args.sig_matrix or args.ref
    sig = load_signature_matrix(sig_path) if sig_path else None
    props, comp_names = estimate_composition(
        bulk["X"],
        bulk["gene_names"],
        method=args.method,
        ref_markers=markers,
        sig_matrix=sig,
        bulk_is_log2=not args.no_log2,
        max_sig_genes=args.max_sig_genes,
        s_mode=args.s_mode,
    )
    df_props = pd.DataFrame(props, index=bulk["sample_ids"], columns=comp_names)
    df_props.to_csv(out_csv)
    print(f"[compbench baseline] Estimated {args.method} proportions {df_props.shape} -> {out_csv}")
    return 0


def _cmd_audit(args: argparse.Namespace) -> int:
    outdir = Path(args.outdir or args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    matrix_path = args.matrix or args.expr
    if not matrix_path:
        raise ValueError("Provide --matrix/--expr.")
    bulk = load_bulk_matrix(matrix_path, transpose=args.transpose, gene2probe_path=args.gene2probe)
    meta = load_metadata(args.meta, sample_ids=bulk["sample_ids"], batch_col=args.batch_col) if args.meta else None
    label = meta["label"] if meta else bulk.get("label")
    patient = meta["patient"] if meta else bulk.get("patient", np.asarray(bulk["sample_ids"]))
    batch = meta.get("batch") if meta else bulk.get("batch")
    if label is None:
        raise ValueError("Labels required via .npz or --meta.")

    panels, directions = load_panels(args.panels)
    markers = load_markers(args.markers) if args.markers else None
    sig_path = args.sig_matrix or args.ref
    sig = load_signature_matrix(sig_path) if sig_path else None
    ext_props = load_external_proportions(args.external_props, bulk["sample_ids"]) if args.external_props else None
    disc_abs_t = load_discovery_abs_t(args.discovery_abs_t) if args.discovery_abs_t else None
    deconv_methods = tuple(x.strip() for x in args.deconv.split(",") if x.strip())
    eval_arg = args.model if args.model else args.evaluators
    evaluators = tuple(x.strip() for x in eval_arg.split(",") if x.strip())
    nulls = tuple(x.strip() for x in args.nulls.split(",") if x.strip())

    res = run_full_audit(
        X=bulk["X"],
        gene_names=bulk["gene_names"],
        sample_ids=bulk["sample_ids"],
        label=label,
        patient=patient,
        panels=panels,
        compartment_markers=markers,
        sig_matrix=sig,
        external_proportions=ext_props,
        batch=batch,
        deconv_methods=deconv_methods,
        evaluators=evaluators,
        null_designs=nulls,
        discovery_abs_t=disc_abs_t,
        directions=directions,
        cohort_name=args.cohort_name,
        B=args.B,
        n_repeats=args.repeats,
        n_folds=args.folds,
        n_bins=args.n_bins,
        lam=args.lam,
        n_boot=args.n_boot,
        ci_method=args.ci_method,
        seed=args.seed,
        bulk_is_log2=not args.no_log2,
        max_sig_genes=args.max_sig_genes,
        s_mode=args.s_mode,
        orthogonalize_features=args.orthogonalize_features,
        n_jobs=args.n_jobs,
    )
    res["benchmark_df"].to_csv(outdir / "benchmark_results.csv", index=False)
    res["sigqc_df"].to_csv(outdir / "sigqc_results.csv", index=False)
    summary_payload = {k: v for k, v in res.items() if k not in ("benchmark_df", "sigqc_df")}
    (outdir / "audit_summary.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    html_path = generate_html_report(res, outdir / "audit_report.html")
    print(f"[compbench audit] Complete -> {html_path}")
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    bench_path = args.benchmark_csv or args.results
    out_path = args.output or args.out
    if not bench_path or not out_path:
        raise ValueError("Provide --benchmark-csv/--results and --output/--out.")
    bench_df = pd.read_csv(bench_path)
    sigqc_df = (
        pd.read_csv(args.sigqc_csv)
        if args.sigqc_csv
        else pd.DataFrame(columns=["panel_id", "standalone_cv_auc", "abs_corr_1d_comp", "passes_traditional_qc"])
    )
    if args.summary:
        summary = json.loads(Path(args.summary).read_text(encoding="utf-8"))
    else:
        hyg = json.loads(Path(args.hygiene).read_text(encoding="utf-8")) if args.hygiene else {"overall_status": "PASS"}
        prim_dm = str(bench_df["deconv_method"].iloc[0])
        prim_ev = str(bench_df["evaluator"].iloc[0])
        bl_vals = set(bench_df["baseline"].astype(str))
        prim_bl = "multi_d" if "multi_d" in bl_vals else str(bench_df["baseline"].iloc[0])
        prim = bench_df[
            (bench_df["deconv_method"].astype(str) == prim_dm)
            & (bench_df["evaluator"].astype(str) == prim_ev)
            & (bench_df["baseline"].astype(str) == prim_bl)
        ]
        pos_col = "positive_primary" if "positive_primary" in prim.columns else "positive_any"
        fixed_sub = prim[prim["null_design"] == "fixed"].set_index("panel_id")
        frozen_sub = prim[prim["null_design"] == "frozen_discovery"].set_index("panel_id")
        unmatched_sub = prim[prim["null_design"] == "unmatched"].set_index("panel_id")
        per_fold_sub = prim[prim["null_design"] == "per_fold_redraw"].set_index("panel_id")
        frozen_redraw_sub = prim[prim["null_design"] == "frozen_discovery_redraw"].set_index("panel_id")

        if len(frozen_sub) and not len(fixed_sub):
            prim_null_name, ref_sub = "frozen_discovery", frozen_sub
        elif len(fixed_sub):
            prim_null_name, ref_sub = "fixed", fixed_sub
        elif len(frozen_sub):
            prim_null_name, ref_sub = "frozen_discovery", frozen_sub
        elif len(unmatched_sub):
            prim_null_name, ref_sub = "unmatched", unmatched_sub
        else:
            prim_null_name = str(prim["null_design"].iloc[0]) if len(prim) else "none"
            ref_sub = prim[prim["null_design"] == prim_null_name].set_index("panel_id") if len(prim) else fixed_sub

        if prim_null_name == "frozen_discovery" and len(frozen_redraw_sub):
            redraw_sub = frozen_redraw_sub
        elif len(per_fold_sub):
            redraw_sub = per_fold_sub
        else:
            redraw_sub = frozen_redraw_sub

        sd_col = float("nan")
        if len(ref_sub) and len(redraw_sub):
            common_p = ref_sub.index.intersection(redraw_sub.index)
            if len(common_p):
                sd_col = float(
                    np.median(ref_sub.loc[common_p, "null_sd_dll"] / np.maximum(redraw_sub.loc[common_p, "null_sd_dll"], 1e-9))
                )

        pat_c = hyg.get("patient_clustering", {}) if isinstance(hyg, dict) else {}
        n_samples = int(pat_c.get("n_samples", 0))
        n_patients = int(pat_c.get("n_patients", 0))
        trad_pass = int(sigqc_df["passes_traditional_qc"].sum()) if len(sigqc_df) else 0
        med_comp_r = float(sigqc_df["abs_corr_1d_comp"].median()) if len(sigqc_df) else float("nan")

        summary = {
            "cohort_name": "Bulk Cohort",
            "n_samples": n_samples,
            "n_cases": 0,
            "n_controls": 0,
            "n_patients": n_patients,
            "n_genes": 0,
            "n_panels": int(prim["panel_id"].nunique()),
            "hygiene": hyg,
            "summary": {
                "primary_deconv_method": prim_dm,
                "primary_evaluator": prim_ev,
                "primary_null_design": prim_null_name,
                "median_baseline_5d_auc": float(prim["base_auc"].median()) if len(prim) else float("nan"),
                "median_panel_comp_abs_r": med_comp_r,
                "traditional_qc_pass_count": trad_pass,
                "primary_null_positive_count": int(ref_sub[pos_col].sum()) if len(ref_sub) else 0,
                "fixed_null_positive_count": int(fixed_sub[pos_col].sum()) if len(fixed_sub) else 0,
                "frozen_discovery_positive_count": int(frozen_sub[pos_col].sum()) if len(frozen_sub) else 0,
                "unmatched_null_positive_count": int(unmatched_sub[pos_col].sum()) if len(unmatched_sub) else 0,
                "redraw_null_positive_count": int(redraw_sub[pos_col].sum()) if len(redraw_sub) else 0,
                "median_sd_collapse_factor": sd_col,
            },
        }
    summary["benchmark_df"] = bench_df
    summary["sigqc_df"] = sigqc_df
    out = generate_html_report(summary, out_path)
    print(f"[compbench report] Generated {out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="compbench", description="CompBench: Bulk Transcriptomic Signature Auditor")
    parser.add_argument("--version", action="version", version=f"compbench {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run built-in synthetic benchmark demo and emit HTML report")
    p_demo.add_argument("--outdir", default="compbench_demo_out")
    p_demo.add_argument("--B", type=int, default=100)
    p_demo.add_argument("--repeats", type=int, default=4)
    p_demo.add_argument("--seed", type=int, default=2026)
    p_demo.set_defaults(func=_cmd_demo)

    p_hyg = sub.add_parser("hygiene", help="Run Step-1 cohort hygiene & duplicate audit")
    p_hyg.add_argument("--matrix", help="Bulk expression matrix (.npz/.csv/.tsv)")
    p_hyg.add_argument("--expr", help="Alias for --matrix")
    p_hyg.add_argument("--other-matrix", help="Optional second cohort matrix for cross-cohort duplicate check")
    p_hyg.add_argument("--meta", help="Sample metadata CSV/TSV")
    p_hyg.add_argument("--gene2probe", help="Optional JSON probe-to-gene map for microarray .npz")
    p_hyg.add_argument("--batch-col", default="batch")
    p_hyg.add_argument("--transpose", action="store_true")
    p_hyg.add_argument("--r-thresh", type=float, default=0.999)
    p_hyg.add_argument("--cel-dir-a", help="Optional raw CEL directory A for MD5 audit")
    p_hyg.add_argument("--cel-dir-b", help="Optional raw CEL directory B for cross-archive MD5 audit")
    p_hyg.add_argument("--outdir", help="Output directory")
    p_hyg.add_argument("--out", help="Output directory or JSON file path (alias for --outdir)")
    p_hyg.set_defaults(func=_cmd_hygiene)

    p_base = sub.add_parser(
        "baseline",
        aliases=["deconv"],
        help="Build scRNA signature matrix (.h5ad) or estimate bulk composition",
    )
    p_base.add_argument("--h5ad", help="Single-cell .h5ad reference atlas")
    p_base.add_argument("--celltype-col", default="celltype")
    p_base.add_argument("--top-n", type=int, default=30)
    p_base.add_argument("--keep-housekeeping", action="store_true", help="Retain ribosomal/mitochondrial genes in .h5ad marker selection")
    p_base.add_argument("--matrix", help="Bulk expression matrix (CSV/TSV defaults to samples x genes; use --transpose for genes x samples)")
    p_base.add_argument("--expr", help="Alias for --matrix")
    p_base.add_argument("--gene2probe", help="Optional JSON probe-to-gene map")
    p_base.add_argument("--transpose", action="store_true", help="Transpose CSV/TSV matrix from genes x samples to samples x genes")
    p_base.add_argument("--method", choices=["marker_proxy", "nnls", "nu_svr", "nnls_smode", "nu_svr_smode"], default="marker_proxy")
    p_base.add_argument("--markers", help="Compartment markers JSON/CSV")
    p_base.add_argument("--sig-matrix", help="Single-cell signature matrix CSV/TSV")
    p_base.add_argument("--ref", help="Alias for --sig-matrix")
    p_base.add_argument("--max-sig-genes", type=int, default=500, help="Max signature genes for nnls/nu_svr")
    p_base.add_argument("--s-mode", action="store_true", help="Enable Empirical Bayes S-mode cross-platform alignment for nnls/nu_svr")
    p_base.add_argument("--no-log2", action="store_true", help="Indicate bulk matrix is already linear-scale (not log2)")
    p_base.add_argument("--outdir", help="Output directory")
    p_base.add_argument("--out", help="Output directory or CSV file path (alias for --outdir)")
    p_base.set_defaults(func=_cmd_baseline)

    p_aud = sub.add_parser(
        "audit",
        aliases=["benchmark"],
        help="Run full 4-step CompBench composition & dual-track random-null audit",
    )
    p_aud.add_argument("--matrix", help="Bulk expression matrix (.npz/.csv/.tsv; CSV/TSV defaults to samples x genes)")
    p_aud.add_argument("--expr", help="Alias for --matrix")
    p_aud.add_argument("--meta", help="Sample metadata CSV/TSV")
    p_aud.add_argument("--gene2probe", help="Optional JSON probe-to-gene map")
    p_aud.add_argument("--batch-col", default="batch")
    p_aud.add_argument("--transpose", action="store_true", help="Transpose CSV/TSV matrix from genes x samples to samples x genes")
    p_aud.add_argument("--panels", required=True, help="Gene panels JSON/CSV/TSV")
    p_aud.add_argument("--markers", help="Compartment markers JSON/CSV")
    p_aud.add_argument("--sig-matrix", help="Single-cell signature matrix CSV/TSV")
    p_aud.add_argument("--ref", help="Alias for --sig-matrix")
    p_aud.add_argument("--external-props", "--proportions", dest="external_props", help="External deconvolution proportions CSV/TSV")
    p_aud.add_argument("--discovery-abs-t", help="Discovery-cohort |t| JSON/CSV/TSV for frozen_discovery null")
    p_aud.add_argument("--deconv", default="marker_proxy", help="Comma-separated: marker_proxy,nnls,nu_svr,nnls_smode,nu_svr_smode,external,none")
    p_aud.add_argument("--evaluators", default="equal_weight_l2", help="Comma-separated: equal_weight_l2,multivariate_l2,random_forest")
    p_aud.add_argument("--model", help="Alias for --evaluators")
    p_aud.add_argument("--nulls", default="unmatched,fixed,fold_adaptive,per_fold_redraw")
    p_aud.add_argument("--cohort-name", default="Bulk Cohort")
    p_aud.add_argument("--B", type=int, default=500)
    p_aud.add_argument("--repeats", type=int, default=10)
    p_aud.add_argument("--folds", type=int, default=5)
    p_aud.add_argument("--n-bins", type=int, default=20, help="Number of |t| quantile bins for Track 2 matching")
    p_aud.add_argument("--lam", type=float, default=1.0, help="Ridge penalty lambda for L2 logistic evaluators")
    p_aud.add_argument("--max-sig-genes", type=int, default=500, help="Max signature genes for nnls/nu_svr")
    p_aud.add_argument("--s-mode", action="store_true", help="Enable Empirical Bayes S-mode cross-platform alignment for nnls/nu_svr")
    p_aud.add_argument("--no-log2", action="store_true", help="Indicate bulk matrix is already linear-scale (not log2)")
    p_aud.add_argument("--orthogonalize-features", action="store_true", help="Orthogonalize candidate/null features against baseline inside each CV fold to prevent L2 penalty sharing")
    p_aud.add_argument("--ci-method", choices=["fixed_oof", "nadeau_bengio"], default="fixed_oof", help="95%% CI estimator: fixed_oof bootstrap or nadeau_bengio overlap-corrected CV t-interval")
    p_aud.add_argument("--n-boot", type=int, default=300)
    p_aud.add_argument("--n-jobs", type=int, default=1)
    p_aud.add_argument("--seed", type=int, default=42)
    p_aud.add_argument("--outdir", help="Output directory")
    p_aud.add_argument("--out", help="Alias for --outdir")
    p_aud.set_defaults(func=_cmd_audit)

    p_rep = sub.add_parser("report", help="Regenerate HTML report from saved audit outputs")
    p_rep.add_argument("--summary", help="Saved audit_summary.json")
    p_rep.add_argument("--hygiene", help="Optional hygiene_summary.json if --summary omitted")
    p_rep.add_argument("--benchmark-csv", help="Saved benchmark_results.csv")
    p_rep.add_argument("--results", help="Alias for --benchmark-csv")
    p_rep.add_argument("--sigqc-csv", help="Optional saved sigqc_results.csv")
    p_rep.add_argument("--output", help="Output HTML path")
    p_rep.add_argument("--out", help="Alias for --output")
    p_rep.set_defaults(func=_cmd_report)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
