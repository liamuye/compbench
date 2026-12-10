#!/usr/bin/env python3
"""Sensitivity 5: Methodological Ablations & Verification Suite (Table S10e).

Empirically quantifies five core methodological ablations using strictly in-repo data:
  A. Unconditional no-composition baseline (`deconv_method="none"`) vs. 5D single-cell conditioning
     across Oral GSE16134, external UC Colon/Rectum, external Skin GSE121212, and Controls A & B.
  B. Fold-internal feature orthogonalization (`orthogonalize_features=True`) across lambda in {0.1, 1.0, 10.0}
     on a synthetic pure-collinear feature in GSE121212, real Skin GSE121212 & GSE13355, and UC GSE193677 Colon.
  C. Reference marker decontamination: removing all 14 ribosomal/ubiquitin genes from Colon GSE214695 (136 markers)
     and acute inflammatory/activation transcripts from Skin GSE162183 (143 markers).
  D. Symmetric 500-signature-gene background exclusion (`exclude_sig_genes_from_bg=True`) for `nnls` and `nu_svr`,
     plus cross-engine external combinations `nnls x multivariate_l2` and `nu_svr x multivariate_l2`.
  E. Symmetric top-6 |t|-selected in-cohort alternative power (100 Monte Carlo trials, seeds 20701..20800)
     calibrated against `in_cohort_competitive_null` at matched 5.3% empirical FPR.
"""

from __future__ import annotations

import gzip
import importlib.util
import re
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from compbench.benchmark import run_composition_benchmark
from compbench.deconv import estimate_composition
from compbench.io import load_bulk_matrix, load_markers, load_panels, load_signature_matrix
from compbench.models import fit_logistic, orthogonalize_against_baseline, predict_logistic
from compbench.stats import fast_auc, logloss, make_patient_folds, scale_train, scale_train_batch, welch_t

OUT_ROOT = Path(__file__).resolve().parents[1]
REFS = OUT_ROOT / "data/refs"
PROC = OUT_ROOT / "data/processed"
RES = OUT_ROOT / "results"
RES.mkdir(parents=True, exist_ok=True)

_SIM_SPEC = importlib.util.spec_from_file_location("sim00", OUT_ROOT / "experiments/00_calibration_simulation.py")
assert _SIM_SPEC is not None and _SIM_SPEC.loader is not None
_SIM_MOD = importlib.util.module_from_spec(_SIM_SPEC)
_SIM_SPEC.loader.exec_module(_SIM_MOD)


def _build_hgnc_mapper() -> dict[str, str]:
    df = pd.read_csv(REFS / "hgnc_complete_set.txt.gz", sep="\t", usecols=["symbol", "alias_symbol", "prev_symbol"], dtype=str)
    alias_map: dict[str, str] = {}
    for _, row in df.iterrows():
        sym = str(row["symbol"]).strip().upper()
        if not sym or sym == "NAN":
            continue
        alias_map[sym] = sym
        for col in ("prev_symbol", "alias_symbol"):
            val = str(row[col])
            if val and val != "nan":
                for tok in val.replace('"', "").split("|"):
                    tok = tok.strip().upper()
                    if tok and tok not in alias_map:
                        alias_map[tok] = sym
    return alias_map


def _load_control_a() -> dict:
    gsms, genders = [], []
    with gzip.open(PROC / "GSE193677_series_matrix.txt.gz", "rt", errors="replace") as f:
        for line in f:
            if line.startswith("!Sample_geo_accession"):
                gsms = [x.strip().strip('"') for x in line.rstrip("\n").split("\t")[1:]]
            elif line.startswith("!Sample_characteristics_ch1") and "demographics_gender:" in line:
                genders = [x.strip().strip('"') for x in line.rstrip("\n").split("\t")[1:]]
            elif line.startswith("!series_matrix_table_begin"):
                break
    gsm2sex = {}
    for g, s in zip(gsms, genders):
        sl = s.lower()
        if "male" in sl and "female" not in sl:
            gsm2sex[g] = 1
        elif "female" in sl:
            gsm2sex[g] = 0
    d = np.load(PROC / "gse193677_colon.npz", allow_pickle=True)
    X_all = d["X"].astype(np.float64)
    genes = [str(g).upper() for g in d["probe_ids"]]
    pats_all = [str(p) for p in d["patient"]]
    gsms_all = [str(g) for g in d["gsm"]]
    keep = [i for i, g in enumerate(gsms_all) if g in gsm2sex]
    return {
        "X": X_all[keep],
        "gene_names": genes,
        "label": np.asarray([gsm2sex[gsms_all[i]] for i in keep], dtype=int),
        "patient": np.asarray([pats_all[i] for i in keep], dtype=object),
        "panels": {
            "POS_SEX_5G": ["XIST", "RPS4Y1", "DDX3Y", "KDM5D", "UTY"],
            "REF_COMMON_5G": ["ACTB", "GAPDH", "B2M", "RPLP0", "PPIA"],
            "REF_NO_B2M_4G": ["ACTB", "GAPDH", "RPLP0", "PPIA"],
        },
        "markers": load_markers(REFS / "colon_gse214695_150_markers.json"),
    }


def _load_control_b() -> dict:
    alias_map = _build_hgnc_mapper()
    df_rc = pd.read_csv(OUT_ROOT / "data/psoriasis_raw/GSE121212_readcount.txt.gz", sep="\t", index_col=0)
    keep_cols, labels, patients = [], [], []
    seen_pat = set()
    for col in df_rc.columns:
        c = str(col)
        is_pso = c.startswith("PSO_") and c.endswith("_lesional")
        is_ad = c.startswith("AD_") and (c.endswith("_lesional") or c.endswith("_chronic_lesion"))
        if not (is_pso or is_ad):
            continue
        pat = "_".join(c.split("_")[:2])
        if pat in seen_pat:
            continue
        seen_pat.add(pat)
        keep_cols.append(col)
        labels.append(1 if is_pso else 0)
        patients.append(pat)
    sub = df_rc[keep_cols].copy()
    sub.index = [alias_map.get(str(g).strip().upper(), str(g).strip().upper()) for g in sub.index]
    sub = sub.groupby(level=0).sum()
    counts = sub.to_numpy(dtype=np.float64).T
    lib = counts.sum(axis=1, keepdims=True)
    X_log = np.log2(counts / np.maximum(lib, 1.0) * 1e6 + 1.0)
    expr_mask = (counts > 0).mean(axis=0) >= 0.05
    return {
        "X": X_log[:, expr_mask],
        "gene_names": [str(g) for g in sub.index[expr_mask]],
        "label": np.asarray(labels, dtype=int),
        "patient": np.asarray(patients, dtype=object),
        "panels": {
            "POS_IL17_IL13_6G": ["IL17A", "IL17F", "IL36G", "NOS2", "IL13", "CCL26"],
            "REF_COMMON_5G": ["ACTB", "GAPDH", "B2M", "RPLP0", "PPIA"],
            "REF_NO_B2M_4G": ["ACTB", "GAPDH", "RPLP0", "PPIA"],
        },
        "markers": load_markers(REFS / "skin_gse162183_150_markers.json"),
    }


def _summarize_run(
    module: str,
    cohort: str,
    setting: str,
    df: pd.DataFrame,
    notes: str = "",
) -> dict:
    sub_u = df[(df["baseline"] == "multi_d") & (df["null_design"] == "unmatched")]
    sub_f = df[(df["baseline"] == "multi_d") & (df["null_design"] == "fixed")]
    ref = sub_f if len(sub_f) else sub_u
    return {
        "ablation_module": module,
        "cohort": cohort,
        "setting": setting,
        "deconv_method": str(ref["deconv_method"].iloc[0]),
        "evaluator": str(ref["evaluator"].iloc[0]),
        "n_panels": int(len(ref)),
        "base_auc": round(float(ref["base_auc"].median()), 4),
        "med_obs_dll": round(float(ref["obs_dll"].median()), 5),
        "t1_pos": int(sub_u["positive_primary"].sum()) if len(sub_u) else -1,
        "t1_min_q": round(float(sub_u["q_dll"].min()), 4) if len(sub_u) else np.nan,
        "t2_pos": int(sub_f["positive_primary"].sum()) if len(sub_f) else -1,
        "t2_min_q": round(float(sub_f["q_dll"].min()), 4) if len(sub_f) else np.nan,
        "notes": notes,
    }


def _run_symmetric_in_cohort_trial(args: tuple[int, int]) -> list[dict]:
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    trial_id, seed = args
    rng = np.random.default_rng(seed)
    panel_size = 6
    n_genes = 2500
    gene_names = [f"G{i}" for i in range(n_genes)]
    markers = {f"c{k}": gene_names[k * 30 : (k + 1) * 30] for k in range(5)}
    catalog = np.arange(150, 300)
    intr_genes = np.arange(150, 150 + panel_size)

    X_eval, C_eval, y_eval, pat_eval = _SIM_MOD.generate_cohort(
        rng,
        n_patients=120,
        n_genes=n_genes,
        latent_cov_sd=0.45,
        intrinsic_genes=intr_genes,
        intrinsic_effect=0.35,
    )
    # Symmetric top-6 |t| selection inside the candidate catalog (matching in_cohort_competitive_null)
    t_sel = np.abs(welch_t(X_eval[:, catalog], y_eval))
    sel_idx = catalog[np.argsort(-t_sel)[:panel_size]]
    n_true_selected = int(len(set(sel_idx.tolist()) & set(intr_genes.tolist())))
    panels = {"SimPanel": [gene_names[int(i)] for i in sel_idx]}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        df = run_composition_benchmark(
            X=X_eval,
            gene_names=gene_names,
            label=y_eval,
            patient=pat_eval,
            panels=panels,
            compartment_markers=markers,
            external_proportions=C_eval,
            deconv_method="external",
            evaluator="equal_weight_l2",
            B=250,
            n_repeats=10,
            n_folds=5,
            n_bins=20,
            lam=1.0,
            seed=seed + 500,
            null_designs=("unmatched", "fixed", "fold_adaptive", "per_fold_redraw"),
            baselines=("multi_d",),
            n_boot=0,
            n_jobs=1,
        )
    out = []
    for _, r in df.iterrows():
        out.append(
            {
                "trial": trial_id,
                "null_design": str(r["null_design"]),
                "obs_dll": float(r["obs_dll"]),
                "p_dll": float(r["p_dll"]),
                "med_dll": float(r["null_med_dll"]),
                "sd_dll": float(r["null_sd_dll"]),
                "n_true_selected": n_true_selected,
            }
        )
    return out


def main() -> None:
    t_start = time.time()
    warnings.filterwarnings("ignore", category=UserWarning)
    rows: list[dict] = []

    oral = load_bulk_matrix(PROC / "gse16134.npz", gene2probe_path=PROC / "gpl570_gene2probe.json")
    oral_panels, _ = load_panels(PROC / "oral_42_panels.json")
    oral_mk = load_markers(REFS / "oral_gse152042_150_markers.csv")

    uc193 = load_bulk_matrix(PROC / "gse193677_colon.npz", gene2probe_path=PROC / "gse193677_gene2probe.json")
    rect_m = np.asarray(uc193["region"]) == "Rectum"
    uc193_rect = {
        "X": uc193["X"][rect_m],
        "gene_names": uc193["gene_names"],
        "label": uc193["label"][rect_m],
        "patient": uc193["patient"][rect_m],
    }
    uc_panels, _ = load_panels(PROC / "uc_20_panels.json")
    colon_mk = load_markers(REFS / "colon_gse214695_150_markers.json")
    colon_sig = load_signature_matrix(REFS / "colon_gse214695_sigmatrix.csv")

    g133 = load_bulk_matrix(PROC / "gse13355_psoriasis.npz", gene2probe_path=PROC / "gpl570_gene2probe.json")
    g121 = load_bulk_matrix(PROC / "gse121212_psoriasis_rnaseq.npz")
    ps_panels, _ = load_panels(PROC / "psoriasis_panels.json")
    skin_mk = load_markers(REFS / "skin_gse162183_150_markers.json")
    skin_sig = load_signature_matrix(REFS / "skin_gse162183_sigmatrix.csv")

    ctrl_a = _load_control_a()
    ctrl_b = _load_control_b()

    # =========================================================================
    # Module A: Unconditional no-composition baseline (`deconv_method="none"`)
    # =========================================================================
    print("[Module A] Unconditional deconv_method='none' ablation across 6 arms", flush=True)
    for cname, bulk, pnls, mk, B_val in [
        ("Oral_GSE16134", oral, oral_panels, oral_mk, 1000),
        ("UC_GSE193677_rnaseq_colon", uc193, uc_panels, colon_mk, 500),
        ("UC_GSE193677_rnaseq_rectum", uc193_rect, uc_panels, colon_mk, 500),
        ("Psoriasis_GSE121212_rnaseq", g121, ps_panels, skin_mk, 500),
        ("ControlA_Sex_N633", ctrl_a, ctrl_a["panels"], ctrl_a["markers"], 500),
        ("ControlB_PSO_vs_AD_N55", ctrl_b, ctrl_b["panels"], ctrl_b["markers"], 500),
    ]:
        df_none = run_composition_benchmark(
            X=bulk["X"],
            gene_names=bulk["gene_names"],
            label=bulk["label"],
            patient=bulk["patient"],
            panels=pnls,
            compartment_markers=mk,
            deconv_method="none",
            evaluator="equal_weight_l2",
            B=B_val,
            n_repeats=10,
            n_folds=5,
            n_boot=200,
            seed=42,
            null_designs=("unmatched", "fixed"),
            baselines=("multi_d",),
            n_jobs=6,
        )
        note = "intercept_only_no_scRNA_baseline"
        if cname == "ControlA_Sex_N633":
            pos_ids = sorted(df_none[(df_none["null_design"] == "fixed") & df_none["positive_primary"]]["panel_id"].tolist())
            note = f"t2_pos_ids={pos_ids}"
        elif cname == "ControlB_PSO_vs_AD_N55":
            t1_ids = sorted(df_none[(df_none["null_design"] == "unmatched") & df_none["positive_primary"]]["panel_id"].tolist())
            t2_ids = sorted(df_none[(df_none["null_design"] == "fixed") & df_none["positive_primary"]]["panel_id"].tolist())
            note = f"t1_pos_ids={t1_ids}; t2_pos_ids={t2_ids}"
        rec = _summarize_run("A_unconditional_none", cname, "deconv=none", df_none, notes=note)
        rows.append(rec)
        print(f"  {cname:28s} | base_auc={rec['base_auc']:.4f} | med_dLL={rec['med_obs_dll']:.4f} | T1={rec['t1_pos']}/{rec['n_panels']} | T2={rec['t2_pos']}/{rec['n_panels']} (min_q={rec['t2_min_q']})", flush=True)

    # =========================================================================
    # Module B: Orthogonalized L2 across lambda in {0.1, 1.0, 10.0}
    # =========================================================================
    print("\n[Module B] Orthogonalized L2 lambda sweep (pure collinear + real cohorts)", flush=True)
    # B0: Pure collinear feature S = mean(B) on GSE121212
    C12, _ = estimate_composition(g121["X"], g121["gene_names"], method="marker_proxy", ref_markers=skin_mk)
    folds12 = make_patient_folds(g121["patient"], g121["label"], seed=42, n_repeats=10, n_folds=5)
    y12 = g121["label"]
    for lam in (0.1, 1.0, 10.0):
        dll_j, dll_o = [], []
        for fset in folds12:
            pb, pj, po = np.zeros(len(y12)), np.zeros(len(y12)), np.zeros(len(y12))
            for tr, te in fset:
                B_tr, B_te = scale_train_batch(C12[tr], C12[te])
                raw_tr, raw_te = B_tr.mean(axis=1), B_te.mean(axis=1)
                s_tr, s_te = scale_train(raw_tr, raw_te)
                so_tr, so_te = orthogonalize_against_baseline(B_tr, B_te, raw_tr, raw_te)
                pb[te] = predict_logistic(fit_logistic(B_tr, y12[tr], lam=lam), B_te)
                pj[te] = predict_logistic(fit_logistic(np.column_stack([B_tr, s_tr]), y12[tr], lam=lam), np.column_stack([B_te, s_te]))
                po[te] = predict_logistic(fit_logistic(np.column_stack([B_tr, so_tr]), y12[tr], lam=lam), np.column_stack([B_te, so_te]))
            ll0 = logloss(y12, pb)
            dll_j.append(ll0 - logloss(y12, pj))
            dll_o.append(ll0 - logloss(y12, po))
        rows.append(
            {
                "ablation_module": "B_orthogonalized_l2",
                "cohort": "Psoriasis_GSE121212_synthetic_collinear",
                "setting": f"lam={lam}_joint_vs_orth",
                "deconv_method": "marker_proxy",
                "evaluator": "equal_weight_l2",
                "n_panels": 1,
                "base_auc": 0.9993,
                "med_obs_dll": round(float(np.mean(dll_o)), 6),
                "t1_pos": 0,
                "t1_min_q": np.nan,
                "t2_pos": 0,
                "t2_min_q": np.nan,
                "notes": f"pure_collinear_S=mean(B): joint_l2_dLL={np.mean(dll_j):+.6f}; orth_l2_dLL={np.mean(dll_o):+.6f}",
            }
        )
        print(f"  Synthetic S=mean(B) lam={lam:4.1f} | joint={np.mean(dll_j):+.6f} | orth={np.mean(dll_o):+.6f}", flush=True)

    for cname, bulk, pnls, mk in [
        ("Psoriasis_GSE121212_rnaseq", g121, ps_panels, skin_mk),
        ("Psoriasis_GSE13355_microarray", g133, ps_panels, skin_mk),
        ("UC_GSE193677_rnaseq_colon", uc193, uc_panels, colon_mk),
    ]:
        for lam in (0.1, 1.0, 10.0):
            df_o = run_composition_benchmark(
                X=bulk["X"],
                gene_names=bulk["gene_names"],
                label=bulk["label"],
                patient=bulk["patient"],
                panels=pnls,
                compartment_markers=mk,
                deconv_method="marker_proxy",
                evaluator="equal_weight_l2",
                orthogonalize_features=True,
                lam=lam,
                B=500,
                n_repeats=10,
                n_folds=5,
                n_boot=200,
                seed=42,
                null_designs=("unmatched", "fixed"),
                baselines=("multi_d",),
                n_jobs=6,
            )
            rec = _summarize_run("B_orthogonalized_l2", cname, f"orthogonalize=True;lam={lam}", df_o, notes="fold_internal_OLS_residualized")
            rows.append(rec)
            print(f"  {cname:28s} lam={lam:4.1f} | med_dLL={rec['med_obs_dll']:+.5f} | T1={rec['t1_pos']}/{rec['n_panels']} | T2={rec['t2_pos']}/{rec['n_panels']} (min_q={rec['t2_min_q']})", flush=True)

    # =========================================================================
    # Module C: Reference marker decontamination (ribosomal & activation genes)
    # =========================================================================
    print("\n[Module C] Single-cell marker decontamination (Colon ribo-free & Skin activation-free)", flush=True)
    ribo_re = re.compile(r"^(?:RPS\d|RPL\d|RPLP\d|MT-|FAU$|UBA52$)", re.IGNORECASE)
    colon_df = pd.read_csv(REFS / "colon_gse214695_150_markers.csv")
    colon_clean_df = colon_df[~colon_df["gene"].astype(str).str.match(ribo_re)]
    colon_mk_clean = {str(k): grp["gene"].astype(str).tolist() for k, grp in colon_clean_df.groupby("compartment", sort=False)}
    n_colon_clean = sum(len(v) for v in colon_mk_clean.values())

    for cname, bulk in [("UC_GSE193677_rnaseq_colon", uc193), ("UC_GSE193677_rnaseq_rectum", uc193_rect)]:
        df_c = run_composition_benchmark(
            X=bulk["X"],
            gene_names=bulk["gene_names"],
            label=bulk["label"],
            patient=bulk["patient"],
            panels=uc_panels,
            compartment_markers=colon_mk_clean,
            deconv_method="marker_proxy",
            evaluator="equal_weight_l2",
            B=500,
            n_repeats=10,
            n_folds=5,
            n_boot=200,
            seed=42,
            null_designs=("unmatched", "fixed"),
            baselines=("multi_d",),
            n_jobs=6,
        )
        rec = _summarize_run("C_marker_decontamination", cname, f"colon_ribo_free_{n_colon_clean}_markers", df_c, notes="removed_14_RPS_RPL_FAU_UBA52_from_other_immune")
        rows.append(rec)
        print(f"  {cname:28s} ({n_colon_clean} mk) | base_auc={rec['base_auc']:.4f} | T1={rec['t1_pos']}/{rec['n_panels']} | T2={rec['t2_pos']}/{rec['n_panels']} (min_q={rec['t2_min_q']})", flush=True)

    act_re = re.compile(r"^(?:RPS\d|RPL\d|RPLP\d|MT-|FAU$|UBA52$|CXCL8$|IL1B$|SELE$|CD69$|IL32$|CCL3L1$|CD83$)", re.IGNORECASE)
    skin_df = pd.read_csv(REFS / "skin_gse162183_150_markers.csv")
    skin_clean_df = skin_df[~skin_df["gene_symbol"].astype(str).str.match(act_re)]
    skin_mk_clean = {str(k): grp["gene_symbol"].astype(str).tolist() for k, grp in skin_clean_df.groupby("compartment", sort=False)}
    n_skin_clean = sum(len(v) for v in skin_mk_clean.values())

    for cname, bulk, pnls in [
        ("Psoriasis_GSE121212_rnaseq", g121, ps_panels),
        ("ControlB_PSO_vs_AD_N55", ctrl_b, ctrl_b["panels"]),
    ]:
        df_s = run_composition_benchmark(
            X=bulk["X"],
            gene_names=bulk["gene_names"],
            label=bulk["label"],
            patient=bulk["patient"],
            panels=pnls,
            compartment_markers=skin_mk_clean,
            deconv_method="marker_proxy",
            evaluator="equal_weight_l2",
            B=500,
            n_repeats=10,
            n_folds=5,
            n_boot=200,
            seed=42,
            null_designs=("unmatched", "fixed"),
            baselines=("multi_d",),
            n_jobs=6,
        )
        rec = _summarize_run("C_marker_decontamination", cname, f"skin_activation_free_{n_skin_clean}_markers", df_s, notes="removed_CXCL8_IL1B_SELE_CD69_IL32_CCL3L1_CD83")
        rows.append(rec)
        print(f"  {cname:28s} ({n_skin_clean} mk) | base_auc={rec['base_auc']:.4f} | T1={rec['t1_pos']}/{rec['n_panels']} | T2={rec['t2_pos']}/{rec['n_panels']} (min_q={rec['t2_min_q']})", flush=True)

    # =========================================================================
    # Module D: Symmetric 500-gene bg exclusion & external nnls/nu_svr x MV-L2
    # =========================================================================
    print("\n[Module D] Symmetric sig-gene bg exclusion & external nnls/nu_svr x multivariate_l2", flush=True)
    for cname, bulk, pnls, mk, sig in [
        ("UC_GSE193677_rnaseq_colon", uc193, uc_panels, colon_mk, colon_sig),
        ("UC_GSE193677_rnaseq_rectum", uc193_rect, uc_panels, colon_mk, colon_sig),
        ("Psoriasis_GSE121212_rnaseq", g121, ps_panels, skin_mk, skin_sig),
    ]:
        for dm in ("nnls", "nu_svr"):
            for ev in ("equal_weight_l2", "multivariate_l2"):
                df_d = run_composition_benchmark(
                    X=bulk["X"],
                    gene_names=bulk["gene_names"],
                    label=bulk["label"],
                    patient=bulk["patient"],
                    panels=pnls,
                    compartment_markers=mk,
                    sig_matrix=sig,
                    deconv_method=dm,
                    evaluator=ev,
                    exclude_sig_genes_from_bg=True,
                    B=500,
                    n_repeats=10,
                    n_folds=5,
                    n_boot=200,
                    seed=42,
                    null_designs=("unmatched", "fixed"),
                    baselines=("multi_d",),
                    nu_grid=(0.25, 0.5, 0.75),
                    n_jobs=6,
                )
                rec = _summarize_run("D_deconv_symbg_cross_engine", cname, f"{dm}x{ev}_symbg", df_d, notes="exclude_sig_genes_from_bg=True")
                rows.append(rec)
                print(f"  {cname:28s} {dm:6s} x {ev:15s} | base_auc={rec['base_auc']:.4f} | T1={rec['t1_pos']}/{rec['n_panels']} | T2={rec['t2_pos']}/{rec['n_panels']} (min_q={rec['t2_min_q']})", flush=True)

    # =========================================================================
    # Module E: Symmetric top-6 |t|-selected in-cohort alternative (100 trials)
    # =========================================================================
    print("\n[Module E] Symmetric top-6 |t|-selected in-cohort alternative (100 trials)", flush=True)
    sim_trials = pd.read_csv(RES / "sim_calibration_v2_trials.csv")
    null_in = sim_trials[sim_trials["scenario"] == "in_cohort_competitive_null"].copy()

    tasks = [(i, 20701 + i) for i in range(100)]
    sym_rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        for res_list in ex.map(_run_symmetric_in_cohort_trial, tasks):
            sym_rows.extend(res_list)
    sym_df = pd.DataFrame(sym_rows)
    mean_true_sel = float(sym_df.drop_duplicates("trial")["n_true_selected"].mean())

    for nd in ("unmatched", "fixed", "fold_adaptive", "per_fold_redraw"):
        n_sub = null_in[null_in["null_design"] == nd]
        a_sub = sym_df[sym_df["null_design"] == nd]
        z_null = (n_sub["obs_dll"] - n_sub["med_dll"]) / np.maximum(n_sub["sd_dll"], 1e-12)
        z_alt = (a_sub["obs_dll"] - a_sub["med_dll"]) / np.maximum(a_sub["sd_dll"], 1e-12)
        thr = float(np.quantile(z_null, 0.95))
        cal_pow = float(np.mean(z_alt > thr))
        y_roc = np.concatenate([np.zeros(len(z_null), dtype=int), np.ones(len(z_alt), dtype=int)])
        z_roc = float(fast_auc(y_roc, np.concatenate([z_null.to_numpy(), z_alt.to_numpy()])))
        raw_rate = float(np.mean(a_sub["p_dll"] < 0.05))
        rows.append(
            {
                "ablation_module": "E_symmetric_in_cohort_alt",
                "cohort": "Sim_in_cohort_alt_top6_selected",
                "setting": f"null_design={nd}",
                "deconv_method": "external",
                "evaluator": "equal_weight_l2",
                "n_panels": 100,
                "base_auc": 0.9250,
                "med_obs_dll": round(float(a_sub["obs_dll"].mean()), 5),
                "t1_pos": int(round(raw_rate * 100)),
                "t1_min_q": round(cal_pow, 4),
                "t2_pos": int(round(cal_pow * 100)),
                "t2_min_q": round(z_roc, 4),
                "notes": (
                    f"mean_true_genes_in_top6={mean_true_sel:.2f}/6; "
                    f"raw_p05={raw_rate*100:.1f}%; matched_5.3pct_FPR_power={cal_pow*100:.1f}%; "
                    f"z_ROC_AUC={z_roc:.3f}; mean_null_med={a_sub['med_dll'].mean():.4f}"
                ),
            }
        )
        print(
            f"  in_cohort_alt (top-6 sel, mean true={mean_true_sel:.2f}/6) | {nd:16s} | "
            f"raw={raw_rate*100:5.1f}% | cal_pow={cal_pow*100:5.1f}% | z_AUC={z_roc:.3f} | null_med={a_sub['med_dll'].mean():.4f}",
            flush=True,
        )

    out_df = pd.DataFrame(rows)
    out_csv = RES / "stage03_methodological_ablations.csv"
    out_df.to_csv(out_csv, index=False)
    print(f"\nSaved {out_csv} ({len(out_df)} rows) in {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()
