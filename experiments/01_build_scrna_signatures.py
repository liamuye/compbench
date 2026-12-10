#!/usr/bin/env python3
"""Build linear-scale single-cell CPM signature matrices for Oral (GSE164241) and Colon (GSE214695),
and export clean 42-panel oral catalog JSON/TSV.
"""

from __future__ import annotations

import gzip
import json
import shutil
import tarfile
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmread

from compbench.deconv import build_signature_matrix_from_h5ad

OUT_ROOT = Path(__file__).resolve().parents[1]
RAW_SCRNA = Path(os.environ.get("COMPBENCH_RAW_SCRNA_DIR", str(OUT_ROOT / "data/raw_scrna")))
REFS = OUT_ROOT / "data/refs"
PROC = OUT_ROOT / "data/processed"
REFS.mkdir(parents=True, exist_ok=True)
PROC.mkdir(parents=True, exist_ok=True)


def load_hgnc_canonicalizer():
    hgnc = pd.read_csv(
        REFS / "hgnc_complete_set.txt.gz",
        sep="\t",
        dtype=str,
        low_memory=False,
    )
    hgnc_app = hgnc[hgnc["status"] == "Approved"]
    approved = set(hgnc_app["symbol"].dropna())
    alias2sym: dict[str, str] = {}
    for _, r in hgnc_app.iterrows():
        sym = r["symbol"]
        if pd.isna(sym):
            continue
        for col in ("prev_symbol", "alias_symbol"):
            val = r[col]
            if pd.notna(val):
                for tok in str(val).split("|"):
                    tok = tok.strip()
                    if tok and tok not in approved and tok not in alias2sym:
                        alias2sym[tok] = sym

    def canon(s: str) -> str:
        s = str(s).strip()
        return s if s in approved else alias2sym.get(s, s)

    return canon


def build_oral_signature():
    print("Building Oral GSE164241 (Williams) 5-Compartment Linear CPM Signature Matrix")
    gpl570_genes = set(
        json.loads((PROC / "gpl570_gene2probe.json").read_text()).keys()
    )
    comp_map = {
        "Plasma": "plasma",
        "T": "other_immune",
        "Macrophage": "other_immune",
        "B": "other_immune",
        "Mast": "other_immune",
        "Neutrophil": "other_immune",
        "Epithelial": "epithelium",
        "Fibroblast": "fibroblast",
        "SmoothMuscle": "fibroblast",
        "Endothelial": "endothelial",
        "Lymphatic": "endothelial",
    }
    h5_env = os.environ.get("COMPBENCH_ORAL_H5AD")
    h5_path = Path(h5_env) if h5_env else (RAW_SCRNA / "williams_processed.h5ad")
    if not h5_path.exists():
        print(f"  [skip] Raw GSE164241 .h5ad not found at {h5_path}; using bundled {REFS / 'oral_gse164241_sigmatrix.csv'}.")
        return
    sig_df, markers = build_signature_matrix_from_h5ad(
        h5_path,
        celltype_col="celltype",
        compartment_map=comp_map,
        allowed_genes=gpl570_genes,
        top_n_markers=30,
        chunk_size=5000,
    )
    col_order = ["plasma", "other_immune", "epithelium", "fibroblast", "endothelial"]
    sig_df = sig_df[col_order]
    out_csv = REFS / "oral_gse164241_sigmatrix.csv"
    sig_df.to_csv(out_csv)
    print(f"Saved {out_csv}: shape={sig_df.shape}")
    for g in ["JCHAIN", "MZB1", "KRT5", "KRT14", "COL1A1", "DCN", "PECAM1", "VWF", "CD3D", "LYZ", "FCGR3B"]:
        if g in sig_df.index:
            row = sig_df.loc[g]
            peak = row.idxmax()
            print(f"  Oral check {g:8s} -> peak={peak:13s} ({row[peak]:.1f} vs next {row.nlargest(2).iloc[1]:.1f})")


def build_colon_signature(canon):
    print("\nBuilding Colon GSE214695 5-Compartment Linear CPM Signature Matrix")
    g2p87 = json.loads((PROC / "gpl13158_gene2probe.json").read_text())
    g2p193 = json.loads((PROC / "gse193677_gene2probe.json").read_text())
    common_genes = set(g2p87.keys()) & set(g2p193.keys())

    annot_path = RAW_SCRNA / "GSE214695_cell_annotation.csv.gz"
    tar_path = RAW_SCRNA / "GSE214695_RAW.tar"
    if not (annot_path.exists() and tar_path.exists()):
        print(f"  [skip] Raw GSE214695 scRNA files not found under {RAW_SCRNA}; using bundled {REFS / 'colon_gse214695_sigmatrix.csv'}.")
        return
    annot = pd.read_csv(annot_path)
    annot = annot[annot["sample"].str.startswith(("HC", "UC"))].copy()
    annot["barcode"] = annot["Unnamed: 0"].str.extract(r"([ACGT]+-\d+)$")

    PLASMA = {"PC IgA", "PC IgG", "PC IgA heat shock", "PC IgA IgM", "PC  immediate early response"}
    EPITHELIUM = {
        "Colonocytes", "Epithelium Ribhi", "Goblet", "Secretory progenitor", "Cycling TA",
        "Tuft cells", "BEST4 OTOP2", "Enteroendocrine", "Paneth-like",
    }
    FIBROBLAST = {
        "S1", "Fibroblasts", "S2a", "Inflammatory fibroblasts", "S2b", "S3",
        "Pericytes", "Myofibroblasts", "FRCs",
    }
    ENDOTHELIAL = {"Endothelium"}
    OTHER_IMMUNE = {
        "CD4", "CD8", "B cell", "Tregs", "T cells CCL20", "gd IEL", "Mast", "Ribhi T cells",
        "DN", "M2", "IDA macrophage", "Inflammatory monocytes", "Naïve B cell", "M1", "M0",
        "MT T cells", "GC B cell", "Memory B cell", "N1", "N2", "N3", "Cycling T cells",
        "NK", "DCs", "ILC4", "MAIT", "Eosinophils", "Cycling myeloid",
    }

    def map_comp(x):
        if x in PLASMA:
            return "plasma"
        if x in OTHER_IMMUNE:
            return "other_immune"
        if x in EPITHELIUM:
            return "epithelium"
        if x in FIBROBLAST:
            return "fibroblast"
        if x in ENDOTHELIAL:
            return "endothelial"
        return "unassigned"

    annot["compartment"] = annot["nanostring_reference"].map(map_comp)
    col_order = ["plasma", "other_immune", "epithelium", "fibroblast", "endothelial"]
    comp_to_idx = {c: i for i, c in enumerate(col_order)}

    sample_to_tar = {f"HC{i}": f"HC-{i}" for i in range(1, 7)}
    sample_to_tar.update({f"UC{i}": f"UC-{i}" for i in range(1, 7)})

    clean_genes = None
    gene_idx_arr = None
    sum_cpm = None
    cell_cnt = np.zeros(len(col_order), dtype=np.float64)

    with tarfile.open(tar_path, "r") as tf:
        members = {m.name: m for m in tf.getmembers()}
        for samp, prefix in sample_to_tar.items():
            bc_name = next(n for n in members if f"_{prefix}_barcodes.tsv.gz" in n)
            ft_name = next(n for n in members if f"_{prefix}_features.tsv.gz" in n)
            mx_name = next(n for n in members if f"_{prefix}_matrix.mtx.gz" in n)

            sub_ann = annot[annot["sample"] == samp].set_index("barcode")
            bcs = [line.strip() for line in gzip.open(tf.extractfile(members[bc_name]), "rt")]
            fts = [line.strip().split("\t") for line in gzip.open(tf.extractfile(members[ft_name]), "rt")]
            syms = [canon(f[1] if len(f) > 1 else f[0]) for f in fts]

            if clean_genes is None:
                seen = set()
                g_idxs, g_names = [], []
                for gi, g in enumerate(syms):
                    if g not in seen and g in common_genes:
                        seen.add(g)
                        g_idxs.append(gi)
                        g_names.append(g)
                gene_idx_arr = np.asarray(g_idxs, dtype=np.int64)
                clean_genes = g_names
                sum_cpm = np.zeros((len(col_order), len(clean_genes)), dtype=np.float64)

            keep_cols, keep_comps = [], []
            for ci_col, bc in enumerate(bcs):
                if bc in sub_ann.index:
                    comp = sub_ann.loc[bc, "compartment"]
                    if isinstance(comp, pd.Series):
                        comp = comp.iloc[0]
                    if comp in comp_to_idx:
                        keep_cols.append(ci_col)
                        keep_comps.append(comp)
            if not keep_cols:
                continue

            mat = mmread(gzip.open(tf.extractfile(members[mx_name]), "rb")).tocsc()
            # cells x genes
            mat_cells = mat[:, keep_cols].T.tocsr().astype(np.float64)
            row_sums = np.asarray(mat_cells.sum(axis=1)).ravel()
            row_sums = np.where(row_sums <= 0, 1.0, row_sums)
            mat_cpm = sparse.diags(1e4 / row_sums) @ mat_cells
            mat_sub = mat_cpm[:, gene_idx_arr]
            keep_comps_arr = np.asarray(keep_comps)
            for c_name, ci in comp_to_idx.items():
                sel = np.where(keep_comps_arr == c_name)[0]
                if sel.size == 0:
                    continue
                sum_cpm[ci] += np.asarray(mat_sub[sel].sum(axis=0)).ravel()
                cell_cnt[ci] += sel.size

    mean_cpm = sum_cpm / np.maximum(cell_cnt[:, None], 1.0)
    sig_df = pd.DataFrame(mean_cpm.T, index=clean_genes, columns=col_order)
    out_csv = REFS / "colon_gse214695_sigmatrix.csv"
    sig_df.to_csv(out_csv)
    print(f"Saved {out_csv}: shape={sig_df.shape}, cells={cell_cnt.astype(int).tolist()}")
    for g in ["JCHAIN", "MZB1", "EPCAM", "KRT8", "COL1A1", "DCN", "PECAM1", "VWF", "CD3D", "LYZ", "S100A9"]:
        if g in sig_df.index:
            row = sig_df.loc[g]
            peak = row.idxmax()
            print(f"  Colon check {g:8s} -> peak={peak:13s} ({row[peak]:.1f} vs next {row.nlargest(2).iloc[1]:.1f})")


def export_oral_42_panels():
    print("\nVerifying Bundled Oral 42 Published Panels JSON & TSV")
    if (PROC / "oral_42_panels.json").exists() and (PROC / "oral_42_panels_metadata.tsv").exists():
        meta = pd.read_csv(PROC / "oral_42_panels_metadata.tsv", sep="\t")
        print(f"  Verified bundled oral catalog: {len(meta)} panels -> {PROC / 'oral_42_panels.json'}")
        return
    raise FileNotFoundError(f"Expected bundled oral panel catalog in {PROC}")


if __name__ == "__main__":
    canon = load_hgnc_canonicalizer()
    build_oral_signature()
    build_colon_signature(canon)
    export_oral_42_panels()
