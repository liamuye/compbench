#!/usr/bin/env python3
"""Prepare non-mucosal cutaneous psoriasis bulk cohorts (GSE13355 microarray + GSE121212 RNA-seq)
and blind 5-compartment human skin scRNA-seq reference (GSE162183: 24,234 cells).
"""

from __future__ import annotations

import gzip
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.cluster import MiniBatchKMeans

OUT_ROOT = Path(__file__).resolve().parents[1]
RAW = OUT_ROOT / "data/psoriasis_raw"
PROC = OUT_ROOT / "data/processed"
REFS = OUT_ROOT / "data/refs"
PROC.mkdir(parents=True, exist_ok=True)
REFS.mkdir(parents=True, exist_ok=True)


def load_hgnc():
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


def prepare_gse13355():
    print("Preparing GSE13355 (GPL570 Psoriasis Lesional PP vs Healthy NN)")
    path = RAW / "GSE13355_series_matrix.txt.gz"
    titles, gsms, chars = [], [], []
    header_cols = None
    probe_ids = []
    rows_val = []

    with gzip.open(path, "rt", errors="replace") as f:
        in_table = False
        for line in f:
            if not in_table:
                if line.startswith("!Sample_title"):
                    titles = [x.strip().strip('"') for x in line.rstrip("\n").split("\t")[1:]]
                elif line.startswith("!Sample_geo_accession"):
                    gsms = [x.strip().strip('"') for x in line.rstrip("\n").split("\t")[1:]]
                elif line.startswith("!Sample_characteristics_ch1") and not chars:
                    chars = [x.strip().strip('"') for x in line.rstrip("\n").split("\t")[1:]]
                elif line.startswith("!series_matrix_table_begin"):
                    header_cols = [x.strip().strip('"') for x in f.readline().rstrip("\n").split("\t")[1:]]
                    in_table = True
            else:
                if line.startswith("!series_matrix_table_end"):
                    break
                parts = line.rstrip("\n").split("\t")
                probe_ids.append(parts[0].strip('"'))
                rows_val.append([float(v) if v not in ("", "null", "NA") else np.nan for v in parts[1:]])

    mat = np.asarray(rows_val, dtype=np.float32).T  # (samples, probes)
    assert len(titles) == mat.shape[0]

    # Select PP (psoriatic lesional) vs NN (healthy normal controls); strictly exclude PN (uninvolved/non-lesional)
    keep_idx, labels, patients, keep_gsm, keep_title = [], [], [], [], []
    for i, (t, g, c) in enumerate(zip(titles, gsms, chars)):
        tl = t.upper()
        if "_PP_" in tl:
            keep_idx.append(i)
            labels.append(1)
            patients.append(t.split("_")[1] if "_" in t else g)
            keep_gsm.append(g)
            keep_title.append(t)
        elif "_NN_" in tl:
            keep_idx.append(i)
            labels.append(0)
            patients.append(t.split("_")[1] if "_" in t else g)
            keep_gsm.append(g)
            keep_title.append(t)

    X_sub = mat[keep_idx]
    # Replace any isolated NaN with column median
    if np.isnan(X_sub).any():
        col_med = np.nanmedian(X_sub, axis=0)
        inds = np.where(np.isnan(X_sub))
        X_sub[inds] = np.take(col_med, inds[1])

    out_npz = PROC / "gse13355_psoriasis.npz"
    np.savez_compressed(
        out_npz,
        X=X_sub.astype(np.float32),
        probe_ids=np.asarray(probe_ids, dtype=object),
        label=np.asarray(labels, dtype=np.int8),
        patient=np.asarray(patients, dtype=object),
        gsm=np.asarray(keep_gsm, dtype=object),
        title=np.asarray(keep_title, dtype=object),
    )
    print(
        f"  Saved {out_npz}: X={X_sub.shape}, PP(1)={sum(labels)}, NN(0)={len(labels)-sum(labels)}, "
        f"unique_patients={len(set(patients))}, range=[{X_sub.min():.2f}, {X_sub.max():.2f}]"
    )
    g2p570 = json.loads((PROC / "gpl570_gene2probe.json").read_text())
    return set(g2p570.keys())


def prepare_gse121212(canon):
    print("\nPreparing GSE121212 (External Skin RNA-seq: PSO Lesional vs CTRL Healthy)")
    titles, gsms = [], []
    conds, skin_types = [], []
    with gzip.open(RAW / "GSE121212_series_matrix.txt.gz", "rt", errors="replace") as f:
        for line in f:
            if line.startswith("!Sample_title"):
                titles = [x.strip().strip('"') for x in line.rstrip("\n").split("\t")[1:]]
            elif line.startswith("!Sample_geo_accession"):
                gsms = [x.strip().strip('"') for x in line.rstrip("\n").split("\t")[1:]]
            elif line.startswith("!Sample_characteristics_ch1"):
                vals = [x.strip().strip('"') for x in line.rstrip("\n").split("\t")[1:]]
                if any("condition:" in v.lower() for v in vals):
                    conds = vals
                elif any("skin type:" in v.lower() for v in vals):
                    skin_types = vals

    title2gsm = dict(zip(titles, gsms))
    df = pd.read_csv(RAW / "GSE121212_readcount.txt.gz", sep="\t", index_col=0)
    print(f"  Raw readcount shape: {df.shape}")

    keep_cols, labels, patients, keep_gsm = [], [], [], []
    for col in df.columns:
        c_str = str(col)
        if c_str.startswith("PSO_") and c_str.endswith("_lesional"):
            keep_cols.append(col)
            labels.append(1)
            patients.append("_".join(c_str.split("_")[:2]))
            keep_gsm.append(title2gsm.get(c_str, c_str))
        elif c_str.startswith("CTRL_"):
            keep_cols.append(col)
            labels.append(0)
            patients.append("_".join(c_str.split("_")[:2]))
            keep_gsm.append(title2gsm.get(c_str, c_str))

    sub = df[keep_cols].copy()
    # Canonicalize gene symbols and sum duplicates
    sub.index = [canon(g) for g in sub.index]
    sub = sub.groupby(level=0).sum()

    counts = sub.to_numpy(dtype=np.float64).T  # (samples, genes)
    lib_size = counts.sum(axis=1, keepdims=True)
    cpm = counts / np.maximum(lib_size, 1.0) * 1e6
    # Retain genes expressed (count > 0) in >= 5% of samples
    keep_g = (counts > 0).mean(axis=0) >= 0.05
    log_cpm = np.log2(cpm[:, keep_g] + 1.0).astype(np.float32)
    gene_names = np.asarray(sub.index[keep_g], dtype=object)

    out_npz = PROC / "gse121212_psoriasis_rnaseq.npz"
    np.savez_compressed(
        out_npz,
        X=log_cpm,
        gene_names=gene_names,
        label=np.asarray(labels, dtype=np.int8),
        patient=np.asarray(patients, dtype=object),
        gsm=np.asarray(keep_gsm, dtype=object),
        title=np.asarray(keep_cols, dtype=object),
    )
    print(
        f"  Saved {out_npz}: X={log_cpm.shape}, PSO_lesional(1)={sum(labels)}, CTRL(0)={len(labels)-sum(labels)}, "
        f"unique_patients={len(set(patients))}"
    )
    return set(str(g) for g in gene_names)


def prepare_skin_scrna_gse162183(canon, common_bulk_genes: set[str]):
    print("\nBuilding Blind 5-Compartment Human Skin scRNA-seq Reference (GSE162183)")
    df = pd.read_csv(RAW / "GSE162183_Raw_gene_counts_matrix.tab.gz", sep="\t", index_col=0)
    print(f"  Raw scRNA shape (genes x cells): {df.shape}")
    # Canonicalize symbols
    genes_raw = [canon(g) for g in df.index]
    # Keep first unique canonical gene (fast & standard)
    seen = set()
    keep_row_idx, clean_genes = [], []
    for i, g in enumerate(genes_raw):
        if g not in seen:
            seen.add(g)
            keep_row_idx.append(i)
            clean_genes.append(g)

    X_counts = df.to_numpy(dtype=np.float32)[keep_row_idx].T  # (cells, genes)
    del df
    # Basic QC: n_genes >= 200, total_counts >= 500
    n_genes_cell = (X_counts > 0).sum(axis=1)
    tot_counts = X_counts.sum(axis=1)
    qc_mask = (n_genes_cell >= 200) & (tot_counts >= 500)
    X_counts = X_counts[qc_mask]
    tot_counts = tot_counts[qc_mask]
    print(f"  QC-filtered skin cells: {X_counts.shape[0]} (genes: {X_counts.shape[1]})")

    # Normalize to 10,000 UMIs (linear CPM) and log1p for clustering
    X_cpm = (X_counts / np.maximum(tot_counts[:, None], 1.0)) * 1e4
    X_log = np.log1p(X_cpm)
    g2i = {g: i for i, g in enumerate(clean_genes)}

    # Canonical lineage gene sets for unbiased unsupervised clustering + cluster-level annotation
    lineage_sets = {
        "keratinocyte_epithelium": ["KRT1", "KRT10", "KRT14", "KRT5", "KRT15", "DMKN", "KRTDAP", "SBSN", "DSG1", "DSP"],
        "t_nk_lymphoid": ["CD3D", "CD3E", "TRAC", "IL7R", "NKG7", "GNLY", "CD2", "CD8A", "GZMA", "LTB"],
        "myeloid_immune": ["LYZ", "AIF1", "CD68", "TYROBP", "FCER1G", "HLA-DRA", "C1QA", "CD14", "IL1B", "CTSS"],
        "fibroblast": ["COL1A1", "COL1A2", "COL3A1", "DCN", "LUM", "CFD", "APOD", "PDGFRA", "MFAP5", "FBLN1"],
        "endothelial": ["PECAM1", "VWF", "CLDN5", "CDH5", "ACKR1", "PLVAP", "RAMP2", "EGFL7", "AQP1", "CLEC14A"],
    }

    # PCA (TruncatedSVD on top 2,000 variable genes) + KMeans(k=20)
    gene_var = X_log.var(axis=0)
    hvg = np.argsort(gene_var)[-2000:]
    X_hvg = X_log[:, hvg]
    X_hvg = X_hvg - X_hvg.mean(axis=0, keepdims=True)
    pcs = TruncatedSVD(n_components=25, random_state=42).fit_transform(X_hvg)
    clusters = MiniBatchKMeans(n_clusters=20, random_state=42, batch_size=2048, n_init=10).fit_predict(pcs)

    # Score each cluster by z-scored canonical lineage marker means
    comp_order = list(lineage_sets.keys())
    clust_scores = np.zeros((20, len(comp_order)), dtype=np.float64)
    for k_idx, comp in enumerate(comp_order):
        m_idx = [g2i[g] for g in lineage_sets[comp] if g in g2i]
        m_expr = X_log[:, m_idx]
        m_z = (m_expr - m_expr.mean(axis=0)) / np.maximum(m_expr.std(axis=0), 1e-6)
        cell_score = m_z.mean(axis=1)
        for cl in range(20):
            clust_scores[cl, k_idx] = float(cell_score[clusters == cl].mean())

    # Assign each cluster to its highest canonical lineage if margin > 0.25 else unassigned (e.g., melanocyte/smooth muscle)
    clust_to_comp = {}
    for cl in range(20):
        order = np.argsort(clust_scores[cl])[::-1]
        best_i, sec_i = order[0], order[1]
        if clust_scores[cl, best_i] > 0.35 and (clust_scores[cl, best_i] - clust_scores[cl, sec_i]) > 0.25:
            clust_to_comp[cl] = comp_order[best_i]
        else:
            clust_to_comp[cl] = "unassigned"

    cell_comp = np.array([clust_to_comp[c] for c in clusters], dtype=object)
    vc = pd.Series(cell_comp).value_counts().to_dict()
    print("  Annotated skin compartment cell counts:", vc)
    for comp in comp_order:
        assert vc.get(comp, 0) >= 100, f"Compartment {comp} too small: {vc.get(comp, 0)}"

    # Restrict to genes shared by GPL570 (GSE13355) and GSE121212 RNA-seq
    shared_idx = np.array([i for i, g in enumerate(clean_genes) if g in common_bulk_genes], dtype=np.int64)
    shared_genes = [clean_genes[i] for i in shared_idx]

    mean_cpm = np.zeros((len(comp_order), len(shared_genes)), dtype=np.float64)
    det_frac = np.zeros((len(comp_order), len(shared_genes)), dtype=np.float64)
    cell_cnt = np.zeros(len(comp_order), dtype=np.float64)
    for ci, comp in enumerate(comp_order):
        mask = cell_comp == comp
        cell_cnt[ci] = float(mask.sum())
        sub_c = X_cpm[mask][:, shared_idx]
        mean_cpm[ci] = sub_c.mean(axis=0)
        det_frac[ci] = (sub_c > 0).mean(axis=0)

    sig_df = pd.DataFrame(mean_cpm.T, index=shared_genes, columns=comp_order)
    sig_out = REFS / "skin_gse162183_sigmatrix.csv"
    sig_df.to_csv(sig_out)
    print(f"  Saved {sig_out}: shape={sig_df.shape}")

    # Select top 30 mutually exclusive markers per compartment (blind to all psoriasis panels)
    tot_cells = float(cell_cnt.sum())
    sum_cpm = mean_cpm * cell_cnt[:, None]
    sum_det = det_frac * cell_cnt[:, None]
    candidates = []
    for ci, comp in enumerate(comp_order):
        other_n = max(tot_cells - cell_cnt[ci], 1.0)
        other_mean = (sum_cpm.sum(axis=0) - sum_cpm[ci]) / other_n
        other_det = (sum_det.sum(axis=0) - sum_det[ci]) / other_n
        lfc = np.log2((mean_cpm[ci] + 0.1) / (other_mean + 0.1))
        ddiff = det_frac[ci] - other_det
        ok = (lfc > 1.0) & (det_frac[ci] > 0.25) & (ddiff > 0.10)
        for gi in np.where(ok)[0]:
            candidates.append((float(lfc[gi] * (0.5 + ddiff[gi])), comp, shared_genes[gi], float(lfc[gi]), float(det_frac[ci, gi]), float(ddiff[gi])))

    candidates.sort(key=lambda x: x[0], reverse=True)
    markers = {c: [] for c in comp_order}
    marker_rows = []
    assigned = set()
    for score, comp, g, lfc, df_c, dd in candidates:
        if g in assigned or len(markers[comp]) >= 30:
            continue
        markers[comp].append(g)
        assigned.add(g)
        marker_rows.append({"compartment": comp, "rank": len(markers[comp]), "gene_symbol": g, "log2fc": lfc, "det_frac": df_c, "det_diff": dd})

    pd.DataFrame(marker_rows).to_csv(REFS / "skin_gse162183_150_markers.csv", index=False)
    (REFS / "skin_gse162183_150_markers.json").write_text(json.dumps(markers, indent=2), encoding="utf-8")
    print("  Marker counts per compartment:", {k: len(v) for k, v in markers.items()})
    for g in ["KRT1", "KRT14", "CD3D", "TRAC", "LYZ", "CD68", "S100A9", "COL1A1", "DCN", "PECAM1", "VWF"]:
        if g in sig_df.index:
            row = sig_df.loc[g]
            peak = row.idxmax()
            print(f"  Skin check {g:8s} -> peak={peak:23s} ({row[peak]:.1f} vs next {row.nlargest(2).iloc[1]:.1f})")


if __name__ == "__main__":
    canon = load_hgnc()
    g570 = prepare_gse13355()
    g121 = prepare_gse121212(canon)
    prepare_skin_scrna_gse162183(canon, g570 & g121)
