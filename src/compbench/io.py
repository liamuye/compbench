"""Data loading and normalization utilities for CompBench."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def load_bulk_matrix(
    path: str | Path,
    transpose: bool = False,
    gene2probe_path: str | Path | None = None,
) -> dict[str, Any]:
    """Load bulk transcriptomic matrix from .npz, .csv, or .tsv.

    CSV/TSV input orientation defaults to `samples x genes` (rows = sample IDs in column 0,
    columns = HGNC gene symbols); pass `transpose=True` (CLI `--transpose`) for `genes x samples` tables.

    Returns a dictionary containing:
      - X: ndarray (N, G) float64
      - gene_names: list[str] of length G
      - sample_ids: list[str] of length N
      - optional label, patient, batch, region if present in .npz
    """
    p = Path(path)
    if p.suffix == ".npz":
        data = np.load(p, allow_pickle=True)
        X = np.asarray(data["X"], dtype=np.float64)
        if "gene_names" in data:
            features = [str(g) for g in data["gene_names"]]
        elif "probe_ids" in data:
            features = [str(g) for g in data["probe_ids"]]
        else:
            features = [f"F{i}" for i in range(X.shape[1])]

        if "gsm" in data:
            sample_ids = [str(s) for s in data["gsm"]]
        elif "sample_ids" in data:
            sample_ids = [str(s) for s in data["sample_ids"]]
        else:
            sample_ids = [f"S{i}" for i in range(X.shape[0])]

        out: dict[str, Any] = {
            "X": X,
            "gene_names": features,
            "sample_ids": sample_ids,
        }
        for opt_key in ("label", "patient", "batch", "region", "title"):
            if opt_key in data:
                out[opt_key] = data[opt_key]

        if gene2probe_path is not None:
            g2p = json.loads(Path(gene2probe_path).read_text(encoding="utf-8"))
            X_gene, gene_names = collapse_probes_to_genes(X, features, g2p, mode="max_mean")
            out["X_probe"] = X
            out["probe_ids"] = features
            out["gene2probe"] = g2p
            out["X"] = X_gene
            out["gene_names"] = gene_names
        return out

    sep = "\t" if p.suffix in (".tsv", ".txt") or str(p).endswith((".tsv.gz", ".txt.gz")) else ","
    df = pd.read_csv(p, sep=sep, index_col=0)
    if transpose:
        df = df.T
    X = df.to_numpy(dtype=np.float64)
    return {
        "X": X,
        "gene_names": [str(c) for c in df.columns],
        "sample_ids": [str(i) for i in df.index],
    }


def collapse_probes_to_genes(
    X: np.ndarray,
    probe_ids: list[str],
    gene2probe: dict[str, list[str]],
    mode: str = "max_mean",
) -> tuple[np.ndarray, list[str]]:
    """Collapse a probe-level matrix (N, P) to a gene-level matrix (N, G).

    Parameters
    ----------
    mode : {"max_mean", "max_var", "mean"}
        Rule for selecting or aggregating multiple probes per gene symbol.
    """
    X = np.asarray(X, dtype=np.float64)
    p2i = {str(p): i for i, p in enumerate(probe_ids)}
    sd = np.nanstd(X, axis=0, ddof=1)
    means = np.nanmean(X, axis=0)

    gene_names: list[str] = []
    cols: list[np.ndarray] = []
    for gene, probes in gene2probe.items():
        idxs = [p2i[p] for p in probes if p in p2i and np.isfinite(sd[p2i[p]]) and sd[p2i[p]] > 1e-8]
        if not idxs:
            continue
        if len(idxs) == 1:
            cols.append(X[:, idxs[0]])
        elif mode == "mean":
            cols.append(np.nanmean(X[:, idxs], axis=1))
        elif mode == "max_var":
            best = max(idxs, key=lambda j: (float(sd[j]), float(means[j])))
            cols.append(X[:, best])
        else:  # max_mean (label-free standard)
            best = max(idxs, key=lambda j: (float(means[j]), float(sd[j])))
            cols.append(X[:, best])
        gene_names.append(str(gene))

    if not cols:
        raise ValueError("No valid probes mapped to gene symbols.")
    return np.column_stack(cols), gene_names


def load_metadata(
    path: str | Path,
    sample_ids: list[str] | None = None,
    sample_col: str = "sample_id",
    label_col: str = "label",
    patient_col: str | None = "patient",
    batch_col: str | None = "batch",
) -> dict[str, np.ndarray]:
    """Load sample metadata CSV/TSV aligned to `sample_ids`."""
    p = Path(path)
    sep = "\t" if p.suffix in (".tsv", ".txt") else ","
    df = pd.read_csv(p, sep=sep)
    if sample_col in df.columns:
        df = df.set_index(sample_col)
    if sample_ids is not None:
        df.index = df.index.astype(str)
        missing = [s for s in sample_ids if s not in df.index]
        if missing:
            raise ValueError(f"Metadata missing {len(missing)} sample IDs, e.g. {missing[:5]}")
        df = df.loc[sample_ids]

    if label_col not in df.columns:
        raise ValueError(f"Label column '{label_col}' not found in metadata.")
    out: dict[str, np.ndarray] = {
        "sample_ids": df.index.astype(str).to_numpy(),
        "label": df[label_col].astype(int).to_numpy(),
    }
    if patient_col and patient_col in df.columns:
        out["patient"] = df[patient_col].astype(str).to_numpy()
    else:
        out["patient"] = df.index.astype(str).to_numpy()
    if batch_col and batch_col in df.columns:
        out["batch"] = df[batch_col].astype(str).to_numpy()
    return out


def load_panels(path: str | Path) -> tuple[dict[str, list[str]], dict[str, dict[str, int]]]:
    """Load gene panels (and optional pre-specified per-gene directions) from JSON/CSV/TSV."""
    p = Path(path)
    panels: dict[str, list[str]] = {}
    directions: dict[str, dict[str, int]] = {}
    if p.suffix == ".json":
        raw = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            for idx, item in enumerate(raw):
                if not isinstance(item, dict):
                    continue
                pid = str(item.get("panel_id") or item.get("id") or f"Panel_{idx+1}").strip()
                if isinstance(item.get("mapped"), list) and item["mapped"]:
                    genes = [str(m.get("symbol") or m.get("gene")).strip() for m in item["mapped"] if (m.get("symbol") or m.get("gene"))]
                    dirs = {
                        str(m.get("symbol") or m.get("gene")).strip(): int(m["direction_published"])
                        for m in item["mapped"]
                        if int(m.get("direction_published", 0)) in (-1, 1)
                    }
                    if dirs:
                        directions[pid] = dirs
                else:
                    genes = [str(g).strip() for g in (item.get("genes") or item.get("symbols") or []) if str(g).strip()]
                if genes:
                    panels[pid] = genes
            return panels, directions

        for pid, val in raw.items():
            if isinstance(val, list):
                panels[str(pid)] = [str(g).strip() for g in val if str(g).strip()]
            elif isinstance(val, dict):
                genes = val.get("genes") or val.get("symbols") or []
                panels[str(pid)] = [str(g).strip() for g in genes if str(g).strip()]
                if "directions" in val and isinstance(val["directions"], dict):
                    directions[str(pid)] = {
                        str(k).strip(): int(v) for k, v in val["directions"].items() if int(v) in (-1, 1)
                    }
        return panels, directions

    sep = "\t" if p.suffix in (".tsv", ".txt") else ","
    df = pd.read_csv(p, sep=sep)
    id_col = next((c for c in ("panel_id", "Panel_ID", "id", "panel") if c in df.columns), df.columns[0])
    gene_col = next(
        (c for c in ("genes", "mapped_genes", "genes_hgnc", "gene_symbols", "symbols") if c in df.columns),
        df.columns[1],
    )
    for _, row in df.iterrows():
        pid = str(row[id_col]).strip()
        raw_g = str(row[gene_col])
        sep_g = ";" if ";" in raw_g else ("," if "," in raw_g else "|")
        genes = [g.strip() for g in raw_g.split(sep_g) if g.strip() and g.strip().lower() != "nan"]
        if genes:
            panels[pid] = genes
    return panels, directions


def load_markers(path: str | Path) -> dict[str, list[str]]:
    """Load compartment marker lists from JSON or CSV/TSV."""
    p = Path(path)
    if p.suffix == ".json":
        raw = json.loads(p.read_text(encoding="utf-8"))
        return {str(k): [str(g).strip() for g in v] for k, v in raw.items()}
    sep = "\t" if p.suffix in (".tsv", ".txt") else ","
    df = pd.read_csv(p, sep=sep)
    comp_col = next((c for c in ("compartment", "celltype", "cell_type", "cluster") if c in df.columns), df.columns[0])
    gene_col = next(
        (c for c in ("gene_symbol", "gene", "symbol", "hgnc_symbol", "marker", "Gene") if c in df.columns),
        df.columns[1],
    )
    markers: dict[str, list[str]] = {}
    for comp, grp in df.groupby(comp_col, sort=False):
        markers[str(comp)] = [str(g).strip() for g in grp[gene_col].dropna().tolist()]
    return markers


def load_signature_matrix(path: str | Path) -> pd.DataFrame:
    """Load a linear-scale cell-type signature matrix (genes x compartments)."""
    p = Path(path)
    sep = "\t" if p.suffix in (".tsv", ".txt") else ","
    df = pd.read_csv(p, sep=sep, index_col=0)
    df.index = df.index.astype(str)
    return df.astype(np.float64)


def load_external_proportions(
    path: str | Path, sample_ids: list[str] | None = None
) -> pd.DataFrame:
    """Load externally computed cell-type proportions (samples x compartments)."""
    p = Path(path)
    sep = "\t" if p.suffix in (".tsv", ".txt") else ","
    df = pd.read_csv(p, sep=sep, index_col=0)
    df.index = df.index.astype(str)
    if sample_ids is not None:
        df = df.loc[[str(s) for s in sample_ids]]
    return df.astype(np.float64)


def load_discovery_abs_t(path: str | Path) -> dict[str, float]:
    """Load precomputed discovery-cohort |t| statistics from JSON or 2-column CSV/TSV."""
    p = Path(path)
    if p.suffix == ".json":
        raw = json.loads(p.read_text(encoding="utf-8"))
        return {str(k).strip(): abs(float(v)) for k, v in raw.items() if np.isfinite(float(v))}
    sep = "\t" if p.suffix in (".tsv", ".txt") else ","
    df = pd.read_csv(p, sep=sep)
    gene_col = next((c for c in ("gene", "gene_symbol", "symbol", "hgnc_symbol") if c in df.columns), df.columns[0])
    t_col = next((c for c in ("abs_t", "abs_welch_t", "t", "welch_t", "stat") if c in df.columns), df.columns[1])
    out: dict[str, float] = {}
    for g, v in zip(df[gene_col], df[t_col]):
        try:
            fv = abs(float(v))
            if np.isfinite(fv):
                out[str(g).strip()] = fv
        except (TypeError, ValueError):
            continue
    return out
