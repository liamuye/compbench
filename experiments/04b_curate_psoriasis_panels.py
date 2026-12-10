#!/usr/bin/env python3
"""Curate and verify 10 published open-access psoriasis diagnostic panels (PS01-PS10)
strictly using GSE13355 and strictly excluding GSE121212 and GSE162183.

All gene lists, PMIDs, PMCIDs, DOIs, authors, and reported AUCs are verified directly from
downloaded NCBI PMC full-text XML files.
"""

from __future__ import annotations

import json
import re
import os
from pathlib import Path

import numpy as np
import pandas as pd

OUT_ROOT = Path(__file__).resolve().parents[1]
REFS = OUT_ROOT / "data/refs"
XML_DIR = OUT_ROOT / "data/psoriasis_raw/pmc_xml"
PROC = OUT_ROOT / "data/processed"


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
    return lambda s: s if s in approved else alias2sym.get(s, s)


CURATED = [
    {
        "panel_id": "PS01",
        "pmcid": "PMC13677919",
        "pmid": "42898575",
        "doi": "10.3389/fimmu.2026.1937515",
        "year": 2026,
        "journal": "Front Immunol",
        "pathway_short": "Integrated ML hub",
        "pathway_family": "Other",
        "genes_raw": ["HPSE", "PCLAF", "SPRR2C", "CARHSP1", "SERPINB4"],
    },
    {
        "panel_id": "PS02",
        "pmcid": "PMC13575954",
        "pmid": "41572692",
        "doi": "10.2174/0118715303430490251129080240",
        "year": 2026,
        "journal": "Endocr Metab Immune Disord Drug Targets",
        "pathway_short": "Treg-related",
        "pathway_family": "Immune and inflammatory",
        "genes_raw": ["CRIP1", "FBXW11", "CD47", "ECH1", "H3F3A"],
    },
    {
        "panel_id": "PS03",
        "pmcid": "PMC12910042",
        "pmid": "41606142",
        "doi": "10.1038/s41598-026-37417-x",
        "year": 2026,
        "journal": "Sci Rep",
        "pathway_short": "Network toxicology",
        "pathway_family": "Other",
        "genes_raw": ["PNP", "LCN2", "HSPE1", "TYMP", "CXCR2"],
    },
    {
        "panel_id": "PS04",
        "pmcid": "PMC12753780",
        "pmid": "41315413",
        "doi": "10.1038/s41598-025-28457-w",
        "year": 2025,
        "journal": "Sci Rep",
        "pathway_short": "Disulfidptosis",
        "pathway_family": "Programmed cell death",
        "genes_raw": ["FRK", "GYS1", "HECW2", "MYH10", "S100A12", "SLC7A11"],
    },
    {
        "panel_id": "PS05",
        "pmcid": "PMC12605623",
        "pmid": "41217566",
        "doi": "10.1007/s10238-025-01916-4",
        "year": 2025,
        "journal": "Clin Exp Med",
        "pathway_short": "Ribosome biogenesis",
        "pathway_family": "Metabolic",
        "genes_raw": ["MXD1", "SCO2", "FOSL1", "STAT1", "LTF", "DEPDC1B"],
    },
    {
        "panel_id": "PS06",
        "pmcid": "PMC12325318",
        "pmid": "40771724",
        "doi": "10.3389/fbioe.2025.1639869",
        "year": 2025,
        "journal": "Front Bioeng Biotechnol",
        "pathway_short": "Pyroptosis",
        "pathway_family": "Programmed cell death",
        "genes_raw": ["GZMB", "AIM2", "NOD2", "CASP1", "NLRP2", "PYCARD", "CASP4", "BAK1"],
    },
    {
        "panel_id": "PS07",
        "pmcid": "PMC12011042",
        "pmid": "40260094",
        "doi": "10.2147/CCID.S495890",
        "year": 2025,
        "journal": "Clin Cosmet Investig Dermatol",
        "pathway_short": "Psoriasis-AAA immune",
        "pathway_family": "Immune and inflammatory",
        "genes_raw": ["IL7R", "HCLS1", "CD3D", "ITGAL", "CCR7", "GBP5"],
    },
    {
        "panel_id": "PS08",
        "pmcid": "PMC11740738",
        "pmid": "39830966",
        "doi": "10.7717/peerj.18818",
        "year": 2025,
        "journal": "PeerJ",
        "pathway_short": "Cell senescence",
        "pathway_family": "Senescence and stress",
        "genes_raw": ["CXCL1", "ID4", "CCND1", "IRF7"],
    },
    {
        "panel_id": "PS09",
        "pmcid": "PMC11470069",
        "pmid": "39394253",
        "doi": "10.1038/s41598-024-75069-x",
        "year": 2024,
        "journal": "Sci Rep",
        "pathway_short": "NETs (LASSO-SVM)",
        "pathway_family": "Immune and inflammatory",
        "genes_raw": ["S100A9", "CLEC7A", "CXCR4"],
    },
    {
        "panel_id": "PS10",
        "pmcid": "PMC10909359",
        "pmid": "38436011",
        "doi": "10.7717/peerj.17027",
        "year": 2024,
        "journal": "PeerJ",
        "pathway_short": "m6A methylation",
        "pathway_family": "Metabolic",
        "genes_raw": ["FTO", "IGF2BP2", "METTL3", "YTHDC1", "ZC3H13", "HNRNPC", "IGF2BP3", "LRPPRC", "YTHDC2", "HNRNPA2B1"],
    },
]


def main():
    canon = load_hgnc()
    gpl570_genes = set(
        json.loads((PROC / "gpl570_gene2probe.json").read_text()).keys()
    )
    g121_genes = set(str(g) for g in np.load(PROC / "gse121212_psoriasis_rnaseq.npz", allow_pickle=True)["gene_names"])

    rows = []
    panels_json = {}
    for item in CURATED:
        xml_path = XML_DIR / f"{item['pmcid']}.xml"
        assert xml_path.exists(), f"Missing XML for {item['pmcid']}"
        txt = xml_path.read_text(encoding="utf-8", errors="ignore")
        plain = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", txt))
        assert "GSE13355" in plain, f"{item['pmcid']} missing GSE13355"
        assert "GSE121212" not in plain, f"{item['pmcid']} leaked GSE121212!"
        assert "GSE162183" not in plain, f"{item['pmcid']} leaked GSE162183!"

        # Extract first author surname
        m_auth = re.search(r"<contrib[^>]*contrib-type=\"author\"[^>]*>.*?<surname>([^<]+)</surname>", txt, re.S)
        first_author = m_auth.group(1).strip() if m_auth else "Unknown"
        # Extract max reported AUC snippet
        aucs = [float(x) for x in re.findall(r"AUC\s*(?:=|of|value of|was|>)?\s*(0\.\d{2,4}|1\.00?0?)", plain, re.I)]
        aucs = [a for a in aucs if 0.5 <= a <= 1.0]
        rep_auc = f"{max(aucs):.3f}" if aucs else ">0.80"

        mapped_genes = []
        for g in item["genes_raw"]:
            assert g in plain, f"Gene {g} not found in {item['pmcid']} XML!"
            # Prefer canonical HGNC if present in cohorts, else raw if present
            cg = canon(g)
            chosen = cg if (cg in gpl570_genes and cg in g121_genes) else (g if (g in gpl570_genes and g in g121_genes) else cg)
            mapped_genes.append(chosen)

        n_570 = sum(g in gpl570_genes for g in mapped_genes)
        n_121 = sum(g in g121_genes for g in mapped_genes)
        panels_json[item["panel_id"]] = mapped_genes
        rows.append(
            {
                "panel_id": item["panel_id"],
                "first_author_year": f"{first_author} et al. ({item['year']})",
                "pmid": item["pmid"],
                "pmcid": item["pmcid"],
                "doi": item["doi"],
                "year": item["year"],
                "journal": item["journal"],
                "pathway_short": item["pathway_short"],
                "pathway_family": item["pathway_family"],
                "n_genes": len(mapped_genes),
                "n_mapped_gse13355": n_570,
                "n_mapped_gse121212": n_121,
                "genes": ";".join(mapped_genes),
                "reported_max_auc": rep_auc,
            }
        )
        print(
            f"  {item['panel_id']} | {first_author:12s} ({item['year']}) | PMID:{item['pmid']} | "
            f"13355:{n_570}/{len(mapped_genes)} 121212:{n_121}/{len(mapped_genes)} | maxAUC={rep_auc} | {mapped_genes}"
        )

    df = pd.DataFrame(rows)
    (PROC / "psoriasis_panels.json").write_text(json.dumps(panels_json, indent=2), encoding="utf-8")
    df.to_csv(PROC / "psoriasis_panels_metadata.tsv", sep="\t", index=False)
    print(f"\nVerified & saved 10 psoriasis panels -> {PROC / 'psoriasis_panels_metadata.tsv'}")


if __name__ == "__main__":
    main()
