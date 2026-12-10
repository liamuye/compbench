#!/usr/bin/env python3
"""Curate and verify 20 published ulcerative colitis (UC) diagnostic gene panels (UC01-UC20).

All 20 panels were verbatim-extracted from PMC full-text XML articles (2022-2026) reporting use of
GSE87466 (19 discovery, 1 validation [UC06]) with zero prior exposure to GSE193677 or GSE214695.
Canonicalizes symbols against bundled HGNC Approved nomenclature and checks mapping across GPL13158
and GSE193677.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

OUT_ROOT = Path(__file__).resolve().parents[1]
REFS = OUT_ROOT / "data/refs"
PROC = OUT_ROOT / "data/processed"

RAW_PANELS = [
    {"panel_id": "UC01", "pmid": "38303405", "pmcid": "PMC10835022", "year": 2024, "journal": "Skin Res Technol",
     "family": "Comorbidity / Other", "pathway_label": "Psoriasis-UC shared", "gse87466_role": "Discovery",
     "genes": ["S100A9", "PI3", "KYNU", "WNT5A", "SERPINB3", "CHI3L2", "ARNTL2", "SLAMF7"]},
    {"panel_id": "UC02", "pmid": "39548254", "pmcid": "PMC11568168", "year": 2024, "journal": "Sci Rep",
     "family": "Senescence and stress", "pathway_label": "Cellular senescence", "gse87466_role": "Discovery",
     "genes": ["TWIST1", "IGFBP5", "MME", "IFNG", "ME1", "FOS"]},
    {"panel_id": "UC03", "pmid": "39414957", "pmcid": "PMC11484944", "year": 2024, "journal": "Sci Rep",
     "family": "Immune and inflammatory", "pathway_label": "Integrative immune", "gse87466_role": "Discovery",
     "genes": ["B4GALNT2", "PDZK1IP1", "FAM195A", "REG4", "MTMR11", "FLJ35024", "CD55", "CD44"]},
    {"panel_id": "UC04", "pmid": "36419192", "pmcid": "PMC9685902", "year": 2022, "journal": "Hereditas",
     "family": "Immune and inflammatory", "pathway_label": "WGCNA immune/ceRNA", "gse87466_role": "Discovery",
     "genes": ["SLC6A14", "TIMP1", "IRAK3", "HMGCS2", "APOBEC3B"]},
    {"panel_id": "UC05", "pmid": "37090740", "pmcid": "PMC10113635", "year": 2023, "journal": "Front Immunol",
     "family": "Programmed cell death", "pathway_label": "Cuproptosis", "gse87466_role": "Discovery",
     "genes": ["ABCB1", "AQP1", "BACE1", "CA3", "COX5A", "DAPK2", "LDHD"]},
    {"panel_id": "UC06", "pmid": "38800594", "pmcid": "PMC11122227", "year": 2024, "journal": "J Inflamm Res",
     "family": "Programmed cell death", "pathway_label": "PANoptosis and autophagy", "gse87466_role": "Validation",
     "genes": ["TIMP1", "TIMP2", "TIMP3", "IL6", "CCL2"]},
    {"panel_id": "UC07", "pmid": "36923072", "pmcid": "PMC10009563", "year": 2023, "journal": "Ann Transl Med",
     "family": "Programmed cell death", "pathway_label": "Ferroptosis", "gse87466_role": "Discovery",
     "genes": ["LCN2", "MUC1", "PARP8", "PLIN2", "TIMP1"]},
    {"panel_id": "UC08", "pmid": "40361222", "pmcid": "PMC12076822", "year": 2025, "journal": "BMC Pharmacol Toxicol",
     "family": "Metabolic", "pathway_label": "Lactylation", "gse87466_role": "Discovery",
     "genes": ["S100A11", "IFI16", "HSDL2"]},
    {"panel_id": "UC09", "pmid": "37383675", "pmcid": "PMC10296601", "year": 2023, "journal": "Pharmacogenomics Pers Med",
     "family": "Immune and inflammatory", "pathway_label": "Immune infiltration", "gse87466_role": "Discovery",
     "genes": ["AQP8", "HMGCS2", "VNN1"]},
    {"panel_id": "UC10", "pmid": "38951638", "pmcid": "PMC11217275", "year": 2024, "journal": "Sci Rep",
     "family": "Immune and inflammatory", "pathway_label": "Multi-cohort ML (13-gene)", "gse87466_role": "Discovery",
     "genes": ["SYK", "CALR", "GATA5", "FLRT2", "IRAK3", "DUSP26", "SPINK5", "PTPN6", "LCN2", "ASS1", "BAK1", "VCP", "ACTN3"]},
    {"panel_id": "UC11", "pmid": "38312708", "pmcid": "PMC10835364", "year": 2024, "journal": "Heliyon",
     "family": "Programmed cell death", "pathway_label": "Cuproptosis", "gse87466_role": "Discovery",
     "genes": ["AHCYL2", "GLTP", "SRI", "STRADB"]},
    {"panel_id": "UC12", "pmid": "38633005", "pmcid": "PMC11023725", "year": 2023, "journal": "Mediators Inflamm",
     "family": "Immune and inflammatory", "pathway_label": "Macrophage-related", "gse87466_role": "Discovery",
     "genes": ["ENPP1", "SLC6A14", "HMGCS2"]},
    {"panel_id": "UC13", "pmid": "39915583", "pmcid": "PMC11802798", "year": 2025, "journal": "Sci Rep",
     "family": "Comorbidity / Other", "pathway_label": "Liquid-liquid phase separation", "gse87466_role": "Discovery",
     "genes": ["HSPB3", "SLC16A1", "TRIM22", "SRI", "PLEKHG6", "GBP1", "PADI2"]},
    {"panel_id": "UC14", "pmid": "35959356", "pmcid": "PMC9359832", "year": 2022, "journal": "Comput Math Methods Med",
     "family": "Immune and inflammatory", "pathway_label": "Immune/ML", "gse87466_role": "Discovery",
     "genes": ["ABCG2", "HSPB3", "SLC6A14", "VNN1"]},
    {"panel_id": "UC15", "pmid": "39148969", "pmcid": "PMC11324823", "year": 2024, "journal": "Heliyon",
     "family": "Programmed cell death", "pathway_label": "Disulfidptosis", "gse87466_role": "Discovery",
     "genes": ["PDLIM1", "SLC7A11", "MYH10", "NUBPL", "OXSM"]},
    {"panel_id": "UC16", "pmid": "41700295", "pmcid": "PMC12906901", "year": 2026, "journal": "Front Genet",
     "family": "Mitochondrial", "pathway_label": "Mitophagy", "gse87466_role": "Discovery",
     "genes": ["CD55", "CPT1A", "SLC16A1"]},
    {"panel_id": "UC17", "pmid": "41890712", "pmcid": "PMC13013276", "year": 2026, "journal": "Front Immunol",
     "family": "Metabolic", "pathway_label": "Lactylation", "gse87466_role": "Discovery",
     "genes": ["HIF1A", "SLC25A12", "SLC16A3", "PFKFB2"]},
    {"panel_id": "UC18", "pmid": "40443529", "pmcid": "PMC12119298", "year": 2025, "journal": "Front Mol Biosci",
     "family": "Comorbidity / Other", "pathway_label": "Asthma-UC shared", "gse87466_role": "Discovery",
     "genes": ["NOS2", "TCN1", "CHI3L1", "TIMP1"]},
    {"panel_id": "UC19", "pmid": "41789070", "pmcid": "PMC12956638", "year": 2026, "journal": "Front Immunol",
     "family": "Programmed cell death", "pathway_label": "PANoptosis", "gse87466_role": "Discovery",
     "genes": ["ECSCR", "IRF1", "MMP1", "PPARG", "S100A8", "S100A9"]},
    {"panel_id": "UC20", "pmid": "41422315", "pmcid": "PMC12722207", "year": 2025, "journal": "Sci Rep",
     "family": "Programmed cell death", "pathway_label": "Autophagy", "gse87466_role": "Discovery",
     "genes": ["PEA15", "SERPINA1", "CASP4", "CASP1"]},
]


def load_hgnc():
    hgnc = pd.read_csv(REFS / "hgnc_complete_set.txt.gz", sep="\t", dtype=str, low_memory=False)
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


def main() -> None:
    canon = load_hgnc()
    g2p87 = json.loads((PROC / "gpl13158_gene2probe.json").read_text(encoding="utf-8"))
    g2p193 = json.loads((PROC / "gse193677_gene2probe.json").read_text(encoding="utf-8"))

    out_panels, rows = [], []
    for p in RAW_PANELS:
        mapped, miss87, miss193 = [], [], []
        for g in p["genes"]:
            sym = canon(g.strip())
            in87, in193 = sym in g2p87, sym in g2p193
            if not in87:
                miss87.append(f"{g}->{sym}")
            if not in193:
                miss193.append(f"{g}->{sym}")
            mapped.append({"gene": g, "symbol": sym, "direction_published": 0, "in_gse87466": in87, "in_gse193677": in193})
        p_out = dict(p)
        p_out["mapped"] = mapped
        out_panels.append(p_out)
        rows.append(
            {
                "panel_id": p["panel_id"],
                "pmid": p["pmid"],
                "pmcid": p["pmcid"],
                "year": p["year"],
                "journal": p["journal"],
                "family": p["family"],
                "pathway_label": p["pathway_label"],
                "gse87466_role": p["gse87466_role"],
                "n_genes": len(p["genes"]),
                "n_mapped_gse87466": sum(m["in_gse87466"] for m in mapped),
                "n_mapped_gse193677": sum(m["in_gse193677"] for m in mapped),
                "genes": ";".join(m["symbol"] for m in mapped),
                "missing_87466": ";".join(miss87),
                "missing_193677": ";".join(miss193),
            }
        )

    (PROC / "uc_20_panels.json").write_text(json.dumps(out_panels, indent=2), encoding="utf-8")
    df = pd.DataFrame(rows)
    df.to_csv(PROC / "uc_20_panels_metadata.tsv", sep="\t", index=False)
    print(f"Verified and exported {len(df)} UC panels -> {PROC / 'uc_20_panels.json'}")


if __name__ == "__main__":
    main()
