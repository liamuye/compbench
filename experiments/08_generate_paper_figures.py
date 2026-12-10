#!/usr/bin/env python3
"""Generate publication-grade CompBench figures (6 asymmetric main figures + 2 supplementary figures).

Design principles (aligned with Journal of Biomedical Informatics, Nature Methods, and Genome Biology editorial standards):
  - Single dark-ink typography (#1A1D21), restrained regular-weight headers, crisp 8.8 pt bold panel letters.
  - Pure white data backgrounds without mechanical zebra striping on short panels or decorative gridlines.
  - Colorblind-safe low-saturation semantic palette paired with redundant marker geometries for grayscale clarity.
  - Zero web-dashboard pills, zero PPT callout boxes, zero redundant subplot titles or in-figure cross-references.
  - Inline SVG text typography on Fig 1 guaranteeing editable live text and zero PDF text-box overlaps.
"""
from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import gaussian_kde, pearsonr, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
BENCH_IN = ROOT / "data/benchmark_inputs"
RES = ROOT / "results"
MANUSCRIPT_DIR = ROOT / "manuscript"
DOCS_DATA = ROOT / "docs/data"
OUT_DIR = ROOT / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MM_TO_IN = 1.0 / 25.4
FIG_W_MM = 180.0
FIG_W_IN = FIG_W_MM * MM_TO_IN

# Low-saturation, colorblind-safe academic palette (Paul Tol / Nature Methods inspired)
PAL = {
    "hero_blue": "#1B4F72",
    "soft_blue": "#7FA4C4",
    "muted_blue": "#4E6B85",
    "accent_red": "#AE3928",
    "soft_red": "#E8A699",
    "teal": "#1E7065",
    "teal_soft": "#E2F1EE",
    "amber": "#B9770E",
    "amber_soft": "#FDF3E1",
    "plum": "#6C4675",
    "rose": "#9A526B",
    "slate": "#8B95A1",
    "slate_light": "#D0D7DE",
    "slate_dark": "#4D5761",
    "ink": "#1A1D21",
    "zebra": "#F7F8FA",
    "guide": "#ECEFF3",
    "cool_bg": "#F4F6F8",
    "blue_soft": "#DCE8F3",
    "red_soft": "#F9E3DF",
    "gray_soft": "#F2F4F7",
}

SVG_W, SVG_H = 850.0, 322.0  # 180 mm x 68 mm pure-visual schematic canvas

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 6.6,
    "axes.titlesize": 6.8,
    "axes.titleweight": "normal",
    "axes.titlepad": 5.0,
    "axes.labelsize": 6.8,
    "axes.labelcolor": PAL["ink"],
    "axes.labelpad": 3.5,
    "axes.edgecolor": PAL["ink"],
    "axes.linewidth": 0.68,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 6.0,
    "ytick.labelsize": 6.0,
    "xtick.color": PAL["ink"],
    "ytick.color": PAL["ink"],
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "xtick.major.size": 2.4,
    "ytick.major.size": 2.4,
    "legend.frameon": False,
    "legend.fontsize": 5.8,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "text.color": PAL["ink"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})

CMAP_DIV_COOLWARM = LinearSegmentedColormap.from_list(
    "compbench_div",
    ["#1B4F72", "#6A9BC2", "#E9F0F6", "#FFFFFF", "#F8E5E1", "#D47967", "#AE3928"],
)
# Native low-saturation diverging colormap (alpha=1.0 -> exact tile-to-colorbar match)
CMAP_DIV_SOFT = LinearSegmentedColormap.from_list(
    "compbench_div_soft",
    ["#9ABDD9", "#C5DCF0", "#EEF4F8", "#FFFFFF", "#FAEDEA", "#E6BBB2", "#D29082"],
)
# Strict semantic split at 0.25 (q = 0.05): <0.05 brick-red; >=0.05 cool white-to-deep-blue
CMAP_QVAL = LinearSegmentedColormap.from_list(
    "compbench_q_strict",
    [
        (0.00, "#942A1D"),
        (0.245, "#C25546"),
        (0.255, "#EEF4F9"),
        (0.52, "#BCD3E6"),
        (0.78, "#6A9BC2"),
        (1.00, "#1B4F72"),
    ],
)
CMAP_PCT = LinearSegmentedColormap.from_list(
    "compbench_pct_seq",
    ["#FAFAFB", "#F5E7DF", "#E5B49D", "#CE745B", "#A33324"],
)


def add_panel_label(ax: plt.Axes, letter: str, dx_pt: float = -26.0, dy_pt: float = 12.0) -> None:
    offset = mtransforms.ScaledTranslation(dx_pt / 72.0, dy_pt / 72.0, ax.figure.dpi_scale_trans)
    ax.text(
        0.0,
        1.0,
        letter,
        transform=ax.transAxes + offset,
        fontsize=8.8,
        fontweight="bold",
        va="bottom",
        ha="left",
        color=PAL["ink"],
    )


def format_pval(p: float) -> str:
    if p < 1e-4:
        return f"p = {p:.1e}"
    if p < 0.001:
        return f"p = {p:.4f}"
    if p < 0.01:
        return f"p = {p:.3f}"
    return f"p = {p:.2f}"


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = k / max(n, 1)
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * np.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return max(0.0, center - half), min(1.0, center + half)


def save_out(fig: plt.Figure, name: str) -> None:
    fig.savefig(OUT_DIR / f"{name}.pdf", facecolor="white")
    fig.savefig(OUT_DIR / f"{name}.svg", facecolor="white")
    png_p = OUT_DIR / f"{name}.png"
    tif_p = OUT_DIR / f"{name}.tif"
    fig.savefig(png_p, dpi=600, facecolor="white")
    fig.savefig(tif_p, dpi=300, facecolor="white")
    plt.close(fig)
    from PIL import Image as _PILImage
    with _PILImage.open(tif_p) as _im:
        if _im.mode != "RGB":
            _bg = _PILImage.new("RGB", _im.size, (255, 255, 255))
            if "A" in _im.getbands():
                _bg.paste(_im, mask=_im.split()[-1])
            else:
                _bg.paste(_im)
            _bg.save(tif_p, dpi=(300, 300), compression="tiff_lzw")
        else:
            _im.save(tif_p, dpi=(300, 300), compression="tiff_lzw")
    print(f"  Saved {name} (180 mm | PDF/SVG/600dpi PNG/300dpi RGB LZW TIF) -> {OUT_DIR}")


def draw_raincloud_vertical(
    ax: plt.Axes,
    x_pos: float,
    vals: np.ndarray,
    color: str,
    width: float = 0.34,
    rng: np.random.Generator | None = None,
) -> None:
    """Publication Raincloud: right half-violin KDE + left raw jitter rain + IQR bar + median dot."""
    v = np.asarray(vals, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) < 3:
        return
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    lo, hi = float(v.min()), float(v.max())
    grid_y = np.linspace(lo, hi, 140)
    try:
        kde = gaussian_kde(v, bw_method="scott")
        dens = kde(grid_y)
        dens = dens / dens.max() * width if dens.max() > 0 else np.zeros_like(grid_y)
    except Exception:
        dens = np.zeros_like(grid_y)

    ax.fill_betweenx(grid_y, x_pos + 0.03, x_pos + 0.03 + dens, color=color, alpha=0.38, linewidth=0.0, zorder=2)
    ax.plot(x_pos + 0.03 + dens, grid_y, color=color, lw=0.70, zorder=3)
    ax.plot([x_pos + 0.03, x_pos + 0.03], [grid_y[0], grid_y[-1]], color=color, lw=0.45, alpha=0.60, zorder=3)

    if rng is None:
        rng = np.random.default_rng(42)
    jit = rng.uniform(-width * 0.65, -0.055, size=len(v))
    ax.scatter(x_pos + jit, v, s=1.8, color=color, alpha=0.22, edgecolors="none", zorder=2, rasterized=False)
    ax.plot([x_pos, x_pos], [q1, q3], color=PAL["ink"], lw=1.30, solid_capstyle="round", zorder=4)
    ax.scatter([x_pos], [med], s=11, facecolor="white", edgecolor=PAL["ink"], lw=0.78, zorder=5)


# ==============================================================================
# Figure 1: Pure-White Academic Vector Workflow (Zero Web Cards / Zero Bullets)
# ==============================================================================
def gaussian_path(x0: float, y_base: float, width: float, height: float, mu: float, sigma: float, n: int = 80) -> tuple[str, str]:
    pts = []
    for i in range(n + 1):
        t = i / n
        x = x0 + t * width
        g = math.exp(-0.5 * ((t - mu) / sigma) ** 2)
        y = y_base - g * height
        pts.append((x, y))
    stroke_d = "M " + " L ".join(f"{x:.2f},{y:.2f}" for x, y in pts)
    fill_d = stroke_d + f" L {x0 + width:.2f},{y_base:.2f} L {x0:.2f},{y_base:.2f} Z"
    return fill_d, stroke_d


def build_svg() -> str:
    """Pure-visual, minimal-text Nature Methods / Genome Biology style workflow schematic.

    - Zero .py filenames, zero bottom footer sentence, zero PPT text-list blocks, zero software-brochure items.
    - Every stage communicates directly through compact scientific graphics + crisp 1-3 word noun labels (>= 5.4 pt).
    - Background fills are emitted before interleaved strokes and <text> tags so z-order is exact and rsvg-convert
      writes independent PDF BT...ET text blocks with zero text-box overlaps.
    """
    FONT = 'Arial, Helvetica, sans-serif'
    INK = PAL["ink"]
    MUTED = PAL["slate_dark"]
    BLUE = PAL["hero_blue"]
    RED = PAL["accent_red"]
    TEAL = PAL["teal"]
    AMBER = PAL["amber"]
    LIGHT_RULE = "#E5E9F0"

    fills: list[str] = []
    strokes: list[str] = []
    texts: list[str] = []

    def txt(x: float, y: float, s: str, size: float = 9.2, weight: str = "normal",
            fill: str = INK, anchor: str = "start", style: str = "normal") -> None:
        eff_size = max(size, 9.0)  # >= 5.40 pt at 180 mm width
        attrs = [
            f'x="{x:.1f}"', f'y="{y:.1f}"',
            f'font-family="{FONT}"', f'font-size="{eff_size:.1f}"',
            f'fill="{fill}"',
        ]
        if weight != "normal":
            attrs.append(f'font-weight="{weight}"')
        if anchor != "start":
            attrs.append(f'text-anchor="{anchor}"')
        if style != "normal":
            attrs.append(f'font-style="{style}"')
        texts.append(f'  <text {" ".join(attrs)}>{s}</text>')

    def stage_hdr(x: float, y: float, num: str, title: str, w: float) -> None:
        lbl = f"{num}  {title}" if num else title
        txt(x, y, lbl, size=10.8, weight="bold", fill=INK)
        strokes.append(
            f'  <line x1="{x:.1f}" y1="{y + 6.5:.1f}" x2="{x + w:.1f}" y2="{y + 6.5:.1f}" '
            f'stroke="{INK}" stroke-width="0.90" />'
        )

    header = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="180mm" height="68mm" viewBox="0 0 {SVG_W:.0f} {SVG_H:.0f}">',
        '  <defs>',
        '    <marker id="arr" viewBox="0 0 10 10" refX="8.2" refY="5" markerWidth="6.0" markerHeight="6.0" orient="auto-start-reverse">',
        f'      <path d="M 0 1.4 L 9 5 L 0 8.6 z" fill="{INK}" />',
        '    </marker>',
        '    <marker id="arr-sm" viewBox="0 0 10 10" refX="8.2" refY="5" markerWidth="4.8" markerHeight="4.8" orient="auto-start-reverse">',
        f'      <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="{MUTED}" />',
        '    </marker>',
        '  </defs>',
        f'  <rect x="0" y="0" width="{SVG_W:.0f}" height="{SVG_H:.0f}" fill="#FFFFFF" />',
    ]

    # ==================== COL 0: INPUTS (x = 14..152) ====================
    stage_hdr(14, 22, "", "Inputs", 138)

    # Top block: Bulk matrix X + candidate signature Panel P
    gx, gy = 18, 56
    hm = [
        ["#1B4F72", "#5D8EB8", "#DCE8F3", "#F3DCD6", "#CE6B58", "#AE3928"],
        ["#316A99", "#8AB2D2", "#EAF1F7", "#E6B6AA", "#C05644", "#942F21"],
        ["#1B4F72", "#6898C0", "#CFDFF0", "#F7E5E0", "#D78070", "#AE3928"],
        ["#6F9CC2", "#AEC8DD", "#F0F4F8", "#EABFB4", "#C35C49", "#9F392A"],
        ["#2D699B", "#79A4C8", "#DFEAF4", "#F2DDD7", "#CC6754", "#A63E2E"],
    ]
    cw, ch = 12.2, 10.6
    txt(gx + 36, gy - 8, "Bulk X", size=9.0, fill=INK, anchor="middle")
    txt(gx + 104, gy - 8, "Panel P", size=9.0, fill=INK, anchor="middle")
    for r, row in enumerate(hm):
        for c, col in enumerate(row):
            fills.append(
                f'  <rect x="{gx + c*cw:.1f}" y="{gy + r*ch:.1f}" width="{cw-1.0:.1f}" height="{ch-1.0:.1f}" fill="{col}" />'
            )
    strokes.append(
        f'  <rect x="{gx - 1}" y="{gy - 1}" width="{6*cw + 1:.1f}" height="{5*ch + 1:.1f}" fill="none" stroke="{INK}" stroke-width="0.75" />'
    )
    px = gx + 6 * cw + 14
    fills.append(f'  <rect x="{px:.1f}" y="{gy + 4:.1f}" width="8.5" height="22" fill="{AMBER}" />')
    strokes.append(f'  <rect x="{px:.1f}" y="{gy + 4:.1f}" width="8.5" height="22" fill="none" stroke="{INK}" stroke-width="0.65" />')
    fills.append(f'  <rect x="{px + 15:.1f}" y="{gy + 25:.1f}" width="8.5" height="21" fill="{TEAL}" />')
    strokes.append(f'  <rect x="{px + 15:.1f}" y="{gy + 25:.1f}" width="8.5" height="21" fill="none" stroke="{INK}" stroke-width="0.65" />')

    strokes.append(f'  <line x1="14" y1="126" x2="152" y2="126" stroke="{LIGHT_RULE}" stroke-width="0.75" />')

    # Middle block: Compact CEL scan & donor nesting icons + single short tag
    strokes.append(f'  <rect x="18" y="138" width="22" height="16" fill="none" stroke="{INK}" stroke-width="0.75" />')
    strokes.append(f'  <line x1="18" y1="144" x2="40" y2="144" stroke="{INK}" stroke-width="0.75" />')
    fills.append(f'  <rect x="21" y="147" width="3.8" height="4.5" fill="{BLUE}" />')
    fills.append(f'  <rect x="27" y="147" width="3.8" height="4.5" fill="{BLUE}" />')
    fills.append(f'  <rect x="33" y="147" width="3.8" height="4.5" fill="{RED}" />')

    fills.append(f'  <circle cx="23" cy="168" r="2.6" fill="{TEAL}" />')
    fills.append(f'  <circle cx="35" cy="163" r="1.9" fill="{MUTED}" />')
    fills.append(f'  <circle cx="35" cy="173" r="1.9" fill="{MUTED}" />')
    strokes.append(f'  <line x1="25.5" y1="167" x2="33.0" y2="163.5" stroke="{MUTED}" stroke-width="0.75" />')
    strokes.append(f'  <line x1="25.5" y1="169" x2="33.0" y2="172.5" stroke="{MUTED}" stroke-width="0.75" />')
    txt(48, 160, "CEL &amp; donor IDs", size=9.0, fill=INK)

    strokes.append(f'  <line x1="14" y1="186" x2="152" y2="186" stroke="{LIGHT_RULE}" stroke-width="0.75" />')

    # Bottom block: Tissue-matched scRNA-seq reference UMAP scatter
    txt(18, 204, "scRNA-seq ref.", size=9.2, weight="bold", fill=INK)
    ux, uy, uw, uh = 24, 218, 108, 78
    strokes.append(f'  <path d="M {ux} {uy} L {ux} {uy+uh} L {ux+uw} {uy+uh}" fill="none" stroke="{INK}" stroke-width="0.80" />')
    clusters = [
        (ux + 25, uy + 20, BLUE, [(0, 0), (-6, 4), (5, -4), (8, 3), (-3, -7), (2, 7), (-7, -2), (10, -2)]),
        (ux + 78, uy + 19, TEAL, [(0, 0), (-6, -3), (5, 4), (7, -4), (-3, 6), (3, -6), (-7, 2), (9, 2)]),
        (ux + 38, uy + 56, AMBER, [(0, 0), (-6, 2), (6, -3), (3, 6), (-5, -5), (7, 3), (-2, 8), (10, -1)]),
        (ux + 82, uy + 57, RED, [(0, 0), (-5, -4), (6, 2), (-5, 5), (3, -6), (7, -2), (3, 6), (-8, 1)]),
    ]
    for cx, cy, ccol, offsets in clusters:
        for dx, dy in offsets:
            fills.append(f'  <circle cx="{cx + dx:.1f}" cy="{cy + dy:.1f}" r="2.2" fill="{ccol}" fill-opacity="0.86" />')

    # ==================== COL 1: STEP 1 (TOP) & STEP 2 (BOTTOM) ====================
    stage_hdr(180, 22, "1", "Cohort hygiene", 188)

    fx, fy = 184, 46
    sample_bars = [
        (BLUE, 0.85, "check", ""),
        (BLUE, 0.85, "check", ""),
        (RED, 0.22, "cross", "Duplicate (MD5/r)"),
        (AMBER, 0.25, "cross", "Single-class batch"),
        (TEAL, 0.85, "check", "Donor-grouped"),
    ]
    for i, (bc, op, status, lbl) in enumerate(sample_bars):
        ry = fy + i * 20.5
        fills.append(f'  <rect x="{fx}" y="{ry:.1f}" width="48" height="10.0" fill="{bc}" fill-opacity="{op}" />')
        strokes.append(f'  <rect x="{fx}" y="{ry:.1f}" width="48" height="10.0" fill="none" stroke="{bc}" stroke-width="0.75" />')
        if status == "cross":
            strokes.append(
                f'  <path d="M {fx+55} {ry+1.6:.1f} L {fx+62} {ry+8.6:.1f} M {fx+62} {ry+1.6:.1f} L {fx+55} {ry+8.6:.1f}" '
                f'stroke="{RED}" stroke-width="1.25" stroke-linecap="round" />'
            )
        else:
            strokes.append(
                f'  <path d="M {fx+54} {ry+5.3:.1f} L {fx+57.5} {ry+8.3:.1f} L {fx+63.5} {ry+1.6:.1f}" '
                f'fill="none" stroke="{TEAL}" stroke-width="1.25" stroke-linecap="round" stroke-linejoin="round" />'
            )
        if lbl:
            txt(fx + 72, ry + 8.2, lbl, size=9.0, fill=INK)
    strokes.append(
        f'  <path d="M {fx+69} {fy+2:.1f} L {fx+73} {fy+2:.1f} L {fx+73} {fy+28.5:.1f} L {fx+69} {fy+28.5:.1f}" '
        f'fill="none" stroke="{MUTED}" stroke-width="0.80" />'
    )
    txt(fx + 79, fy + 18.5, "Clean biopsies", size=9.0, fill=INK)

    # Step 2: Blind Deconvolution
    stage_hdr(180, 178, "2", "Blind deconvolution", 188)

    mx, my = 184, 214
    txt(mx + 19, my - 8, "Ref. S", size=9.0, fill=INK, anchor="middle")
    for r in range(5):
        for c in range(3):
            excl = r in (1, 2)
            fc = PAL["red_soft"] if excl else ("#D4E4F2" if (r + c) % 2 == 0 else "#9EC2DF")
            ec = RED if excl else "#8FA8BF"
            fills.append(f'  <rect x="{mx + c*13:.1f}" y="{my + r*12:.1f}" width="11.5" height="10.5" fill="{fc}" />')
            strokes.append(f'  <rect x="{mx + c*13:.1f}" y="{my + r*12:.1f}" width="11.5" height="10.5" fill="none" stroke="{ec}" stroke-width="0.60" />')
    strokes.append(f'  <line x1="{mx-4}" y1="{my+23}" x2="{mx+42}" y2="{my+23}" stroke="{RED}" stroke-width="1.30" stroke-dasharray="3.2,2.0" />')
    txt(mx + 19, my + 75, "Drop panel P", size=9.0, fill=RED, anchor="middle")

    strokes.append(f'  <line x1="{mx+46}" y1="{my+30}" x2="{mx+64}" y2="{my+30}" stroke="{MUTED}" stroke-width="1.05" marker-end="url(#arr-sm)" />')
    bx = mx + 70
    txt(bx + 22, my - 8, "Comp. C", size=9.0, fill=INK, anchor="middle")
    bar_data = [[0.46, 0.30, 0.24], [0.22, 0.48, 0.30], [0.36, 0.20, 0.44], [0.28, 0.36, 0.36]]
    bcols = [BLUE, TEAL, AMBER]
    for si, frs in enumerate(bar_data):
        cur_y = my + 58
        for fv, bc in zip(frs, bcols):
            bh = fv * 55
            cur_y -= bh
            fills.append(f'  <rect x="{bx + si*11.5:.1f}" y="{cur_y:.1f}" width="9.2" height="{bh:.1f}" fill="{bc}" fill-opacity="0.86" />')
    txt(bx + 22, my + 75, "Blind baseline", size=9.0, fill=MUTED, anchor="middle")

    txt(314, 229, "Proxy", size=9.0, fill=INK)
    txt(314, 249, "NNLS", size=9.0, fill=INK)
    txt(314, 269, '<tspan font-style="italic">ν</tspan>-SVR', size=9.0, fill=INK)

    # ==================== COL 2: STEP 3 (DUAL-TRACK NULLS — PURE VISUAL) ====================
    stage_hdr(396, 22, "3", "Dual-track nulls", 214)

    # Upper visual: Background gene-pool |t|-bin spectrum + Track 1 vs. Track 2 sampling + Conditioned CV model
    txt(503, 47, "Background pool (|t| bins)", size=9.0, fill=INK, anchor="middle")
    bin_cols = ["#EEF2F6", "#DFEAf3", "#CDE0EE", "#B5D1E6", "#98BEDB", "#78A7CD", "#568EBC", "#3874A6", "#235E8C", "#1B4F72"]
    bx3, by3, bw3, bh3 = 406.0, 54.0, 19.4, 13.0
    for bi, bcol in enumerate(bin_cols):
        fills.append(f'  <rect x="{bx3 + bi*bw3:.1f}" y="{by3:.1f}" width="{bw3 - 0.8:.1f}" height="{bh3:.1f}" fill="{bcol}" />')
    strokes.append(f'  <rect x="{bx3:.1f}" y="{by3:.1f}" width="{10*bw3 - 0.8:.1f}" height="{bh3:.1f}" fill="none" stroke="{INK}" stroke-width="0.65" />')

    # Track 1 (unmatched uniform draws across pool) in amber
    for sx in (424.0, 472.0, 526.0):
        strokes.append(f'  <line x1="{sx:.1f}" y1="{by3 + bh3 + 1:.1f}" x2="{sx:.1f}" y2="{by3 + bh3 + 9:.1f}" stroke="{AMBER}" stroke-width="1.35" />')
    strokes.append(f'  <line x1="424.0" y1="{by3 + bh3 + 9:.1f}" x2="526.0" y2="{by3 + bh3 + 9:.1f}" stroke="{AMBER}" stroke-width="1.15" />')
    txt(475, 92, "Track 1 (unmatched)", size=9.0, fill=AMBER, anchor="middle")

    # Track 2 (matched strictly within a single high-|t| bin, bin index 8: x = 561.2..579.8) in deep navy
    for sx in (565.5, 570.5, 575.5):
        strokes.append(f'  <line x1="{sx:.1f}" y1="{by3 + bh3 + 1:.1f}" x2="{sx:.1f}" y2="{by3 + bh3 + 9:.1f}" stroke="{BLUE}" stroke-width="1.35" />')
    strokes.append(f'  <line x1="565.5" y1="{by3 + bh3 + 9:.1f}" x2="575.5" y2="{by3 + bh3 + 9:.1f}" stroke="{BLUE}" stroke-width="1.15" />')
    txt(570.5, 92, "Track 2 (|t|-bin)", size=9.0, fill=BLUE, anchor="middle")

    # Conditioned shared-CV model comparison graphic: [Base C] vs. [C + Panel] -> ΔlogLoss
    fills.append(f'  <rect x="406" y="114" width="52" height="24" fill="{PAL["cool_bg"]}" />')
    strokes.append(f'  <rect x="406" y="114" width="52" height="24" fill="none" stroke="{INK}" stroke-width="0.75" />')
    txt(432, 129, "Base C", size=9.0, fill=INK, anchor="middle")

    txt(469, 129, "vs.", size=9.0, fill=MUTED, anchor="middle")

    fills.append(f'  <rect x="480" y="114" width="64" height="24" fill="{PAL["blue_soft"]}" />')
    strokes.append(f'  <rect x="480" y="114" width="64" height="24" fill="none" stroke="{BLUE}" stroke-width="0.80" />')
    txt(512, 129, "C + Panel", size=9.0, weight="bold", fill=INK, anchor="middle")

    strokes.append(f'  <line x1="548" y1="126" x2="564" y2="126" stroke="{INK}" stroke-width="1.05" marker-end="url(#arr-sm)" />')
    txt(568, 129, "ΔlogLoss", size=9.0, weight="bold", fill=INK)

    strokes.append(f'  <line x1="396" y1="156" x2="610" y2="156" stroke="{LIGHT_RULE}" stroke-width="0.75" />')

    # Lower visual: Dual-track null density curves
    nx, ny_base, nw, nh = 406, 282, 194, 92
    f1, s1 = gaussian_path(nx, ny_base, nw, nh * 0.64, mu=0.25, sigma=0.100)
    f2, s2 = gaussian_path(nx, ny_base, nw, nh * 0.62, mu=0.69, sigma=0.125)
    fills.append(f'  <path d="{f1}" fill="{AMBER}" fill-opacity="0.22" />')
    strokes.append(f'  <path d="{s1}" fill="none" stroke="{AMBER}" stroke-width="1.45" />')
    fills.append(f'  <path d="{f2}" fill="{BLUE}" fill-opacity="0.20" />')
    strokes.append(f'  <path d="{s2}" fill="none" stroke="{BLUE}" stroke-width="1.45" />')
    strokes.append(f'  <path d="M {nx} {ny_base - nh + 6} L {nx} {ny_base} L {nx + nw} {ny_base}" fill="none" stroke="{INK}" stroke-width="0.95" />')

    x_p95_1, x_obs, x_p95_2 = nx + 0.42 * nw, nx + 0.54 * nw, nx + 0.89 * nw
    strokes.append(f'  <line x1="{x_p95_1:.1f}" y1="{ny_base - 40}" x2="{x_p95_1:.1f}" y2="{ny_base}" stroke="{AMBER}" stroke-width="0.95" stroke-dasharray="2.5,2" />')
    strokes.append(f'  <line x1="{x_obs:.1f}" y1="{ny_base - nh + 10}" x2="{x_obs:.1f}" y2="{ny_base}" stroke="{RED}" stroke-width="1.45" stroke-dasharray="4,2.5" />')
    strokes.append(f'  <line x1="{x_p95_2:.1f}" y1="{ny_base - 40}" x2="{x_p95_2:.1f}" y2="{ny_base}" stroke="{BLUE}" stroke-width="0.95" stroke-dasharray="2.5,2" />')
    strokes.append(f'  <line x1="{nx + 0.30*nw:.1f}" y1="{ny_base - 18}" x2="{nx + 0.62*nw:.1f}" y2="{ny_base - 18}" stroke="{MUTED}" stroke-width="0.90" marker-end="url(#arr-sm)" />')

    txt(nx + 0.22 * nw, ny_base - nh * 0.72, "Track 1", size=9.0, weight="bold", fill=INK, anchor="middle")
    txt(nx + 0.78 * nw, ny_base - nh * 0.72, "Track 2", size=9.0, weight="bold", fill=INK, anchor="middle")
    txt(x_obs, ny_base - nh + 3, "Observed", size=9.0, weight="bold", fill=RED, anchor="middle")
    txt(nx + nw / 2, ny_base + 18, "Null ΔlogLoss", size=9.0, fill=MUTED, anchor="middle")

    # ==================== COL 3: STEP 4 (CALIBRATED AUDIT — SPACIOUS 3-OUTCOME FOREST) ====================
    stage_hdr(638, 22, "4", "Calibrated audit", 198)

    gx4, gy4, gw4, gh4 = 642, 54, 192, 192
    strokes.append(f'  <line x1="{gx4}" y1="{gy4 + 64}" x2="{gx4 + gw4}" y2="{gy4 + 64}" stroke="{LIGHT_RULE}" stroke-width="0.75" />')
    strokes.append(f'  <line x1="{gx4}" y1="{gy4 + 128}" x2="{gx4 + gw4}" y2="{gy4 + 128}" stroke="{LIGHT_RULE}" stroke-width="0.75" />')
    strokes.append(f'  <line x1="{gx4 + 18}" y1="{gy4}" x2="{gx4 + 18}" y2="{gy4 + gh4}" stroke="{MUTED}" stroke-width="0.80" stroke-dasharray="2.5,2" />')
    strokes.append(f'  <line x1="{gx4}" y1="{gy4 + gh4}" x2="{gx4 + gw4}" y2="{gy4 + gh4}" stroke="{INK}" stroke-width="0.90" />')

    for y_row, lo, hi, obs, t1x, t2x, code, sub_lbl, fw, bcol in [
        (gy4 + 32, 74, 120, 97, 32, 54, "T1+ T2+", "Non-redundant", "bold", INK),
        (gy4 + 96, 42, 80, 61, 34, 96, "T1+ T2−", "|t|-redundant", "normal", INK),
        (gy4 + 160, 10, 42, 26, 46, 86, "T1− T2−", "No gain over C", "normal", MUTED),
    ]:
        strokes.append(f'  <line x1="{gx4 + lo}" y1="{y_row}" x2="{gx4 + hi}" y2="{y_row}" stroke="{BLUE}" stroke-width="1.65" />')
        fills.append(f'  <circle cx="{gx4 + obs}" cy="{y_row}" r="3.4" fill="{BLUE}" />')
        strokes.append(f'  <line x1="{gx4 + t1x}" y1="{y_row - 5.5}" x2="{gx4 + t1x}" y2="{y_row + 5.5}" stroke="{AMBER}" stroke-width="1.60" />')
        fills.append(
            f'  <polygon points="{gx4+t2x},{y_row-4.6} {gx4+t2x+4.6},{y_row} {gx4+t2x},{y_row+4.6} {gx4+t2x-4.6},{y_row}" fill="#FFFFFF" />'
        )
        strokes.append(
            f'  <polygon points="{gx4+t2x},{y_row-4.6} {gx4+t2x+4.6},{y_row} {gx4+t2x},{y_row+4.6} {gx4+t2x-4.6},{y_row}" fill="none" stroke="{RED}" stroke-width="1.35" />'
        )
        txt(gx4 + gw4, y_row - 3.5, code, size=9.2, weight=fw, fill=bcol, anchor="end")
        txt(gx4 + gw4, y_row + 12.5, sub_lbl, size=9.0, fill=MUTED, anchor="end")

    txt(gx4 + gw4 / 2, gy4 + gh4 + 18, "OOF ΔlogLoss (Cond. CI)", size=9.0, fill=MUTED, anchor="middle")

    # Compact 3-symbol inline legend for Step 4 only (NO full-width footer sentence!)
    ly4 = 294.0
    strokes.append(f'  <line x1="642" y1="{ly4}" x2="656" y2="{ly4}" stroke="{BLUE}" stroke-width="1.45" />')
    fills.append(f'  <circle cx="649" cy="{ly4}" r="2.8" fill="{BLUE}" />')
    txt(661, ly4 + 3.2, "Cond. CI", size=9.0, fill=INK)

    strokes.append(f'  <line x1="712" y1="{ly4 - 4.5}" x2="712" y2="{ly4 + 4.5}" stroke="{AMBER}" stroke-width="1.50" />')
    txt(718, ly4 + 3.2, "T1 p95", size=9.0, fill=INK)

    fills.append(f'  <polygon points="774,{ly4-3.8} 777.8,{ly4} 774,{ly4+3.8} 770.2,{ly4}" fill="#FFFFFF" />')
    strokes.append(f'  <polygon points="774,{ly4-3.8} 777.8,{ly4} 774,{ly4+3.8} 770.2,{ly4}" fill="none" stroke="{RED}" stroke-width="1.25" />')
    txt(783, ly4 + 3.2, "T2 p95", size=9.0, fill=INK)

    # ==================== CLEAN DATA & CONSTRAINT CONNECTORS ====================
    # Solid dark-ink = primary data flow; dashed muted = optional metadata / donor-grouped CV folds
    strokes.append(f'  <line x1="156" y1="82" x2="174" y2="82" stroke="{INK}" stroke-width="1.20" marker-end="url(#arr)" />')
    strokes.append(f'  <path d="M 156 158 L 166 158 L 166 122 L 174 122" fill="none" stroke="{MUTED}" stroke-width="1.05" stroke-dasharray="3.2,2.2" marker-end="url(#arr-sm)" />')
    strokes.append(f'  <line x1="156" y1="248" x2="174" y2="248" stroke="{INK}" stroke-width="1.20" marker-end="url(#arr)" />')
    # Step 1 -> Step 2 (vertical downward)
    strokes.append(f'  <line x1="274" y1="146" x2="274" y2="165" stroke="{INK}" stroke-width="1.20" marker-end="url(#arr)" />')
    # Step 1 donor-grouped folds -> Step 3 (dashed constraint)
    strokes.append(f'  <line x1="372" y1="86" x2="390" y2="86" stroke="{MUTED}" stroke-width="1.05" stroke-dasharray="3.2,2.2" marker-end="url(#arr-sm)" />')
    # Step 2 Comp. C -> Step 3 Base C (orthogonal solid flow directly into conditioned model)
    strokes.append(f'  <path d="M 372 246 L 383 246 L 383 126 L 390 126" fill="none" stroke="{INK}" stroke-width="1.20" marker-end="url(#arr)" />')
    # Step 3 -> Step 4
    strokes.append(f'  <line x1="614" y1="150" x2="632" y2="150" stroke="{INK}" stroke-width="1.20" marker-end="url(#arr)" />')

    # Emit all fills first (correct z-order behind text/strokes), then interleave non-overlapping strokes
    # between consecutive <text> tags so rsvg-convert emits clean, independent PDF BT...ET text blocks.
    interleaved: list[str] = list(fills)
    extra_strokes = len(strokes) - len(texts)
    if extra_strokes > 0:
        interleaved.extend(strokes[:extra_strokes])
        rem_strokes = strokes[extra_strokes:]
    else:
        rem_strokes = strokes
    for st, tx in zip(rem_strokes, texts):
        interleaved.append(st)
        interleaved.append(tx)
    if len(texts) > len(rem_strokes):
        interleaved.extend(texts[len(rem_strokes):])

    return "\n".join(header + interleaved + ["</svg>"]) + "\n"


def make_fig1() -> None:
    svg_path = OUT_DIR / "Fig1.svg"
    pdf_path = OUT_DIR / "Fig1.pdf"
    png_path = OUT_DIR / "Fig1.png"
    tif_path = OUT_DIR / "Fig1.tif"
    svg_path.write_text(build_svg(), encoding="utf-8")
    subprocess.run(["rsvg-convert", "-f", "pdf", "-o", str(pdf_path), str(svg_path)], check=True)
    # 180 mm x 68 mm @ 600 DPI = 4252 x 1612 px
    subprocess.run(["rsvg-convert", "-f", "png", "-w", "4252", "-h", "1612", "-b", "#FFFFFF", "-o", str(png_path), str(svg_path)], check=True)
    with Image.open(png_path) as im:
        rgb = im.convert("RGB")
        rgb.save(png_path, dpi=(600, 600))
        rgb_300 = rgb.resize((2126, 806), Image.Resampling.LANCZOS)
        rgb_300.save(tif_path, dpi=(300, 300), compression="tiff_lzw")
    print(f"  Saved Fig1 (180 mm x 68 mm pure-visual vector SVG -> PDF/600dpi PNG/300dpi LZW TIF) -> {OUT_DIR}")


# ==============================================================================
# Figure 2: Asymmetric 5p Pyramid [A 56% | B 44%] + [C 32% | D 33% | E 35%]
# ==============================================================================
def make_fig2() -> None:
    trials = pd.read_csv(RES / "sim_calibration_v2_trials.csv")
    summ = pd.read_csv(RES / "sim_calibration_v2_summary.csv")
    deconv_ou = pd.read_csv(RES / "deconv_comparison_oral_uc.csv")
    fz_ou = pd.read_csv(RES / "frozen_discovery_null_uc.csv")
    ps_all = pd.read_csv(RES / "psoriasis_benchmark_all.csv")

    fig_h_mm = 148.0
    fig = plt.figure(figsize=(FIG_W_IN, fig_h_mm * MM_TO_IN))
    gs_outer = GridSpec(
        2, 1, figure=fig,
        height_ratios=[1.04, 1.00],
        left=0.075, right=0.985, top=0.905, bottom=0.088, hspace=0.50,
    )
    gs_top = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_outer[0], width_ratios=[54, 46], wspace=0.33)
    ax_a = fig.add_subplot(gs_top[0, 0])
    gs_b = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_top[0, 1], width_ratios=[2.9, 1.15], wspace=0.10)
    ax_b1 = fig.add_subplot(gs_b[0, 0])
    ax_b2 = fig.add_subplot(gs_b[0, 1], sharey=ax_b1)

    gs_bot = GridSpecFromSubplotSpec(1, 3, subplot_spec=gs_outer[1], width_ratios=[32, 33, 35], wspace=0.50)
    ax_c = fig.add_subplot(gs_bot[0, 0])
    ax_d = fig.add_subplot(gs_bot[0, 1])
    ax_e = fig.add_subplot(gs_bot[0, 2])

    null_order = ["unmatched", "fixed", "frozen_discovery", "frozen_discovery_redraw", "fold_adaptive", "per_fold_redraw"]
    null_lbls = ["Unm.\n(T1)", "Fix.\n(T2)", "Frz.\ndisc.", "Frz.\nredraw", "Fold-\nadapt.", "Per-fold\nredraw"]
    null_short = ["Unmatched (T1)", "Fixed (T2)", "Frozen disc.", "Frozen redraw", "Fold-adaptive", "Per-fold redraw"]
    null_cols = [PAL["teal"], PAL["hero_blue"], PAL["plum"], PAL["rose"], PAL["amber"], PAL["accent_red"]]
    col_map = dict(zip(null_order, null_cols))

    # --- Panel A: Empirical FPR with 95% Wilson CI (dark-ink restrained percentages!) ---
    x = np.arange(len(null_order))
    scen_specs = [
        ("external_strict_null", "Ext. strict", -0.24, PAL["slate_dark"], "o"),
        ("external_competitive_null", "Ext. competitive", -0.08, PAL["hero_blue"], "s"),
        ("external_noisy_proxy_null", "Ext. noisy proxy", 0.08, PAL["teal"], "^"),
        ("in_cohort_competitive_null", "In-cohort comp.", 0.24, PAL["accent_red"], "D"),
    ]
    ax_a.axhspan(0.0, 5.0, color=PAL["cool_bg"], zorder=0, lw=0)
    ax_a.axhline(5.0, color=PAL["accent_red"], ls="--", lw=0.80, zorder=1, label="Nominal α = 5%")
    for sep in range(len(null_order) - 1):
        ax_a.axvline(sep + 0.5, color=PAL["guide"], ls=":", lw=0.60, zorder=0)

    val_lookup: dict[tuple[str, str], float] = {}
    hi_lookup: dict[tuple[str, str], float] = {}
    for scen, lbl, dx, col, mkr in scen_specs:
        sub = summ[summ["scenario"] == scen].set_index("null_design")
        xs_s, ys_s, lo_e, hi_e = [], [], [], []
        for idx, nd in enumerate(null_order):
            if nd not in sub.index:
                continue
            n_tr = int(sub.loc[nd, "n_trials"])
            v = float(sub.loc[nd, "rate_dll_005"]) * 100.0
            k = int(round(v / 100.0 * n_tr))
            lo, hi = wilson_ci(k, n_tr)
            xs_s.append(idx + dx)
            ys_s.append(v)
            lo_e.append(v - lo * 100.0)
            hi_e.append(hi * 100.0 - v)
            val_lookup[(scen, nd)] = v
            hi_lookup[(scen, nd)] = hi * 100.0
        ax_a.errorbar(
            xs_s, ys_s, yerr=[lo_e, hi_e], fmt=mkr, color=col, ecolor=col,
            markersize=3.5, markeredgecolor="none", capsize=1.5, lw=0.82, zorder=3, label=lbl,
        )

    for scen, nd, xpos, yoff in [
        ("in_cohort_competitive_null", "unmatched", 0.24, 1.8),
        ("external_competitive_null", "frozen_discovery_redraw", 2.92, 2.2),
        ("in_cohort_competitive_null", "fold_adaptive", 4.24, 2.0),
        ("in_cohort_competitive_null", "per_fold_redraw", 5.24, 2.0),
    ]:
        ax_a.text(xpos, hi_lookup[(scen, nd)] + yoff, f"{val_lookup[(scen, nd)]:.0f}%", ha="center", va="bottom", fontsize=5.8, color=PAL["ink"])
    v_np = val_lookup[("external_noisy_proxy_null", "per_fold_redraw")]
    hi_np = hi_lookup[("external_noisy_proxy_null", "per_fold_redraw")]
    ax_a.annotate(
        f"{v_np:.0f}%", xy=(5.08, hi_np + 0.8), xytext=(4.80, 48.0), ha="center", va="bottom",
        fontsize=5.8, color=PAL["ink"],
        arrowprops=dict(arrowstyle="-", color=PAL["slate_dark"], lw=0.68, shrinkA=1.8, shrinkB=2.0),
    )
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(null_lbls, fontsize=5.9)
    ax_a.set_ylabel("Empirical FPR (%, 95% Wilson CI)")
    ax_a.set_xlim(-0.55, 5.55)
    ax_a.set_ylim(0.0, 62.0)
    ax_a.set_yticks([0, 15, 30, 45, 60])
    ax_a.legend(loc="upper center", bbox_to_anchor=(0.50, 1.24), ncol=3, fontsize=5.7, handlelength=1.0, handletextpad=0.30, columnspacing=0.65)
    add_panel_label(ax_a, "A", dx_pt=-32.0, dy_pt=22.0)

    # --- Panel B: Pure-White Matched-5.3%-FPR Power Dumbbell + z-ROC Strip (zero zebra striping!) ---
    sub_alt = summ[summ["scenario"] == "external_alt"].set_index("null_design").loc[null_order]
    raw_tpr = sub_alt["rate_dll_005"].to_numpy() * 100.0
    cal_pow = sub_alt["calibrated_power_fpr05_dll"].to_numpy() * 100.0
    z_aucs = sub_alt["alt_vs_null_roc_auc_dll"].to_numpy()
    yd = np.arange(len(null_order))

    for i in range(len(null_order)):
        if i < len(null_order) - 1:
            ax_b1.axhline(i + 0.5, color=PAL["guide"], lw=0.40, zorder=0)
            ax_b2.axhline(i + 0.5, color=PAL["guide"], lw=0.40, zorder=0)
        diff = raw_tpr[i] - cal_pow[i]
        seg_col = PAL["accent_red"] if diff > 3.0 else PAL["slate"]
        ax_b1.plot([cal_pow[i], raw_tpr[i]], [i, i], color=seg_col, lw=1.40, zorder=2)
        if diff > 3.0:
            ax_b1.text((cal_pow[i] + raw_tpr[i]) / 2.0, i - 0.24, f"+{diff:.0f} pp", ha="center", va="bottom", fontsize=5.7, color=PAL["accent_red"])
            ax_b1.text(cal_pow[i] - 1.3, i, f"{cal_pow[i]:.0f}", ha="right", va="center", fontsize=5.7, color=PAL["ink"])
            ax_b1.text(raw_tpr[i] + 1.3, i, f"{raw_tpr[i]:.0f}", ha="left", va="center", fontsize=5.7, color=PAL["ink"])
        elif diff < -1.0:
            ax_b1.text(cal_pow[i] + 1.3, i, f"{cal_pow[i]:.0f}", ha="left", va="center", fontsize=5.7, color=PAL["ink"])
            ax_b1.text(raw_tpr[i] - 1.3, i, f"{raw_tpr[i]:.0f}", ha="right", va="center", fontsize=5.7, color=PAL["slate_dark"])
        else:
            ax_b1.text(cal_pow[i] + 1.4, i, f"{cal_pow[i]:.0f}", ha="left", va="center", fontsize=5.7, color=PAL["ink"])

    ax_b1.scatter(raw_tpr, yd, s=24, facecolor="white", edgecolor=PAL["accent_red"], lw=1.10, zorder=4, label="Raw TPR (uncal.)")
    ax_b1.scatter(cal_pow, yd, s=22, color=PAL["hero_blue"], edgecolors="none", zorder=5, label="Cal. power (5.3% FPR)")
    ax_b1.set_yticks(yd)
    ax_b1.set_yticklabels(null_short, fontsize=5.9)
    ax_b1.invert_yaxis()
    ax_b1.set_xlim(61, 93)
    ax_b1.set_xticks([65, 75, 85])
    ax_b1.set_xlabel("Detection rate (%)")
    ax_b1.legend(loc="upper center", bbox_to_anchor=(0.66, 1.22), ncol=2, fontsize=5.7, handlelength=0.95, handletextpad=0.28, columnspacing=0.55)

    ax_b2.axvline(0.885, color=PAL["slate_light"], ls=":", lw=0.70, zorder=1)
    ax_b2.scatter(z_aucs, yd, marker="D", s=16, color=PAL["teal"], edgecolors="none", zorder=4)
    for i, a in enumerate(z_aucs):
        ax_b2.text(a + 0.008, i, f"{a:.2f}", va="center", ha="left", fontsize=5.8, color=PAL["ink"])
    ax_b2.set_xlim(0.84, 0.948)
    ax_b2.set_xticks([0.85, 0.91])
    ax_b2.set_xlabel("z-ROC AUC")
    plt.setp(ax_b2.get_yticklabels(), visible=False)
    ax_b2.tick_params(axis="y", length=0)
    add_panel_label(ax_b1, "B", dx_pt=-48.0, dy_pt=22.0)

    # --- Panel C: Null Median Raincloud (zero text-stroke crossing!) ---
    in_designs = ["unmatched", "fixed", "fold_adaptive", "per_fold_redraw"]
    ex_designs = null_order
    pos_in = np.array([0.0, 1.0, 2.0, 3.0])
    pos_ex = np.array([4.4, 5.4, 6.4, 7.4, 8.4, 9.4])
    rng_c = np.random.default_rng(11)

    for xp, nd in zip(pos_in, in_designs):
        v = trials[(trials["scenario"] == "in_cohort_competitive_null") & (trials["null_design"] == nd)]["med_dll"].to_numpy()
        draw_raincloud_vertical(ax_c, xp, v, col_map[nd], width=0.34, rng=rng_c)
    for xp, nd in zip(pos_ex, ex_designs):
        v = trials[(trials["scenario"] == "external_competitive_null") & (trials["null_design"] == nd)]["med_dll"].to_numpy()
        draw_raincloud_vertical(ax_c, xp, v, col_map[nd], width=0.34, rng=rng_c)

    obs_in = float(trials[(trials["scenario"] == "in_cohort_competitive_null") & (trials["null_design"] == "fixed")]["obs_dll"].median())
    obs_ex = float(trials[(trials["scenario"] == "external_competitive_null") & (trials["null_design"] == "fixed")]["obs_dll"].median())
    ax_c.plot([-0.55, 3.55], [obs_in, obs_in], color=PAL["ink"], ls="--", lw=0.85, zorder=4)
    ax_c.plot([3.95, 9.95], [obs_ex, obs_ex], color=PAL["ink"], ls="--", lw=0.85, zorder=4)
    ax_c.axvline(3.75, color=PAL["guide"], ls=":", lw=0.75, zorder=1)
    # Place compact 2-line label cleanly in pure white space above In-cohort peaks (y=0.0465),
    # safely left of x=3.75 divider and pointing down without crossing any violin peak!
    ax_c.annotate(
        "−42%\nWinner's curse", xy=(2.0, obs_in * 0.62), xytext=(1.55, 0.0465),
        ha="center", va="bottom", fontsize=5.6, color=PAL["ink"], linespacing=1.18,
        arrowprops=dict(arrowstyle="->", color=PAL["slate_dark"], lw=0.68, shrinkA=2.0, shrinkB=2.5, connectionstyle="arc3,rad=-0.06"),
    )
    ax_c.set_xticks([1.5, 6.9])
    ax_c.set_xticklabels(["In-cohort\n(4 designs)", "External\n(6 designs)"], fontsize=5.9)
    ax_c.set_xlim(-0.75, 10.15)
    ax_c.set_ylim(-0.008, 0.060)
    ax_c.set_yticks([0.00, 0.01, 0.02, 0.03, 0.04, 0.05])
    ax_c.set_ylabel("Null median ΔlogLoss")
    ax_c.legend(
        handles=[Line2D([0], [0], color=PAL["ink"], ls="--", lw=0.85, label="Observed null median")],
        loc="upper right", bbox_to_anchor=(1.00, 1.03), frameon=False, fontsize=5.6, handlelength=1.1,
    )
    add_panel_label(ax_c, "C", dx_pt=-32.0, dy_pt=12.0)

    # --- Panel D: Simulated Null SD Collapse Raincloud ---
    rng_d = np.random.default_rng(22)
    for xp, nd in zip(pos_in, in_designs):
        v = trials[(trials["scenario"] == "in_cohort_competitive_null") & (trials["null_design"] == nd)]["sd_dll"].to_numpy()
        draw_raincloud_vertical(ax_d, xp, v, col_map[nd], width=0.34, rng=rng_d)
    for xp, nd in zip(pos_ex, ex_designs):
        v = trials[(trials["scenario"] == "external_competitive_null") & (trials["null_design"] == nd)]["sd_dll"].to_numpy()
        draw_raincloud_vertical(ax_d, xp, v, col_map[nd], width=0.34, rng=rng_d)

    ax_d.axvline(3.75, color=PAL["guide"], ls=":", lw=0.75, zorder=1)
    sim_idx = summ.set_index(["scenario", "null_design"])
    r_inc = float(sim_idx.loc[("in_cohort_competitive_null", "fixed"), "mean_null_sd_dll"] / sim_idx.loc[("in_cohort_competitive_null", "per_fold_redraw"), "mean_null_sd_dll"])
    r_frz = float(sim_idx.loc[("external_competitive_null", "frozen_discovery"), "mean_null_sd_dll"] / sim_idx.loc[("external_competitive_null", "frozen_discovery_redraw"), "mean_null_sd_dll"])
    r_ext = float(sim_idx.loc[("external_competitive_null", "fixed"), "mean_null_sd_dll"] / sim_idx.loc[("external_competitive_null", "per_fold_redraw"), "mean_null_sd_dll"])
    for xp_t, y_tip, x_txt, y_txt, txt, col in [
        (3.0, 0.0036, 3.0, 0.0080, f"{r_inc:.1f}×", PAL["ink"]),
        (7.4, 0.0036, 8.35, 0.0145, f"{r_frz:.1f}×\n(0% ext)", PAL["ink"]),
        (9.4, 0.0036, 9.4, 0.0076, f"{r_ext:.1f}×", PAL["ink"]),
    ]:
        ax_d.annotate(
            txt, xy=(xp_t, y_tip), xytext=(x_txt, y_txt), ha="center", va="bottom",
            fontsize=5.7, color=col,
            arrowprops=dict(arrowstyle="->", color=PAL["slate_dark"], lw=0.68, shrinkA=1.2, shrinkB=1.5),
        )
    ax_d.set_xticks([1.5, 6.9])
    ax_d.set_xticklabels(["In-cohort\n(4 designs)", "External\n(6 designs)"], fontsize=5.9)
    ax_d.set_xlim(-0.75, 10.15)
    ax_d.set_ylim(0.0, 0.0225)
    ax_d.set_yticks([0.000, 0.005, 0.010, 0.015, 0.020])
    ax_d.set_ylabel("Simulated null SD (ΔlogLoss)")
    add_panel_label(ax_d, "D", dx_pt=-34.0, dy_pt=12.0)

    # Concise frameless shared legend (removed textbook-style AI explanation!)
    shared_handles = [
        Patch(facecolor=col_map[nd], edgecolor=col_map[nd], alpha=0.50, lw=0.65, label=lbl)
        for nd, lbl in zip(null_order, ["Unmatched", "Fixed", "Frozen disc.", "Frozen redraw", "Fold-adaptive", "Per-fold redraw"])
    ]
    fig.legend(
        handles=shared_handles,
        loc="center",
        bbox_to_anchor=(0.375, 0.486),
        ncol=6,
        frameon=False,
        fontsize=5.7,
        handlelength=0.85,
        handletextpad=0.28,
        columnspacing=0.60,
    )

    # --- Panel E: 6 Real Cohorts Empirical SD Collapse (zero cross-figure footnote!) ---
    real_specs = [
        ("Oral_GSE16134", "Oral GSE16134", deconv_ou, None),
        ("UC_GSE87466_microarray", "UC GSE87466", deconv_ou, None),
        ("Psoriasis_GSE13355_microarray", "Skin GSE13355", ps_all, None),
        ("UC_GSE193677_rnaseq_colon", "UC Colon (Ext)", deconv_ou, fz_ou),
        ("UC_GSE193677_rnaseq_rectum", "UC Rectum (Sub)", deconv_ou, fz_ou),
        ("Psoriasis_GSE121212_rnaseq", "Skin GSE121212", ps_all, ps_all),
    ]
    ye = np.arange(len(real_specs), dtype=float)
    ax_e.axvspan(0.0, 1.0, color=PAL["cool_bg"], zorder=0, lw=0)
    ax_e.axvline(1.0, color=PAL["slate_dark"], ls="--", lw=0.75, zorder=1)
    ax_e.axhline(2.5, color=PAL["slate_light"], ls=":", lw=0.80, zorder=1)

    for yi, (cid, _lbl, src_main, src_frz) in enumerate(real_specs):
        sf = src_main[(src_main["cohort"] == cid) & (src_main["deconv_method"] == "marker_proxy") & (src_main["baseline"] == "multi_d") & (src_main["null_design"] == "fixed")].set_index("panel_id")
        sr = src_main[(src_main["cohort"] == cid) & (src_main["deconv_method"] == "marker_proxy") & (src_main["baseline"] == "multi_d") & (src_main["null_design"] == "per_fold_redraw")].set_index("panel_id")
        r_pf = float(np.median(sf["null_sd_dll"] / np.maximum(sr["null_sd_dll"], 1e-9)))

        if src_frz is not None:
            s_fz = src_frz[(src_frz["cohort"] == cid) & (src_frz["deconv_method"] == "marker_proxy") & (src_frz["baseline"] == "multi_d") & (src_frz["null_design"] == "frozen_discovery")].set_index("panel_id")
            s_fr = src_frz[(src_frz["cohort"] == cid) & (src_frz["deconv_method"] == "marker_proxy") & (src_frz["baseline"] == "multi_d") & (src_frz["null_design"] == "frozen_discovery_redraw")].set_index("panel_id")
            r_fz = float(np.median(s_fz["null_sd_dll"] / np.maximum(s_fr["null_sd_dll"], 1e-9)))
            ax_e.plot([1.0, r_pf], [yi, yi], color=PAL["amber"], lw=1.25, alpha=0.85, zorder=2)
            ax_e.plot([r_pf, r_fz], [yi, yi], color=PAL["accent_red"], lw=1.45, alpha=0.90, zorder=3)
            ax_e.scatter([r_pf], [yi], s=20, color=PAL["amber"], edgecolors="none", zorder=4)
            ax_e.scatter([r_fz], [yi], marker="D", s=22, color=PAL["accent_red"], edgecolors="none", zorder=5)
            ax_e.text(r_fz + 0.30, yi, f"{r_fz:.2f}×", va="center", ha="left", fontsize=5.8, fontweight="bold", color=PAL["accent_red"])
        else:
            ax_e.plot([1.0, r_pf], [yi, yi], color=PAL["amber"], lw=1.25, alpha=0.85, zorder=2)
            ax_e.scatter([r_pf], [yi], s=22, color=PAL["amber"], edgecolors="none", zorder=4)
            ax_e.text(r_pf + 0.30, yi, f"{r_pf:.2f}×", va="center", ha="left", fontsize=5.8, color=PAL["ink"])

    ax_e.set_yticks(ye)
    ax_e.set_yticklabels([r[1] for r in real_specs], fontsize=5.8)
    ax_e.invert_yaxis()
    ax_e.set_xlim(0.0, 10.6)
    ax_e.set_xticks([0, 1, 3, 5, 7, 9])
    ax_e.set_xlabel("Real-cohort SD collapse ratio")
    leg_e = [
        Line2D([0], [0], lw=0, marker="o", markersize=3.8, color=PAL["amber"], label="Per-fold redraw"),
        Line2D([0], [0], lw=0, marker="D", markersize=3.8, color=PAL["accent_red"], label="Frozen redraw"),
    ]
    ax_e.legend(handles=leg_e, loc="upper center", bbox_to_anchor=(0.45, 1.24), ncol=1, fontsize=5.7, handlelength=0.8, handletextpad=0.30)
    add_panel_label(ax_e, "E", dx_pt=-48.0, dy_pt=12.0)

    save_out(fig, "Fig2")


# ==============================================================================
# Figure 3: Clean scIB-Style Full-Width Table (A) + 3-Column Lower Row [B | C | D]
# ==============================================================================
def make_fig3() -> None:
    sq = pd.read_csv(RES / "sigqc_vs_compbench_oral_uc.csv")
    psq = pd.read_csv(RES / "psoriasis_sigqc_vs_compbench.csv")
    dc = pd.read_csv(RES / "deconv_comparison_oral_uc.csv")
    mm = pd.read_csv(RES / "multimodel_comparison_oral_uc.csv")
    fz = pd.read_csv(RES / "frozen_discovery_null_uc.csv")
    ps = pd.read_csv(RES / "psoriasis_benchmark_all.csv")
    ps_dm = pd.read_csv(RES / "psoriasis_deconv_and_models.csv")

    fig_h_mm = 162.0
    fig = plt.figure(figsize=(FIG_W_IN, fig_h_mm * MM_TO_IN))
    gs_outer = GridSpec(
        2, 1, figure=fig,
        height_ratios=[0.96, 1.32],
        left=0.025, right=0.985, top=0.905, bottom=0.068, hspace=0.36,
    )

    gs_top = GridSpecFromSubplotSpec(1, 3, subplot_spec=gs_outer[0], width_ratios=[45, 59, 76], wspace=0.04)
    ax_meta = fig.add_subplot(gs_top[0, 0])
    ax_attr = fig.add_subplot(gs_top[0, 1], sharey=ax_meta)
    ax_mat = fig.add_subplot(gs_top[0, 2], sharey=ax_meta)

    gs_bot = GridSpecFromSubplotSpec(1, 3, subplot_spec=gs_outer[1], width_ratios=[27, 38, 35], wspace=0.30)
    ax_b = fig.add_subplot(gs_bot[0, 0])
    ax_c = fig.add_subplot(gs_bot[0, 1])
    gs_d = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs_bot[0, 2], height_ratios=[1.36, 0.56], hspace=0.34)
    ax_d = fig.add_subplot(gs_d[0, 0])
    ax_d_leg = fig.add_subplot(gs_d[1, 0])

    cohorts = [
        ("Oral_GSE16134", "Oral GSE16134", "Array", 42, sq, dc, mm, False),
        ("UC_GSE87466_microarray", "UC GSE87466", "Array", 20, sq, dc, mm, False),
        ("Psoriasis_GSE13355_microarray", "Skin GSE13355", "Array", 10, psq, ps_dm, ps_dm, False),
        ("UC_GSE193677_rnaseq_colon", "UC Colon (193677)", "RNA-seq", 20, sq, dc, mm, True),
        ("UC_GSE193677_rnaseq_rectum", "UC Rectum (sub.)", "RNA-seq", 20, sq, dc, mm, True),
        ("Psoriasis_GSE121212_rnaseq", "Skin GSE121212", "RNA-seq", 10, psq, ps_dm, ps_dm, True),
    ]
    n_r = len(cohorts)

    # A-Left: Pure-White Academic Table Columns (ZERO Web UI Pill Badges & ZERO Zebra!)
    ax_meta.set_xlim(-0.08, 1.02)
    ax_meta.set_ylim(n_r - 0.5, -0.5)
    for i in (0, 1, 3, 4):
        ax_meta.plot([0.10, 1.00], [i + 0.5, i + 0.5], color=PAL["guide"], lw=0.42, zorder=0)
    ax_meta.plot([0.08, 1.02], [2.5, 2.5], color=PAL["ink"], ls="--", lw=0.90, zorder=2)

    # Restrained dark-ink group brackets placed cleanly left of shaded rows (zero edge warning!)
    ax_meta.plot([0.055, 0.055], [-0.25, 2.25], color=PAL["ink"], lw=0.85, zorder=3)
    ax_meta.text(-0.015, 1.0, "In-cohort", rotation=90, ha="center", va="center", fontsize=5.8, color=PAL["ink"])
    ax_meta.plot([0.055, 0.055], [2.75, 5.25], color=PAL["ink"], lw=0.85, zorder=3)
    ax_meta.text(-0.015, 4.0, "External", rotation=90, ha="center", va="center", fontsize=5.8, color=PAL["ink"])

    for i, (_cid, short_nm, plat, n_p, _s, _d, _m, is_ext) in enumerate(cohorts):
        ax_meta.text(0.10, i, short_nm, ha="left", va="center", fontsize=6.0, fontweight="bold" if is_ext else "normal", color=PAL["ink"])
        ax_meta.text(0.75, i, plat, ha="center", va="center", fontsize=5.8, color=PAL["slate_dark"])
        ax_meta.text(0.99, i, str(n_p), ha="right", va="center", fontsize=5.9, color=PAL["ink"])

    # Clean publication column headers + single thin rule
    ax_meta.plot([0.10, 1.00], [-0.56, -0.56], color=PAL["ink"], lw=0.65, clip_on=False)
    ax_meta.text(0.10, -0.72, "Cohort", ha="left", va="bottom", fontsize=6.1, color=PAL["ink"])
    ax_meta.text(0.75, -0.72, "Platform", ha="center", va="bottom", fontsize=6.1, color=PAL["ink"])
    ax_meta.text(0.99, -0.72, "n", ha="right", va="bottom", fontsize=6.1, style="italic", color=PAL["ink"])
    ax_meta.axis("off")
    add_panel_label(ax_meta, "A", dx_pt=2.0, dy_pt=20.0)

    # A-Center: 3-Stage Cleveland Attrition Track (pure white + inter-row hairlines matching A-Left)
    for i in (0, 1, 3, 4):
        ax_attr.axhline(i + 0.5, color=PAL["guide"], lw=0.42, zorder=0)
    ax_attr.axhline(2.5, color=PAL["ink"], ls="--", lw=0.90, zorder=2)

    for i, (cid, _nm, _pl, n_p, s_df, _d_df, _m_df, is_ext) in enumerate(cohorts):
        ss = s_df[s_df["cohort"] == cid]
        scol = "trad_pass" if "trad_pass" in ss.columns else [c for c in ss.columns if "pass" in c.lower()][0]
        p_sq = 100.0 * int(ss[scol].astype(bool).sum()) / n_p
        src_t = ps if "Psoriasis" in cid else dc
        t1 = src_t[(src_t["cohort"] == cid) & (src_t["deconv_method"] == "marker_proxy") & (src_t["baseline"] == "multi_d") & (src_t["null_design"] == "unmatched")]
        t2 = src_t[(src_t["cohort"] == cid) & (src_t["deconv_method"] == "marker_proxy") & (src_t["baseline"] == "multi_d") & (src_t["null_design"] == "fixed")]
        n_t2 = int(t2["positive_primary"].sum())
        p_t1 = 100.0 * int(t1["positive_primary"].sum()) / n_p
        p_t2 = 100.0 * n_t2 / n_p

        ax_attr.plot([p_t2, max(p_sq, p_t1)], [i, i], color="#B8C2CC", lw=1.35, zorder=2)
        ax_attr.plot([p_t2, p_t1], [i, i], color=PAL["amber"], lw=1.10, alpha=0.65, zorder=3)
        ax_attr.scatter([p_sq], [i], marker="s", s=26, facecolor="white", edgecolor=PAL["slate_dark"], lw=1.0, zorder=5)
        ax_attr.scatter([p_t1], [i], marker="^", s=28, color=PAL["amber"], edgecolors="none", zorder=6)
        t2_col = PAL["accent_red"] if is_ext else PAL["hero_blue"]
        ax_attr.scatter([p_t2], [i], marker="o", s=28, color=t2_col, edgecolors="none", zorder=7)
        ax_attr.text(p_t2 + 2.2, i - 0.25, f"{n_t2}/{n_p}", ha="left", va="center", fontsize=5.8,
                     fontweight="bold" if is_ext else "normal", color=PAL["accent_red"] if is_ext else PAL["ink"], zorder=8)

    ax_attr.set_xlim(-6, 108)
    ax_attr.set_xticks([0, 25, 50, 75, 100])
    ax_attr.set_xlabel("Panels passing (%)", fontsize=6.4, labelpad=2.5)
    plt.setp(ax_attr.get_yticklabels(), visible=False)
    ax_attr.tick_params(axis="y", length=0)
    ax_attr.spines["left"].set_visible(False)
    leg_attr = [
        Line2D([0], [0], lw=0, marker="s", markersize=4.0, markerfacecolor="white", markeredgecolor=PAL["slate_dark"], markeredgewidth=0.95, label="sigQC-style"),
        Line2D([0], [0], lw=0, marker="^", markersize=4.2, color=PAL["amber"], label="Track 1"),
        Line2D([0], [0], lw=0, marker="o", markersize=4.0, color=PAL["accent_red"], label="Track 2 (Ext red)"),
    ]
    ax_attr.legend(handles=leg_attr, loc="upper center", bbox_to_anchor=(0.50, 1.15), ncol=3, fontsize=5.4, handlelength=0.75, handletextpad=0.20, columnspacing=0.45)
    ax_attr.set_title("Dual-track attrition (5D proxy)", fontsize=6.4, fontweight="normal", pad=25.0)

    # A-Right: Deduplicated 5-Column Cross-Engine Bubble-Tile Matrix (clean monochrome spanning rules!)
    cols_5 = [
        ("Primary\nProxy+L2", "marker_proxy", "equal_weight_l2"),
        ("Linear\nNNLS", "nnls", "equal_weight_l2"),
        (r"Multi-$\nu$" + "\nSVR", "nu_svr", "equal_weight_l2"),
        ("Multiv.\nL2", "marker_proxy", "multivariate_l2"),
        ("Random\nForest", "marker_proxy", "random_forest"),
    ]
    n_c = len(cols_5)
    z_mat = np.zeros((n_r, n_c))
    pct_mat = np.zeros((n_r, n_c))
    frac_lbls = [["" for _ in range(n_c)] for _ in range(n_r)]

    for r, (cid, _nm, _pl, n_p, _s, df_d, df_m, _ext) in enumerate(cohorts):
        for c, (_clbl, dm, ev) in enumerate(cols_5):
            src = df_d if ev == "equal_weight_l2" else df_m
            sub = src[(src["cohort"] == cid) & (src["deconv_method"] == dm) & (src["evaluator"] == ev) & (src["baseline"] == "multi_d") & (src["null_design"] == "fixed")]
            pos = int(sub["positive_primary"].sum())
            pct_mat[r, c] = 100.0 * pos / n_p
            z_mat[r, c] = float(((sub["obs_dll"] - sub["null_med_dll"]) / sub["null_sd_dll"].clip(lower=1e-9)).median())
            frac_lbls[r][c] = f"{pos}/{n_p}"

    norm_z = TwoSlopeNorm(vmin=-1.4, vcenter=0.0, vmax=2.5)
    ax_mat.imshow(z_mat, cmap=CMAP_DIV_SOFT, norm=norm_z, aspect="auto", zorder=1)
    for r in range(n_r + 1):
        ax_mat.axhline(r - 0.5, color="white", lw=1.0, zorder=2)
    for c in range(n_c + 1):
        ax_mat.axvline(c - 0.5, color="white", lw=1.0, zorder=2)
    ax_mat.axhline(2.5, color=PAL["ink"], lw=1.05, ls="--", zorder=4)
    ax_mat.axvline(0.5, color=PAL["ink"], lw=0.85, zorder=4)
    ax_mat.axvline(2.5, color=PAL["ink"], lw=0.85, zorder=4)

    for r in range(n_r):
        for c in range(n_c):
            pct = pct_mat[r, c]
            y_circ, y_txt = r - 0.14, r + 0.28
            if pct > 0:
                rad_s = 17.0 + pct * 2.2
                ax_mat.scatter([c], [y_circ], s=rad_s, color=PAL["hero_blue"] if r < 3 else PAL["accent_red"], alpha=0.90, edgecolors=PAL["ink"], lw=0.45, zorder=5)
                ax_mat.text(c, y_txt, frac_lbls[r][c], ha="center", va="center", fontsize=5.7, color=PAL["ink"], zorder=6)
            else:
                ax_mat.scatter([c], [y_circ], s=13, facecolor="white", edgecolor=PAL["slate_dark"], lw=0.72, zorder=5)
                ax_mat.text(c, y_txt, frac_lbls[r][c], ha="center", va="center", fontsize=5.7, color=PAL["slate_dark"], zorder=6)

    ax_mat.set_xticks(np.arange(n_c))
    ax_mat.set_xticklabels([c[0] for c in cols_5], fontsize=5.8)
    ax_mat.xaxis.tick_top()
    plt.setp(ax_mat.get_yticklabels(), visible=False)
    ax_mat.tick_params(length=0)
    for sp in ["top", "right", "bottom", "left"]:
        ax_mat.spines[sp].set_visible(True)
        ax_mat.spines[sp].set_color("#CBD5E1")
        ax_mat.spines[sp].set_linewidth(0.55)

    # Academic monochrome spanning rules above column groups (zero rainbow group headers!)
    trans_m = mtransforms.blended_transform_factory(ax_mat.transData, ax_mat.transAxes)
    for x0, x1, glbl in [(-0.38, 0.38, "Anchor"), (0.62, 2.38, "Alt. deconv (Eq-L2)"), (2.62, 4.38, "Alt. evaluators (5D)")]:
        ax_mat.plot([x0, x1], [1.19, 1.19], transform=trans_m, color=PAL["ink"], lw=0.65, clip_on=False)
        ax_mat.text((x0 + x1) / 2.0, 1.22, glbl, transform=trans_m, ha="center", va="bottom", fontsize=5.8, color=PAL["ink"], clip_on=False)

    pos_m = ax_mat.get_position()
    cax_m = fig.add_axes([pos_m.x0 + 0.01, pos_m.y0 - 0.044, pos_m.width * 0.44, 0.010])
    cb_m = fig.colorbar(plt.cm.ScalarMappable(cmap=CMAP_DIV_SOFT, norm=norm_z), cax=cax_m, orientation="horizontal", ticks=[-1.0, 0.0, 1.0, 2.0])
    cb_m.ax.tick_params(labelsize=5.4, length=1.8, pad=1.2)
    cb_m.outline.set_linewidth(0.45)
    cax_m.set_xlabel("Tile: median Track 2 z", fontsize=5.6, labelpad=1.5)

    sz_handles = [
        Line2D([0], [0], lw=0, marker="o", markersize=2.8, markerfacecolor="white", markeredgecolor=PAL["slate_dark"], markeredgewidth=0.7, label="0%"),
        Line2D([0], [0], lw=0, marker="o", markersize=4.5, markerfacecolor=PAL["hero_blue"], markeredgecolor=PAL["ink"], markeredgewidth=0.4, label="10%"),
        Line2D([0], [0], lw=0, marker="o", markersize=6.2, markerfacecolor=PAL["hero_blue"], markeredgecolor=PAL["ink"], markeredgewidth=0.4, label="40%"),
    ]
    fig.legend(
        handles=sz_handles, title="Bubble: T2+ rate", title_fontsize=5.6,
        loc="center", bbox_to_anchor=(pos_m.x0 + pos_m.width * 0.77, pos_m.y0 - 0.042),
        ncol=3, frameon=False, fontsize=5.6, handletextpad=0.22, columnspacing=0.45,
    )

    # --- Panel B (Lower Left 27%): Clean Cross-Platform Slopegraph (redundant title removed!) ---
    uc_disc = sq[sq["cohort"] == "UC_GSE87466_microarray"].set_index("panel_id")
    uc_ext = sq[sq["cohort"] == "UC_GSE193677_rnaseq_colon"].set_index("panel_id")
    uc_t2_disc = dc[(dc["cohort"] == "UC_GSE87466_microarray") & (dc["deconv_method"] == "marker_proxy") & (dc["baseline"] == "multi_d") & (dc["null_design"] == "fixed")].set_index("panel_id")
    uc_t2_ext = dc[(dc["cohort"] == "UC_GSE193677_rnaseq_colon") & (dc["deconv_method"] == "marker_proxy") & (dc["baseline"] == "multi_d") & (dc["null_design"] == "fixed")].set_index("panel_id")
    sk_disc = psq[psq["cohort"] == "Psoriasis_GSE13355_microarray"].set_index("panel_id")
    sk_ext = psq[psq["cohort"] == "Psoriasis_GSE121212_rnaseq"].set_index("panel_id")
    sk_t2_disc = ps[(ps["cohort"] == "Psoriasis_GSE13355_microarray") & (ps["deconv_method"] == "marker_proxy") & (ps["baseline"] == "multi_d") & (ps["null_design"] == "fixed")].set_index("panel_id")
    sk_t2_ext = ps[(ps["cohort"] == "Psoriasis_GSE121212_rnaseq") & (ps["deconv_method"] == "marker_proxy") & (ps["baseline"] == "multi_d") & (ps["null_design"] == "fixed")].set_index("panel_id")

    pos_b = ax_b.get_position()
    ax_b.set_position([pos_b.x0 + 0.048, pos_b.y0, pos_b.width - 0.048, pos_b.height])

    ax_b.axvline(1.12, color=PAL["slate_light"], ls=":", lw=0.70, zorder=1)
    x_uc0, x_uc1, x_sk0, x_sk1 = 0.0, 0.82, 1.42, 2.24
    for (df0, df1, t2d, t2e, xa, xb) in [
        (uc_disc, uc_ext, uc_t2_disc, uc_t2_ext, x_uc0, x_uc1),
        (sk_disc, sk_ext, sk_t2_disc, sk_t2_ext, x_sk0, x_sk1),
    ]:
        for pid in df0.index.intersection(df1.index):
            y0, y1 = float(df0.loc[pid, "standalone_cv_auc"]), float(df1.loc[pid, "standalone_cv_auc"])
            if bool(t2d.loc[pid, "positive_primary"]):
                ax_b.plot([xa, xb], [y0, y1], color=PAL["accent_red"], lw=1.0, alpha=0.88, zorder=4)
                ax_b.scatter([xa, xb], [y0, y1], s=11, color=PAL["accent_red"], edgecolors="none", zorder=5)
            else:
                ax_b.plot([xa, xb], [y0, y1], color="#9AA5B1", lw=0.62, alpha=0.65, zorder=2)
                ax_b.scatter([xa, xb], [y0, y1], s=8, color="#9AA5B1", edgecolors="none", alpha=0.75, zorder=3)
        b0, b1 = float(t2d["base_auc"].median()), float(t2e["base_auc"].median())
        ax_b.plot([xa, xb], [b0, b1], color=PAL["ink"], lw=1.35, ls="--", zorder=6)
        ax_b.scatter([xa, xb], [b0, b1], marker="D", s=19, facecolor="white", edgecolor=PAL["ink"], lw=0.95, zorder=7)

    uc_b0, uc_b1 = float(uc_t2_disc["base_auc"].median()), float(uc_t2_ext["base_auc"].median())
    sk_b0, sk_b1 = float(sk_t2_disc["base_auc"].median()), float(sk_t2_ext["base_auc"].median())
    ax_b.text(0.41, 0.660, f"UC (n=20)\n5D: {uc_b0:.2f}→{uc_b1:.2f}", ha="center", va="bottom", fontsize=5.7, color=PAL["ink"])
    ax_b.text(1.83, 0.660, f"Skin (n=10)\n5D: {sk_b0:.2f}→{sk_b1:.2f}", ha="center", va="bottom", fontsize=5.7, color=PAL["ink"])
    ax_b.set_xticks([x_uc0, x_uc1, x_sk0, x_sk1])
    ax_b.set_xticklabels(["UC\nDisc.", "UC\nExt.", "Skin\nDisc.", "Skin\nExt."], fontsize=5.8)
    ax_b.set_xlim(-0.22, 2.46)
    ax_b.set_ylim(0.645, 1.032)
    ax_b.set_yticks([0.70, 0.80, 0.90, 1.00])
    ax_b.set_ylabel("Standalone CV ROC AUC")
    legend_b = [
        Line2D([0], [0], color=PAL["accent_red"], lw=1.05, marker="o", markersize=3.2, label="In T2+"),
        Line2D([0], [0], color="#9AA5B1", lw=0.75, marker="o", markersize=3.0, label="In T2−"),
        Line2D([0], [0], color=PAL["ink"], lw=1.25, ls="--", marker="D", markersize=3.3, markerfacecolor="white", label="5D base"),
    ]
    ax_b.legend(handles=legend_b, loc="upper center", bbox_to_anchor=(0.48, 1.10), ncol=3, fontsize=5.6, handlelength=0.95, handletextpad=0.22, columnspacing=0.40)
    add_panel_label(ax_b, "B", dx_pt=-28.0, dy_pt=14.0)

    # --- Panels C & D: Pure-White Individual External Forests (zero zebra / zero PPT callout box!) ---
    def draw_ext_forest(ax, coh_key, df_main, df_frozen, title_str, xlim, xticks, letter, y_font):
        sub_fix = df_main[(df_main["cohort"] == coh_key) & (df_main["deconv_method"] == "marker_proxy") & (df_main["baseline"] == "multi_d") & (df_main["null_design"] == "fixed")].copy()
        sub_unm = df_main[(df_main["cohort"] == coh_key) & (df_main["deconv_method"] == "marker_proxy") & (df_main["baseline"] == "multi_d") & (df_main["null_design"] == "unmatched")].set_index("panel_id")
        sub_frz = df_frozen[(df_frozen["cohort"] == coh_key) & (df_frozen["deconv_method"] == "marker_proxy") & (df_frozen["baseline"] == "multi_d") & (df_frozen["null_design"] == "frozen_discovery")].set_index("panel_id")
        sub_red = df_main[(df_main["cohort"] == coh_key) & (df_main["deconv_method"] == "marker_proxy") & (df_main["baseline"] == "multi_d") & (df_main["null_design"] == "per_fold_redraw")].set_index("panel_id")
        sub_fix = sub_fix.sort_values("obs_dll", ascending=True).reset_index(drop=True)
        n_rows = len(sub_fix)
        ypos = np.arange(n_rows, dtype=float)
        if n_rows >= 20:
            for i in range(n_rows):
                ax.axhline(i, color=PAL["guide"], lw=0.35, zorder=0)
        ax.axvline(0.0, color=PAL["slate_dark"], ls="--", lw=0.68, zorder=1)
        pids = sub_fix["panel_id"].tolist()
        ax.hlines(ypos, sub_fix["ci_lo_dll"].to_numpy(), sub_fix["ci_hi_dll"].to_numpy(), color=PAL["hero_blue"], lw=1.0, alpha=0.88, zorder=3)
        ax.scatter(sub_fix["obs_dll"].to_numpy(), ypos, s=14, color=PAL["hero_blue"], edgecolors="none", zorder=5)
        ms = 14 if n_rows == 20 else 17
        ax.scatter(sub_unm.loc[pids, "null_p95_dll"].to_numpy(), ypos, marker="|", s=ms + 13, color=PAL["amber"], lw=1.20, zorder=4)
        ax.scatter(sub_fix["null_p95_dll"].to_numpy(), ypos, marker="D", s=ms, facecolor="white", edgecolor=PAL["accent_red"], lw=0.92, zorder=6)
        ax.scatter(sub_frz.loc[pids, "null_p95_dll"].to_numpy(), ypos, marker="^", s=ms + 2, facecolor="white", edgecolor=PAL["teal"], lw=0.88, zorder=5)
        ax.scatter(sub_red.loc[pids, "null_p95_dll"].to_numpy(), ypos, marker="x", s=ms + 2, color=PAL["plum"], lw=0.92, zorder=4)
        ax.set_yticks(ypos)
        ax.set_yticklabels(pids, fontsize=y_font)
        ax.set_ylim(-0.65, n_rows - 0.30)
        ax.set_xlim(*xlim)
        ax.set_xticks(xticks)
        ax.set_xlabel("Observed OOF 5D ΔlogLoss (95% CI)", fontsize=6.4, labelpad=3.0)
        ax.set_title(
            f"{title_str}\nT1 {int(sub_unm['positive_primary'].sum())}/{n_rows} | T2 {int(sub_fix['positive_primary'].sum())}/{n_rows} | Frz {int(sub_frz['positive_primary'].sum())}/{n_rows} | Redr {int(sub_red['positive_primary'].sum())}/{n_rows}",
            fontsize=5.9, fontweight="normal", color=PAL["ink"], pad=5.0, linespacing=1.28,
        )
        add_panel_label(ax, letter, dx_pt=-28.0, dy_pt=14.0)

    draw_ext_forest(ax_c, "UC_GSE193677_rnaseq_colon", dc, fz, "External UC Colon (GSE193677, n = 20)", (-0.015, 0.165), [0.0, 0.04, 0.08, 0.12, 0.16], "C", 5.8)
    draw_ext_forest(ax_d, "Psoriasis_GSE121212_rnaseq", ps, ps, "External Skin (GSE121212, n = 10)", (-0.020, 0.076), [-0.02, 0.0, 0.02, 0.04, 0.06], "D", 6.0)

    # Clean, frameless shared forest-plot legend below Panel D (removed redundant PPT summary card!)
    ax_d_leg.axis("off")
    legend_cd = [
        Line2D([0], [0], color=PAL["hero_blue"], lw=1.15, marker="o", markersize=3.8, markeredgecolor="none", label="Observed ΔlogLoss (95% CI)"),
        Line2D([0], [0], color=PAL["amber"], lw=0, marker="|", markersize=6.2, markeredgewidth=1.30, label="Track 1 unmatched p95"),
        Line2D([0], [0], color=PAL["accent_red"], lw=0, marker="D", markersize=3.8, markerfacecolor="white", markeredgewidth=0.92, label="Track 2 fixed |t|-matched p95"),
        Line2D([0], [0], color=PAL["teal"], lw=0, marker="^", markersize=4.2, markerfacecolor="white", markeredgewidth=0.92, label="Zero-label frozen discovery p95"),
        Line2D([0], [0], color=PAL["plum"], lw=0, marker="x", markersize=4.2, markeredgewidth=0.95, label="Inflated per-fold redraw p95"),
    ]
    ax_d_leg.legend(
        handles=legend_cd, loc="upper left", bbox_to_anchor=(-0.05, 1.00), ncol=1,
        frameon=False, fontsize=5.8, handlelength=1.15, handletextpad=0.38, labelspacing=0.40,
    )

    save_out(fig, "Fig3")


# ==============================================================================
# Figure 4: Left 2-Tier [A 62% / B 34% + C 28%] + Right Full-Height Spanning [D 38%]
# ==============================================================================
def make_fig4() -> None:
    rpc = pd.read_csv(RES / "real_positive_controls.csv")
    rho = pd.read_csv(RES / "stage03_rho_cond_diagnostics.csv")
    cm = pd.read_csv(RES / "stage03_corr_matched_track2.csv")
    grid = pd.read_csv(RES / "stage03_robustness_grid.csv")

    fig_h_mm = 152.0
    fig = plt.figure(figsize=(FIG_W_IN, fig_h_mm * MM_TO_IN))
    gs_outer = GridSpec(
        1, 2, figure=fig,
        width_ratios=[64, 36],
        left=0.168, right=0.985, top=0.905, bottom=0.095, wspace=0.34,
    )
    gs_left = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs_outer[0], height_ratios=[0.96, 1.18], hspace=0.44)
    ax_a = fig.add_subplot(gs_left[0, 0])
    gs_bc = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_left[1, 0], width_ratios=[55, 45], wspace=0.30)
    ax_b = fig.add_subplot(gs_bc[0, 0])
    ax_c = fig.add_subplot(gs_bc[0, 1])
    ax_d = fig.add_subplot(gs_outer[1])

    # --- Panel A: Pure-White Biological Positive Controls (zero zebra, zero in-figure cross-ref!) ---
    ctrl_rows = [
        ("GSE193677_colon_sex", "POS_SEX_5G", "equal_weight_l2", "Ctrl A: Sex 5G (Eq-L2)"),
        ("GSE193677_colon_sex", "POS_SEX_5G", "multivariate_l2", "Ctrl A: Sex 5G (MV-L2)"),
        ("GSE193677_colon_sex", "REF_COMMON_5G", "equal_weight_l2", "Ctrl A: REF 5G (Eq-L2)"),
        ("GSE121212_skin_pso_vs_ad_n55", "POS_IL17_IL13_6G", "equal_weight_l2", "Ctrl B N=55: IL17/13 (Eq)"),
        ("GSE121212_skin_pso_vs_ad_n55", "POS_IL17_IL13_6G", "multivariate_l2", "Ctrl B N=55: IL17/13 (MV)"),
        ("GSE121212_skin_pso_vs_ad_n49", "POS_IL17_IL13_6G", "equal_weight_l2", "Ctrl B N=49: IL17/13 (Eq)"),
        ("GSE121212_skin_pso_vs_ad_n55", "REF_COMMON_5G", "equal_weight_l2", "Ctrl B N=55: REF 5G (Eq)"),
    ]
    ax_a.axvline(0.0, color=PAL["slate_dark"], ls="--", lw=0.68, zorder=1)
    ax_a.axhline(2.5, color=PAL["slate_light"], ls=":", lw=0.80, zorder=1)
    y_a = np.arange(len(ctrl_rows))

    for i, (coh, pid, ev, _lbl) in enumerate(ctrl_rows):
        if i in (0, 1, 3, 4, 5):
            ax_a.axhline(i + 0.5, color=PAL["guide"], lw=0.40, zorder=0)
        ru = rpc[(rpc["cohort"] == coh) & (rpc["panel_id"] == pid) & (rpc["evaluator"] == ev) & (rpc["null_design"] == "unmatched")].iloc[0]
        rf = rpc[(rpc["cohort"] == coh) & (rpc["panel_id"] == pid) & (rpc["evaluator"] == ev) & (rpc["null_design"] == "fixed")].iloc[0]
        ax_a.hlines(i, rf["ci_lo_dll"], rf["ci_hi_dll"], color=PAL["hero_blue"], lw=1.20, zorder=3)
        ax_a.scatter(ru["null_p95_dll"], i, marker="|", color=PAL["amber"], s=36, lw=1.35, zorder=4)
        ax_a.scatter(rf["null_p95_dll"], i, marker="D", facecolor="white", edgecolor=PAL["accent_red"], s=24, lw=0.92, zorder=5)
        ax_a.scatter(rf["obs_dll"], i, color=PAL["hero_blue"], edgecolors="none", s=17, zorder=6)
        t1p, t2p = bool(ru["positive_primary"]), bool(rf["positive_primary"])
        badge = "T1+ T2+" if (t1p and t2p) else ("T1+ T2−" if t1p else "T1− T2−")
        bcol = PAL["ink"] if t1p else PAL["slate_dark"]
        fwt = "bold" if (t1p and t2p) else "normal"
        ax_a.text(0.80, i, badge, ha="left", va="center", fontsize=5.9, fontweight=fwt, color=bcol)

    ax_a.set_yticks(y_a)
    ax_a.set_yticklabels([r[3] for r in ctrl_rows], fontsize=5.9)
    ax_a.set_ylim(6.65, -0.65)
    ax_a.set_xlim(-0.06, 1.00)
    ax_a.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8])
    ax_a.set_xlabel("Observed OOF 5D ΔlogLoss (95% CI)")
    a_handles = [
        Line2D([0], [0], color=PAL["hero_blue"], lw=1.15, marker="o", markersize=3.8, markeredgecolor="none", label="Observed (95% CI)"),
        Line2D([0], [0], color=PAL["amber"], lw=0, marker="|", markersize=6.0, markeredgewidth=1.30, label="Track 1 p95"),
        Line2D([0], [0], color=PAL["accent_red"], lw=0, marker="D", markersize=3.8, markerfacecolor="white", markeredgewidth=0.92, label="Track 2 fixed p95"),
    ]
    ax_a.legend(handles=a_handles, loc="upper center", bbox_to_anchor=(0.48, 1.18), ncol=3, fontsize=5.8, handlelength=1.0, handletextpad=0.30, columnspacing=0.70)
    add_panel_label(ax_a, "A", dx_pt=-70.0, dy_pt=16.0)

    # --- Panel B: Conditional Residual Correlation Ridgeline KDE (generous legend spacing -> 0 FAIL!) ---
    row_specs = [
        ("Oral_GSE16134", "Oral GSE16134", False),
        ("UC_GSE87466_microarray", "UC disc. GSE87466", False),
        ("UC_GSE193677_rnaseq_colon", "UC Colon ext.", False),
        ("UC_GSE193677_rnaseq_rectum", "UC Rect. sub.", False),
        ("Psoriasis_GSE13355_microarray", "Skin disc. GSE13355", False),
        ("Psoriasis_GSE121212_rnaseq", "Skin ext. GSE121212", False),
        ("GSE121212_skin_pso_vs_ad_n55", "Ctrl B IL17/13 6G", True),
    ]
    y_coords = np.arange(len(row_specs) - 1, -1, -1, dtype=float)
    ax_b.axvline(0.0, color=PAL["slate_dark"], ls=":", lw=0.65, zorder=1)
    ax_b.axhline(0.65, color=PAL["slate_light"], ls="--", lw=0.70, zorder=1)

    for y_i, (coh_key, _lbl, is_pos_ctrl) in zip(y_coords, row_specs):
        if is_pos_ctrl:
            g = rho[(rho["cohort"] == coh_key) & (rho["panel_id"] == "POS_IL17_IL13_6G")]
            obs_val = float(g["obs_rho_cond_mean_signed"].iloc[0])
            nul_val = float(g["null_rho_cond_mean_signed"].iloc[0])
            ax_b.plot([nul_val, obs_val], [y_i + 0.15, y_i + 0.15], color=PAL["accent_red"], lw=1.30, zorder=5)
            ax_b.scatter([nul_val], [y_i + 0.15], s=19, facecolor="white", edgecolor=PAL["slate_dark"], lw=0.82, zorder=6)
            ax_b.scatter([obs_val], [y_i + 0.15], marker="D", s=18, color=PAL["accent_red"], edgecolors="none", zorder=7)
            ax_b.text(0.88, y_i + 0.15, f"Δ=+{obs_val - nul_val:.2f}", va="center", ha="right", fontsize=5.6, color=PAL["ink"])
        else:
            g = rho[rho["cohort"] == coh_key]
            obs_arr = g["obs_rho_cond_mean_signed"].to_numpy()
            nul_arr = g["null_rho_cond_mean_signed"].to_numpy()
            obs_med, nul_med = float(np.median(obs_arr)), float(np.median(nul_arr))
            _, pval = wilcoxon(obs_arr, nul_arr)
            ax_b.plot([-0.16, 0.52], [y_i, y_i], color="#E5E9F0", lw=0.55, zorder=2)
            for arr, col, alp, z_o in [(nul_arr, PAL["slate"], 0.34, 3), (obs_arr, PAL["hero_blue"], 0.32, 4)]:
                span_a = max(float(arr.max() - arr.min()), 0.04)
                pad_a = max(0.05, 0.28 * span_a)
                xg_loc = np.linspace(max(-0.18, float(arr.min()) - pad_a), min(0.53, float(arr.max()) + pad_a), 140)
                bw = 0.62 if len(arr) <= 10 else 0.48
                try:
                    d = gaussian_kde(arr, bw_method=bw)(xg_loc)
                    w_taper = np.ones_like(d)
                    w_taper[:14] = 0.5 * (1.0 - np.cos(np.linspace(0, np.pi, 14)))
                    w_taper[-14:] = 0.5 * (1.0 - np.cos(np.linspace(np.pi, 0, 14)))
                    d = d * w_taper
                    d = d / max(d.max(), 1e-9) * 0.66
                except Exception:
                    d = np.zeros_like(xg_loc)
                ax_b.fill_between(xg_loc, y_i, y_i + d, color=col, alpha=alp, lw=0.0, zorder=z_o)
                ax_b.plot(xg_loc, y_i + d, color=col, lw=0.70, zorder=z_o + 1)
            ax_b.scatter(obs_arr, np.full_like(obs_arr, y_i + 0.03), marker="|", s=8, color=PAL["hero_blue"], alpha=0.45, lw=0.55, zorder=5)
            ax_b.scatter([nul_med], [y_i], s=19, facecolor="white", edgecolor=PAL["slate_dark"], lw=0.82, zorder=7)
            ax_b.scatter([obs_med], [y_i], s=11, color=PAL["hero_blue"], edgecolors="none", zorder=8)
            ax_b.text(0.88, y_i + 0.22, format_pval(pval), va="center", ha="right", fontsize=5.6,
                      color=PAL["ink"] if pval < 0.05 else PAL["slate_dark"], fontweight="bold" if pval < 0.05 else "normal")

    ax_b.set_yticks(y_coords + 0.15)
    ax_b.set_yticklabels([r[1] for r in row_specs], fontsize=5.8)
    ax_b.set_ylim(-0.35, 7.15)
    ax_b.set_xlim(-0.18, 0.90)
    ax_b.set_xticks([-0.1, 0.1, 0.3, 0.5])
    ax_b.set_xticklabels(["−0.1", "0.1", "0.3", "0.5"], fontsize=5.8)
    ax_b.spines["bottom"].set_bounds(-0.15, 0.50)
    ax_b.set_xlabel(r"Residual correlation $\bar{\rho}_{\mathrm{cond}}$ (KDE)", x=0.35)
    leg_b = [
        Patch(facecolor=PAL["slate"], edgecolor=PAL["slate_dark"], alpha=0.45, lw=0.6, label="Null"),
        Patch(facecolor=PAL["hero_blue"], edgecolor=PAL["hero_blue"], alpha=0.45, lw=0.6, label="Obs."),
        Line2D([0], [0], color=PAL["accent_red"], lw=0, marker="D", markersize=3.4, label="Ctrl B"),
    ]
    ax_b.legend(handles=leg_b, loc="upper center", bbox_to_anchor=(0.45, 1.14), ncol=3, fontsize=5.6, handlelength=0.90, handletextpad=0.38, columnspacing=1.05)
    add_panel_label(ax_b, "B", dx_pt=-70.0, dy_pt=14.0)

    # --- Panel C: Paired Track 2 q-value Slopegraph ---
    cm_cohorts = [
        ("UC_GSE193677_rnaseq_colon", "UC\nCol."),
        ("UC_GSE193677_rnaseq_rectum", "UC\nRect."),
        ("Psoriasis_GSE121212_rnaseq", "Skin\nExt."),
        ("GSE121212_skin_pso_vs_ad_n55", "Ctrl B\n(n=3)"),
    ]
    ax_c.axhspan(0.0, 0.05, color=PAL["cool_bg"], zorder=0, lw=0)
    ax_c.axhline(0.05, color=PAL["accent_red"], ls="--", lw=0.78, zorder=2)
    dx_pair = 0.17
    for idx, (coh_key, _lbl) in enumerate(cm_cohorts):
        g = cm[cm["cohort"] == coh_key].copy()
        x0, x1 = idx - dx_pair, idx + dx_pair
        q_std, q_cm = g["std_fixed_q_dll"].to_numpy(), g["corr_matched_q_dll"].to_numpy()
        min_idx = int(np.argmin(q_cm))
        for j in range(len(g)):
            if j != min_idx:
                ax_c.plot([x0, x1], [q_std[j], q_cm[j]], color="#B8C2CC", lw=0.58, alpha=0.72, zorder=2)
        ax_c.scatter(np.full(len(g), x0), q_std, s=9.5, color=PAL["slate_dark"], alpha=0.58, edgecolors="none", zorder=3)
        ax_c.scatter(np.full(len(g), x1), q_cm, s=9.5, color=PAL["teal"], alpha=0.65, edgecolors="none", zorder=3)
        ax_c.plot([x0, x1], [q_std[min_idx], q_cm[min_idx]], color=PAL["hero_blue"], lw=1.30, zorder=5)
        ax_c.scatter([x0], [q_std[min_idx]], s=17, color=PAL["slate_dark"], edgecolors="none", zorder=6)
        ax_c.scatter([x1], [q_cm[min_idx]], s=17, color=PAL["teal"], edgecolors="none", zorder=6)
        min_std, min_cm = float(q_std.min()), float(q_cm.min())
        if abs(min_std - min_cm) >= 0.02:
            y_ann = max(min(min_std, min_cm) - 0.08, 0.18)
            ax_c.text(idx, y_ann, f"{min_std:.2f}→\n{min_cm:.2f}", ha="center", va="top", fontsize=5.6, color=PAL["ink"], linespacing=1.22)

    ax_c.text(3.48, 0.070, "q = 0.05", ha="right", va="bottom", fontsize=5.7, color=PAL["accent_red"])
    ax_c.set_xticks(np.arange(len(cm_cohorts)))
    ax_c.set_xticklabels([c[1] for c in cm_cohorts], fontsize=5.8, linespacing=1.32)
    ax_c.set_xlim(-0.55, 3.55)
    ax_c.set_ylim(0.0, 1.08)
    ax_c.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax_c.set_ylabel("Track 2 BH q-value")
    leg_c = [
        Line2D([0], [0], color=PAL["slate_dark"], lw=0, marker="o", markersize=3.6, label="Std. fixed"),
        Line2D([0], [0], color=PAL["teal"], lw=0, marker="o", markersize=3.6, label="Corr.-match"),
    ]
    ax_c.legend(handles=leg_c, loc="upper center", bbox_to_anchor=(0.48, 1.14), ncol=2, fontsize=5.6, handlelength=0.85, handletextpad=0.25, columnspacing=0.60)
    add_panel_label(ax_c, "C", dx_pt=-28.0, dy_pt=14.0)

    # --- Panel D (Right Full-Height Spanning Column): Clean Spanning Cohort Headers (no redundant bold title!) ---
    row_defs = [
        ("n_bins", "n_bins=10", "n_bins = 10"),
        ("n_bins", "n_bins=20", "n_bins = 20"),
        ("n_bins", "n_bins=40", "n_bins = 40"),
        ("lam", "lam=0.1", "Ridge λ = 0.1"),
        ("lam", "lam=1.0", "Ridge λ = 1.0"),
        ("lam", "lam=10.0", "Ridge λ = 10"),
        ("nnls_max_sig", "max_sig_genes=150", "NNLS 150 g"),
        ("nnls_max_sig", "max_sig_genes=300", "NNLS 300 g"),
        ("nnls_max_sig", "max_sig_genes=500", "NNLS 500 g"),
        ("nnls_max_sig", "max_sig_genes=1000", "NNLS 1000 g"),
        ("seed", "seed=42", "CV seed 42"),
        ("seed", "seed=101", "CV seed 101"),
        ("seed", "seed=2026", "CV seed 2026"),
        ("orientation", "fold_internal_welch_t", "Orient. internal"),
        ("orientation", "frozen_discovery_directions", "Orient. frozen"),
    ]
    mat_q = np.zeros((len(row_defs), 4))
    for ri, (sw, st, _lbl) in enumerate(row_defs):
        ru = grid[(grid["cohort"] == "UC_GSE193677_rnaseq_colon") & (grid["sweep_type"] == sw) & (grid["setting"] == st)].iloc[0]
        rs = grid[(grid["cohort"] == "Psoriasis_GSE121212_rnaseq") & (grid["sweep_type"] == sw) & (grid["setting"] == st)].iloc[0]
        mat_q[ri, 0], mat_q[ri, 1] = float(ru["t1_min_q"]), float(ru["t2_min_q"])
        mat_q[ri, 2], mat_q[ri, 3] = float(rs["t1_min_q"]), float(rs["t2_min_q"])

    q_norm_vis = np.where(
        mat_q < 0.05,
        (mat_q / 0.05) * 0.245,
        0.255 + (np.minimum(mat_q, 1.0) - 0.05) / 0.95 * 0.745,
    )
    ax_d.imshow(q_norm_vis, cmap=CMAP_QVAL, vmin=0.0, vmax=1.0, aspect="auto", zorder=1)
    for r in range(len(row_defs) + 1):
        ax_d.axhline(r - 0.5, color="white", lw=0.80, zorder=2)
    for grp_cut in [2.5, 5.5, 9.5, 12.5]:
        ax_d.axhline(grp_cut, color="white", lw=2.2, zorder=3)
    for c in range(5):
        ax_d.axvline(c - 0.5, color="white", lw=0.90, zorder=2)
    ax_d.axvline(1.5, color=PAL["ink"], lw=1.15, zorder=4)

    for r in range(len(row_defs)):
        for c in range(4):
            qv = mat_q[r, c]
            txt = f"{qv:.3f}" if qv < 0.10 else f"{qv:.2f}"
            tcol = "white" if (qv < 0.05 or qv > 0.72) else PAL["ink"]
            ax_d.text(c, r, txt, ha="center", va="center", fontsize=5.8, color=tcol, fontweight="bold" if qv < 0.05 else "normal", zorder=5)

    ax_d.set_yticks(np.arange(len(row_defs)))
    ax_d.set_yticklabels([rd[2] for rd in row_defs], fontsize=5.9)
    ax_d.set_xticks([0, 1, 2, 3])
    ax_d.set_xticklabels(["T1", "T2", "T1", "T2"], fontsize=6.0)
    ax_d.xaxis.tick_top()
    ax_d.tick_params(length=0)
    for sp in ["top", "right", "bottom", "left"]:
        ax_d.spines[sp].set_visible(True)
        ax_d.spines[sp].set_color("#CBD5E1")
        ax_d.spines[sp].set_linewidth(0.55)

    trans_d = mtransforms.blended_transform_factory(ax_d.transData, ax_d.transAxes)
    for x0, x1, clbl in [(-0.38, 1.38, "UC Colon"), (1.62, 3.38, "Skin GSE121212")]:
        ax_d.plot([x0, x1], [1.045, 1.045], transform=trans_d, color=PAL["ink"], lw=0.65, clip_on=False)
        ax_d.text((x0 + x1) / 2.0, 1.055, clbl, transform=trans_d, ha="center", va="bottom", fontsize=6.1, color=PAL["ink"], clip_on=False)

    pos_d = ax_d.get_position()
    cax_d = fig.add_axes([pos_d.x0 + 0.008, pos_d.y0 - 0.048, pos_d.width - 0.016, 0.011])
    cb_d = fig.colorbar(plt.cm.ScalarMappable(cmap=CMAP_QVAL, norm=plt.Normalize(vmin=0.0, vmax=1.0)), cax=cax_d, orientation="horizontal", ticks=[0.0, 0.25, 0.625, 1.0])
    cb_d.set_ticklabels(["0", "0.05", "0.5", "1.0"])
    cb_d.ax.tick_params(labelsize=5.6, length=1.8, pad=1.2)
    cb_d.outline.set_linewidth(0.45)
    cax_d.set_xlabel("Min BH q (T2: 24 unique / 30 cells = 0 pos.)", fontsize=5.4, labelpad=2.0)
    add_panel_label(ax_d, "D", dx_pt=-48.0, dy_pt=16.0)

    save_out(fig, "Fig4")


# ==============================================================================
# Figure 5: Exception-Focused Audit Matrix (A) + Provenance Chain [B | C | D]
# ==============================================================================
def make_fig5() -> None:
    hyg_all = json.loads((RES / "stage03_hygiene_all_cohorts.json").read_text())
    hyg_ps = json.loads((RES / "psoriasis_hygiene_summary.json").read_text())
    cel_ledger = json.loads((DOCS_DATA / "cel_overlap_ledger.json").read_text())
    scan_df = pd.read_csv(BENCH_IN / "GSE16134_scan_dates_and_patients.csv")
    id_df = pd.read_csv(BENCH_IN / "GSE10334_GSE16134_identical_arrays.tsv", sep="\t")
    dc = pd.read_csv(RES / "deconv_comparison_oral_uc.csv")
    non2008 = pd.read_csv(RES / "stage03_oral_non2008_sensitivity.csv")
    gse164 = pd.read_csv(RES / "stage03_oral_gse164241_12d_sensitivity.csv")
    abl_df = pd.read_csv(BENCH_IN / "panel38_gene_ablation.csv")

    fig_h_mm = 152.0
    fig = plt.figure(figsize=(FIG_W_IN, fig_h_mm * MM_TO_IN))
    gs_outer = GridSpec(
        2, 1, figure=fig,
        height_ratios=[1.00, 1.06],
        left=0.145, right=0.985, top=0.905, bottom=0.130, hspace=0.46,
    )
    gs_top = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_outer[0], width_ratios=[48, 52], wspace=0.24)
    ax_a = fig.add_subplot(gs_top[0, 0])
    ax_b = fig.add_subplot(gs_top[0, 1])

    gs_bot = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_outer[1], width_ratios=[40, 60], wspace=0.30)
    ax_c = fig.add_subplot(gs_bot[0, 0])
    gs_d = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_bot[0, 1], width_ratios=[1.22, 1.08], wspace=0.07)
    ax_d_hm = fig.add_subplot(gs_d[0, 0])
    ax_d_lol = fig.add_subplot(gs_d[0, 1], sharey=ax_d_hm)

    # --- Panel A: Clean White Exception-Focused Hygiene Table (zero traffic-light dashboard fills!) ---
    n_cel_dup = sum(1 for r in cel_ledger if str(r.get("gse10334_identical_gsm", "")).startswith("GSM"))
    pct_cel_dup = 100.0 * n_cel_dup / max(len(cel_ledger), 1)
    g16_col_a = next((c for c in id_df.columns if "16134" in c.lower()), id_df.columns[1])
    ov_set_a = set(id_df[g16_col_a].astype(str))
    scan_non2008 = scan_df[scan_df["year"] != 2008]
    pct_cel_non2008 = 100.0 * int(scan_non2008["gsm"].astype(str).isin(ov_set_a).sum()) / max(len(scan_non2008), 1)
    o307 = hyg_all["Oral_GSE16134_full_N307"]
    o274 = hyg_all["Oral_GSE16134_non2008_N274"]
    u87 = hyg_all["UC_GSE87466_microarray"]
    u_col = hyg_all["UC_GSE193677_rnaseq_colon_vs_GSE87466"]
    u_rec = hyg_all["UC_GSE193677_rnaseq_rectum"]
    s121 = hyg_all["Skin_GSE121212_rnaseq"]

    hyg_rows = [
        (
            "Oral GSE16134 (307)",
            [
                ("PASS", f"r={o307['within_cohort_duplicates']['max_pairwise_r']:.3f}"),
                ("FAIL", f"{pct_cel_dup:.1f}% CEL"),
                ("FAIL", "2008 (33/0)"),
                ("CAUTION", f"{o307['patient_clustering']['n_multi_biopsy_patients']} multi"),
            ],
        ),
        (
            "Oral non-2008 (274)",
            [
                ("PASS", f"r={o274['within_cohort_duplicates']['max_pairwise_r']:.3f}"),
                ("FAIL", f"{pct_cel_non2008:.1f}% CEL"),
                ("PASS", f"p={o274['batch_confounding']['p_value']:.2f}"),
                ("CAUTION", f"{o274['patient_clustering']['n_multi_biopsy_patients']} multi"),
            ],
        ),
        (
            "UC GSE87466 (108)",
            [
                ("PASS", f"r={u87['within_cohort_duplicates']['max_pairwise_r']:.3f}"),
                ("PASS", f"r={u_col['cross_cohort_duplicates']['max_pairwise_r']:.3f}"),
                ("NA", "–"),
                ("PASS", "1/patient"),
            ],
        ),
        (
            "UC Colon (633)",
            [
                ("PASS", f"r={u_col['within_cohort_duplicates']['max_pairwise_r']:.3f}"),
                ("PASS", f"r={u_col['cross_cohort_duplicates']['max_pairwise_r']:.3f}"),
                ("NA", "–"),
                ("CAUTION", f"{u_col['patient_clustering']['n_multi_biopsy_patients']} multi"),
            ],
        ),
        (
            "UC Rectum (369)",
            [
                ("PASS", f"r={u_rec['within_cohort_duplicates']['max_pairwise_r']:.3f}"),
                ("PASS", "0 dup"),
                ("NA", "–"),
                ("PASS", "1/patient"),
            ],
        ),
        (
            "Skin GSE13355 (122)",
            [
                ("PASS", f"r={hyg_ps['within_cohort_duplicates']['max_pairwise_r']:.3f}"),
                ("PASS", f"r={hyg_ps['cross_cohort_duplicates']['max_pairwise_r']:.3f}"),
                ("NA", "–"),
                ("PASS", "1/patient"),
            ],
        ),
        (
            "Skin GSE121212 (66)",
            [
                ("PASS", f"r={s121['within_cohort_duplicates']['max_pairwise_r']:.3f}"),
                ("PASS", f"r={hyg_ps['cross_cohort_duplicates']['max_pairwise_r']:.3f}"),
                ("NA", "–"),
                ("PASS", "1/patient"),
            ],
        ),
    ]
    # Exception-focused styling: PASS is white, N/A is soft cool gray, CAUTION & FAIL receive restrained tints
    st_style = {
        "PASS": ("#FFFFFF", "#E2E8F0", PAL["ink"], "normal"),
        "CAUTION": (PAL["amber_soft"], "#E7C58B", "#7A4705", "bold"),
        "FAIL": (PAL["red_soft"], "#D98A7F", PAL["accent_red"], "bold"),
        "NA": ("#F1F5F9", "#CBD5E1", "#64748B", "normal"),
    }

    ax_a.set_xlim(-0.5, 3.5)
    ax_a.set_ylim(len(hyg_rows) - 0.5, -0.5)
    for r, (_rlbl, cells) in enumerate(hyg_rows):
        for c, (code, txt) in enumerate(cells):
            bg, ec, fg, fw = st_style[code]
            lw_c = 0.75 if code in ("FAIL", "CAUTION") else 0.55
            z_c = 2 if code in ("FAIL", "CAUTION") else 1
            ax_a.add_patch(Rectangle((c - 0.48, r - 0.46), 0.96, 0.92, facecolor=bg, edgecolor=ec, lw=lw_c, zorder=z_c))
            ax_a.text(c, r, txt, ha="center", va="center", fontsize=5.8, fontweight=fw, color=fg, zorder=3)

    ax_a.set_yticks(np.arange(len(hyg_rows)))
    ax_a.set_yticklabels([r[0] for r in hyg_rows], fontsize=5.8)
    ax_a.set_xticks([0, 1, 2, 3])
    ax_a.set_xticklabels(["Within\ndup", "Cross\narchive", "Scan\nbatch", "Patient\nCV"], fontsize=5.9)
    ax_a.xaxis.tick_top()
    ax_a.tick_params(length=0)
    for sp in ["top", "right", "bottom", "left"]:
        ax_a.spines[sp].set_visible(False)
    ax_a.axhline(-0.5, color=PAL["ink"], lw=0.75, zorder=4)
    ax_a.axhline(len(hyg_rows) - 0.5, color=PAL["ink"], lw=0.75, zorder=4)

    leg_hyg = [
        Patch(facecolor="#FFFFFF", edgecolor="#CBD5E1", lw=0.65, label="PASS"),
        Patch(facecolor="#F1F5F9", edgecolor="#CBD5E1", lw=0.65, label="N/A (no scan date)"),
        Patch(facecolor=PAL["amber_soft"], edgecolor="#E7C58B", lw=0.70, label="CAUTION (clustered CV)"),
        Patch(facecolor=PAL["red_soft"], edgecolor="#D98A7F", lw=0.70, label="FAIL"),
    ]
    ax_a.legend(handles=leg_hyg, loc="lower center", bbox_to_anchor=(0.48, -0.20), ncol=2, fontsize=5.6, handlelength=0.9, handletextpad=0.25, columnspacing=0.60)
    add_panel_label(ax_a, "A", dx_pt=-68.0, dy_pt=20.0)

    # --- Panel B: GSE16134 CEL Overlap & 2008 Case-Only Batch Stacked Bar ---
    g16_col = next((c for c in id_df.columns if "16134" in c.lower()), id_df.columns[1])
    ov_set = set(id_df[g16_col].astype(str))
    scan_df["in_10334"] = scan_df["gsm"].astype(str).isin(ov_set)
    scan_valid = scan_df[scan_df["year"].notna()].copy()
    years = sorted(scan_valid["year"].astype(int).unique())
    ov_case = [int(((scan_valid["year"] == yr) & (scan_valid["in_10334"]) & (scan_valid["label"] == 1)).sum()) for yr in years]
    ov_ctrl = [int(((scan_valid["year"] == yr) & (scan_valid["in_10334"]) & (scan_valid["label"] == 0)).sum()) for yr in years]
    uq_case = [int(((scan_valid["year"] == yr) & (~scan_valid["in_10334"]) & (scan_valid["label"] == 1)).sum()) for yr in years]
    uq_ctrl = [int(((scan_valid["year"] == yr) & (~scan_valid["in_10334"]) & (scan_valid["label"] == 0)).sum()) for yr in years]

    xb = np.arange(len(years))
    ax_b.bar(xb, ov_case, color=PAL["hero_blue"], edgecolor=PAL["ink"], lw=0.45, label="GSE10334 overlap case")
    ax_b.bar(xb, ov_ctrl, bottom=ov_case, color=PAL["soft_blue"], edgecolor=PAL["ink"], lw=0.45, label="GSE10334 overlap ctrl")
    b2 = np.array(ov_case) + np.array(ov_ctrl)
    ax_b.bar(xb, uq_case, bottom=b2, color=PAL["accent_red"], edgecolor=PAL["ink"], lw=0.45, label="GSE16134 unique case")
    b3 = b2 + np.array(uq_case)
    ax_b.bar(xb, uq_ctrl, bottom=b3, color=PAL["teal"], edgecolor=PAL["ink"], lw=0.45, label="GSE16134 unique ctrl")

    idx_2008 = years.index(2008)
    ax_b.annotate(
        "2008 case-only (33/0)\nNon-2008: p = 0.971",
        xy=(idx_2008, 35), xytext=(idx_2008 - 0.85, 102), ha="center", va="bottom",
        fontsize=5.8, color=PAL["accent_red"],
        arrowprops=dict(arrowstyle="->", color=PAL["accent_red"], lw=0.78),
    )
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([str(y) for y in years], fontsize=6.0)
    ax_b.set_ylim(0, 128)
    ax_b.set_yticks([0, 25, 50, 75, 100])
    ax_b.spines["left"].set_bounds(0, 100)
    ax_b.set_ylabel("Gingival biopsies (n)", y=0.40)
    ax_b.set_xlabel("Affymetrix CEL scan year (GSE16134)", fontsize=6.2)
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.48, 1.24), ncol=2, fontsize=5.7, handlelength=0.95, handletextpad=0.28, columnspacing=0.55)
    add_panel_label(ax_b, "B", dx_pt=-28.0, dy_pt=20.0)

    # --- Panel C: Non-2008 & 12D GSE164241 Concordance Scatter ---
    oral_prim = dc[(dc["cohort"] == "Oral_GSE16134") & (dc["deconv_method"] == "marker_proxy") & (dc["baseline"] == "multi_d") & (dc["null_design"] == "fixed")].set_index("panel_id")
    oral_n2008 = non2008[(non2008["deconv_method"] == "marker_proxy") & (non2008["baseline"] == "multi_d") & (non2008["null_design"] == "fixed")].set_index("panel_id")
    oral_12d = gse164[(gse164["deconv_method"] == "marker_proxy") & (gse164["baseline"] == "multi_d") & (gse164["null_design"] == "fixed")].set_index("panel_id")
    pids42 = oral_prim.index
    x_prim = oral_prim.loc[pids42, "obs_dll"].to_numpy()
    y_n2008 = oral_n2008.loc[pids42, "obs_dll"].to_numpy()
    y_12d = oral_12d.loc[pids42, "obs_dll"].to_numpy()
    r_n2008, _ = pearsonr(x_prim, y_n2008)
    r_12d, _ = pearsonr(x_prim, y_12d)

    ax_c.plot([-0.01, 0.072], [-0.01, 0.072], color=PAL["slate_dark"], ls="--", lw=0.72, zorder=1)
    ax_c.scatter(x_prim, y_n2008, s=15, color=PAL["hero_blue"], alpha=0.82, edgecolors="none", zorder=3, label=f"Non-2008 (N=274), r={r_n2008:.4f}")
    ax_c.scatter(x_prim, y_12d, s=16, marker="^", color=PAL["amber"], alpha=0.84, edgecolors="none", zorder=4, label=f"12D GSE164241, r={r_12d:.4f}")

    p38_x, p38_y1, p38_y2 = float(oral_prim.loc["P38", "obs_dll"]), float(oral_n2008.loc["P38", "obs_dll"]), float(oral_12d.loc["P38", "obs_dll"])
    ax_c.scatter([p38_x, p38_x], [p38_y1, p38_y2], s=36, facecolor="none", edgecolor=PAL["accent_red"], lw=0.92, zorder=6)
    ax_c.annotate("P38 (T2+)", xy=(p38_x - 0.001, p38_y2 - 0.002), xytext=(0.044, 0.030), fontsize=5.8, color=PAL["accent_red"], arrowprops={"arrowstyle": "->", "color": PAL["accent_red"], "lw": 0.68}, va="center", ha="left")
    p06_x, p06_y1, p06_y2 = float(oral_prim.loc["P06", "obs_dll"]), float(oral_n2008.loc["P06", "obs_dll"]), float(oral_12d.loc["P06", "obs_dll"])
    ax_c.scatter([p06_x, p06_x], [p06_y1, p06_y2], s=28, marker="s", facecolor="none", edgecolor=PAL["ink"], lw=0.82, zorder=6)
    ax_c.annotate("P06 (retracted)", xy=(p06_x + 0.002, p06_y1 - 0.001), xytext=(0.025, 0.003), fontsize=5.8, color=PAL["ink"], arrowprops={"arrowstyle": "-", "color": PAL["slate_dark"], "lw": 0.65}, va="center", ha="left")

    ax_c.set_xlim(-0.010, 0.072)
    ax_c.set_ylim(-0.010, 0.074)
    ax_c.set_xticks([0.0, 0.02, 0.04, 0.06])
    ax_c.set_yticks([0.0, 0.02, 0.04, 0.06])
    ax_c.set_xlabel("Primary 5D Oral ΔlogLoss (N = 307)")
    ax_c.set_ylabel("Sensitivity ΔlogLoss")
    ax_c.legend(loc="upper left", frameon=False, handlelength=0.85, handletextpad=0.3, borderaxespad=0.4, fontsize=5.7)
    add_panel_label(ax_c, "C", dx_pt=-36.0, dy_pt=14.0)

    # --- Panel D: Wide 104 mm P38 8x5 Lineage Heatmap + Pure-White LOO Ablation ---
    adf = abl_df.sort_values("only_dLL", ascending=False).reset_index(drop=True)
    lin_cols = ["r_keratinocyte", "r_plasma", "r_other_immune", "r_fibroblast", "r_endothelial"]
    lin_lbls = ["Kerat.", "Plasma", "Immune", "Fibro.", "Endo."]
    r_mat = adf[lin_cols].to_numpy()
    y_g = np.arange(len(adf))

    ax_d_hm.imshow(r_mat, cmap=CMAP_DIV_COOLWARM, vmin=-0.95, vmax=0.95, aspect="auto", zorder=1)
    for r in range(len(adf) + 1):
        ax_d_hm.axhline(r - 0.5, color="white", lw=0.90, zorder=2)
    for c in range(len(lin_cols) + 1):
        ax_d_hm.axvline(c - 0.5, color="white", lw=0.90, zorder=2)
    for r in range(len(adf)):
        for c in range(len(lin_cols)):
            rv = r_mat[r, c]
            tcol = "white" if abs(rv) > 0.56 else PAL["ink"]
            ax_d_hm.text(c, r, f"{rv:+.2f}".replace("+0.", "+.").replace("-0.", "−."), ha="center", va="center", fontsize=5.6, color=tcol, zorder=3)
    ax_d_hm.set_yticks(y_g)
    ax_d_hm.set_yticklabels(adf["gene"], fontsize=6.1, style="italic")
    ax_d_hm.set_xticks(np.arange(len(lin_lbls)))
    ax_d_hm.set_xticklabels(lin_lbls, fontsize=5.9, rotation=24, ha="right")
    ax_d_hm.tick_params(length=0)
    for sp in ["top", "right", "bottom", "left"]:
        ax_d_hm.spines[sp].set_visible(True)
        ax_d_hm.spines[sp].set_color("#CBD5E1")
        ax_d_hm.spines[sp].set_linewidth(0.55)
    ax_d_hm.set_title("5D lineage r (P38)", fontsize=6.2, fontweight="normal", pad=4.5)

    pos_dhm = ax_d_hm.get_position()
    cax_d = fig.add_axes([pos_dhm.x0 + 0.015, pos_dhm.y0 - 0.074, pos_dhm.width - 0.03, 0.010])
    cb_d = fig.colorbar(plt.cm.ScalarMappable(cmap=CMAP_DIV_COOLWARM, norm=TwoSlopeNorm(vmin=-0.95, vcenter=0.0, vmax=0.95)), cax=cax_d, orientation="horizontal", ticks=[-0.8, 0.0, 0.8])
    cb_d.ax.tick_params(labelsize=5.5, length=1.8, pad=1.2)
    cb_d.outline.set_linewidth(0.45)
    cax_d.set_xlabel("Pearson r", fontsize=5.6, labelpad=1.5)

    # Pure white background on 8-row lollipop (zero zebra striping, open left border for clean negative LOO breathing room!)
    ax_d_lol.axvline(0.0, color=PAL["slate_dark"], ls="--", lw=0.68, zorder=1)
    for i, row in adf.iterrows():
        if i < len(adf) - 1:
            ax_d_lol.axhline(i + 0.5, color=PAL["guide"], lw=0.38, zorder=0)
        col_g = PAL["accent_red"] if str(row["gene"]) == "LGALSL" else PAL["hero_blue"]
        ax_d_lol.plot([0.0, row["only_dLL"]], [i - 0.14, i - 0.14], color=col_g, lw=1.30, zorder=3)
        ax_d_lol.scatter([row["only_dLL"]], [i - 0.14], s=22, color=col_g, edgecolors="none", zorder=4)
        ax_d_lol.plot([0.0, row["loss_on_drop_dLL"]], [i + 0.16, i + 0.16], color=PAL["slate_dark"], lw=0.95, zorder=3)
        ax_d_lol.scatter([row["loss_on_drop_dLL"]], [i + 0.16], marker="s", s=15, facecolor="white", edgecolor=PAL["slate_dark"], lw=0.88, zorder=4)
    ax_d_lol.set_xlim(-0.0055, 0.046)
    ax_d_lol.set_xticks([0.0, 0.02, 0.04])
    ax_d_lol.set_xlabel("OOF 5D ΔlogLoss")
    ax_d_lol.set_title("Single-gene vs. LOO drop", fontsize=6.2, fontweight="normal", pad=4.5)
    plt.setp(ax_d_lol.get_yticklabels(), visible=False)
    ax_d_lol.tick_params(axis="y", length=0)
    ax_d_lol.spines["left"].set_visible(False)
    leg_d = [
        Line2D([0], [0], color=PAL["accent_red"], lw=1.15, marker="o", markersize=3.6, label=r"$\it{LGALSL}$ (single)"),
        Line2D([0], [0], color=PAL["hero_blue"], lw=1.15, marker="o", markersize=3.6, label="Other (single)"),
        Line2D([0], [0], color=PAL["slate_dark"], lw=0.95, marker="s", markersize=3.4, markerfacecolor="white", label="LOO drop"),
    ]
    ax_d_lol.legend(handles=leg_d, loc="upper center", bbox_to_anchor=(0.04, 1.24), ncol=3, fontsize=5.6, handlelength=0.95, handletextpad=0.28, columnspacing=0.65)
    add_panel_label(ax_d_hm, "D", dx_pt=-40.0, dy_pt=14.0)

    save_out(fig, "Fig5")


# ==============================================================================
# Figure 6: Grid-Free Minimalist Scalability Profile (2p, Zero Collisions, Single Focal Accent!)
# ==============================================================================
def make_fig6() -> None:
    scal_df = pd.read_csv(RES / "scalability_benchmark.csv")

    fig_h_mm = 80.0
    fig = plt.figure(figsize=(FIG_W_IN, fig_h_mm * MM_TO_IN))
    gs = GridSpec(
        1, 2, figure=fig,
        width_ratios=[52, 48],
        left=0.088, right=0.980, top=0.905, bottom=0.165, wspace=0.36,
    )
    gs_a = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 0], height_ratios=[1.05, 0.85], hspace=0.15)
    ax_a1 = fig.add_subplot(gs_a[0, 0])
    ax_a2 = fig.add_subplot(gs_a[1, 0], sharex=ax_a1)
    ax_b = fig.add_subplot(gs[0, 1])

    # --- Panel A: Clean Grid-Free Shared-X Dual-Track Scaling (0 text-stroke FAIL!) ---
    s1 = scal_df[scal_df["sweep"] == "sample_size_j1"].sort_values("N")
    s4 = scal_df[scal_df["sweep"] == "sample_size_j4"].sort_values("N")

    ax_a1.plot(s1["N"], s1["runtime_sec"], "o-", color=PAL["hero_blue"], lw=1.35, ms=3.6, markeredgecolor="none", label="Wall time (n_jobs = 1)")
    ax_a1.plot(s4["N"], s4["runtime_sec"], "s-", color=PAL["teal"], lw=1.35, ms=3.4, markeredgecolor="none", label="Wall time (n_jobs = 4, spawn)")
    ax_a1.text(4960, float(s1["runtime_sec"].iloc[-1]) - 4.2, f"{float(s1['runtime_sec'].iloc[-1]):.1f} s", ha="right", va="top", fontsize=5.8, color=PAL["ink"])
    ax_a1.text(4840, float(s4["runtime_sec"].iloc[-1]) + 2.5, f"{float(s4['runtime_sec'].iloc[-1]):.1f} s", ha="right", va="bottom", fontsize=5.8, color=PAL["ink"])
    ax_a1.set_ylabel("Runtime (s)")
    ax_a1.set_ylim(-4, 76)
    ax_a1.set_yticks([0, 20, 40, 60])
    ax_a1.legend(loc="upper left", frameon=False, fontsize=5.7, handlelength=1.25, handletextpad=0.35)
    plt.setp(ax_a1.get_xticklabels(), visible=False)
    ax_a1.tick_params(axis="x", length=0)

    ax_a2.fill_between(s1["N"], 0, s1["peak_mem_mb"], color=PAL["amber"], alpha=0.14, lw=0)
    ax_a2.plot(s1["N"], s1["peak_mem_mb"], "^-", color=PAL["amber"], lw=1.30, ms=3.6, markeredgecolor="none", label="Peak traced RAM (n_jobs = 1)")
    ax_a2.text(4760, float(s1["peak_mem_mb"].iloc[-1]) + 180, f"{round(float(s1['peak_mem_mb'].iloc[-1])):,} MB", ha="right", va="bottom", fontsize=5.8, color=PAL["ink"])
    ax_a2.set_ylabel("RAM (MB)")
    ax_a2.set_xlabel("Sample size N (G = 15,000, B = 500, 10×5 CV)")
    ax_a2.set_ylim(-150, 3600)
    ax_a2.set_yticks([0, 1500, 3000])
    ax_a2.set_xticks([0, 1000, 2000, 3000, 4000, 5000])
    ax_a2.legend(loc="upper left", frameon=False, fontsize=5.7, handlelength=1.25, handletextpad=0.35)
    add_panel_label(ax_a1, "A", dx_pt=-36.0, dy_pt=8.0)

    # --- Panel B: Unified-Family Cleveland Dot Plot (zero rainbow dots, zero vertical grid crossing text!) ---
    sb = scal_df[scal_df["sweep"] == "null_B"].sort_values("B")
    sm = scal_df[scal_df["sweep"] == "method_compare"].copy()
    name_map = {
        ("marker_proxy", "equal_weight_l2"): "Proxy + Eq-L2",
        ("nnls", "equal_weight_l2"): "NNLS + Eq-L2",
        ("nu_svr", "equal_weight_l2"): r"$\nu$-SVR + Eq-L2",
        ("marker_proxy", "multivariate_l2"): "Proxy + MV-L2",
        ("marker_proxy", "random_forest"): "Proxy + RF (5×5, B=100)",
    }
    labels_b = [f"B = {int(b):,}" for b in sb["B"]] + [name_map.get((r["deconv_method"], r["evaluator"]), "") for _, r in sm.iterrows()]
    vals_b = list(sb["runtime_sec"]) + list(sm["runtime_sec"])
    yb = np.arange(len(labels_b))

    x_floor = 0.45
    x_ceil = max(vals_b) * 5.8
    ax_b.axvspan(100.0, x_ceil, color="#FAF4F3", zorder=0, lw=0)
    ax_b.axvline(100.0, color=PAL["accent_red"], ls=":", lw=0.70, alpha=0.75, zorder=1)
    ax_b.text(135.0, -0.35, ">100 s", ha="left", va="top", fontsize=5.7, color=PAL["accent_red"])
    ax_b.axhline(len(sb) - 0.5, color=PAL["slate_light"], ls="--", lw=0.75, zorder=2)

    for yi, v in zip(yb, vals_b):
        is_rf = v > 100.0
        is_budget = yi < len(sb)
        col = PAL["accent_red"] if is_rf else (PAL["hero_blue"] if is_budget else PAL["muted_blue"])
        mkr = "o" if (is_budget or is_rf) else "s"
        ax_b.plot([x_floor, v], [yi, yi], color="#D0D7DE", lw=0.85, zorder=2)
        ax_b.scatter([v], [yi], marker=mkr, s=28 if mkr == "o" else 24, color=col, edgecolors="none", zorder=4)
        ax_b.text(v * 1.32, yi, f"{v:.1f} s", ha="left", va="center", fontsize=5.8,
                  fontweight="bold" if is_rf else "normal", color=PAL["accent_red"] if is_rf else PAL["ink"])

    ax_b.set_xscale("log")
    ax_b.set_xticks([1, 10, 100, 1000])
    ax_b.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v)}"))
    ax_b.xaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
    ax_b.set_yticks(yb)
    ax_b.set_yticklabels(labels_b, fontsize=5.9)
    ax_b.invert_yaxis()
    ax_b.set_xlim(x_floor, x_ceil)
    ax_b.set_xlabel("Wall-clock runtime at N = 300 (s, log scale)")
    add_panel_label(ax_b, "B", dx_pt=-54.0, dy_pt=8.0)

    save_out(fig, "Fig6")


# ==============================================================================
# Supplementary Figure S1: Complete 42-Panel Oral Periodontitis Audit Atlas (2p)
# ==============================================================================
def make_fig_s1() -> None:
    s2 = pd.read_excel(MANUSCRIPT_DIR / "Supplementary_Tables_S1_to_S10.xlsx", sheet_name="S2_72_Panels_Catalog")
    s2_oral = s2[s2["organ"].str.contains("Oral", na=False)].copy()
    dc = pd.read_csv(RES / "deconv_comparison_oral_uc.csv")

    dc_fix = dc[(dc["cohort"] == "Oral_GSE16134") & (dc["deconv_method"] == "marker_proxy") & (dc["baseline"] == "multi_d") & (dc["null_design"] == "fixed")].set_index("panel_id")
    dc_unm = dc[(dc["cohort"] == "Oral_GSE16134") & (dc["deconv_method"] == "marker_proxy") & (dc["baseline"] == "multi_d") & (dc["null_design"] == "unmatched")].set_index("panel_id")

    df = s2_oral.set_index("panel_id").join(
        dc_fix[["obs_dll", "ci_lo_dll", "ci_hi_dll", "null_p95_dll"]], how="inner"
    )
    df["t1_p95"] = dc_unm.loc[df.index, "null_p95_dll"]
    df = df.sort_values("obs_dll", ascending=False).reset_index()

    fam_order = [
        "Programmed cell death",
        "Immune and inflammatory",
        "Senescence and stress",
        "Metabolic",
        "Mitochondrial",
        "Other",
    ]
    fam_short = {
        "Programmed cell death": "Cell death",
        "Immune and inflammatory": "Immune/infl.",
        "Senescence and stress": "Senesc./stress",
        "Metabolic": "Metabolic",
        "Mitochondrial": "Mitochondrial",
        "Other": "Other",
    }
    # Muted Paul Tol qualitative academic palette for 6 pathway families
    fam_cols = {
        "Programmed cell death": "#B65347",
        "Immune and inflammatory": "#3B6C94",
        "Senescence and stress": "#C48B3B",
        "Metabolic": "#368277",
        "Mitochondrial": "#7B5B85",
        "Other": "#96A0AB",
    }

    fig_h_mm = 180.0
    fig = plt.figure(figsize=(FIG_W_IN, fig_h_mm * MM_TO_IN))
    gs_outer = GridSpec(
        1, 2, figure=fig,
        width_ratios=[67, 33],
        left=0.025, right=0.985, top=0.920, bottom=0.105, wspace=0.22,
    )
    gs_a = GridSpecFromSubplotSpec(1, 3, subplot_spec=gs_outer[0], width_ratios=[25, 53, 22], wspace=0.03)
    ax_id = fig.add_subplot(gs_a[0, 0])
    ax_for = fig.add_subplot(gs_a[0, 1], sharey=ax_id)
    ax_eng = fig.add_subplot(gs_a[0, 2], sharey=ax_id)

    gs_b = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs_outer[1], height_ratios=[1.12, 0.96], hspace=0.42)
    ax_b1 = fig.add_subplot(gs_b[0, 0])
    ax_b2 = fig.add_subplot(gs_b[1, 0])

    n_p = len(df)
    ys = np.arange(n_p, dtype=float)

    # --- Panel A Left Strip ---
    ax_id.set_xlim(0.0, 1.0)
    ax_id.set_ylim(n_p - 0.5, -0.5)
    for i in range(0, n_p, 2):
        ax_id.axhspan(i - 0.5, i + 0.5, color=PAL["zebra"], zorder=0, lw=0)

    for i, row in df.iterrows():
        pid = str(row["panel_id"])
        fc = fam_cols.get(str(row["pathway_family"]), PAL["slate"])
        ax_id.add_patch(Rectangle((0.02, i - 0.34), 0.13, 0.68, facecolor=fc, edgecolor="none", zorder=2))
        sq_pass = str(row["trad_qc"]) == "PASS"
        ax_id.scatter([0.26], [i], s=13, facecolor=PAL["slate_dark"] if sq_pass else "white", edgecolor=PAL["slate_dark"], lw=0.68, zorder=3)
        if pid == "P38":
            lbl, col_t, wt = "P38 [T2+]", PAL["accent_red"], "bold"
        elif pid == "P06":
            lbl, col_t, wt = "P06 [Retr.]", PAL["ink"], "bold"
        else:
            lbl, col_t, wt = pid, PAL["ink"], "normal"
        ax_id.text(0.37, i, lbl, ha="left", va="center", fontsize=5.8, color=col_t, fontweight=wt)

    ax_id.axis("off")
    ax_id.text(0.085, -1.1, "Fam.", ha="center", va="bottom", fontsize=5.8, color=PAL["ink"])
    ax_id.text(0.26, -1.1, "QC", ha="center", va="bottom", fontsize=5.8, color=PAL["ink"])
    ax_id.text(0.38, -1.1, "Panel", ha="left", va="bottom", fontsize=5.8, color=PAL["ink"])
    add_panel_label(ax_id, "A", dx_pt=0.0, dy_pt=16.0)

    # --- Panel A Center: 42-Panel Forest Plot (redundant long title removed!) ---
    for i in range(0, n_p, 2):
        ax_for.axhspan(i - 0.5, i + 0.5, color=PAL["zebra"], zorder=0, lw=0)
    p38_i = int(df.index[df["panel_id"] == "P38"][0])
    p06_i = int(df.index[df["panel_id"] == "P06"][0])
    ax_for.axhspan(p38_i - 0.48, p38_i + 0.48, color=PAL["red_soft"], zorder=1, lw=0)
    ax_for.axhspan(p06_i - 0.48, p06_i + 0.48, color="#ECEEF1", zorder=1, lw=0)

    ax_for.axvline(0.0, color=PAL["slate_dark"], ls="--", lw=0.68, zorder=2)
    ax_for.hlines(ys, df["ci_lo_dll"].to_numpy(), df["ci_hi_dll"].to_numpy(), color=PAL["hero_blue"], lw=0.92, alpha=0.88, zorder=3)
    dot_cols = [PAL["accent_red"] if p == "P38" else PAL["hero_blue"] for p in df["panel_id"]]
    ax_for.scatter(df["obs_dll"].to_numpy(), ys, s=12.5, color=dot_cols, edgecolors="none", zorder=5)
    ax_for.scatter(df["t1_p95"].to_numpy(), ys, marker="|", s=23, color=PAL["amber"], lw=1.15, zorder=4)
    ax_for.scatter(df["null_p95_dll"].to_numpy(), ys, marker="D", s=12.5, facecolor="white", edgecolor=PAL["accent_red"], lw=0.85, zorder=6)

    ax_for.set_xlim(-0.012, 0.088)
    ax_for.set_xticks([0.0, 0.02, 0.04, 0.06, 0.08])
    ax_for.set_xlabel("Observed OOF 5D ΔlogLoss (Cond. 95% CI)", labelpad=2.5)
    plt.setp(ax_for.get_yticklabels(), visible=False)
    ax_for.tick_params(axis="y", length=0)
    ax_for.spines["left"].set_visible(False)

    leg_for = [
        Line2D([0], [0], color=PAL["hero_blue"], lw=1.05, marker="o", markersize=3.4, label="Obs. ΔlogLoss (Cond. CI)"),
        Line2D([0], [0], color=PAL["amber"], lw=0, marker="|", markersize=5.8, markeredgewidth=1.25, label="T1 p95"),
        Line2D([0], [0], color=PAL["accent_red"], lw=0, marker="D", markersize=3.4, markerfacecolor="white", label="T2 fixed p95"),
    ]
    ax_for.legend(handles=leg_for, loc="upper center", bbox_to_anchor=(0.48, 1.042), ncol=3, fontsize=5.7, handlelength=0.9, handletextpad=0.22, columnspacing=0.45)

    # --- Panel A Right Strip: 5-Engine Track 2 Verdict Dot Matrix ---
    eng_cols = [
        ("fixed_5d_verdict", "Prx"),
        ("nnls_verdict", "NNL"),
        ("nusvr_verdict", "SVR"),
        ("mvl2_verdict", "MV"),
        ("rf_verdict", "RF"),
    ]
    ax_eng.set_xlim(-0.5, len(eng_cols) - 0.5)
    for i in range(0, n_p, 2):
        ax_eng.axhspan(i - 0.5, i + 0.5, color=PAL["zebra"], zorder=0, lw=0)
    ax_eng.axhspan(p38_i - 0.48, p38_i + 0.48, color=PAL["red_soft"], zorder=1, lw=0)

    for i, row in df.iterrows():
        is_p38 = str(row["panel_id"]) == "P38"
        for c, (ecol, _elbl) in enumerate(eng_cols):
            if str(row[ecol]) == "PASS":
                ax_eng.scatter([c], [i], s=21, color=PAL["accent_red"] if is_p38 else PAL["hero_blue"], edgecolors="none", zorder=4)
            else:
                ax_eng.scatter([c], [i], s=7.5, facecolor="white", edgecolor="#CBD5E1", lw=0.65, zorder=3)

    ax_eng.set_xticks(np.arange(len(eng_cols)))
    ax_eng.set_xticklabels([e[1] for e in eng_cols], fontsize=5.5)
    ax_eng.xaxis.tick_top()
    plt.setp(ax_eng.get_yticklabels(), visible=False)
    ax_eng.tick_params(length=0)
    for sp in ["top", "right", "bottom", "left"]:
        ax_eng.spines[sp].set_visible(False)
    ax_eng.set_title("5-engine T2+", fontsize=6.0, fontweight="normal", pad=16.0)

    # --- Panel B1 (Upper Right): 1D Composition Collinearity |r| by Pathway Family ---
    yb = np.arange(len(fam_order), dtype=float)
    rng_s1 = np.random.default_rng(7)
    for i, fam in enumerate(fam_order):
        sub = df[df["pathway_family"] == fam]
        vals = sub["comp_abs_r"].to_numpy()
        col = fam_cols[fam]
        q1, med, q3 = np.percentile(vals, [25, 50, 75])
        ax_b1.plot([q1, q3], [i, i], color=col, lw=3.0, alpha=0.45, solid_capstyle="round", zorder=2)
        ax_b1.scatter([med], [i], s=24, facecolor="white", edgecolor=PAL["ink"], lw=0.95, zorder=5)
        jit = rng_s1.uniform(-0.18, 0.18, size=len(vals))
        ax_b1.scatter(vals, i + jit, s=13, color=col, alpha=0.85, edgecolors="none", zorder=4)
        ax_b1.text(0.99, i, f"n={len(vals)}", ha="left", va="center", fontsize=5.7, color=PAL["slate_dark"])

    ax_b1.axvline(0.84, color=PAL["slate_dark"], ls=":", lw=0.75, zorder=1)
    ax_b1.text(0.83, -0.52, "Median |r| = 0.84", ha="right", va="bottom", fontsize=5.7, color=PAL["slate_dark"])
    ax_b1.set_yticks(yb)
    ax_b1.set_yticklabels([fam_short[f] for f in fam_order], fontsize=5.9)
    ax_b1.invert_yaxis()
    ax_b1.set_xlim(0.30, 1.12)
    ax_b1.set_xticks([0.4, 0.6, 0.8, 1.0])
    ax_b1.set_xlabel("1D composition collinearity |r|")
    add_panel_label(ax_b1, "B", dx_pt=-46.0, dy_pt=14.0)

    # --- Panel B2 (Lower Right): Clean Family-Level Attrition (removed superfluous outer gray bars!) ---
    for i, fam in enumerate(fam_order):
        sub = df[df["pathway_family"] == fam]
        n_tot = len(sub)
        n_sq = int((sub["trad_qc"] == "PASS").sum())
        n_t1 = int((sub["unmatched_5d_verdict"] == "PASS").sum())
        n_t2 = int((sub["fixed_5d_verdict"] == "PASS").sum())
        if i < len(fam_order) - 1:
            ax_b2.axhline(i + 0.5, color=PAL["guide"], lw=0.42, zorder=0)
        ax_b2.plot([n_t2, n_sq], [i, i], color="#B8C2CC", lw=1.35, zorder=2)
        ax_b2.plot([n_t2, n_t1], [i, i], color=PAL["amber"], lw=1.05, alpha=0.65, zorder=3)
        ax_b2.scatter([n_sq], [i], marker="s", s=24, facecolor="white", edgecolor=PAL["slate_dark"], lw=0.95, zorder=4)
        ax_b2.scatter([n_t1], [i], marker="^", s=25, color=PAL["amber"], edgecolors="none", zorder=5)
        ax_b2.scatter([n_t2], [i], marker="o", s=25, color=PAL["accent_red"], edgecolors="none", zorder=6)
        ax_b2.text(max(n_sq, n_tot) + 0.45, i, f"{n_sq}→{n_t1}→{n_t2}", ha="left", va="center", fontsize=5.8, color=PAL["ink"])

    ax_b2.set_yticks(yb)
    ax_b2.set_yticklabels([fam_short[f] for f in fam_order], fontsize=5.9)
    ax_b2.invert_yaxis()
    ax_b2.set_xlim(-0.5, 12.2)
    ax_b2.set_xticks([0, 3, 6, 9])
    ax_b2.set_xlabel("Panels passing (sigQC-style → T1 → T2)")
    leg_b2 = [
        Line2D([0], [0], lw=0, marker="s", markersize=3.8, markerfacecolor="white", markeredgecolor=PAL["slate_dark"], label="sigQC-style"),
        Line2D([0], [0], lw=0, marker="^", markersize=4.0, color=PAL["amber"], label="T1"),
        Line2D([0], [0], lw=0, marker="o", markersize=3.8, color=PAL["accent_red"], label="T2"),
    ]
    ax_b2.legend(handles=leg_b2, loc="upper center", bbox_to_anchor=(0.48, 1.13), ncol=3, fontsize=5.7, handlelength=0.8, handletextpad=0.22, columnspacing=0.50)

    fam_handles = [Patch(facecolor=fam_cols[f], edgecolor="none", label=fam_short[f]) for f in fam_order]
    fig.legend(
        handles=fam_handles, title="Pathway family:",
        title_fontsize=5.8, loc="lower center", bbox_to_anchor=(0.44, 0.012),
        ncol=6, frameon=False, fontsize=5.7, handlelength=0.85, handletextpad=0.28, columnspacing=0.60,
    )

    save_out(fig, "FigS1")


# ==============================================================================
# Supplementary Figure S2: Clean 4-Panel Methodological Boundary Diagnostics (4p)
# ==============================================================================
def make_fig_s2() -> None:
    deconv_ou = pd.read_csv(RES / "deconv_comparison_oral_uc.csv")
    ps_all = pd.read_csv(RES / "psoriasis_benchmark_all.csv")
    rg_df = pd.read_csv(RES / "stage03_robustness_grid.csv")
    rdiag = pd.read_csv(RES / "real_positive_controls_gene_diag.csv")
    spike = pd.read_csv(BENCH_IN / "calibration_spikein_80pct_crossings.csv")

    fig_h_mm = 152.0
    fig = plt.figure(figsize=(FIG_W_IN, fig_h_mm * MM_TO_IN))
    gs = GridSpec(
        2, 2, figure=fig,
        width_ratios=[1.06, 1.00],
        height_ratios=[1.00, 1.02],
        left=0.145, right=0.980, top=0.905, bottom=0.088, wspace=0.38, hspace=0.64,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    gs_d = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, 1], width_ratios=[1.02, 1.08], wspace=0.40)
    ax_d1 = fig.add_subplot(gs_d[0, 0])
    ax_d2 = fig.add_subplot(gs_d[0, 1])

    # --- Panel A: 6 Cohorts x 4 Null Designs Positive-Rate Sequential Tile Heatmap ---
    cohorts_s2 = [
        ("Oral_GSE16134", "Oral GSE16134 (In)", 42),
        ("UC_GSE87466_microarray", "UC GSE87466 (In)", 20),
        ("Psoriasis_GSE13355_microarray", "Skin GSE13355 (In)", 10),
        ("UC_GSE193677_rnaseq_colon", "UC Colon (Ext)", 20),
        ("UC_GSE193677_rnaseq_rectum", "UC Rectum (Sub)", 20),
        ("Psoriasis_GSE121212_rnaseq", "Skin GSE121212 (Ext)", 10),
    ]
    null_cols_s2 = [
        ("unmatched", "Unm.\n(T1)"),
        ("fixed", "Fixed\n(T2)"),
        ("fold_adaptive", "Fold-\nadapt."),
        ("per_fold_redraw", "Per-fold\nredraw"),
    ]
    mat_pct = np.zeros((len(cohorts_s2), len(null_cols_s2)))
    mat_txt = [["" for _ in null_cols_s2] for _ in cohorts_s2]
    for r, (cid, _lbl, n_p) in enumerate(cohorts_s2):
        src = ps_all if "Psoriasis" in cid else deconv_ou
        for c, (nd, _nlbl) in enumerate(null_cols_s2):
            sub = src[(src["cohort"] == cid) & (src["deconv_method"] == "marker_proxy") & (src["baseline"] == "multi_d") & (src["null_design"] == nd)]
            pos = int(sub["positive_primary"].sum())
            pct = 100.0 * pos / n_p
            mat_pct[r, c] = pct
            mat_txt[r][c] = f"{pct:.0f}%\n({pos}/{n_p})"

    ax_a.imshow(mat_pct, cmap=CMAP_PCT, vmin=0.0, vmax=85.0, aspect="auto", zorder=1)
    for r in range(len(cohorts_s2) + 1):
        ax_a.axhline(r - 0.5, color="white", lw=0.95, zorder=2)
    for c in range(len(null_cols_s2) + 1):
        ax_a.axvline(c - 0.5, color="white", lw=0.95, zorder=2)
    ax_a.axhline(2.5, color=PAL["ink"], lw=1.05, ls="--", zorder=3)
    ax_a.axvline(1.5, color=PAL["ink"], lw=0.85, ls=":", zorder=3)
    for r in range(len(cohorts_s2)):
        for c in range(len(null_cols_s2)):
            v = mat_pct[r, c]
            ax_a.text(c, r, mat_txt[r][c], ha="center", va="center", fontsize=5.6, fontweight="bold" if v > 0 else "normal", color="white" if v >= 58 else PAL["ink"], linespacing=1.12, zorder=4)

    ax_a.set_yticks(np.arange(len(cohorts_s2)))
    ax_a.set_yticklabels([c[1] for c in cohorts_s2], fontsize=5.9)
    ax_a.set_xticks(np.arange(len(null_cols_s2)))
    ax_a.set_xticklabels([n[1] for n in null_cols_s2], fontsize=5.9)
    ax_a.xaxis.tick_top()
    ax_a.tick_params(length=0)
    for sp in ["top", "right", "bottom", "left"]:
        ax_a.spines[sp].set_visible(True)
        ax_a.spines[sp].set_color("#CBD5E1")
        ax_a.spines[sp].set_linewidth(0.55)
    pos_a = ax_a.get_position()
    cax_a = fig.add_axes([pos_a.x0 + 0.03, pos_a.y0 - 0.044, pos_a.width - 0.06, 0.011])
    cb_a = fig.colorbar(plt.cm.ScalarMappable(cmap=CMAP_PCT, norm=plt.Normalize(vmin=0.0, vmax=85.0)), cax=cax_a, orientation="horizontal", ticks=[0, 25, 50, 75])
    cb_a.ax.tick_params(labelsize=5.5, length=1.8, pad=1.2)
    cb_a.outline.set_linewidth(0.45)
    cax_a.set_xlabel("Panels declared positive (%)", fontsize=5.8, labelpad=1.5)
    add_panel_label(ax_a, "A", dx_pt=-68.0, dy_pt=24.0)

    # --- Panel B: Pure-White Housekeeping Gene Shift (zero zebra, zero Table S9d bracket!) ---
    genes_ord = ["GAPDH", "PPIA", "RPLP0", "ACTB", "B2M"]
    coh_specs = [
        ("GSE193677_colon_sex", "Colon Sex (N=633)", -0.22, PAL["slate_dark"], "o"),
        ("GSE121212_skin_pso_vs_ad_n55", "Skin PSO/AD (N=55)", 0.0, PAL["amber"], "s"),
        ("GSE121212_skin_pso_vs_ad_n49", "Skin PSO/AD (N=49)", 0.22, PAL["accent_red"], "D"),
    ]
    yb_g = np.arange(len(genes_ord), dtype=float)
    ax_b.axvline(2.0, color=PAL["accent_red"], ls="--", lw=0.75, zorder=1)
    ax_b.text(2.08, 4.42, "|t| = 2.0", ha="left", va="bottom", fontsize=5.6, color=PAL["accent_red"])

    for i in range(len(genes_ord) - 1):
        ax_b.axhline(i + 0.5, color=PAL["guide"], lw=0.42, zorder=0)

    for coh_k, clbl, dy, col, mkr in coh_specs:
        sub = rdiag[rdiag["cohort"] == coh_k].set_index("gene")
        for i, g in enumerate(genes_ord):
            val = float(sub.loc[g, "abs_welch_t"])
            pv = float(sub.loc[g, "p_value"])
            ax_b.plot([0.0, val], [i + dy, i + dy], color=col, lw=1.12, alpha=0.82, zorder=2)
            ax_b.scatter([val], [i + dy], marker=mkr, s=21, color=col, edgecolors="none", zorder=4, label=clbl if i == 0 else None)
            if val >= 2.9:
                stars = "***" if pv < 0.001 else "**"
                ax_b.text(val + 0.16, i + dy, f"{val:.2f}{stars}", ha="left", va="center", fontsize=5.6, color=PAL["ink"])

    ax_b.set_yticks(yb_g)
    ax_b.set_yticklabels(genes_ord, fontsize=6.1, style="italic")
    ax_b.invert_yaxis()
    ax_b.set_xlim(0.0, 6.2)
    ax_b.set_xticks([0, 1, 2, 3, 4, 5])
    ax_b.set_xlabel("Marginal |Welch t| between classes")
    ax_b.set_title("Housekeeping gene shift", fontsize=6.3, fontweight="normal", pad=26.0)
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.48, 1.19), ncol=2, fontsize=5.6, handlelength=0.9, handletextpad=0.25, columnspacing=0.55)
    add_panel_label(ax_b, "B", dx_pt=-42.0, dy_pt=24.0)

    # --- Panel C: Clean NNLS max_sig_genes Curve (removed extraneous text patch & point-label spam!) ---
    sig_vals = [150, 300, 500, 1000]
    ax_c.axvspan(245, 555, facecolor=PAL["cool_bg"], edgecolor="none", lw=0.0, zorder=0)
    for cid, lbl, col, mkr in [
        ("UC_GSE193677_rnaseq_colon", "UC Colon GSE193677", PAL["hero_blue"], "o"),
        ("Psoriasis_GSE121212_rnaseq", "Skin ext. GSE121212", PAL["teal"], "s"),
    ]:
        sub = rg_df[(rg_df["cohort"] == cid) & (rg_df["sweep_type"] == "nnls_max_sig")].copy()
        sub["k"] = sub["setting"].str.extract(r"(\d+)").astype(int)
        sub = sub.sort_values("k")
        ax_c.plot(sub["k"], sub["base_auc"], f"{mkr}-", color=col, lw=1.35, ms=3.8, markeredgecolor="none", label=lbl, zorder=3)
        # Only label key anchor points (default 500 plateau & 1,000 dilution drop) instead of every point!
        for kv, av in zip(sub["k"], sub["base_auc"]):
            if kv in (500, 1000):
                dy = 0.020 if cid.startswith("Psoriasis") else -0.024
                ax_c.text(kv, av + dy, f"{av:.3f}", ha="center", va="bottom" if dy > 0 else "top", fontsize=5.7, color=PAL["ink"])
    ax_c.text(400, 0.892, "Stable plateau\n(300–500 genes)", ha="center", va="center", fontsize=5.8, color=PAL["slate_dark"], style="italic")
    ax_c.set_xticks(sig_vals)
    ax_c.set_xticklabels([str(v) for v in sig_vals], fontsize=5.9)
    ax_c.set_xlim(90, 1080)
    ax_c.set_ylim(0.68, 1.045)
    ax_c.set_yticks([0.70, 0.80, 0.90, 1.00])
    ax_c.set_xlabel("NNLS max signature genes (total)")
    ax_c.set_ylabel("Baseline composition CV AUC")
    ax_c.legend(loc="upper center", bbox_to_anchor=(0.50, 1.18), ncol=2, fontsize=5.8, handlelength=1.1, handletextpad=0.3, columnspacing=0.7)
    add_panel_label(ax_c, "C", dx_pt=-42.0, dy_pt=26.0)

    # --- Panel D: Orthogonal 200-Base Spike-In (GSE16134; zero Table bracket, zero label WARN!) ---
    sigs = [0.80, 0.90, 0.95]
    ax_d1.axhline(80.0, color=PAL["accent_red"], ls="--", lw=0.75, zorder=1)
    ax_d1.text(0.962, 81.5, "80% target", ha="right", va="bottom", fontsize=5.4, color=PAL["accent_red"])
    for base, met, thr, lbl, col, ls, mkr in [
        ("compFull", "auc", "fam27", "compFull ΔAUC", PAL["hero_blue"], "-", "o"),
        ("compFull", "logloss", "fam27", "compFull ΔLL", PAL["teal"], "-", "s"),
        ("comp1d", "auc", "fam27", "comp1d ΔAUC", PAL["soft_blue"], "--", "^"),
        ("comp1d", "logloss", "fam27", "comp1d ΔLL", PAL["amber"], "--", "D"),
    ]:
        sub = spike[(spike["baseline"] == base) & (spike["metric"] == met) & (spike["thr"] == thr)].sort_values("sig")
        ax_d1.plot(sub["sig"], sub["maxdet"] * 100.0, linestyle=ls, marker=mkr, color=col, lw=1.20, ms=3.4, markeredgecolor="none", label=lbl, zorder=3)
    ax_d1.set_xticks(sigs)
    ax_d1.set_xticklabels(["0.80", "0.90", "0.95"], fontsize=5.8)
    ax_d1.set_xlim(0.78, 0.97)
    ax_d1.set_ylim(50, 106)
    ax_d1.set_yticks([55, 70, 80, 90, 100])
    ax_d1.set_ylabel("Max detection (%)")
    ax_d1.set_xlabel("Injected signal (sig)")
    ax_d1.legend(loc="lower right", frameon=False, fontsize=5.3, handlelength=1.1, handletextpad=0.25, labelspacing=0.25)

    sp_ok = spike[spike["inc80"].notna()].copy()
    d2_specs = [
        ("compFull", "auc", "compFull\nΔAUC", PAL["hero_blue"]),
        ("comp1d", "auc", "comp1d\nΔAUC", PAL["soft_blue"]),
        ("compFull", "logloss", "compFull\nΔLL", PAL["teal"]),
        ("comp1d", "logloss", "comp1d\nΔLL", PAL["amber"]),
    ]
    yd2 = np.arange(len(d2_specs), dtype=float)
    for i, (base, met, _lbl, col) in enumerate(d2_specs):
        s90 = sp_ok[(sp_ok["baseline"] == base) & (sp_ok["metric"] == met) & (sp_ok["sig"] == 0.90)]["inc80"].to_numpy()
        s95 = sp_ok[(sp_ok["baseline"] == base) & (sp_ok["metric"] == met) & (sp_ok["sig"] == 0.95)]["inc80"].to_numpy()
        lo_all, hi_all = float(min(s90.min(), s95.min())), float(max(s90.max(), s95.max()))
        ax_d2.plot([lo_all, hi_all], [i, i], color=col, lw=2.0, alpha=0.62, solid_capstyle="round", zorder=2)
        ax_d2.scatter(s90, np.full_like(s90, i - 0.10), s=17, marker="o", color=col, edgecolors="none", zorder=4, label="sig=0.90" if i == 0 else None)
        ax_d2.scatter(s95, np.full_like(s95, i + 0.10), s=17, marker="D", facecolor="white", edgecolor=col, lw=0.92, zorder=5, label="sig=0.95" if i == 0 else None)
        ax_d2.text(hi_all + 0.0072, i, f"{lo_all:.3f}–{hi_all:.3f}", ha="left", va="center", fontsize=5.3, color=PAL["ink"])

    ax_d2.set_yticks(yd2)
    ax_d2.set_yticklabels([d[2] for d in d2_specs], fontsize=5.6)
    ax_d2.tick_params(axis="y", pad=4.5)
    ax_d2.invert_yaxis()
    ax_d2.set_xlim(0.0, 0.128)
    ax_d2.set_xticks([0.0, 0.04, 0.08, 0.12])
    ax_d2.set_xlabel("80% crossing inc80")
    ax_d2.legend(loc="upper center", bbox_to_anchor=(0.48, 1.15), ncol=2, frameon=False, fontsize=5.3, handlelength=0.8, handletextpad=0.28, columnspacing=1.05)

    pos_d1, pos_d2 = ax_d1.get_position(), ax_d2.get_position()
    fig.text(
        (pos_d1.x0 + pos_d2.x1) / 2.0 - 0.010,
        pos_d1.y1 + 0.055,
        "Orthogonal 200-base spike-in (GSE16134)",
        ha="center", va="bottom", fontsize=6.2, fontweight="normal", color=PAL["ink"],
    )
    add_panel_label(ax_d1, "D", dx_pt=-32.0, dy_pt=26.0)

    save_out(fig, "FigS2")


if __name__ == "__main__":
    print("Generating De-AI Publication Figures (Fig1-Fig6, FigS1-FigS2 | 180 mm | 600 dpi PNG)...")
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()
    make_fig_s1()
    make_fig_s2()
    print("All 8 de-AI publication figures (32 files: PDF/SVG/PNG/TIF) generated successfully!")
