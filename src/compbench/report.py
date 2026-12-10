"""Module 4B: MultiQC-Style Self-Contained Interactive HTML Audit Report Generator.

Produces a single offline-capable HTML report with:
  - Traffic-light QC summary cards across all 4 CompBench audit steps
  - Embedded publication-quality diagnostic plots (base64 PNG, zero external CDN dependency)
  - Interactive searchable, filterable, sortable panel audit table with CSV export
  - Cohort hygiene provenance summary (duplicates, batch confounding, patient clustering)
"""

from __future__ import annotations

import base64
import io
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from jinja2 import Template


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>CompBench Audit Report: {{ cohort_name }}</title>
<style>
  :root {
    --bg: #f6f8fb; --card: #ffffff; --ink: #1b2430; --muted: #5a6778;
    --border: #dfe5ee; --accent: #1d4ed8;
    --pass-bg: #e7f6ec; --pass-ink: #137333;
    --caution-bg: #fef3c7; --caution-ink: #92400e;
    --fail-bg: #fde8e8; --fail-ink: #b91c1c;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
         background: var(--bg); color: var(--ink); line-height: 1.5; }
  header { background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 100%); color: #fff; padding: 28px 36px; }
  header h1 { margin: 0 0 6px; font-size: 24px; letter-spacing: -0.01em; }
  header .meta { font-size: 13px; color: #cbd5e1; display: flex; flex-wrap: wrap; gap: 18px; }
  main { max-width: 1280px; margin: 24px auto; padding: 0 24px 48px; }
  .grid-4 { display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 16px; margin-bottom: 24px; }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 18px 20px;
          box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04); }
  .card h3 { margin: 0 0 8px; font-size: 13px; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); }
  .metric { font-size: 26px; font-weight: 700; margin: 4px 0 8px; }
  .sub { font-size: 12.5px; color: var(--muted); }
  .badge { display: inline-block; padding: 2px 9px; border-radius: 999px; font-size: 11px; font-weight: 700; letter-spacing: 0.04em; }
  .badge-PASS { background: var(--pass-bg); color: var(--pass-ink); }
  .badge-CAUTION { background: var(--caution-bg); color: var(--caution-ink); }
  .badge-FAIL { background: var(--fail-bg); color: var(--fail-ink); }
  section { margin-bottom: 26px; }
  h2 { font-size: 18px; margin: 0 0 12px; border-bottom: 2px solid var(--border); padding-bottom: 6px; }
  .fig-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 18px; }
  .fig-card img { width: 100%; height: auto; border-radius: 6px; border: 1px solid var(--border); }
  .controls { display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 12px; align-items: center; }
  .controls input, .controls select, .controls button {
    padding: 7px 11px; border: 1px solid var(--border); border-radius: 6px; font-size: 13px; background: #fff;
  }
  .controls button { background: var(--accent); color: #fff; border-color: var(--accent); cursor: pointer; font-weight: 600; }
  .controls button:hover { opacity: 0.92; }
  .table-wrap { overflow-x: auto; background: var(--card); border: 1px solid var(--border); border-radius: 10px; }
  table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
  th, td { padding: 9px 11px; border-bottom: 1px solid var(--border); text-align: left; white-space: nowrap; }
  th { background: #f1f5f9; font-weight: 600; cursor: pointer; user-select: none; position: sticky; top: 0; }
  th:hover { background: #e2e8f0; }
  tr:hover td { background: #f8fafc; }
  .kv-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(290px, 1fr)); gap: 14px; }
  .kv-list { margin: 0; padding-left: 18px; font-size: 13px; }
  .kv-list li { margin-bottom: 4px; }
  footer { text-align: center; font-size: 12px; color: var(--muted); padding: 18px; }
</style>
</head>
<body>
<header>
  <h1>CompBench: Transcriptomic Signature Audit Report</h1>
  <div class="meta">
    <span><strong>Cohort:</strong> {{ cohort_name }}</span>
    <span><strong>Samples:</strong> {{ samples_meta_str }}</span>
    <span><strong>Genes:</strong> {{ genes_meta_str }}</span>
    <span><strong>Panels Audited:</strong> {{ n_panels }}</span>
    <span><strong>Generated (UTC):</strong> {{ timestamp }}</span>
  </div>
</header>
<main>
  <div class="grid-4">
    <div class="card">
      <h3>Step 1 · Cohort Hygiene</h3>
      <div class="metric"><span class="badge badge-{{ hygiene_status }}">{{ hygiene_status }}</span></div>
      <div class="sub">{{ hygiene_summary_text }}</div>
    </div>
    <div class="card">
      <h3>Step 2 · Blind Composition Baseline</h3>
      <div class="metric">AUC {{ "%.3f"|format(med_base_auc) }}</div>
      <div class="sub">Method: <code>{{ primary_deconv }}</code> · Median panel |r| with 1D proxy: <strong>{{ "%.3f"|format(med_comp_r) }}</strong></div>
    </div>
    <div class="card">
      <h3>Step 3 · {{ primary_null_label }} Null Pass Rate</h3>
      <div class="metric">{{ fixed_pos }} / {{ n_panels }}</div>
      <div class="sub">sigQC-style QC: <strong>{{ trad_pass }} / {{ n_panels }}</strong>{% if has_track1 %} · Track 1 unmatched: <strong>{{ unmatched_pos }} / {{ n_panels }}</strong>{% endif %} · Redraw FPs: <strong>{{ redraw_pos }} / {{ n_panels }}</strong></div>
    </div>
    <div class="card">
      <h3>Step 4 · Null Calibration Risk</h3>
      <div class="metric"><span class="badge badge-{{ calib_status }}">{{ "%.2f"|format(sd_collapse) if sd_collapse == sd_collapse else "N/A" }}× SD collapse</span></div>
      <div class="sub">{{ primary_null_label }} vs. paired per-fold redraw null SD ratio on primary multi-D baseline.</div>
    </div>
  </div>

  <section>
    <h2>1. Cohort Hygiene & Provenance Checks</h2>
    <div class="kv-grid">
      <div class="card">
        <h3>Sample Clustering & Duplicates</h3>
        <ul class="kv-list">
          <li>Within-cohort duplicate pairs (r ≥ 0.999): <strong>{{ within_dups }}</strong> <span class="badge badge-{{ within_dup_status }}">{{ within_dup_status }}</span></li>
          {% if has_cross_dup %}
          <li>Cross-cohort duplicate pairs: <strong>{{ cross_dups }}</strong> ({{ "%.1f"|format(cross_dup_pct) }}%) <span class="badge badge-{{ cross_dup_status }}">{{ cross_dup_status }}</span></li>
          {% endif %}
          <li>Multi-biopsy patients: <strong>{{ multi_biopsy_pats }}</strong> (paired case/ctrl: <strong>{{ paired_pats }}</strong>, max/pt: {{ max_biopsy }})</li>
          <li>Patient-clustered CV required: <strong>{{ "Yes" if req_clustered else "No (1 biopsy/patient)" }}</strong></li>
        </ul>
      </div>
      <div class="card">
        <h3>Batch-to-Label Confounding & Audit Notes</h3>
        <ul class="kv-list">
          {% if has_batch %}
          <li>Batches inspected: <strong>{{ n_batches }}</strong> · Test p = <strong>{{ "%.3g"|format(batch_p) }}</strong> (Cramér's V = {{ "%.3f"|format(batch_v) }}) <span class="badge badge-{{ batch_status }}">{{ batch_status }}</span></li>
          <li>Single-class batches detected: <strong>{{ n_single_batches }}</strong></li>
          {% else %}
          <li>No external batch column supplied in this run.</li>
          {% endif %}
          {% for note in extra_notes %}
          <li>{{ note }}</li>
          {% endfor %}
        </ul>
      </div>
    </div>
  </section>

  <section>
    <h2>2. Diagnostic Visualizations</h2>
    <div class="fig-grid">
      <div class="card fig-card">
        <h3>Incremental ΔlogLoss Over Multi-D Composition vs. {{ primary_null_label }} Null 95th Percentile</h3>
        <img src="data:image/png;base64,{{ fig_forest_b64 }}" alt="Incremental logLoss Forest Plot">
      </div>
      <div class="card fig-card">
        <h3>sigQC-Style Standalone QC vs. CompBench Audit &amp; Null Calibration Inflation</h3>
        <img src="data:image/png;base64,{{ fig_compare_b64 }}" alt="sigQC-Style Standalone QC vs CompBench">
      </div>
    </div>
  </section>

  <section>
    <h2>3. Interactive Panel-Level Audit Table</h2>
    <div class="controls">
      <input id="searchBox" type="text" placeholder="Filter panel ID..." oninput="filterTable()">
      <select id="verdictFilter" onchange="filterTable()">
        <option value="ALL">All Verdicts</option>
        <option value="PASS">CompBench PASS</option>
        <option value="FAIL">CompBench NULL/FAIL</option>
      </select>
      <button onclick="downloadCSV()">Download CSV</button>
    </div>
    <div class="table-wrap">
      <table id="auditTable">
        <thead>
          <tr>
            <th onclick="sortTable(0)">Panel ID</th>
            <th onclick="sortTable(1)">Mapped Genes</th>
            <th onclick="sortTable(2)">Standalone AUC</th>
            <th onclick="sortTable(3)">|r| 1D Comp</th>
            <th onclick="sortTable(4)">sigQC-style QC</th>
            <th onclick="sortTable(5)">Base 5D AUC</th>
            <th onclick="sortTable(6)">ΔlogLoss (Cond. 95% CI)</th>
            <th onclick="sortTable(7)">Null p95</th>
            <th onclick="sortTable(8)">BH q ({{ primary_null_label }})</th>
            <th onclick="sortTable(9)">ΔAUC</th>
            <th onclick="sortTable(10)">CompBench Verdict</th>
            <th onclick="sortTable(11)">Dual-Track Class</th>
          </tr>
        </thead>
        <tbody>
          {% for r in table_rows %}
          <tr data-verdict="{{ r.verdict }}" data-panel="{{ r.panel_id }}">
            <td><strong>{{ r.panel_id }}</strong></td>
            <td>{{ r.mapped_str }}</td>
            <td>{{ "%.3f"|format(r.standalone_auc) if r.standalone_auc == r.standalone_auc else "NA" }}</td>
            <td>{{ "%.3f"|format(r.abs_r_comp) if r.abs_r_comp == r.abs_r_comp else "NA" }}</td>
            <td><span class="badge badge-{{ 'PASS' if r.passes_trad else 'FAIL' }}">{{ "PASS" if r.passes_trad else "FAIL" }}</span></td>
            <td>{{ "%.3f"|format(r.base_auc) }}</td>
            <td>{{ "%.4f"|format(r.obs_dll) }} ({{ "%.4f"|format(r.ci_lo_dll) if r.ci_lo_dll == r.ci_lo_dll else "NA" }}, {{ "%.4f"|format(r.ci_hi_dll) if r.ci_hi_dll == r.ci_hi_dll else "NA" }})</td>
            <td>{{ "%.4f"|format(r.null_p95_dll) }}</td>
            <td>{{ "%.4f"|format(r.q_dll) }}</td>
            <td>{{ "%.4f"|format(r.obs_dauc) }}</td>
            <td><span class="badge badge-{{ r.verdict }}">{{ "PASS" if r.verdict == "PASS" else "NULL" }}</span></td>
            <td><span class="badge badge-{{ 'PASS' if r.dual_track_class == 'T1+ T2+' else ('CAUTION' if r.dual_track_class == 'T1+ T2-' else 'FAIL') }}">{{ r.dual_track_class }}</span></td>
          </tr>
          {% endfor %}
        </tbody>
      </table>
    </div>
  </section>
</main>
<footer>Generated offline by CompBench · MIT License · Reproducible Bulk Transcriptomic Signature Auditor</footer>
<script>
const TABLE_DATA = {{ table_json|safe }};
function filterTable() {
  const q = document.getElementById('searchBox').value.toLowerCase();
  const vf = document.getElementById('verdictFilter').value;
  document.querySelectorAll('#auditTable tbody tr').forEach(tr => {
    const txt = tr.innerText.toLowerCase();
    const v = tr.getAttribute('data-verdict');
    const okQ = !q || txt.includes(q);
    const okV = (vf === 'ALL') || (v === vf);
    tr.style.display = (okQ && okV) ? '' : 'none';
  });
}
let sortAsc = true;
function sortTable(colIdx) {
  const tbody = document.querySelector('#auditTable tbody');
  const rows = Array.from(tbody.querySelectorAll('tr'));
  rows.sort((a, b) => {
    const va = a.children[colIdx].innerText.trim();
    const vb = b.children[colIdx].innerText.trim();
    const na = parseFloat(va), nb = parseFloat(vb);
    if (!isNaN(na) && !isNaN(nb)) return sortAsc ? na - nb : nb - na;
    return sortAsc ? va.localeCompare(vb) : vb.localeCompare(va);
  });
  sortAsc = !sortAsc;
  rows.forEach(r => tbody.appendChild(r));
}
function downloadCSV() {
  if (!TABLE_DATA.length) return;
  const visPanels = new Set();
  document.querySelectorAll('#auditTable tbody tr').forEach(tr => {
    if (tr.style.display !== 'none') visPanels.add(tr.getAttribute('data-panel'));
  });
  const rows = TABLE_DATA.filter(r => visPanels.has(r.panel_id));
  const target = rows.length ? rows : TABLE_DATA;
  const cols = Object.keys(target[0]);
  const lines = [cols.join(',')].concat(target.map(r => cols.map(c => JSON.stringify(r[c] ?? '')).join(',')));
  const blob = new Blob([lines.join('\n')], {type: 'text/csv;charset=utf-8;'});
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url; a.download = 'compbench_audit_table.csv'; a.click();
  URL.revokeObjectURL(url);
}
</script>
</body>
</html>
"""


def _fig_to_b64(fig: plt.Figure) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("ascii")


def _null_display_label(null_name: str) -> str:
    return {
        "fixed": "Fixed |t|",
        "frozen_discovery": "Frozen Discovery |t|",
        "unmatched": "Unmatched",
        "fold_adaptive": "Fold-Adaptive",
    }.get(null_name, null_name)


def _make_forest_plot(prim_fixed: pd.DataFrame, primary_null_label: str = "Fixed |t|") -> str:
    df = prim_fixed.sort_values("obs_dll", ascending=True).tail(50)
    h = max(3.6, min(13.5, 0.26 * len(df) + 1.2))
    fig, ax = plt.subplots(figsize=(6.4, h))
    y_pos = np.arange(len(df))
    pos_col = "positive_primary" if "positive_primary" in df.columns else "positive_any"
    colors = ["#dc2626" if p else "#334155" for p in df[pos_col]]
    ax.axvline(0.0, color="#94a3b8", lw=1.0, ls="--")
    for i, (_, r) in enumerate(df.iterrows()):
        if np.isfinite(r.get("ci_lo_dll", np.nan)) and np.isfinite(r.get("ci_hi_dll", np.nan)):
            ax.plot([r["ci_lo_dll"], r["ci_hi_dll"]], [i, i], color=colors[i], lw=1.5, alpha=0.8)
        ax.scatter(r["obs_dll"], i, color=colors[i], s=36, zorder=3)
        ax.plot([r["null_p95_dll"], r["null_p95_dll"]], [i - 0.3, i + 0.3], color="#0284c7", lw=1.8, zorder=4)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df["panel_id"], fontsize=8.5)
    ax.set_xlabel("Out-of-fold ΔlogLoss over Multi-D Composition Baseline", fontsize=9.5)
    ax.set_title(f"Observed Gain (dots ± cond. 95% CI) vs. {primary_null_label} 95th Pct (blue ticks)", fontsize=9.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return _fig_to_b64(fig)


def _make_comparison_plot(audit_result: dict[str, Any], prim_df: pd.DataFrame, primary_null: str = "fixed") -> str:
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.8))
    sigqc = audit_result["sigqc_df"]
    n_tot = max(len(sigqc), 1)

    # Left: Bar comparison of pass rates
    labels = ["sigQC-style\nStandalone QC"]
    counts = [int(sigqc["passes_traditional_qc"].sum())]
    colors = ["#64748b"]
    for nm, lbl, col in [
        ("unmatched", "Track 1\nUnmatched", "#0284c7"),
        ("fixed", "Track 2\nFixed |t|", "#1d4ed8"),
        ("frozen_discovery", "Track 2\nFrozen |t|", "#0f766e"),
        ("fold_adaptive", "Fold-\nAdaptive", "#d97706"),
        ("per_fold_redraw", "Per-Fold\nRedraw", "#dc2626"),
        ("frozen_discovery_redraw", "Frozen\nRedraw", "#991b1b"),
    ]:
        sub = prim_df[prim_df["null_design"] == nm]
        if len(sub):
            labels.append(lbl)
            pos_col = "positive_primary" if "positive_primary" in sub.columns else "positive_any"
            counts.append(int(sub[pos_col].sum()))
            colors.append(col)
    pcts = [100.0 * c / n_tot for c in counts]
    bars = axes[0].bar(range(len(labels)), pcts, color=colors, width=0.62)
    axes[0].set_xticks(range(len(labels)))
    axes[0].set_xticklabels(labels, fontsize=7.6)
    axes[0].set_ylabel("Panels Declared Positive (%)")
    axes[0].set_ylim(0, max(105, max(pcts) + 12))
    axes[0].set_title("Pass Rate: sigQC-Style vs. Null Designs", fontsize=9.5)
    for bar, c in zip(bars, counts):
        axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2, f"{c}/{n_tot}", ha="center", fontsize=8)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    # Right: Scatter standalone AUC vs |r| with 1D composition
    valid = sigqc.dropna(subset=["standalone_cv_auc", "abs_corr_1d_comp"])
    pos_col_all = "positive_primary" if "positive_primary" in prim_df.columns else "positive_any"
    prim_pos_ids = set(prim_df[(prim_df["null_design"] == primary_null) & (prim_df[pos_col_all])]["panel_id"])
    if len(valid):
        c_pts = ["#dc2626" if pid in prim_pos_ids else "#1d4ed8" for pid in valid["panel_id"]]
        axes[1].scatter(valid["abs_corr_1d_comp"], valid["standalone_cv_auc"], c=c_pts, s=36, alpha=0.85)
    axes[1].axhline(0.80, color="#94a3b8", ls=":", lw=1)
    axes[1].axvline(0.70, color="#94a3b8", ls=":", lw=1)
    axes[1].set_xlabel("|r| with Blind 1D Composition Proxy", fontsize=9)
    axes[1].set_ylabel("Standalone CV ROC AUC", fontsize=9)
    axes[1].set_title("Standalone AUC Driven by Composition", fontsize=9.5)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)
    fig.tight_layout()
    return _fig_to_b64(fig)


def generate_html_report(
    audit_result: dict[str, Any],
    output_html: str | Path,
    extra_notes: list[str] | None = None,
) -> Path:
    """Render a self-contained interactive MultiQC-style HTML report from `run_full_audit` output."""
    out_path = Path(output_html)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    summary = audit_result["summary"]
    hygiene = audit_result["hygiene"]
    bench_df: pd.DataFrame = audit_result["benchmark_df"]
    sigqc_df: pd.DataFrame = audit_result["sigqc_df"]

    prim_dm = summary["primary_deconv_method"]
    prim_ev = summary["primary_evaluator"]
    prim_df = bench_df[
        (bench_df["deconv_method"] == prim_dm)
        & (bench_df["evaluator"] == prim_ev)
        & (bench_df["baseline"] == "multi_d")
    ]
    prim_null = summary.get("primary_null_design", "fixed")
    prim_null_label = _null_display_label(prim_null)
    prim_fixed = prim_df[prim_df["null_design"] == prim_null].copy()
    if prim_fixed.empty:
        prim_fixed = prim_df[prim_df["null_design"] == "fixed"].copy()
    if prim_fixed.empty:
        prim_fixed = prim_df.drop_duplicates(subset=["panel_id"]).copy()

    unmatched_sub = prim_df[prim_df["null_design"] == "unmatched"].set_index("panel_id")
    has_track1 = len(unmatched_sub) > 0 and prim_null in ("fixed", "frozen_discovery")
    pos_col = "positive_primary" if "positive_primary" in prim_fixed.columns else "positive_any"

    sigqc_map = sigqc_df.set_index("panel_id").to_dict(orient="index")
    table_rows = []
    for _, r in prim_fixed.sort_values("obs_dll", ascending=False).iterrows():
        pid = str(r["panel_id"])
        sq = sigqc_map.get(pid, {})
        t2_pass = bool(r[pos_col])
        verdict = "PASS" if t2_pass else "FAIL"
        if has_track1 and pid in unmatched_sub.index:
            t1_pass = bool(unmatched_sub.loc[pid, pos_col if pos_col in unmatched_sub.columns else "positive_any"])
            dt_class = f"T1{'+' if t1_pass else '-'} T2{'+' if t2_pass else '-'}"
        else:
            dt_class = "PASS" if t2_pass else "NULL"
        table_rows.append(
            {
                "panel_id": pid,
                "mapped_str": f"{int(r['n_genes_mapped'])}/{int(r['n_genes_total'])}",
                "standalone_auc": float(sq.get("standalone_cv_auc", np.nan)),
                "abs_r_comp": float(sq.get("abs_corr_1d_comp", np.nan)),
                "passes_trad": bool(sq.get("passes_traditional_qc", False)),
                "base_auc": float(r["base_auc"]),
                "obs_dll": float(r["obs_dll"]),
                "ci_lo_dll": float(r.get("ci_lo_dll", np.nan)),
                "ci_hi_dll": float(r.get("ci_hi_dll", np.nan)),
                "null_p95_dll": float(r["null_p95_dll"]),
                "q_dll": float(r["q_dll"]),
                "obs_dauc": float(r["obs_dauc"]),
                "verdict": verdict,
                "dual_track_class": dt_class,
            }
        )

    fig_forest_b64 = _make_forest_plot(prim_fixed, primary_null_label=prim_null_label)
    fig_compare_b64 = _make_comparison_plot(audit_result, prim_df, primary_null=prim_null)

    within = hygiene.get("within_cohort_duplicates", {"n_flagged_pairs": 0, "status": "PASS"})
    pat_c = hygiene.get(
        "patient_clustering",
        {
            "n_multi_biopsy_patients": 0,
            "n_paired_case_control_patients": 0,
            "max_biopsies_per_patient": 0,
            "requires_patient_clustered_cv": False,
        },
    )
    cross = hygiene.get("cross_cohort_duplicates")
    batch = hygiene.get("batch_confounding")

    n_samp_val = int(audit_result.get("n_samples", 0))
    n_cases_val = int(audit_result.get("n_cases", 0))
    n_ctrl_val = int(audit_result.get("n_controls", 0))
    n_pats_val = int(audit_result.get("n_patients", 0))
    n_genes_val = int(audit_result.get("n_genes", 0))
    if n_samp_val > 0 and (n_cases_val > 0 or n_ctrl_val > 0):
        samples_meta_str = f"{n_samp_val} ({n_cases_val} cases / {n_ctrl_val} controls; {n_pats_val} patients)"
    elif n_samp_val > 0:
        samples_meta_str = f"{n_samp_val} ({n_pats_val} patients)"
    else:
        samples_meta_str = "N/A"
    genes_meta_str = str(n_genes_val) if n_genes_val > 0 else "N/A"

    sd_col = float(summary.get("median_sd_collapse_factor", np.nan))
    calib_status = "FAIL" if (np.isfinite(sd_col) and sd_col >= 2.0) else ("CAUTION" if np.isfinite(sd_col) and sd_col >= 1.3 else "PASS")

    hyg_parts = [f"Within-dups: {within['n_flagged_pairs']}"]
    if cross:
        hyg_parts.append(f"Cross-dups: {cross['n_flagged_pairs']}")
    if batch:
        hyg_parts.append(f"Single-class batches: {batch['n_single_class_batches']}")
    if pat_c["requires_patient_clustered_cv"]:
        hyg_parts.append(f"Clustered ({pat_c['n_multi_biopsy_patients']} multi-biopsy pts)")

    html = Template(HTML_TEMPLATE).render(
        cohort_name=audit_result["cohort_name"],
        samples_meta_str=samples_meta_str,
        genes_meta_str=genes_meta_str,
        n_panels=audit_result["n_panels"],
        timestamp=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"),
        hygiene_status=hygiene["overall_status"],
        hygiene_summary_text=" · ".join(hyg_parts),
        med_base_auc=float(summary["median_baseline_5d_auc"]),
        primary_deconv=prim_dm,
        med_comp_r=float(summary["median_panel_comp_abs_r"]),
        primary_null_label=prim_null_label,
        has_track1=has_track1,
        unmatched_pos=int(summary.get("unmatched_null_positive_count", 0)),
        fixed_pos=int(summary.get("primary_null_positive_count", summary["fixed_null_positive_count"])),
        trad_pass=int(summary["traditional_qc_pass_count"]),
        redraw_pos=int(summary["redraw_null_positive_count"]),
        sd_collapse=sd_col,
        calib_status=calib_status,
        within_dups=int(within["n_flagged_pairs"]),
        within_dup_status=within["status"],
        has_cross_dup=cross is not None,
        cross_dups=int(cross["n_flagged_pairs"]) if cross else 0,
        cross_dup_pct=100.0 * float(cross["flagged_fraction"]) if cross else 0.0,
        cross_dup_status=cross["status"] if cross else "PASS",
        multi_biopsy_pats=int(pat_c["n_multi_biopsy_patients"]),
        paired_pats=int(pat_c["n_paired_case_control_patients"]),
        max_biopsy=int(pat_c["max_biopsies_per_patient"]),
        req_clustered=bool(pat_c["requires_patient_clustered_cv"]),
        has_batch=batch is not None,
        n_batches=int(batch["n_batches"]) if batch else 0,
        batch_p=float(batch["p_value"]) if batch else 1.0,
        batch_v=float(batch["cramers_v"]) if batch else 0.0,
        batch_status=batch["status"] if batch else "PASS",
        n_single_batches=int(batch["n_single_class_batches"]) if batch else 0,
        extra_notes=extra_notes or [],
        fig_forest_b64=fig_forest_b64,
        fig_compare_b64=fig_compare_b64,
        table_rows=table_rows,
        table_json=json.dumps(table_rows),
    )
    out_path.write_text(html, encoding="utf-8")
    return out_path
