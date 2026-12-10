"""End-to-end CLI and HTML report generation tests."""

from pathlib import Path

from compbench.cli import main


def test_cli_demo_generates_offline_html_report(tmp_path: Path):
    outdir = tmp_path / "demo"
    rc = main(["demo", "--outdir", str(outdir), "--B", "40", "--repeats", "3", "--seed", "11"])
    assert rc == 0
    html_file = outdir / "audit_report.html"
    json_file = outdir / "audit_summary.json"
    csv_file = outdir / "benchmark_results.csv"
    assert html_file.exists() and html_file.stat().st_size > 5000
    assert json_file.exists()
    assert csv_file.exists()

    html_txt = html_file.read_text(encoding="utf-8")
    assert "CompBench: Transcriptomic Signature Audit Report" in html_txt
    assert "data:image/png;base64," in html_txt
    assert "OrthogonalPanel_TrueSignal" in html_txt


def test_cli_aliases_and_frozen_discovery_end_to_end(tmp_path: Path):
    import json
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(2026)
    N, G = 80, 120
    genes = [f"G{i}" for i in range(G)]
    sids = [f"S{i:03d}" for i in range(N)]
    y = np.array([1] * 40 + [0] * 40)
    X = rng.normal(5.0, 1.0, size=(N, G))
    X[:, :15] += 1.5 * y[:, None]

    expr_csv = tmp_path / "bulk.csv"
    pd.DataFrame(X, index=sids, columns=genes).to_csv(expr_csv)
    meta_csv = tmp_path / "meta.csv"
    pd.DataFrame({"sample_id": sids, "label": y, "patient": sids}).to_csv(meta_csv, index=False)
    markers_json = tmp_path / "markers.json"
    markers_json.write_text(json.dumps({"c0": genes[0:5], "c1": genes[5:10], "c2": genes[10:15]}))
    panels_json = tmp_path / "panels.json"
    panels_json.write_text(json.dumps({"P_Test": genes[20:25]}))
    disc_json = tmp_path / "disc_t.json"
    disc_json.write_text(json.dumps({g: float((i % 20) + 0.5) for i, g in enumerate(genes)}))

    # 1. Test `deconv` alias with --expr / --out
    props_csv = tmp_path / "props.csv"
    rc1 = main(["deconv", "--expr", str(expr_csv), "--markers", str(markers_json), "--method", "marker_proxy", "--out", str(props_csv)])
    assert rc1 == 0 and props_csv.exists()

    # 2. Test `benchmark` alias with --expr, --model, --discovery-abs-t, and frozen_discovery-only + unmatched
    aud_dir = tmp_path / "bench_out"
    rc2 = main([
        "benchmark",
        "--expr", str(expr_csv),
        "--meta", str(meta_csv),
        "--panels", str(panels_json),
        "--markers", str(markers_json),
        "--discovery-abs-t", str(disc_json),
        "--model", "equal_weight_l2",
        "--nulls", "unmatched,frozen_discovery",
        "--B", "30", "--repeats", "2", "--folds", "4", "--n-boot", "40",
        "--out", str(aud_dir),
    ])
    assert rc2 == 0
    summ = json.loads((aud_dir / "audit_summary.json").read_text())
    assert summ["summary"]["primary_null_design"] == "frozen_discovery"
    assert np.isfinite(summ["summary"]["median_baseline_5d_auc"])
    assert (aud_dir / "audit_report.html").exists()


def test_cli_proportions_alias_cel_out_and_standalone_report_no_double_count(tmp_path: Path):
    import json
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(77)
    N, G = 60, 100
    genes = [f"G{i}" for i in range(G)]
    sids = [f"S{i:03d}" for i in range(N)]
    y = np.array([1] * 30 + [0] * 30)
    X = rng.normal(5.0, 1.0, size=(N, G))
    props = rng.dirichlet(np.ones(3), size=N)

    expr_csv = tmp_path / "bulk.csv"
    pd.DataFrame(X, index=sids, columns=genes).to_csv(expr_csv)
    meta_csv = tmp_path / "meta.csv"
    pd.DataFrame({"sample_id": sids, "label": y, "patient": sids}).to_csv(meta_csv, index=False)
    props_csv = tmp_path / "ext_props.csv"
    pd.DataFrame(props, index=sids, columns=["c0", "c1", "c2"]).to_csv(props_csv)
    panels_json = tmp_path / "panels.json"
    panels_json.write_text(json.dumps({"P1": genes[0:5], "P2": genes[5:10]}))

    # 1. Verify --proportions alias works for external deconvolution mode
    aud_dir = tmp_path / "ext_audit"
    rc = main([
        "benchmark", "--expr", str(expr_csv), "--meta", str(meta_csv),
        "--panels", str(panels_json), "--deconv", "external",
        "--proportions", str(props_csv), "--nulls", "fixed,per_fold_redraw",
        "--B", "20", "--repeats", "2", "--folds", "3", "--n-boot", "30",
        "--out", str(aud_dir),
    ])
    assert rc == 0
    assert (aud_dir / "benchmark_results.csv").exists()

    # 2. Verify hygiene --cel-dir-a respects --out <file.json>
    cel_a = tmp_path / "cel_a"
    cel_a.mkdir()
    (cel_a / "A1.CEL").write_bytes(b"payload-1")
    (cel_a / "A2.CEL").write_bytes(b"payload-1")
    cel_out = tmp_path / "custom_cel_hygiene.json"
    rc_cel = main(["hygiene", "--cel-dir-a", str(cel_a), "--out", str(cel_out)])
    assert rc_cel == 0 and cel_out.exists()
    cel_res = json.loads(cel_out.read_text(encoding="utf-8"))
    assert cel_res["status"] == "FAIL" and cel_res["n_duplicate_pairs"] == 1

    # 3. Verify standalone `compbench report` (without --summary) filters to primary baseline
    #    and never double-counts positives across 1d & multi_d, and populates real sample count from --hygiene
    hyg_json = tmp_path / "hyg.json"
    rc_hyg = main(["hygiene", "--expr", str(expr_csv), "--meta", str(meta_csv), "--out", str(hyg_json)])
    assert rc_hyg == 0

    df_b = pd.read_csv(aud_dir / "benchmark_results.csv")
    # Force positive_primary/positive_any = True on BOTH 1d and multi_d for P1 under fixed
    df_b["positive_primary"] = (df_b["panel_id"] == "P1") & (df_b["null_design"] == "fixed")
    df_b["positive_any"] = df_b["positive_primary"]
    mod_csv = tmp_path / "bench_multi.csv"
    df_b.to_csv(mod_csv, index=False)

    rep_html = tmp_path / "standalone_report.html"
    rc_rep = main(["report", "--results", str(mod_csv), "--hygiene", str(hyg_json), "--out", str(rep_html)])
    assert rc_rep == 0 and rep_html.exists()
    html_txt = rep_html.read_text(encoding="utf-8")
    # Must show 1 / 2 (multi_d only), NOT 2 / 2 (double-counted across 1d + multi_d)
    assert "<div class=\"metric\">1 / 2</div>" in html_txt
    # Must show real sample count (60), not hardcoded 0
    assert "60 (60 patients)" in html_txt
