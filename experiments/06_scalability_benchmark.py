#!/usr/bin/env python3
"""Wall-clock runtime and peak memory (tracemalloc) scalability profiling for CompBench.

Tests scaling across:
  1. Sample size N in {100, 300, 1000, 3000, 5000} (G=15,000 genes, B=500, 10x5 CV, equal_weight_l2)
  2. Null iterations B in {100, 500, 1000, 5000} (N=300, G=15,000, 10x5 CV)
  3. Deconvolution baselines (marker_proxy, nnls, nu_svr) & evaluators (equal_weight_l2, multivariate_l2, random_forest) at N=300
"""

from __future__ import annotations

import gc
import time
import tracemalloc
import os
from pathlib import Path

import numpy as np
import pandas as pd

from compbench.benchmark import run_composition_benchmark

OUT_ROOT = Path(__file__).resolve().parents[1]
RES = OUT_ROOT / "results"
RES.mkdir(parents=True, exist_ok=True)


def make_synth(N: int, G: int = 15000, n_panels: int = 5, seed: int = 42):
    rng = np.random.default_rng(seed)
    pat = np.arange(N)
    y = (np.arange(N) < N // 2).astype(int)
    C = y[:, None] * np.array([[1.2, 0.9, -1.1, 0.5, 0.3]]) + rng.normal(0, 0.8, size=(N, 5))
    W = rng.normal(0, 0.3, size=(5, G)).astype(np.float32)
    for k in range(5):
        W[:, k * 30 : (k + 1) * 30] = 0.02
        W[k, k * 30 : (k + 1) * 30] = 2.0
    X = (C.astype(np.float32) @ W + rng.normal(0, 0.8, size=(N, G)).astype(np.float32))
    # Shift to non-negative log2-like scale for NNLS/nu-SVR compatibility
    X = np.clip(X + 5.0, 0.0, 16.0)
    genes = [f"G{i}" for i in range(G)]
    markers = {f"c{k}": genes[k * 30 : (k + 1) * 30] for k in range(5)}
    panels = {f"P{p+1}": genes[150 + p * 6 : 150 + (p + 1) * 6] for p in range(n_panels)}

    # Synthetic linear-scale signature matrix on marker genes + 150 background
    sig_genes = genes[:300]
    S = np.full((300, 5), 5.0, dtype=np.float64)
    for k in range(5):
        S[k * 30 : (k + 1) * 30, k] = 200.0
    sig_df = pd.DataFrame(S, index=sig_genes, columns=list(markers.keys()))
    return X, genes, y, pat, panels, markers, sig_df


def measure(fn):
    gc.collect()
    tracemalloc.start()
    t0 = time.perf_counter()
    fn()
    elapsed = time.perf_counter() - t0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return elapsed, peak / (1024.0 * 1024.0)


def main():
    rows = []

    # 1. Sample size scaling (n_jobs=1 vs n_jobs=4)
    print("[1] Sample Size Scaling (G=15,000, B=500, 10x5 CV, 1 panel; n_jobs=1 vs 4)", flush=True)
    for N in (100, 300, 1000, 3000, 5000):
        X, genes, y, pat, panels, markers, _ = make_synth(N, G=15000, n_panels=1, seed=42)
        for nj in (1, 4):
            sec, mb = measure(
                lambda nj=nj: run_composition_benchmark(
                    X, genes, y, pat, panels, compartment_markers=markers,
                    deconv_method="marker_proxy", evaluator="equal_weight_l2",
                    B=500, n_repeats=10, n_folds=5, n_boot=0,
                    null_designs=("fixed",), baselines=("multi_d",), seed=42, n_jobs=nj,
                )
            )
            rows.append({"sweep": f"sample_size_j{nj}", "N": N, "G": 15000, "n_panels": 1, "B": 500, "n_repeats": 10,
                         "n_jobs": nj, "deconv_method": "marker_proxy", "evaluator": "equal_weight_l2",
                         "runtime_sec": sec, "peak_mem_mb": mb})
            print(f"  N={N:4d} n_jobs={nj} | runtime={sec:6.2f}s | peak_mem={mb:7.1f} MB", flush=True)
        del X
        gc.collect()

    # 2. Null iteration B scaling
    print("\n[2] Null Iterations B Scaling (N=300, G=15,000, 10x5 CV, 1 panel)", flush=True)
    X, genes, y, pat, panels1, markers, sig_df = make_synth(300, G=15000, n_panels=1, seed=42)
    for B in (100, 500, 1000, 5000):
        sec, mb = measure(
            lambda: run_composition_benchmark(
                X, genes, y, pat, panels1, compartment_markers=markers,
                deconv_method="marker_proxy", evaluator="equal_weight_l2",
                B=B, n_repeats=10, n_folds=5, n_boot=0,
                null_designs=("fixed",), baselines=("multi_d",), seed=42,
            )
        )
        rows.append({"sweep": "null_B", "N": 300, "G": 15000, "n_panels": 1, "B": B, "n_repeats": 10,
                     "deconv_method": "marker_proxy", "evaluator": "equal_weight_l2", "runtime_sec": sec, "peak_mem_mb": mb})
        print(f"  B={B:4d} | runtime={sec:6.2f}s | peak_mem={mb:7.1f} MB", flush=True)

    # 3. Deconv & Evaluator comparison at N=300
    print("\n[3] Method Comparison (N=300, G=15,000, 1 panel)", flush=True)
    for dm, ev, B_v, R_v in [
        ("marker_proxy", "equal_weight_l2", 500, 10),
        ("nnls", "equal_weight_l2", 500, 10),
        ("nu_svr", "equal_weight_l2", 500, 10),
        ("marker_proxy", "multivariate_l2", 500, 10),
        ("marker_proxy", "random_forest", 100, 5),
    ]:
        sec, mb = measure(
            lambda dm=dm, ev=ev, B_v=B_v, R_v=R_v: run_composition_benchmark(
                X, genes, y, pat, panels1, compartment_markers=markers, sig_matrix=sig_df,
                deconv_method=dm, evaluator=ev, B=B_v, n_repeats=R_v, n_folds=5, n_boot=0,
                null_designs=("fixed",), baselines=("multi_d",), seed=42, rf_n_estimators=100,
            )
        )
        rows.append({"sweep": "method_compare", "N": 300, "G": 15000, "n_panels": 1, "B": B_v, "n_repeats": R_v,
                     "deconv_method": dm, "evaluator": ev, "runtime_sec": sec, "peak_mem_mb": mb})
        print(f"  {dm:12s} + {ev:15s} (B={B_v:3d}, R={R_v:2d}) | runtime={sec:6.2f}s | peak_mem={mb:7.1f} MB", flush=True)

    out_csv = RES / "scalability_benchmark.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"\nSaved {out_csv}")


if __name__ == "__main__":
    main()
