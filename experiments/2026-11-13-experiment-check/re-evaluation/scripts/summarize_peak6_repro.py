#!/usr/bin/env python3
"""Compare all six peak-6x methods across three workload seeds."""

import csv
from pathlib import Path

import numpy as np
import pandas as pd


EXP_ROOT = Path(__file__).resolve().parents[1]
STORYLINE = EXP_ROOT.parent
OUTPUT = EXP_ROOT / "analysis"
METHODS = (
    "local_only", "redirect_cold", "kv_redirect_only",
    "pp_only", "redirect_cold_pp", "kv_redirect_pp",
)


def request_path(seed, method):
    return EXP_ROOT / 'results' / f'seed{seed}' / method / 'requests.csv'



def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(path)


def main():
    metrics = []
    for seed in (1, 2, 3):
        for method in METHODS:
            path = request_path(seed, method)
            data = pd.read_csv(path)
            if len(data) != 600:
                raise ValueError(f"{path}: expected 600 requests, got {len(data)}")
            ttft_ms = pd.to_numeric(data["e2e_ttft_ns"]).to_numpy() / 1e6
            metrics.append({
                "seed": seed,
                "method": method,
                "requests": len(ttft_ms),
                "mean_ttft_ms": float(np.mean(ttft_ms)),
                "p50_ttft_ms": float(np.percentile(ttft_ms, 50)),
                "p95_ttft_ms": float(np.percentile(ttft_ms, 95)),
                "p99_ttft_ms": float(np.percentile(ttft_ms, 99)),
                "ttft_slo_2s_percent": float(np.mean(ttft_ms <= 2000) * 100),
            })

    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUTPUT / "peak_6x_repro_by_seed.csv", metrics)
    paired = []
    for seed in (1, 2, 3):
        by_method = {r["method"]: r for r in metrics if r["seed"] == seed}
        proposed = by_method["kv_redirect_pp"]
        for baseline in METHODS[:-1]:
            reference = by_method[baseline]
            paired.append({
                "seed": seed,
                "baseline": baseline,
                "proposed_mean_ttft_reduction_percent": (
                    1 - proposed["mean_ttft_ms"] / reference["mean_ttft_ms"]
                ) * 100,
                "proposed_p95_ttft_reduction_percent": (
                    1 - proposed["p95_ttft_ms"] / reference["p95_ttft_ms"]
                ) * 100,
                "proposed_slo_gain_percentage_points": (
                    proposed["ttft_slo_2s_percent"]
                    - reference["ttft_slo_2s_percent"]
                ),
            })
    write_csv(OUTPUT / "peak_6x_repro_paired_improvements.csv", paired)


if __name__ == "__main__":
    main()
