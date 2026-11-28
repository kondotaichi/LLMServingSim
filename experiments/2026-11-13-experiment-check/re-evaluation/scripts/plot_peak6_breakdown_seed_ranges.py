#!/usr/bin/env python3
"""Plot three-seed mean peak-6x breakdowns and empirical CDFs."""

import os
from pathlib import Path

import numpy as np
import pandas as pd


os.environ["RESULTS_SUBDIR"] = "results_ran75_fixed_timing_split"
os.environ["ANALYSIS_SUBDIR"] = "analysis_ran75_fixed_timing_split"
os.environ["FIGURES_SUBDIR"] = "figures_ran75_fixed_timing_split"
os.environ["RUN_TAG"] = "ran75_fixed"

import analyze_peak5 as breakdown  # noqa: E402


SUMMARY = (
    Path(__file__).resolve().parents[1]
    / "analysis/peak_6x_repro_by_seed.csv"
)
SUMMARY_METHODS = {
    "local_only": "local_only",
    "redirect_cold": "redirect_cold",
    "kv_redirect": "kv_redirect_only",
    "pp2": "pp_only",
    "redirect_cold_pp": "redirect_cold_pp",
    "proposed": "kv_redirect_pp",
}
ROOT = Path(__file__).resolve().parents[1]
breakdown.FIGURE_ROOT = ROOT / 'figures'
OUTPUT = breakdown.FIGURE_ROOT / 'peak_6x' 


def main():
    data = pd.read_csv(SUMMARY)
    if len(data) != 18 or set(data["seed"]) != {1, 2, 3}:
        raise ValueError(f"Expected 18 results across seeds 1, 2, and 3 in {SUMMARY}")
    seed_runs = {}
    for seed in (1, 2, 3):
        specs = []
        for method, label, baseline_path in breakdown.runs_for_peak(6):
            path = ROOT / 'results' / f'seed{seed}' / SUMMARY_METHODS[method] / 'requests.csv'
            specs.append((method, label, path))
        seed_runs[seed] = breakdown.load_runs(tuple(specs))

    runs = {}
    seed_ranges = {}
    for method, summary_method in SUMMARY_METHODS.items():
        rows = data.loc[data["method"] == summary_method].sort_values("seed")
        if list(rows["seed"]) != [1, 2, 3]:
            raise ValueError(f"Incomplete seed results for {summary_method}")
        values = rows["mean_ttft_ms"].to_numpy(dtype=float)
        if not np.all(np.isfinite(values)):
            raise ValueError(f"Invalid TTFT values for {summary_method}")
        frames = []
        for seed, expected_mean in zip((1, 2, 3), values):
            label, requests = seed_runs[seed][method]
            if len(requests) != 600:
                raise ValueError(f"Expected 600 requests for {method}, seed {seed}")
            actual_mean = requests["e2e_ttft_ns"].mean() / 1e6
            if not np.isclose(expected_mean, actual_mean, rtol=0, atol=1e-6):
                raise ValueError(f"Seed {seed} summary does not match {method}")
            frames.append(requests)
        runs[method] = (label, pd.concat(frames, ignore_index=True))
        combined_mean = runs[method][1]["e2e_ttft_ns"].mean() / 1e6
        if not np.isclose(combined_mean, values.mean(), rtol=0, atol=1e-6):
            raise ValueError(f"Combined mean does not match {method}")
        seed_ranges[method] = (float(values.min()), float(values.max()))

    groups = breakdown.GROUPS + breakdown.ADDITIONAL_GROUPS + (
        (breakdown.OVERVIEW_GROUP[0], "Overall comparison",
         breakdown.OVERVIEW_GROUP[1]),
        ("08_all_methods", "All six methods", tuple(SUMMARY_METHODS)),
    )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for stem, subtitle, methods in groups:
        breakdown.plot_breakdown(runs, methods, stem, subtitle, peak=6,
                                 ttft_seed_ranges=seed_ranges)
        if stem == breakdown.OVERVIEW_GROUP[0]:
            breakdown.plot_overview_cdf(runs, methods, stem, peak=6)
        else:
            breakdown.plot_cdf(runs, methods, stem, subtitle, peak=6)
        for kind in ("breakdown", "cdf"):
            for suffix in ("png", "pdf"):
                source = breakdown.FIGURE_ROOT / f"peak_6x_{stem}_ttft_{kind}.{suffix}"
                target = OUTPUT / f"{stem}_ttft_{kind}.{suffix}"
                source.replace(target)
            print(OUTPUT / f"{stem}_ttft_{kind}.png")


if __name__ == "__main__":
    main()
