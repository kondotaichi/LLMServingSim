#!/usr/bin/env python3
"""Plot peak-6x reproducibility over the three workload seeds."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


EXP_ROOT = Path(__file__).resolve().parents[1]
SUMMARY = EXP_ROOT / "analysis/peak_6x_repro_by_seed.csv"
FIGURES = EXP_ROOT / "figures/peak_6x"
METHODS = (
    ("local_only", "Local"),
    ("redirect_cold", "Cold redirect"),
    ("kv_redirect_only", "KV redirect"),
    ("pp_only", "PP=2"),
    ("redirect_cold_pp", "Cold + PP=2"),
    ("kv_redirect_pp", "KV + PP=2"),
)
COLORS = ("#37689b", "#d59748", "#388875")


def main():
    data = pd.read_csv(SUMMARY).set_index(["seed", "method"])
    fig, axes = plt.subplots(2, 1, figsize=(20, 13), sharex=True)
    x = np.arange(len(METHODS))
    width = 0.25
    for axis, metric, ylabel in (
        (axes[0], "p95_ttft_ms", "P95 end-to-end TTFT (ms)"),
        (axes[1], "ttft_slo_2s_percent", "TTFT within 2 s (%)"),
    ):
        for index, seed in enumerate((1, 2, 3)):
            values = [data.loc[(seed, method), metric] for method, _ in METHODS]
            axis.bar(x + (index - 1) * width, values, width,
                     label=f"Seed {seed}", color=COLORS[index])
        axis.set_ylabel(ylabel, fontsize=23)
        axis.tick_params(axis="y", labelsize=19)
        axis.grid(axis="y", color="#d9d2c8", linewidth=0.8)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].legend(loc="upper right", ncol=3, frameon=False, fontsize=20)
    axes[1].set_ylim(0, 105)
    axes[1].set_xticks(x, [label for _, label in METHODS], fontsize=18)
    fig.suptitle("Peak 6x reproducibility across workload seeds", fontsize=29,
                 fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    FIGURES.mkdir(parents=True, exist_ok=True)
    stem = FIGURES / "repro_p95_ttft_and_slo"
    fig.savefig(stem.with_suffix(".png"), dpi=180, facecolor="white")
    fig.savefig(stem.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)
    print(stem)

    fig, axes = plt.subplots(2, 1, figsize=(20, 13), sharex=True)
    method_names = [method for method, _ in METHODS]
    summary = data.reset_index().groupby("method")
    for axis, metric, ylabel in (
        (axes[0], "p95_ttft_ms", "P95 end-to-end TTFT (ms)"),
        (axes[1], "ttft_slo_2s_percent", "TTFT within 2 s (%)"),
    ):
        means = summary[metric].mean().reindex(method_names).to_numpy()
        stds = summary[metric].std(ddof=1).reindex(method_names).to_numpy()
        axis.bar(x, means, width=0.64, color="#37689b", alpha=0.85,
                 yerr=stds, capsize=9,
                 error_kw={"ecolor": "#243447", "elinewidth": 2.5,
                           "capthick": 2.5}, label="Mean ± sample SD")
        for index, seed in enumerate((1, 2, 3)):
            values = [data.loc[(seed, method), metric] for method in method_names]
            axis.scatter(x + (index - 1) * 0.13, values, s=85,
                         color=COLORS[index], edgecolor="white", linewidth=1.2,
                         zorder=4, label=f"Seed {seed}")
        axis.set_ylabel(ylabel, fontsize=23)
        axis.tick_params(axis="y", labelsize=19)
        axis.grid(axis="y", color="#d9d2c8", linewidth=0.8)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].legend(loc="upper right", ncol=4, frameon=False, fontsize=17)
    axes[1].set_ylim(0, 105)
    axes[1].set_xticks(x, [label for _, label in METHODS], fontsize=18)
    fig.suptitle("Peak 6x across three workload seeds", fontsize=29,
                 fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    stem = FIGURES / "repro_mean_sd_errorbars"
    fig.savefig(stem.with_suffix(".png"), dpi=180, facecolor="white")
    fig.savefig(stem.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)
    print(stem)


if __name__ == "__main__":
    main()
