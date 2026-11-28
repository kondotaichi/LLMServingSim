#!/usr/bin/env python3
"""Draw the TTFT panel of the PP=2 validation scatter without a title."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import analyze


ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "results/pp2_comparison.csv"
OUTPUT = ROOT / "figures/pp2_ttft_measured_vs_sim_no_title"


def main():
    analyze.style()
    plt.rcParams.update({
        "axes.labelsize": 44,
        "xtick.labelsize": 38,
        "ytick.labelsize": 38,
        "legend.fontsize": 36,
    })
    df = pd.read_csv(SOURCE)
    measured = "ttft_mean_ms"
    simulated = "sim_ttft_mean_ms"
    markers = {1024: "o", 2048: "s", 4096: "^"}
    colors = {1024: analyze.C_BASE, 2048: analyze.C_PROP, 4096: analyze.C_ORANGE}
    filled = df[df["case"] == "pp2_apriori_stagger1ms"][[measured, simulated, "input_tokens"]].dropna()
    hollow = df[df["case"] == "pp2_calibrated_stagger1ms"][[measured, simulated, "input_tokens"]].dropna()

    fig, ax = plt.subplots(figsize=(12, 10))
    hi = max(filled[[measured, simulated]].max().max() * 1.12,
             hollow[simulated].max() * 1.05)
    ax.plot([0, hi], [0, hi], color=analyze.C_GRAY, lw=2.3, ls=":", zorder=1)
    for input_tokens, group in filled.groupby("input_tokens"):
        ax.scatter(group[measured], group[simulated], s=330,
                   marker=markers[input_tokens], color=colors[input_tokens],
                   edgecolor="#ffffff", linewidth=2, zorder=3,
                   label=f"input {input_tokens}")
    for input_tokens, group in hollow.groupby("input_tokens"):
        ax.scatter(group[measured], group[simulated], s=330,
                   marker=markers[input_tokens], facecolor="none",
                   edgecolor=colors[input_tokens], linewidth=2.5, zorder=3)
    ax.set_xlim(0, hi)
    ax.set_ylim(0, hi)
    ax.set_axisbelow(True)
    ax.set_xlabel("measured TTFT mean (ms)")
    ax.set_ylabel("simulated TTFT mean (ms)")
    ax.legend(loc="lower right")
    fig.subplots_adjust(left=0.19, right=0.98, bottom=0.19, top=0.96)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT.with_suffix(".png"), dpi=180, facecolor="#ffffff")
    fig.savefig(OUTPUT.with_suffix(".pdf"), facecolor="#ffffff")
    plt.close(fig)
    print(OUTPUT.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
