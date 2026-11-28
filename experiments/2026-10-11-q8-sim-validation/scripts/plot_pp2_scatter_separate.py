#!/usr/bin/env python3
"""Export the three PP2 validation scatter panels as standalone figures."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import analyze

ROOT = Path(__file__).resolve().parent.parent


def main():
    analyze.style()
    df = pd.read_csv(ROOT / "results/pp2_comparison.csv")
    markers = {1024: "o", 2048: "s", 4096: "^"}
    colors = {1024: analyze.C_BASE, 2048: analyze.C_PROP, 4096: analyze.C_ORANGE}
    for key, (label, simulated, measured) in zip(
            ("ttft", "tpot", "e2e"),
            (analyze.PP_PAIRS[0], analyze.PP_PAIRS[3], analyze.PP_PAIRS[4])):
        filled = df[df["case"] == "pp2_apriori_stagger1ms"]
        hollow = df[df["case"] == "pp2_calibrated_stagger1ms"]
        hi = max(filled[simulated].max(), filled[measured].max()) * 1.12
        hi = max(hi, hollow[simulated].max() * 1.05)
        fig, ax = plt.subplots(figsize=(12, 12))
        ax.plot([0, hi], [0, hi], color=analyze.C_GRAY, lw=2.3, ls=":", zorder=1)
        for n, group in filled.groupby("input_tokens"):
            ax.scatter(group[measured], group[simulated], s=330,
                       marker=markers[n], color=colors[n], edgecolor="white",
                       linewidth=2, zorder=3, label=f"input {n}")
        for n, group in hollow.groupby("input_tokens"):
            ax.scatter(group[measured], group[simulated], s=330,
                       marker=markers[n], facecolor="none", edgecolor=colors[n],
                       linewidth=2.5, zorder=3)
        ax.set(xlim=(0, hi), ylim=(0, hi), aspect="equal",
               xlabel=f"measured {label} (ms)",
               ylabel=f"simulated {label} (ms)")
        ax.set_axisbelow(True)
        ax.tick_params(axis="both", labelsize=29)
        ax.legend(loc="lower right", fontsize=27)
        fig.text(0.55, 0.95, f"PP=2 over APN: {label}", ha="center", fontsize=32)
        fig.text(0.55, 0.055,
                 "filled: a priori (1 ms stagger)\nhollow: calibrated on c=1",
                 ha="center", va="center", fontsize=23, linespacing=1.4)
        fig.subplots_adjust(left=0.19, right=0.97, bottom=0.20, top=0.90)
        output = ROOT / f"figures/pp2_scatter_measured_vs_sim_{key}"
        for extension in ("png", "pdf"):
            fig.savefig(output.with_suffix(f".{extension}"), dpi=180, facecolor="white")
        plt.close(fig)
        print(output)


if __name__ == "__main__":
    main()
