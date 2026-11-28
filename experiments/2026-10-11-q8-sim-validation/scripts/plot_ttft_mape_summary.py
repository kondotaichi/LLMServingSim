#!/usr/bin/env python3
"""Compare uncalibrated TTFT MAPE across the three validation settings."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import MultipleLocator


ROOT = Path(__file__).resolve().parent.parent


def read_mape(filename, case, metric):
    with (ROOT / "results" / filename).open() as stream:
        rows = csv.DictReader(stream)
        return next(float(row["MAPE_pct"]) for row in rows
                    if row["case"] == case and row["metric"] == metric)


def main():
    font_path = "/System/Library/Fonts/ヒラギノ角ゴシック W6.ttc"
    font_manager.fontManager.addfont(font_path)
    plt.rcParams.update({
        "font.family": font_manager.FontProperties(fname=font_path).get_name(),
        "font.size": 32, "axes.labelsize": 36, "xtick.labelsize": 36,
        "ytick.labelsize": 30, "pdf.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    values = [
        read_mape("kv_error_summary.csv", "kv_apriori", "TTFT (RECOMPUTE, PP=1 single GPU)"),
        read_mape("kv_error_summary.csv", "kv_apriori", "TTFT (MIGRATE_KV)"),
        read_mape("pp2_error_summary.csv", "pp2_apriori_stagger1ms", "TTFT mean"),
    ]
    fig, ax = plt.subplots(figsize=(16, 10))
    bars = ax.bar([0, 1, 2], values, width=0.58,
                  color=["#0072b2", "#9c4dad", "#009e73"], zorder=3)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.18,
                f"{value:.1f}%", ha="center", va="bottom",
                fontsize=46, fontweight="bold")
    ax.set_xticks([0, 1, 2], ["単一GPU", "KV移送あり", "PP=2"])
    ax.set_ylabel("TTFTの誤差（MAPE）[%]", labelpad=20)
    ax.set_ylim(0, 8)
    ax.set_xlim(-0.6, 2.6)
    ax.yaxis.set_major_locator(MultipleLocator(2))
    ax.grid(axis="y", color="#dddddd", linewidth=1.1, zorder=0)
    ax.tick_params(axis="x", length=0, pad=18)
    ax.tick_params(axis="y", pad=10)
    fig.text(0.5, 0.055, "RTX 4090・パラメータ校正前\nPP=2：リクエスト到着を1 msずつずらす", ha="center",
             va="center", fontsize=25, linespacing=1.5, color="#444444")
    fig.subplots_adjust(left=0.15, right=0.97, top=0.94, bottom=0.23)
    output = ROOT / "figures/ttft_mape_summary"
    for extension in ("png", "pdf"):
        fig.savefig(output.with_suffix(f".{extension}"), dpi=200, facecolor="white")
    plt.close(fig)
    print(dict(zip(["single_gpu", "kv_migration", "pp2"], values)))


if __name__ == "__main__":
    main()
