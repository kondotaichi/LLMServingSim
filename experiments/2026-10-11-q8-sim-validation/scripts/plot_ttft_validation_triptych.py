#!/usr/bin/env python3
"""Compare measured and simulated TTFT in three uncalibrated settings."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent


def main():
    font_path = "/System/Library/Fonts/ヒラギノ角ゴシック W6.ttc"
    font_manager.fontManager.addfont(font_path)
    plt.rcParams.update({
        "font.family": font_manager.FontProperties(fname=font_path).get_name(),
        "font.size": 29, "axes.labelsize": 31, "axes.titlesize": 36,
        "xtick.labelsize": 27, "ytick.labelsize": 27, "pdf.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    kv = pd.read_csv(ROOT / "results/kv_comparison.csv")
    pp = pd.read_csv(ROOT / "results/pp2_comparison.csv")
    cases = [
        ("単一GPU", kv[(kv.case == "kv_apriori") & (kv["mode"] == "RECOMPUTE")],
         "meas_ttft_ms", "sim_ttft_ms", "#0072b2"),
        ("KV移送あり", kv[(kv.case == "kv_apriori") & (kv["mode"] == "MIGRATE_KV")],
         "meas_ttft_ms", "sim_ttft_ms", "#9c4dad"),
        ("PP=2", pp[pp.case == "pp2_apriori_stagger1ms"],
         "ttft_mean_ms", "sim_ttft_mean_ms", "#009e73"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(30, 11))
    for ax, (title, data, measured, simulated, color) in zip(axes, cases):
        mape = ((data[simulated] - data[measured]).abs() / data[measured]).mean() * 100
        limit = max(data[measured].max(), data[simulated].max()) * 1.13
        ax.plot([0, limit], [0, limit], color="#888888", ls=":", lw=3, zorder=1)
        ax.scatter(data[measured], data[simulated], s=310, color=color,
                   edgecolors="white", linewidths=1.8, zorder=3)
        ax.set(xlim=(0, limit), ylim=(0, limit), aspect="equal",
               xlabel="実測TTFT [ms]", ylabel="予測TTFT [ms]")
        ax.set_title(f"{title}\nMAPE {mape:.1f}%", pad=24, linespacing=1.5)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.grid(color="#e2e2e2", linewidth=1)
        ax.set_axisbelow(True)
        ax.tick_params(pad=9)
        ax.xaxis.labelpad = 16
        ax.yaxis.labelpad = 12
    fig.subplots_adjust(left=0.055, right=0.985, bottom=0.22, top=0.80, wspace=0.38)
    fig.text(0.5, 0.075,
             "RTX 4090・パラメータ校正前 ｜ 点線：実測と予測が一致\n"
             "PP=2：リクエスト到着を1 msずつずらす ｜ 軸範囲は各条件で異なる",
             ha="center", va="center", fontsize=25, color="#444444", linespacing=1.6)
    output = ROOT / "figures/ttft_validation_three_conditions"
    for extension in ("pdf", "png"):
        fig.savefig(output.with_suffix(f".{extension}"), dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
