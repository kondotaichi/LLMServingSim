#!/usr/bin/env python3
"""Compact single-column FP8 KV figure: Local vs Proposed at two VRAM budgets."""
import argparse
import csv
import hashlib
from pathlib import Path

from plot_discussion import (
    HERE, STEP08, METHODS, NORMAL_VRAM, LOW_VRAM,
    check_precision_provenance, pick, read_csv,
)


def collect(high, low, seed):
    check_precision_provenance(high, low)
    rows = []
    for path, vram in ((high, NORMAL_VRAM), (low, LOW_VRAM)):
        data = read_csv(path)
        for method, label in (("local_only", "Local"), ("kv_redirect_pp", "Proposed")):
            row = pick(data, path, method, seed, vram, "q1")
            row["label"] = label
            rows.append(row)
    return rows


def plot(rows, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 7.5,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    fig, ax = plt.subplots(figsize=(3.35, 1.62), facecolor="white")
    positions = [0, 1]
    width = .30
    maximum = max(r["ttft_mean_ms"] for r in rows)
    for label, offset, color in (
        ("Local", -width / 2, "#b94b3f"),
        ("Proposed", width / 2, "#38768c"),
    ):
        values = [next(r["ttft_mean_ms"] for r in rows
                       if r["vram_gib"] == vram and r["label"] == label)
                  for vram in (NORMAL_VRAM, LOW_VRAM)]
        bars = ax.bar([x + offset for x in positions], values, width=width,
                      color=color, edgecolor="black", linewidth=.35, label=label)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    value + .025 * maximum, f"{value:.0f}",
                    ha="center", va="bottom", fontsize=7.3)
    ax.set_xticks(positions)
    ax.set_xticklabels([f"{NORMAL_VRAM:.2f}", f"{LOW_VRAM:.2f}"])
    ax.set_xlabel("Available VRAM (GiB/GPU)", labelpad=2)
    ax.set_ylabel("Mean TTFT (ms)", labelpad=3)
    ax.set_ylim(0, maximum * 1.19)
    ax.set_xlim(-.46, 1.46)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    ax.grid(axis="y", color="#d9d9d9", linewidth=.45)
    ax.set_axisbelow(True)
    ax.tick_params(length=2.5, pad=2)
    fig.legend(loc="upper center", ncol=2, frameon=False,
               bbox_to_anchor=(.54, .995), handlelength=1.2,
               columnspacing=1.4, borderaxespad=0)
    fig.subplots_adjust(left=.18, right=.985, top=.82, bottom=.25)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"discussion_fp8_ttft.{ext}", dpi=220,
                    facecolor="white")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fp8-high", type=Path, default=STEP08 /
                   "analysis/vram_23.89425/seeds_1/by_seed.csv")
    selected = hashlib.sha256(",".join((*METHODS, "q1")).encode()).hexdigest()[:12]
    p.add_argument("--fp8-low", type=Path, default=STEP08 /
                   f"analysis/vram_19.43/seeds_1/selected_{selected}/by_seed.csv")
    p.add_argument("--out", type=Path, default=HERE / "analysis/discussion_seed1")
    a = p.parse_args()
    rows = collect(a.fp8_high, a.fp8_low, 1)
    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out / "discussion_fp8_ttft.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plot(rows, a.out)
    for row in rows:
        print(f"{row['vram_gib']:.2f} GiB/GPU {row['label']}: "
              f"{row['ttft_mean_ms']:.2f} ms")
    print(f"COMPLETE: {a.out}")


if __name__ == "__main__":
    main()
