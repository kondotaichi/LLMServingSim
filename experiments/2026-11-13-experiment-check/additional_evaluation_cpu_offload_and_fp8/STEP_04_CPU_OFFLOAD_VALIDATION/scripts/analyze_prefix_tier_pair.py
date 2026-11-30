#!/usr/bin/env python3
"""Compare the original swap pair with the same runs using CPU prefix tier."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parents[1]
METHODS = ("local_only_swap", "kv_redirect_pp_swap")


def rows(path):
    with path.open(newline="") as f:
        return {r["method"]: r for r in csv.DictReader(f)}


def main():
    base = rows(HERE / "results/summary.csv")
    tier = rows(HERE / "results_cpu_prefix_tier/summary.csv")
    data = []
    for method in METHODS:
        old = base[method]
        new = tier[method]
        offload = json.loads((HERE / "results_cpu_prefix_tier/seed1" / method / "kv_offload.json").read_text())["totals"]
        data.append({
            "method": method,
            "ttft_mean_ms_base": old["ttft_mean_ms"], "ttft_mean_ms_cpu_prefix_tier": new["ttft_mean_ms"],
            "ttft_p95_ms_base": old["ttft_p95_ms"], "ttft_p95_ms_cpu_prefix_tier": new["ttft_p95_ms"],
            "ttft_p99_ms_base": old["ttft_p99_ms"], "ttft_p99_ms_cpu_prefix_tier": new["ttft_p99_ms"],
            "tbt_mean_ms_base": old["tbt_mean_ms"], "tbt_mean_ms_cpu_prefix_tier": new["tbt_mean_ms"],
            "tbt_p95_ms_base": old["tbt_p95_ms"], "tbt_p95_ms_cpu_prefix_tier": new["tbt_p95_ms"],
            "tbt_p99_ms_base": old["tbt_p99_ms"], "tbt_p99_ms_cpu_prefix_tier": new["tbt_p99_ms"],
            "throughput_tok_s_base": old["generation_tok_s"], "throughput_tok_s_cpu_prefix_tier": new["generation_tok_s"],
            "cpu_prefix_store_bytes": offload["cpu_tier_store_bytes"],
            "cpu_prefix_load_bytes": offload["prefix_load_bytes"],
            "cpu_prefix_hit_tokens": offload["cpu_hit_tokens"],
            "peak_cpu_used_bytes": offload["peak_cpu_used_bytes_max"],
            "active_swap_outs": offload["swap_outs"], "active_swap_ins": offload["swap_ins"],
        })
    out = HERE / "analysis/cpu_prefix_tier_pair.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader(); w.writerows(data)

    labels = ["Local only + Swap", "KV redirect + PP + Swap"]
    x = np.arange(len(METHODS)); width = .34
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8), constrained_layout=True)
    colors = ("#9aa0a6", "#3977a8")
    for ax, key, title in (
        (axes[0], "ttft_p95_ms", "P95 TTFT (ms)"),
        (axes[1], "tbt_p95_ms", "P95 TBT (ms)"),
        (axes[2], "generation_tok_s", "Generation throughput (tok/s)"),
    ):
        old = [float(base[m][key]) for m in METHODS]
        new = [float(tier[m][key]) for m in METHODS]
        ax.bar(x-width/2, old, width, color=colors[0], label="Active Swap only")
        ax.bar(x+width/2, new, width, color=colors[1], label="Swap + CPU prefix tier")
        ax.set_title(title); ax.set_xticks(x, labels, rotation=0); ax.grid(axis="y", alpha=.25); ax.set_axisbelow(True)
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle("Peak 6x seed 1: CPU prefix tier pair rerun", fontsize=14)
    fig.savefig(HERE / "figures/step04_cpu_prefix_tier_pair.png", dpi=180, bbox_inches="tight")
    fig.savefig(HERE / "figures/step04_cpu_prefix_tier_pair.pdf", bbox_inches="tight")
    print(out)


if __name__ == "__main__":
    main()
