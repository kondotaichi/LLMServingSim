#!/usr/bin/env python3
import ast
import csv
import json
import math
import re
import statistics as stats
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parents[1]
OLD = HERE.parent.parent / "re-evaluation"
RESULTS = HERE / "results"
ANALYSIS = HERE / "analysis"
FIGURES = HERE / "figures"
ANALYSIS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)
METHODS = ["local_only", "pp_only", "redirect_cold", "redirect_cold_pp", "kv_redirect_only", "kv_redirect_pp", "local_only_swap", "kv_redirect_pp_swap"]
BASELINE = {"local_only": "local_only", "pp_only": "pp_only", "redirect_cold": "redirect_cold", "redirect_cold_pp": "redirect_cold_pp", "kv_redirect_only": "kv_redirect_only", "kv_redirect_pp": "kv_redirect_pp"}

def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))

def quantile(xs, p):
    a = sorted(xs)
    i = (len(a) - 1) * p
    j = int(i)
    return a[j] + (a[min(j + 1, len(a) - 1)] - a[j]) * (i - j)

def throughput(log):
    m = re.search(r"Average generation throughput \(tok/s\):\s*([\d.]+)", log.read_text())
    return float(m.group(1)) if m else float("nan")

def summarize(method, path, log, old=False):
    rows = read_csv(path)
    ttft = [float(r["e2e_ttft_ns"]) / 1e6 for r in rows]
    tbt = [float(x) / 1e6 for r in rows for x in ast.literal_eval(r["ITL"])]
    d = {"method": method, "requests": len(rows), "ttft_mean_ms": stats.mean(ttft), "ttft_p95_ms": quantile(ttft, .95), "ttft_p99_ms": quantile(ttft, .99), "tbt_mean_ms": stats.mean(tbt), "tbt_p95_ms": quantile(tbt, .95), "tbt_p99_ms": quantile(tbt, .99), "generation_tok_s": throughput(log)}
    values = {k: 0.0 for k in ("vram_wait", "scheduler_queue", "gpu_inference", "pp_transfer", "kv_migration", "other_communication", "residual")}
    for r in rows:
        total = float(r["e2e_ttft_ns"])
        wait = float(r.get("router_capacity_wait_ns") or 0)
        queue = max(0.0, float(r.get("queueing_before_ttft_ns") or 0) - wait)
        gpu = float(r.get("gpu_inference_ns") or 0)
        pp = float(r.get("pp_transfer_ns") or 0)
        kv = float(r.get("kv_migration_latency_ns") or 0)
        comm = max(0.0, float(r.get("communication_latency_ns") or 0) - kv)
        parts = {"vram_wait": wait, "scheduler_queue": queue, "gpu_inference": gpu, "pp_transfer": pp, "kv_migration": kv, "other_communication": comm}
        parts["residual"] = max(0.0, total - sum(parts.values()))
        for k, v in parts.items():
            values[k] += v / len(rows) / 1e6
    d.update({"ttft_" + k + "_mean_ms": v for k, v in values.items()})
    d["cpu_kv_load_bytes"] = sum(int(float(r.get("cpu_kv_load_bytes") or 0)) for r in rows)
    d["request_swap_outs"] = sum(int(float(r.get("swap_out_count") or 0)) for r in rows)
    d["request_swap_out_bytes"] = sum(int(float(r.get("swap_out_bytes") or 0)) for r in rows)
    d["request_swap_in_bytes"] = sum(int(float(r.get("swap_in_bytes") or 0)) for r in rows)
    totals_path = path.parent / "kv_offload.json"
    totals = json.loads(totals_path.read_text())["totals"] if totals_path.exists() else {
        "preemptions": d["request_swap_outs"], "swap_outs": d["request_swap_outs"], "swap_ins": 0,
        "swap_out_bytes": d["request_swap_out_bytes"], "swap_in_bytes": d["request_swap_in_bytes"],
        "recompute_preemptions": 0, "recomputed_tokens": 0,
        "peak_npu_used_bytes_max": 0, "peak_cpu_used_bytes_max": 0,
    }
    for k in ("preemptions", "swap_outs", "swap_ins", "swap_out_bytes", "swap_in_bytes", "recompute_preemptions", "recomputed_tokens", "peak_npu_used_bytes_max", "peak_cpu_used_bytes_max"):
        d[k] = totals[k]
    return d

def write_csv(path, rows):
    fields = list(rows[0])
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

def main():
    new = {m: summarize(m, RESULTS / "seed1" / m / "requests.csv", RESULTS / "seed1" / m / "run.log") for m in METHODS}
    old = {m: summarize(m, OLD / "results" / "seed1" / b / "requests.csv", OLD / "logs" / "seed1" / f"{b}.log", True) for m, b in BASELINE.items()}
    write_csv(ANALYSIS / "step04_summary.csv", [new[m] for m in METHODS])
    comp = []
    for method, baseline in BASELINE.items():
        for metric in ("ttft_mean_ms", "ttft_p95_ms", "ttft_p99_ms", "tbt_mean_ms", "tbt_p95_ms", "tbt_p99_ms", "generation_tok_s"):
            a, b = new[method][metric], old[method][metric]
            comp.append({"method": method, "metric": metric, "old": b, "step04": a, "delta": a-b, "delta_percent": 100*(a-b)/b if b else math.nan})
    write_csv(ANALYSIS / "step04_vs_existing6_seed1.csv", comp)
    # Full old/new method comparison. Only six methods have an old run.
    labels = [m.replace("_", "\n") for m in METHODS]
    x = np.arange(len(METHODS)); width = .37
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), constrained_layout=True)
    specs = [("ttft_p95_ms", "P95 TTFT (ms)"), ("tbt_p95_ms", "P95 TBT (ms)"), ("generation_tok_s", "Generation throughput (tok/s)")]
    for ax, (key, title) in zip(axes.flat[:3], specs):
        nv = [new[m][key] for m in METHODS]
        ov = [old[m][key] if m in old else np.nan for m in METHODS]
        ax.bar(x-width/2, ov, width, label="Existing", color="#9aa0a6")
        ax.bar(x+width/2, nv, width, label="STEP 04", color="#3977a8")
        ax.set_title(title); ax.set_xticks(x, labels, fontsize=8); ax.grid(axis="y", alpha=.25); ax.set_axisbelow(True)
    axes.flat[0].legend(frameon=False)
    ax = axes.flat[3]
    stack_keys = ["ttft_vram_wait_mean_ms", "ttft_scheduler_queue_mean_ms", "ttft_gpu_inference_mean_ms", "ttft_pp_transfer_mean_ms", "ttft_kv_migration_mean_ms", "ttft_other_communication_mean_ms", "ttft_residual_mean_ms"]
    stack_labels = ["VRAM wait", "Scheduler queue", "GPU inference", "PP transfer", "KV migration", "Other communication", "Residual"]
    stack_colors = ["#31866f", "#4f83c2", "#c74b3a", "#75a8d7", "#8a5ca8", "#8a8178", "#e79b37"]
    bottoms = np.zeros(len(METHODS))
    for key, label, color in zip(stack_keys, stack_labels, stack_colors):
        vals = [new[m][key] for m in METHODS]
        ax.bar(x, vals, bottom=bottoms, label=label, color=color)
        bottoms += vals
    ax.set_title("Mean TTFT breakdown (ms)"); ax.set_xticks(x, labels, fontsize=8); ax.grid(axis="y", alpha=.25); ax.set_axisbelow(True); ax.legend(fontsize=7, frameon=False)
    fig.suptitle("Peak 6x, seed 1, 600 requests", fontsize=15)
    fig.savefig(FIGURES / "step04_eight_methods.png", dpi=180, bbox_inches="tight")
    fig.savefig(FIGURES / "step04_eight_methods.pdf", bbox_inches="tight")
    # Transfer and swap report table is separately explicit to avoid implying zero is missing.
    transfer = [{"method": m, **{k: new[m][k] for k in ("cpu_kv_load_bytes", "swap_outs", "swap_ins", "swap_out_bytes", "swap_in_bytes", "recompute_preemptions", "recomputed_tokens", "peak_npu_used_bytes_max", "peak_cpu_used_bytes_max")}} for m in METHODS]
    write_csv(ANALYSIS / "step04_transfer_swap.csv", transfer)
    print(ANALYSIS)
    print(FIGURES)

if __name__ == "__main__":
    main()
