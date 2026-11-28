"""Summarize Q11 CPU-offload runs: TTFT/TPOT/E2E/throughput plus KV offload counters.

Usage: python3 summarize.py <run_dir> [<run_dir> ...]
Each run_dir holds requests.csv and (optionally) kv_offload.json.
"""
import csv
import json
import os
import sys

SLO_NS = 2_000_000_000


def _pct(values, q):
    if not values:
        return float("nan")
    values = sorted(values)
    idx = min(len(values) - 1, max(0, int(round(q * (len(values) - 1)))))
    return values[idx]


def summarize(run_dir):
    with open(os.path.join(run_dir, "requests.csv")) as f:
        rows = list(csv.DictReader(f))
    ttft = [int(r["e2e_ttft_ns"]) for r in rows]
    tpot = [float(r["TPOT"]) for r in rows if float(r["TPOT"]) > 0]
    e2e = [int(r["request_completion_latency_ns"]) for r in rows]
    out_tokens = sum(int(r["output"]) for r in rows)
    start = min(int(r["arrival"]) for r in rows)
    end = max(int(r["end_time"]) for r in rows)
    out = {
        "run": os.path.basename(run_dir.rstrip("/")),
        "n": len(rows),
        "ttft_mean_ms": sum(ttft) / len(ttft) / 1e6,
        "ttft_p95_ms": _pct(ttft, 0.95) / 1e6,
        "ttft_p99_ms": _pct(ttft, 0.99) / 1e6,
        "ttft_max_ms": max(ttft) / 1e6,
        "slo2s_pct": 100.0 * sum(1 for t in ttft if t <= SLO_NS) / len(ttft),
        "tpot_mean_ms": (sum(tpot) / len(tpot) / 1e6) if tpot else float("nan"),
        "e2e_mean_ms": sum(e2e) / len(e2e) / 1e6,
        "throughput_tok_s": out_tokens / ((end - start) / 1e9),
    }
    if "cpu_prefix_hit_tokens" in rows[0]:
        out["cpu_hit_tokens"] = sum(int(r["cpu_prefix_hit_tokens"]) for r in rows)
        out["gpu_hit_tokens"] = sum(int(r["gpu_prefix_hit_tokens"]) for r in rows)
        out["preempted_reqs"] = sum(1 for r in rows if int(r["preempt_count"]) > 0)
    summary_path = os.path.join(run_dir, "kv_offload.json")
    if os.path.exists(summary_path):
        with open(summary_path) as f:
            totals = json.load(f)["totals"]
        out.update({
            "preemptions": totals["preemptions"],
            "swap_outs": totals["swap_outs"],
            "swap_fallbacks": totals["swap_fallbacks"],
            "h2d_GB": totals["h2d_bytes"] / 1e9,
            "d2h_GB": totals["d2h_bytes"] / 1e9,
            "h2d_est_ms": totals["h2d_est_ns"] / 1e6,
            "d2h_est_ms": totals["d2h_est_ns"] / 1e6,
            "gpu_evicted_tok": totals["npu_evicted_tokens"],
            "cpu_evicted_tok": totals["cpu_evicted_tokens"],
            "cpu_hit_rate_pct": totals["cpu_hit_rate_pct"],
            "peak_hbm_GB": totals["peak_npu_used_bytes_max"] / 1e9,
            "peak_cpu_GB": totals["peak_cpu_used_bytes_max"] / 1e9,
        })
    return out


def main():
    results = [summarize(d) for d in sys.argv[1:]]
    keys = []
    for r in results:
        for k in r:
            if k not in keys:
                keys.append(k)
    writer = csv.writer(sys.stdout)
    writer.writerow(keys)
    for r in results:
        writer.writerow([
            f"{r[k]:.2f}" if isinstance(r.get(k), float) else r.get(k, "")
            for k in keys
        ])


if __name__ == "__main__":
    main()
