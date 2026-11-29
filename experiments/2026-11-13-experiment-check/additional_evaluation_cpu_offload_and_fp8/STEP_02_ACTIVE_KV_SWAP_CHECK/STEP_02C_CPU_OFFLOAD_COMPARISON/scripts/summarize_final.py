#!/usr/bin/env python3
"""Summarize the final eight STEP 02C runs and render comparison figures."""
import csv
import json
import math
import re
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
RESULTS = HERE / "results/final"
OUT = HERE / "analysis/final"
FIG = HERE / "figures/final"
METHODS = ("gpu_only_recompute", "active_swap")
CAPACITIES = (16, 20, 24, 28)


def percentile(values, pct):
    if not values:
        return math.nan
    return float(sorted(values)[min(len(values) - 1,
                                    math.ceil(pct * len(values)) - 1)])


def load_run(method, blocks):
    run = RESULTS / method / f"kv{blocks}"
    if (run / "exit_code.txt").read_text().strip() != "0":
        raise RuntimeError(f"run failed: {run}")
    with (run / "requests.csv").open(newline="") as stream:
        requests = list(csv.DictReader(stream))
    ttft = [float(r["TTFT"]) / 1e6 for r in requests if r.get("TTFT")]
    tpot = [float(r["TPOT"]) / 1e6 for r in requests if r.get("TPOT")]
    tbt = []
    for row in requests:
        raw = row.get("ITL", "")
        if raw:
            try:
                values = json.loads(raw)
            except json.JSONDecodeError:
                values = []
            tbt.extend(float(value) / 1e6 for value in values)
    with (run / "kv_offload.json").open() as stream:
        offload = json.load(stream)
    totals = offload.get("totals", {})
    log = (run / "run.log").read_text()
    throughput_match = re.search(r"Total token throughput \(tok/s\):\s+([\d.]+)", log)
    return {
        "method": method,
        "capacity_blocks": blocks,
        "ttft_mean_ms": statistics.mean(ttft),
        "ttft_p50_ms": percentile(ttft, .50),
        "ttft_p95_ms": percentile(ttft, .95),
        "ttft_p99_ms": percentile(ttft, .99),
        "tpot_mean_ms": statistics.mean(tpot),
        "tpot_p95_ms": percentile(tpot, .95),
        "tbt_mean_ms": statistics.mean(tbt),
        "tbt_p50_ms": percentile(tbt, .50),
        "tbt_p95_ms": percentile(tbt, .95),
        "tbt_p99_ms": percentile(tbt, .99),
        "total_token_throughput_tok_s": float(throughput_match.group(1)),
        "preemptions": int(totals.get("preemptions", 0)),
        "swap_outs": int(totals.get("swap_outs", 0)),
        "swap_ins": int(totals.get("swap_ins", 0)),
        "recompute_preemptions": int(totals.get("recompute_preemptions", 0)),
        "recomputed_tokens": int(totals.get("recomputed_tokens", 0)),
        "d2h_bytes": int(totals.get("d2h_bytes", 0)),
        "h2d_bytes": int(totals.get("h2d_bytes", 0)),
        "peak_npu_used_bytes": int(totals.get("peak_npu_used_bytes_max", 0)),
        "peak_cpu_used_bytes": int(totals.get("peak_cpu_used_bytes_max", 0)),
    }


def reproducibility(rows):
    keys = ("ttft_mean_ms", "ttft_p95_ms", "tpot_mean_ms", "tbt_p95_ms",
            "total_token_throughput_tok_s", "preemptions", "swap_outs",
            "swap_ins", "recomputed_tokens", "d2h_bytes", "h2d_bytes")
    comparisons = []
    for method in METHODS:
        base = next(r for r in rows if r["method"] == method and r["capacity_blocks"] == 16)
        repeat_dir = HERE / "results/kv16_repeat" / method / "kv16"
        with (repeat_dir / "requests.csv").open(newline="") as stream:
            requests = list(csv.DictReader(stream))
        with (repeat_dir / "kv_offload.json").open() as stream:
            offload = json.load(stream).get("totals", {})
        repeat_log = (repeat_dir / "run.log").read_text()
        throughput = float(re.search(r"Total token throughput \(tok/s\):\s+([\d.]+)", repeat_log).group(1))
        ttft = [float(r["TTFT"]) / 1e6 for r in requests]
        tpot = [float(r["TPOT"]) / 1e6 for r in requests]
        itl = [float(x) / 1e6 for r in requests for x in json.loads(r["ITL"] or "[]")]
        repeat = {
            "ttft_mean_ms": statistics.mean(ttft), "ttft_p95_ms": percentile(ttft, .95),
            "tpot_mean_ms": statistics.mean(tpot), "tbt_p95_ms": percentile(itl, .95),
            "total_token_throughput_tok_s": throughput,
            "preemptions": int(offload.get("preemptions", 0)),
            "swap_outs": int(offload.get("swap_outs", 0)),
            "swap_ins": int(offload.get("swap_ins", 0)),
            "recomputed_tokens": int(offload.get("recomputed_tokens", 0)),
            "d2h_bytes": int(offload.get("d2h_bytes", 0)),
            "h2d_bytes": int(offload.get("h2d_bytes", 0)),
        }
        delta = {key: repeat[key] - base[key] for key in keys}
        comparisons.append({"method": method, "baseline": base, "repeat": repeat,
                            "delta": delta,
                            "exact_match": all(delta[key] == 0 for key in keys)})
    (OUT / "kv16_reproducibility.json").write_text(json.dumps(comparisons, indent=2) + "\n")


def write_svg(rows):
    width, height = 1200, 900
    panel_w, panel_h = 520, 230
    lefts, tops = (75, 665), (75, 365, 655)
    panels = [
        ("ttft_mean_ms", "Mean TTFT (ms)"),
        ("tbt_p95_ms", "p95 TBT (ms)"),
        ("tpot_mean_ms", "Mean TPOT (ms)"),
        ("total_token_throughput_tok_s", "Total token throughput (tokens/s)"),
        ("swap_outs", "Swap-out count"),
        ("transfer_mib", "CPU transfer volume (MiB)"),
    ]
    methods = (("gpu_only_recompute", "GPU-only + Recompute", "#2878B5"),
               ("active_swap", "Active KV Swap", "#D9534F"))
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
             '<rect width="100%" height="100%" fill="white"/>',
             '<style>text{font-family:Arial,sans-serif;fill:#222}.grid{stroke:#ddd;stroke-width:1}.axis{stroke:#333;stroke-width:1.2}</style>',
             '<text x="600" y="32" text-anchor="middle" font-size="21" font-weight="bold">STEP 02C: GPU-only Recompute vs Active KV Swap</text>']
    for panel_idx, (key, title) in enumerate(panels):
        x0, y0 = lefts[panel_idx % 2], tops[panel_idx // 2]
        x1, y1 = x0 + panel_w, y0 + panel_h
        parts.append(f'<text x="{x0}" y="{y0 - 14}" font-size="16" font-weight="bold">{title}</text>')
        values = []
        for method, _, _ in methods:
            for row in rows:
                if row["method"] == method:
                    value = ((row["d2h_bytes"] + row["h2d_bytes"]) / 2**20
                             if key == "transfer_mib" else row[key])
                    values.append(value)
        vmax = max(values) if values else 1
        vmax = vmax * 1.12 if vmax > 0 else 1
        for step in range(5):
            y = y1 - step * panel_h / 4
            parts.append(f'<line class="grid" x1="{x0}" y1="{y:.1f}" x2="{x1}" y2="{y:.1f}"/>')
            parts.append(f'<text x="{x0 - 9}" y="{y + 4:.1f}" text-anchor="end" font-size="10">{vmax * step / 4:.3g}</text>')
        parts.append(f'<line class="axis" x1="{x0}" y1="{y0}" x2="{x0}" y2="{y1}"/>')
        parts.append(f'<line class="axis" x1="{x0}" y1="{y1}" x2="{x1}" y2="{y1}"/>')
        for i, blocks in enumerate(CAPACITIES):
            x = x0 + i * panel_w / (len(CAPACITIES) - 1)
            parts.append(f'<text x="{x}" y="{y1 + 18}" text-anchor="middle" font-size="11">{blocks}</text>')
        for method, label, color in methods:
            series = [row for row in rows if row["method"] == method]
            coords = []
            for i, row in enumerate(series):
                value = ((row["d2h_bytes"] + row["h2d_bytes"]) / 2**20
                         if key == "transfer_mib" else row[key])
                x = x0 + i * panel_w / (len(CAPACITIES) - 1)
                y = y1 - (value / vmax) * panel_h
                coords.append((x, y))
            point_str = " ".join(f"{x:.1f},{y:.1f}" for x, y in coords)
            parts.append(f'<polyline points="{point_str}" fill="none" stroke="{color}" stroke-width="2.5"/>')
            for x, y in coords:
                parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{color}"/>')
            if panel_idx == 0:
                parts.append(f'<line x1="{x0 + 250}" y1="{y0 + 7 + methods.index((method,label,color))*19}" x2="{x0 + 276}" y2="{y0 + 7 + methods.index((method,label,color))*19}" stroke="{color}" stroke-width="3"/>')
                parts.append(f'<text x="{x0 + 282}" y="{y0 + 11 + methods.index((method,label,color))*19}" font-size="11">{label}</text>')
        parts.append(f'<text x="{(x0+x1)/2}" y="{y1 + 35}" text-anchor="middle" font-size="11">GPU KV capacity (blocks)</text>')
    parts.append('</svg>')
    (FIG / "step02c_comparison.svg").write_text("\n".join(parts) + "\n")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    rows = [load_run(method, blocks) for method in METHODS for blocks in CAPACITIES]
    with (OUT / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    reproducibility(rows)
    write_svg(rows)
    print(OUT / "summary.csv")
    print(OUT / "kv16_reproducibility.json")
    print(FIG / "step02c_comparison.svg")


if __name__ == "__main__":
    main()
