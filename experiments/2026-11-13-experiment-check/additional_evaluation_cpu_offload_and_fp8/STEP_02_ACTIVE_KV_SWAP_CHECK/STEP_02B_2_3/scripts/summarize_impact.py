#!/usr/bin/env python3
"""Write paired 02B-3 impact metrics for the three completed seed-1 methods."""

import ast
import csv
import json
from pathlib import Path
import statistics

import compare_representatives as compare


METHODS = ("pp_only", "kv_redirect_only", "kv_redirect_pp")
OUTPUT = compare.HERE / "results/representative_comparison"


def metrics(rows, gpu_rows, log, summary_path=None):
    ttft = [compare.number(row, "e2e_ttft_ns") / 1e6 for row in rows]
    tpot = [compare.number(row, "TPOT") / 1e6 for row in rows]
    intervals = []
    for row in rows:
        value = row.get("ITL", "")
        if value:
            intervals.extend(float(item) / 1e6 for item in ast.literal_eval(value))
    summary = json.loads(summary_path.read_text()) if summary_path and summary_path.exists() else None
    totals = summary.get("totals", {}) if summary else {}
    return {
        "mean_ttft_ms": statistics.mean(ttft),
        "p50_ttft_ms": compare.percentile(ttft, 0.50),
        "p95_ttft_ms": compare.percentile(ttft, 0.95),
        "p99_ttft_ms": compare.percentile(ttft, 0.99),
        "mean_tpot_ms": statistics.mean(tpot),
        "p99_tbt_ms": compare.percentile(intervals, 0.99),
        "ttft_2s_slo_pct": sum(value <= 2000 for value in ttft) * 100 / len(ttft),
        "sampled_max_npu_used_mib": compare.sampled_peak_mb(log),
        "true_peak_npu_used_bytes": totals.get("peak_npu_used_bytes_max"),
        "max_concurrent_running_requests": max(
            compare.number(row, "max_running_requests") for row in gpu_rows),
        "kv_migration_records": sum(compare.number(row, "kv_migration_bytes") > 0 for row in rows),
        "kv_migration_positive_latency_records": sum(
            compare.number(row, "kv_migration_latency_ns") > 0 for row in rows),
        "kv_migration_bytes": sum(compare.number(row, "kv_migration_bytes") for row in rows),
        "prefix_hit_tokens": compare.prefix_hit_tokens_from_log(log),
        "prefix_evicted_tokens": totals.get("npu_evicted_tokens"),
        "prefix_evict_calls": totals.get("npu_evict_calls"),
        "preemptions": sum(compare.number(row, "preempt_count") for row in rows),
    }


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    table = []
    for method in METHODS:
        before = compare.BASE / "results/seed1" / method
        after = compare.AFTER / method
        old = metrics(compare.read_rows(before / "requests.csv"),
                      compare.read_rows(before / "gpus.csv"),
                      compare.BASE / "logs/seed1" / f"{method}.log")
        new = metrics(compare.read_rows(after / "requests.csv"),
                      compare.read_rows(after / "gpus.csv"),
                      after / "run.log", after / "kv_summary.json")
        for name, old_value in old.items():
            new_value = new[name]
            absolute = new_value - old_value if old_value is not None and new_value is not None else None
            percent = absolute / old_value * 100 if absolute is not None and old_value else None
            table.append({"method": method, "metric": name, "before": old_value,
                          "after": new_value, "delta": absolute, "change_pct": percent})
    with (OUTPUT / "impact_metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    (OUTPUT / "impact_metrics.json").write_text(json.dumps(table, indent=2) + "\n")
    lines = ["# STEP 02B-3: seed 1代表3手法の修正前後比較", "",
             "TTFT/TPOT/TBTはms。p99 TBTは全requestのITLサンプルを合算した99パーセンタイル。",
             "GPU使用量は1秒間隔のログ観測ピークMiB。修正前の真のピークとeviction件数は未記録。",
             "変化率は `(修正後 - 修正前) / 修正前 × 100`。基準値0または未記録の場合は算出しない。",
             "`kv_migration_records` はrequest CSVの転送payloadが正の件数、`kv_migration_positive_latency_records` は転送遅延が正の件数。local条件でもpayloadは記録されるため、両方を併記する。", ""]
    for method in METHODS:
        lines.extend([f"## {method}", "", "| 指標 | 修正前 | 修正後 | 差分 | 変化率 |",
                      "|---|---:|---:|---:|---:|"])
        for row in (entry for entry in table if entry["method"] == method):
            def fmt(value):
                if value is None:
                    return "—"
                if isinstance(value, float) and not value.is_integer():
                    return f"{value:,.3f}"
                return f"{value:,.0f}"
            percent = "—" if row["change_pct"] is None else f"{row['change_pct']:+.2f}%"
            lines.append(f"| `{row['metric']}` | {fmt(row['before'])} | {fmt(row['after'])} "
                         f"| {fmt(row['delta'])} | {percent} |")
        lines.append("")
    (OUTPUT / "impact_metrics.md").write_text("\n".join(lines) + "\n")
    print(OUTPUT / "impact_metrics.csv")


if __name__ == "__main__":
    main()
