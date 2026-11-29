#!/usr/bin/env python3
"""Compare isolated seed-1 reruns with preserved re-evaluation outputs."""

import csv
import json
from pathlib import Path
import re
import statistics


HERE = Path(__file__).resolve().parents[1]
ROOT = next(parent for parent in HERE.parents if (parent / "serving/core").is_dir())
BASE = ROOT / "experiments/2026-11-13-experiment-check/re-evaluation"
AFTER = HERE / "results/representative_after_fix"
METHODS = ("local_only", "pp_only", "kv_redirect_only", "kv_redirect_pp")
AFTER_OVERRIDES = {"local_only": HERE / "results/pp1_stall_before_recompute/local_only"}
MEMORY_RE = re.compile(r"Each NPU Memory Usage ([0-9.]+) MB")
PREFIX_HIT_RE = re.compile(r"NPU prefix hit prompt tokens:\s+([0-9]+)")


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def number(row, key):
    value = row.get(key, "")
    return float(value) if value not in (None, "") else 0.0


def percentile(values, p):
    if not values:
        return None
    ordered = sorted(values)
    index = (len(ordered) - 1) * p
    lower = int(index)
    return ordered[lower] + (ordered[min(lower + 1, len(ordered) - 1)] - ordered[lower]) * (index - lower)


def sampled_peak_mb(path):
    if not path.exists():
        return None
    matches = [float(value) for value in MEMORY_RE.findall(path.read_text(errors="replace"))]
    return max(matches) if matches else None


def prefix_hit_tokens_from_log(path):
    if not path.exists():
        return None
    matches = PREFIX_HIT_RE.findall(path.read_text(errors="replace"))
    return int(matches[-1]) if matches else None


def metrics(rows, gpu_rows, log, kv_summary=None):
    ttft = [number(row, "e2e_ttft_ns") / 1e6 for row in rows]
    tbt = [number(row, "TPOT") / 1e6 for row in rows]
    migration = sum(number(row, "kv_migration_bytes") for row in rows)
    summary = json.loads(kv_summary.read_text()) if kv_summary and kv_summary.exists() else None
    totals = summary.get("totals", {}) if summary else {}
    return {
        "requests": len(rows),
        "rerouted_requests": sum(int(number(row, "rerouted")) for row in rows),
        "routing_by_gpu": {gpu: sum(row.get("gpu_id") == gpu for row in rows)
                           for gpu in sorted({row.get("gpu_id", "") for row in rows})},
        "sampled_max_npu_used_mb": sampled_peak_mb(log),
        "true_peak_npu_used_bytes_max": totals.get("peak_npu_used_bytes_max"),
        "mean_first_batch_num_seqs": statistics.mean(number(row, "scheduler_batch_num_seqs") for row in rows),
        "completed_batch_count": sum(number(row, "completed_batch_count") for row in gpu_rows),
        "gpu_prefix_hit_tokens": sum(number(row, "gpu_prefix_hit_tokens") for row in rows),
        "npu_prefix_hit_prompt_tokens": prefix_hit_tokens_from_log(log),
        "npu_evicted_tokens": totals.get("npu_evicted_tokens"),
        "npu_evict_calls": totals.get("npu_evict_calls"),
        "kv_migration_payload_bytes": migration,
        "cpu_h2d_bytes": totals.get("h2d_bytes"),
        "cpu_d2h_bytes": totals.get("d2h_bytes"),
        "mean_ttft_ms": statistics.mean(ttft),
        "p95_ttft_ms": percentile(ttft, 0.95),
        "mean_tbt_ms": statistics.mean(tbt),
        "p95_tbt_ms": percentile(tbt, 0.95),
        "ttft_2s_slo_pct": 100 * sum(value <= 2000 for value in ttft) / len(ttft),
    }


def main():
    comparison = {}
    detail = []
    for method in METHODS:
        before_dir = BASE / "results/seed1" / method
        after_dir = AFTER_OVERRIDES.get(method, AFTER / method)
        if not (after_dir / "requests.csv").exists():
            comparison[method] = {"status": "rerun_incomplete"}
            continue
        before = read_rows(before_dir / "requests.csv")
        after = read_rows(after_dir / "requests.csv")
        before_by_id = {row["request id"]: row for row in before}
        after_by_id = {row["request id"]: row for row in after}
        same_ids = set(before_by_id) == set(after_by_id)
        for request_id in sorted(set(before_by_id) & set(after_by_id), key=int):
            old, new = before_by_id[request_id], after_by_id[request_id]
            detail.append({
                "method": method, "request_id": request_id,
                "old_gpu_id": old.get("gpu_id"), "new_gpu_id": new.get("gpu_id"),
                "old_rerouted": old.get("rerouted"), "new_rerouted": new.get("rerouted"),
                "old_first_batch_num_seqs": old.get("scheduler_batch_num_seqs"),
                "new_first_batch_num_seqs": new.get("scheduler_batch_num_seqs"),
                "old_gpu_prefix_hit_tokens": old.get("gpu_prefix_hit_tokens"),
                "new_gpu_prefix_hit_tokens": new.get("gpu_prefix_hit_tokens"),
                "old_kv_migration_bytes": old.get("kv_migration_bytes"),
                "new_kv_migration_bytes": new.get("kv_migration_bytes"),
                "delta_ttft_ms": (number(new, "e2e_ttft_ns") - number(old, "e2e_ttft_ns")) / 1e6,
                "delta_tbt_ms": (number(new, "TPOT") - number(old, "TPOT")) / 1e6,
            })
        old_metrics = metrics(before, read_rows(before_dir / "gpus.csv"),
                              BASE / "logs/seed1" / f"{method}.log")
        new_metrics = metrics(after, read_rows(after_dir / "gpus.csv"),
                              after_dir / "run.log", after_dir / "kv_summary.json")
        delta = {key: new_metrics[key] - value
                 for key, value in old_metrics.items()
                 if isinstance(value, (int, float)) and isinstance(new_metrics.get(key), (int, float))}
        comparison[method] = {"status": "complete" if len(after) == 600 and same_ids else "request_mismatch",
                              "same_request_ids": same_ids, "before": old_metrics,
                              "after": new_metrics, "delta": delta}
    output = HERE / "results/representative_comparison"
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(comparison, indent=2) + "\n")
    if detail:
        with (output / "requests_delta.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(detail[0]))
            writer.writeheader()
            writer.writerows(detail)
    print(json.dumps({method: entry["status"] for method, entry in comparison.items()}, indent=2))
    return 0 if all(entry["status"] == "complete" for entry in comparison.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
