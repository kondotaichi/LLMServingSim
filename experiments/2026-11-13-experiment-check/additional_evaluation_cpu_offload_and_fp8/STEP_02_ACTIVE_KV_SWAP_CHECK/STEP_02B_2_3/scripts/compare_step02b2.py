#!/usr/bin/env python3
"""Compare the isolated 02B-2 representative reruns with 02B-3 outputs."""

import csv
import json
from pathlib import Path

import compare_representatives as compare
import summarize_impact as impact


HERE = Path(__file__).resolve().parents[1]
BEFORE = HERE / "results/representative_after_fix"
BEFORE_LOCAL = HERE / "results/pp1_stall_before_recompute/local_only"
AFTER = HERE / "results/step02b2_after"
OUTPUT = HERE / "results/step02b2_comparison"
METHODS = ("local_only", "pp_only", "kv_redirect_only", "kv_redirect_pp")


def metric_set(directory):
    return impact.metrics(
        compare.read_rows(directory / "requests.csv"),
        compare.read_rows(directory / "gpus.csv"),
        directory / "run.log",
        directory / "kv_summary.json",
    )


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows = []
    completion = {}
    for method in METHODS:
        previous = BEFORE_LOCAL if method == "local_only" else BEFORE / method
        current = AFTER / method
        if not (current / "requests.csv").exists():
            completion[method] = "incomplete"
            continue
        before_rows = compare.read_rows(previous / "requests.csv")
        after_rows = compare.read_rows(current / "requests.csv")
        before_by_id = {row["request id"]: row for row in before_rows}
        after_by_id = {row["request id"]: row for row in after_rows}
        common_ids = set(before_by_id) & set(after_by_id)
        completion[method] = {
            "before": len(before_rows),
            "after": len(after_rows),
            "same_request_ids": set(before_by_id) == set(after_by_id),
            "changed_routing_requests": sum(
                before_by_id[key].get("gpu_id") != after_by_id[key].get("gpu_id")
                for key in common_ids),
            "changed_first_batch_size_requests": sum(
                before_by_id[key].get("scheduler_batch_num_seqs") !=
                after_by_id[key].get("scheduler_batch_num_seqs")
                for key in common_ids),
            "recompute_count": sum(int(row.get("recompute_count", 0))
                                   for row in after_rows),
        }
        old = metric_set(previous)
        new = metric_set(current)
        for metric, before in old.items():
            after = new[metric]
            delta = after - before if before is not None and after is not None else None
            rows.append({
                "method": method, "metric": metric, "before": before,
                "after": after, "delta": delta,
                "change_pct": delta / before * 100 if delta is not None and before else None,
            })
    (OUTPUT / "completion.json").write_text(json.dumps(completion, indent=2) + "\n")
    if rows:
        with (OUTPUT / "metrics.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        (OUTPUT / "metrics.json").write_text(json.dumps(rows, indent=2) + "\n")
        lines = ["# STEP 02B-3 → STEP 02B-2 representative reruns", "",
                 "TTFT, TPOT, TBTはms。GPU使用量はログからの観測ピークMiB。", ""]
        for method in METHODS:
            lines.extend([f"## {method}", "",
                          "| Metric | Before | After | Delta | Change |",
                          "|---|---:|---:|---:|---:|"])
            for row in rows:
                if row["method"] != method:
                    continue
                def fmt(value):
                    if value is None:
                        return "—"
                    return f"{value:,.3f}" if isinstance(value, float) else f"{value:,}"
                percent = (f"{row['change_pct']:+.2f}%"
                           if row["change_pct"] is not None else "—")
                lines.append(
                    f"| `{row['metric']}` | {fmt(row['before'])} | "
                    f"{fmt(row['after'])} | {fmt(row['delta'])} | {percent} |"
                )
            lines.append("")
        (OUTPUT / "metrics.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(completion, indent=2))


if __name__ == "__main__":
    main()
