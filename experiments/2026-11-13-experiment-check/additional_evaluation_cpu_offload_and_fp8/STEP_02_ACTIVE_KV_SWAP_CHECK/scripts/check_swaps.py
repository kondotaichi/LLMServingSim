#!/usr/bin/env python3
"""Check completed per-request CSV for nonzero active swaps; not a correctness proof."""
import argparse
import csv
import json
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("csv", type=Path)
p.add_argument("--expected-requests", required=True, type=int)
p.add_argument("--expect", choices=["swap", "no-swap"], required=True)
args = p.parse_args()
with args.csv.open() as f:
    reader = csv.DictReader(f)
    required = ["preempt_count", "swap_out_count", "swap_out_bytes", "swap_in_bytes"]
    if not set(required).issubset(reader.fieldnames or []):
        raise SystemExit("Missing active-swap columns: " + str(set(required) - set(reader.fieldnames or [])))
    rows = list(reader)
if len(rows) != args.expected_requests:
    raise SystemExit(f"Expected {args.expected_requests} completed requests, got {len(rows)}")
totals = {k: sum(int(r[k]) for r in rows) for k in required}
if any(int(r[k]) < 0 for r in rows for k in required):
    raise SystemExit("Negative counters")
print(json.dumps({"completed_requests": len(rows), **totals}, indent=2))
if args.expect == "swap":
    if not all(totals[k] > 0 for k in required):
        raise SystemExit("Active swap and nonzero restore not demonstrated")
else:
    if any(totals[k] for k in required[1:]):
        raise SystemExit("Unexpected active swap")
print("PASS: aggregate counters only; event ordering, memory and charge need additional tests.")
