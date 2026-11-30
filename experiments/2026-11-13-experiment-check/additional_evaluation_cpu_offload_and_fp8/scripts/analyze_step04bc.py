#!/usr/bin/env python3
"""Check completion and expose transfer/hit counters before interpreting latency."""
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path
from common import BASE
from run_step04bc import METHODS, FOLDERS
from summarize import write

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--step", choices=("b","c","both"), default="both")
    p.add_argument("--multiplier", type=float, choices=(1.5,2.0), default=1.5)
    a=p.parse_args()
    for step in ("b","c"):
        if a.step not in (step,"both"): continue
        root=BASE/FOLDERS[step]/("results_factor2" if step=="b" and a.multiplier==2 else "results")
        subprocess.run([sys.executable,str(BASE/"scripts/summarize.py"),str(root),"--expected","2","--requests","600"],check=True)
        with (root/"summary.csv").open() as f: rows=list(csv.DictReader(f))
        by_method={}
        for row in rows:
            dest=root/row["group"]/row["method"]
            summary=json.loads((dest/"kv_offload.json").read_text())
            totals=summary["totals"]
            config=json.loads((dest/"cluster.json").read_text())
            # All GPUs in this PP1 experiment use the same physical limit.
            gpu_limit = min(round(i["npu_mem"]["mem_size"] * 1024**3) for node in config["nodes"] for i in node["instances"])
            cpu_limit = min(round(node["cpu_mem"]["mem_size"] * 1024**3) for node in config["nodes"])
            if totals["peak_npu_used_bytes_max"] > gpu_limit or totals["peak_cpu_used_bytes_max"] > cpu_limit:
                raise RuntimeError(f"Capacity exceeded: {dest}")
            row["gpu_limit_bytes"]=gpu_limit
            row["cpu_limit_bytes"]=cpu_limit
            for key in ("gpu_hit_tokens","cpu_hit_tokens","prefill_requested_tokens","cpu_tier_seeded_tokens",
                        "prefix_load_bytes","prefix_store_bytes","h2d_bytes","d2h_bytes",
                        "h2d_transfers","d2h_blocking_transfers","d2h_async_transfers","npu_evicted_tokens"):
                row[key]=totals[key]
            row["total_hit_tokens"]=totals["gpu_hit_tokens"]+totals["cpu_hit_tokens"]
            by_method[row["method"]]=totals
        expected={m for m,s in METHODS.items() if s==step}
        if set(by_method)!=expected: raise RuntimeError(f"Unexpected methods: {set(by_method)}")
        write(root/"summary_with_transfer.csv",rows)
        if step=="b":
            no=by_method["local_relaxed_recompute"]
            yes=by_method["local_relaxed_swap"]
            checks={"recompute_control_no_swap":no["swap_outs"]==no["swap_ins"]==0,
                    "active_swap_out":yes["swap_outs"]>0 and yes["swap_out_bytes"]>0,
                    "active_swap_in":yes["swap_ins"]>0 and yes["swap_in_bytes"]>0,
                    "no_prefix_offload":all(x["prefix_load_bytes"]==x["prefix_store_bytes"]==0 for x in (no,yes))}
        else:
            no=by_method["local_gpu_seed"]; yes=by_method["local_cpu_seed"]
            checks={"gpu_seed_no_cpu_load":no["prefix_load_bytes"]==0,
                    "cpu_seed_supplied":yes["cpu_tier_seeded_tokens"]>0,
                    "cpu_seed_read":yes["prefix_load_bytes"]>0 and yes["cpu_hit_tokens"]>0,
                    "no_swap_or_writeback":all(x["swap_outs"]==x["swap_ins"]==x["prefix_store_bytes"]==0 for x in (no,yes))}
        report={"checks":checks,"mechanism_observed":all(checks.values()),
                "note":"PASS refers to mechanism counters and completion only; compare hit totals, memory limits, and workload provenance before causal claims."}
        (root/"mechanism_gate.json").write_text(json.dumps(report,indent=2)+"\n")
        print(root/"summary_with_transfer.csv",json.dumps(report),flush=True)
        if not report["mechanism_observed"]: print("Mechanism not established; do not interpret as zero performance effect.",flush=True)

if __name__=="__main__":
    main()
