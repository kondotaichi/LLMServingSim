#!/usr/bin/env python3
"""Run STEP 02C's four capacity points for one method."""
import argparse, json, subprocess
import os
from pathlib import Path

HERE=Path(__file__).resolve().parents[1]
STEP=HERE.parent
ROOT=next(p for p in HERE.parents if (p/"serving").is_dir())
CFG=json.loads((HERE/"configs/conditions.json").read_text())
BASE=STEP/"configs/pp1_bf16.json"

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--method",choices=["gpu_only_recompute","active_swap"],required=True)
    ap.add_argument("--capacity",type=int,choices=CFG["capacity_blocks"])
    ap.add_argument("--output-root",type=Path,default=HERE/"results")
    a=ap.parse_args()
    base=json.loads(BASE.read_text())
    for blocks in ([a.capacity] if a.capacity else CFG["capacity_blocks"]):
        c=json.loads(json.dumps(base))
        c["nodes"][0]["instances"][0]["npu_mem"]["mem_size"]=(CFG["weight_bytes_per_rank"]+blocks*CFG["kv_bytes_per_block"])/2**30
        c["nodes"][0]["cpu_mem"]["mem_bw"]=CFG["bandwidth_gbps"]
        c["nodes"][0]["cpu_mem"]["mem_latency"]=CFG["fixed_latency_ns"]
        out=HERE/"configs/generated"/f"kv{blocks}.json"
        out.parent.mkdir(parents=True,exist_ok=True)
        out.write_text(json.dumps(c,indent=2)+"\n")
        dest=a.output_root/a.method/f"kv{blocks}"
        dest.mkdir(parents=True,exist_ok=True)
        command=["python3","-m","serving","--cluster-config",str(out.relative_to(ROOT)),
          "--dataset",str((STEP/"configs/decode_growth.jsonl").relative_to(ROOT)),
          "--num-reqs","4","--request-routing-policy","RR","--max-num-seqs","4",
          "--max-num-batched-tokens","64","--block-size","16","--dtype","bfloat16",
          "--kv-cache-dtype","auto","--enable-chunked-prefill","--enable-prefix-caching",
          "--kv-transfer-accounting","physical","--no-cleanup-inputs","--inputs-root",str((dest/"inputs").resolve()),
          "--output",str((dest/"requests.csv").resolve()),"--kv-offload-summary-output",str((dest/"kv_offload.json").resolve()),
          "--log-level","WARNING"]
        if a.method=="active_swap": command += ["--cpu-kv-swap"]
        (dest/"command.txt").write_text(" ".join(command)+"\n")
        with (dest/"run.log").open("w") as f:
            env=dict(os.environ,TEMPORARILY_DISABLE_PROTOBUF_VERSION_CHECK="true")
            if a.method == "active_swap" and blocks == 20:
                env["KV_OWNER_TRACE_REQUEST_ID"] = "3"
                env["KV_OWNER_TRACE_PATH"] = str((dest/"ownership_trace.jsonl").resolve())
            r=subprocess.run(command,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,env=env)
        (dest/"exit_code.txt").write_text(str(r.returncode)+"\n")
        if r.returncode: return r.returncode
    return 0
if __name__=="__main__": raise SystemExit(main())
