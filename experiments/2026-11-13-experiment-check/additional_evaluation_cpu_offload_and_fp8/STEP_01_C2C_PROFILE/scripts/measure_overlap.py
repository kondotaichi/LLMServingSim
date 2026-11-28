#!/usr/bin/env python3
"""Explicit pinned copies and synthetic GPU compute contention on GH200."""
import argparse
import csv
import json
import os
import platform
import statistics
import time
from collections import defaultdict
from pathlib import Path

import torch


def trial(host, gpu, direction, copies, compute, ops, mode, streams, events):
    cs, gs = streams
    anchor, cb, ce, gb, ge = events
    torch.cuda.synchronize()
    start = time.perf_counter_ns()
    anchor.record()
    if mode != "copy":
        gs.wait_event(anchor)
        with torch.cuda.stream(gs):
            gb.record()
            for _ in range(ops):
                torch.mm(*compute[:2], out=compute[2])
            ge.record()
    if mode != "compute":
        cs.wait_event(anchor)
        with torch.cuda.stream(cs):
            cb.record()
            for _ in range(copies):
                if direction == "h2d":
                    gpu.copy_(host, non_blocking=True)
                else:
                    host.copy_(gpu, non_blocking=True)
            ce.record()
    torch.cuda.synchronize()
    wall = time.perf_counter_ns() - start
    copy_ns = cb.elapsed_time(ce) * 1e6 if mode != "compute" else None
    compute_ns = gb.elapsed_time(ge) * 1e6 if mode != "copy" else None
    overlap = None
    if mode == "both":
        c0, c1 = anchor.elapsed_time(cb), anchor.elapsed_time(ce)
        g0, g1 = anchor.elapsed_time(gb), anchor.elapsed_time(ge)
        overlap = max(0, min(c1, g1) - max(c0, g0)) * 1e6
    return wall, copy_ns, compute_ns, overlap


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--sizes", default="4096,65536,1048576,4194304,16777216,67108864,134217728,536870912,1073741824")
    p.add_argument("--repeats", type=int, default=20)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--copies", type=int, default=8)
    p.add_argument("--ops", type=int, default=16)
    args = p.parse_args()
    assert args.repeats > 1 and args.warmup > 0 and args.copies > 0 and args.ops > 0
    sizes = sorted(set(map(int, args.sizes.split(","))))
    assert sizes and min(sizes) > 0
    args.output.mkdir(parents=True, exist_ok=False)
    props = torch.cuda.get_device_properties(0)
    meta = dict(gpu=props.name, gpu_bytes=props.total_memory, torch=torch.__version__,
                cuda=torch.version.cuda, job=os.getenv("PBS_JOBID"), host=platform.node(),
                sizes_bytes=sizes, warmup=args.warmup, repeats=args.repeats,
                copies=args.copies, ops=args.ops, dtype="bfloat16",
                compute_shapes={"prefill_like": [1024,8192,8192], "decode_like": [16,8192,8192]},
                note="Synthetic GEMMs, not actual vLLM prefill/decode; CUDA events measure stream intervals, including potential enqueue gaps.")
    (args.output / "meta.json").write_text(json.dumps(meta, indent=2))
    streams = (torch.cuda.Stream(), torch.cuda.Stream())
    events = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
    w = torch.randn((8192, 8192), dtype=torch.bfloat16, device="cuda")
    fields = ["workload", "direction", "size_bytes", "copies", "mode", "repeat",
              "wall_ns", "copy_event_ns", "compute_event_ns", "stream_overlap_ns"]
    groups = defaultdict(list)
    with (args.output / "samples.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        def run(workload, direction, size, copies, mode, host, gpu, compute):
            for i in range(-args.warmup, args.repeats):
                vals = trial(host, gpu, direction, copies, compute, args.ops, mode, streams, events)
                if i >= 0:
                    row = dict(zip(fields, [workload, direction, size, copies, mode, i, *vals]))
                    writer.writerow(row)
                    groups[(workload, direction, size, copies, mode)].append(vals)
            f.flush()
        for m, workload in [(1024,"prefill_like"), (16,"decode_like")]:
            a = torch.randn((m,8192), dtype=torch.bfloat16, device="cuda")
            out = torch.empty((m,8192), dtype=torch.bfloat16, device="cuda")
            compute = (a,w,out)
            run(workload,"none",0,0,"compute",None,None,compute)
            for size in sizes:
                host = torch.full((size,), 37, dtype=torch.uint8).pin_memory()
                gpu = torch.full((size,), 19, dtype=torch.uint8, device="cuda")
                for direction in ("h2d","d2h"):
                    host.fill_(37)
                    gpu.fill_(19)
                    torch.cuda.synchronize()
                    run(workload,direction,size,1,"copy",host,gpu,compute)
                    run(workload,direction,size,args.copies,"copy",host,gpu,compute)
                    if direction == "h2d":
                        assert gpu[0].item() == 37 and gpu[-1].item() == 37
                    else:
                        assert host[0].item() == 19 and host[-1].item() == 19
                    run(workload,direction,size,args.copies,"both",host,gpu,compute)
                del host, gpu
            del a, out, compute
    def med(rows, i):
        values=[r[i] for r in rows if r[i] is not None]
        return statistics.median(values) if values else None
    def p95(rows, i):
        values=sorted(r[i] for r in rows if r[i] is not None)
        if not values:
            return None
        pos=(len(values)-1)*0.95
        lo=int(pos)
        return values[lo]+(values[min(lo+1,len(values)-1)]-values[lo])*(pos-lo)
    with (args.output/"summary.csv").open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["workload","direction","size_bytes","copies","mode","samples",
                         "wall_p50_ns","wall_p95_ns","copy_event_p50_ns","copy_event_p95_ns",
                         "compute_event_p50_ns","compute_event_p95_ns","overlap_p50_ns",
                         "copy_GB_s","copy_slowdown","compute_slowdown"])
        for key, rows in sorted(groups.items()):
            workload,direction,size,copies,mode=key
            wall,copy,comp,overlap=[med(rows,i) for i in range(4)]
            cb=groups.get((workload,direction,size,copies,"copy"))
            gb=groups[(workload,"none",0,0,"compute")]
            writer.writerow([*key,len(rows),wall,p95(rows,0),copy,p95(rows,1),comp,p95(rows,2),overlap,
                             size*copies/copy if copy else None,
                             copy/med(cb,1) if mode=="both" and cb and copy else None,
                             comp/med(gb,2) if mode=="both" and comp else None])
    print("Completed:", args.output)


if __name__ == "__main__":
    main()
