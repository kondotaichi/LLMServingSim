#!/usr/bin/env python3
"""Measure explicit CPU/GPU copies on one GH200, not unified-memory access."""
import argparse
import csv
import json
import os
import platform
import statistics
import time
from pathlib import Path

import torch


def measure(n, pinned, mode, warmup, repeats):
    a = torch.empty(n, dtype=torch.uint8, pin_memory=pinned)
    b = torch.empty(n, dtype=torch.uint8, pin_memory=pinned)
    a.fill_(37)
    b.zero_()
    x = torch.empty(n, dtype=torch.uint8, device="cuda")
    y = torch.full((n,), 19, dtype=torch.uint8, device="cuda")
    h2d, d2h = torch.cuda.Stream(), torch.cuda.Stream()
    torch.cuda.synchronize()
    rows = []
    for i in range(-warmup, repeats):
        start = time.perf_counter_ns()
        if mode in ("h2d", "duplex"):
            with torch.cuda.stream(h2d):
                x.copy_(a, non_blocking=True)
        if mode in ("d2h", "duplex"):
            with torch.cuda.stream(d2h):
                b.copy_(y, non_blocking=True)
        if mode in ("h2d", "duplex"):
            h2d.synchronize()
        if mode in ("d2h", "duplex"):
            d2h.synchronize()
        elapsed = time.perf_counter_ns() - start
        if i >= 0:
            rows.append((n, "pinned" if pinned else "pageable", mode, i, elapsed))
    if mode in ("h2d", "duplex"):
        assert x[0].item() == 37 and x[-1].item() == 37
    if mode in ("d2h", "duplex"):
        assert b[0].item() == 19 and b[-1].item() == 19
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--sizes", default="4096,16384,65536,262144,1048576,4194304,16777216,67108864,134217728,268435456,536870912,1073741824")
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--repeats", type=int, default=30)
    p.add_argument("--memory", choices=["pinned", "pageable", "both"], default="both")
    args = p.parse_args()
    assert args.repeats >= 2 and args.warmup >= 1
    sizes = sorted(set(map(int, args.sizes.split(","))))
    assert sizes and min(sizes) > 0
    args.output.mkdir(parents=True, exist_ok=False)
    props = torch.cuda.get_device_properties(0)
    meta = dict(gpu=props.name, gpu_bytes=props.total_memory, torch=torch.__version__,
                cuda=torch.version.cuda, host=platform.node(), platform=platform.platform(),
                job=os.getenv("PBS_JOBID"), sizes_bytes=sizes, repeats=args.repeats,
                warmup=args.warmup, timing="host wall clock including copy submission and synchronization",
                memory=args.memory, workload="idle explicit copies, separate buffers/streams for duplex")
    (args.output / "meta.json").write_text(json.dumps(meta, indent=2))
    with (args.output / "samples.csv").open("w", newline="") as raw:
        writer = csv.writer(raw)
        writer.writerow(["size_bytes", "host_memory", "direction", "repeat", "time_ns"])
        for pinned in ([True, False] if args.memory == "both" else [args.memory == "pinned"]):
            for n in sizes:
                for mode in ("h2d", "d2h", "duplex"):
                    rows = measure(n, pinned, mode, args.warmup, args.repeats)
                    writer.writerows(rows)
                    raw.flush()
                    print(n, pinned, mode, statistics.median(r[-1] for r in rows), flush=True)


if __name__ == "__main__":
    main()
