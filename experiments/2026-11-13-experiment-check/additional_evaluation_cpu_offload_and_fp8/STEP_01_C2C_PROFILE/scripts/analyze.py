#!/usr/bin/env python3
"""Summarize copy samples and fit a single-direction linear transfer model."""
import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path


def quantile(values, q):
    v = sorted(values)
    i = (len(v)-1)*q
    lo, hi = math.floor(i), math.ceil(i)
    return v[lo] + (v[hi]-v[lo])*(i-lo)


def fit(points):
    xs, ys = zip(*points)
    xm, ym = statistics.mean(xs), statistics.mean(ys)
    slope = sum((x-xm)*(y-ym) for x,y in points)/sum((x-xm)**2 for x in xs)
    intercept = ym - slope*xm
    if slope <= 0:
        return {"valid": False, "reason": "nonpositive slope"}
    # Nonnegative least squares with one intercept and one slope.
    if intercept < 0:
        intercept = 0.0
        slope = sum(x*y for x,y in points)/sum(x*x for x in xs)
    residuals = [y-intercept-slope*x for x,y in points]
    return dict(valid=True, latency_ns=intercept, bandwidth_GB_s=1/slope,
                rmse_ns=math.sqrt(statistics.mean(r*r for r in residuals)),
                max_relative_error=max(abs(r)/y for r,y in zip(residuals,ys)),
                points=len(points), min_bytes=min(xs), max_bytes=max(xs))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument("--fit-min-bytes", type=int, default=4096)
    p.add_argument("--fit-max-bytes", type=int, default=1073741824)
    args=p.parse_args()
    groups=defaultdict(list)
    with (args.directory/"samples.csv").open() as f:
        for r in csv.DictReader(f):
            groups[(r["host_memory"],r["direction"],int(r["size_bytes"]))].append(int(r["time_ns"]))
    points=defaultdict(list)
    with (args.directory/"summary.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["host_memory","direction","size_bytes_each_direction","samples","p50_ns","p95_ns","per_direction_GB_s","aggregate_GB_s"])
        for (mem,direction,n),values in sorted(groups.items()):
            med=statistics.median(values)
            w.writerow([mem,direction,n,len(values),med,quantile(values,0.95),n/med,(2 if direction=="duplex" else 1)*n/med])
            if direction != "duplex" and args.fit_min_bytes<=n<=args.fit_max_bytes:
                points[(mem,direction)].append((n,med))
    fits={f"{mem}/{direction}":fit(v) for (mem,direction),v in points.items() if len(v)>=2}
    (args.directory/"fits.json").write_text(json.dumps(fits,indent=2))
    print(json.dumps(fits,indent=2))


if __name__=="__main__":
    main()
