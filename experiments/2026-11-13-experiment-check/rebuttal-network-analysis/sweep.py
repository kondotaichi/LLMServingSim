#!/usr/bin/env python3
"""One-factor network sensitivity sweep; run from Docker or repo root."""
import argparse
import ast
import csv
import json
import os
from pathlib import Path
import subprocess
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent / "re-evaluation"
METHODS = ("local_only", "redirect_cold", "kv_redirect_only", "pp_only", "redirect_cold_pp", "kv_redirect_pp")
BASELINE = dict(wan_gbps=10.7, wan_ms=5, pp_gbps=128, pp_us=20)
SWEEPS = dict(wan_gbps=[1,5,10.7,25,100], wan_ms=[1,5,10,20],
              pp_gbps=[10,25,50,128,200], pp_us=[10,20,50,100,500,1000])

def cases(axes):
    yield "baseline", BASELINE.copy()
    for axis in axes:
        for value in SWEEPS[axis]:
            if value != BASELINE[axis]:
                yield f"{axis}_{value:g}", dict(BASELINE, **{axis: value})

def prepare(name, values):
    for pp in (1,2):
        cfg = json.loads((BASE / f"inputs/configs/pp{pp}.json").read_text())
        cfg.update(link_bw=values["pp_gbps"]/8, link_latency=int(values["pp_us"]*1000))
        folder = ROOT / "configs" / name
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"pp{pp}.json"
        data = json.dumps(cfg, indent=2)+"\n"
        if path.exists() and path.read_text() != data:
            raise RuntimeError(f"Configuration changed: {path}; preserve old results before retrying")
        path.write_text(data)

def run(job):
    name, vals, seed, method = job
    env = dict(os.environ, NETWORK_CASE=name, WAN_GBPS=str(vals["wan_gbps"]),
               WAN_NS=str(int(vals["wan_ms"]*1e6)), PEAK6_REPRO_SEED=str(seed))
    subprocess.run(["bash", str(ROOT/"scripts/run_worker.sh"), method, "6"], env=env, check=True)

def analyze(selected, seeds):
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = []
    for name, vals in selected:
        for seed in seeds:
            for method in METHODS:
                path = ROOT/"results"/name/f"seed{seed}"/method/"requests.csv"
                with path.open(newline="") as f:
                    data = list(csv.DictReader(f))
                if len(data) != 600:
                    raise ValueError(f"{path}: expected 600 requests")
                ttft = np.array([float(r["e2e_ttft_ns"]) for r in data])/1e6
                tbt = np.array([float(v) for r in data for v in ast.literal_eval(r["ITL"])])/1e6
                if not len(tbt) or not all(np.isfinite(a).all() and (a>=0).all() for a in (ttft,tbt)):
                    raise ValueError(f"Invalid metrics: {path}")
                row = dict(case=name, seed=seed, method=method, **vals,
                           mean_ttft_ms=ttft.mean(), p95_ttft_ms=np.percentile(ttft,95),
                           p99_ttft_ms=np.percentile(ttft,99), ttft_2s_percent=100*(ttft<=2000).mean(),
                           median_tbt_ms=np.median(tbt), p99_tbt_ms=np.percentile(tbt,99))
                for key in ("router_capacity_wait_ns","pp_transfer_ns","gpu_inference_ns"):
                    row["mean_"+key.replace("_ns","_ms")] = np.mean([float(r[key]) for r in data])/1e6
                rows.append(row)
    out = ROOT/"analysis"
    out.mkdir(exist_ok=True)
    with (out/"by_seed.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for axis in SWEEPS:
        names = {"baseline"} | {name for name,_ in selected if name.startswith(axis+"_")}
        if len(names)==1: continue
        for metric in ("mean_ttft_ms","p95_ttft_ms","p99_ttft_ms","median_tbt_ms","p99_tbt_ms"):
            fig, ax = plt.subplots(figsize=(6,3.5))
            for method in METHODS:
                xs=sorted({r[axis] for r in rows if r["case"] in names})
                ys=[np.array([r[metric] for r in rows if r["case"] in names and r["method"]==method and r[axis]==x]) for x in xs]
                ax.errorbar(xs,[y.mean() for y in ys],yerr=[[y.mean()-y.min() for y in ys],[y.max()-y.mean() for y in ys]],marker="o",label=method)
            ax.set_xscale("log"); ax.set_xlabel(axis); ax.set_ylabel(metric); ax.axvline(BASELINE[axis],ls=":",color="gray")
            ax.legend(fontsize=7,ncol=2); fig.tight_layout()
            for ext in ("pdf","png"): fig.savefig(out/f"{axis}_{metric}.{ext}",dpi=180)
            plt.close(fig)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("plan","run","analyze"))
    p.add_argument("--axes",nargs="+",choices=SWEEPS,default=list(SWEEPS))
    p.add_argument("--seeds",nargs="+",type=int,choices=(1,2,3),default=[1,2,3])
    p.add_argument("--workers",type=int,default=6)
    a=p.parse_args()
    selected=list(cases(dict.fromkeys(a.axes)))
    jobs=[(name,vals,s,m) for name,vals in selected for s in dict.fromkeys(a.seeds) for m in METHODS]
    print(json.dumps(dict(cases=selected,runs=len(jobs)),indent=2))
    if a.action=="run":
        for name,vals in selected: prepare(name,vals)
        with ThreadPoolExecutor(max_workers=a.workers) as pool: list(pool.map(run,jobs))
    elif a.action=="analyze": analyze(selected,list(dict.fromkeys(a.seeds)))
if __name__=="__main__":
    main()
