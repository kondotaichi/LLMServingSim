#!/usr/bin/env python3
"""VRAM reservation sweep, using the same workloads and networking as issue #2."""
import argparse
import ast
import csv
import json
import math
import os
from pathlib import Path
import subprocess
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent / "re-evaluation"
NETWORK = ROOT.parent / "rebuttal-network-analysis"
METHODS = ("local_only", "redirect_cold", "kv_redirect_only", "pp_only", "redirect_cold_pp", "kv_redirect_pp")
RATIOS = (50, 60, 70, 75, 80)
PHYSICAL_GIB = 95.577

def capacity(ratio):
    return round(PHYSICAL_GIB * (100-ratio)/100, 8)

def config(ratio, pp):
    cfg = json.loads((BASE / f"inputs/configs/pp{pp}.json").read_text())
    assert cfg["link_bw"] == 16 and cfg["link_latency"] == 20000
    for node in cfg["nodes"]:
        for inst in node["instances"]:
            assert inst["npu_mem"]["mem_size"] == 23.89425
            inst["npu_mem"]["mem_size"] = capacity(ratio)
    return cfg

def prepare(ratio):
    for pp in (1, 2):
        cfg = config(ratio, pp)
        path = ROOT / "configs" / f"ran{ratio}" / f"pp{pp}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and json.loads(path.read_text()) != cfg:
            raise RuntimeError(f"Existing config differs: {path}")
        path.write_text(json.dumps(cfg, indent=2)+"\n")

def preflight(ratios, seeds):
    # Conservative screening only: 15 GiB non-KV overhead inferred from
    # the paper's PP1 baseline, plus block-rounded BF16 KV (128 KiB/token).
    # Not an exact simulator memory calculation.
    for seed in seeds:
        for pp in (1, 2):
            p = BASE / f"inputs/workloads/seed{seed}/pp{pp}.jsonl"
            rows = [json.loads(line) for line in p.read_text().splitlines()]
            if len(rows) != 600:
                raise ValueError(f"{p}: expected 600 requests")
            lengths = [16 * math.ceil((int(r["input_toks"]) + int(r["output_toks"]))/16) for r in rows]
            max_tokens = max(lengths)
            for ratio in ratios:
                # Use 15 GiB for PP1 and 8.5 GiB for PP2 (paper baseline).
                non_kv = 15 if pp == 1 else 8.5
                required = non_kv + max_tokens * 131072 / pp / 2**30
                print(f"seed={seed} PP={pp} RAN={ratio}% max_tokens={max_tokens} estimated_required={required:.3f} GiB available={capacity(ratio):.3f} GiB")
                if required >= capacity(ratio):
                    raise ValueError("Estimated single-request capacity exceeded; exclude this ratio pending exact capacity verification.")

def valid(path):
    if not path.is_file():
        return False
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        return {"e2e_ttft_ns", "ITL", "router_capacity_wait_ns", "gpu_inference_ns", "pp_transfer_ns"}.issubset(reader.fieldnames or ()) and sum(1 for _ in reader) == 600

def result_path(ratio, seed, method, reuse):
    own = ROOT / "results" / f"ran{ratio}" / f"seed{seed}" / method / "requests.csv"
    if valid(own):
        return own
    if ratio == 75 and reuse:
        pp = 2 if method in METHODS[3:] else 1
        cfg = NETWORK / "configs/baseline" / f"pp{pp}.json"
        old = NETWORK / "results/baseline" / f"seed{seed}" / method / "requests.csv"
        if cfg.is_file() and json.loads(cfg.read_text()) == config(75, pp) and valid(old):
            return old
    return own

def run(job):
    ratio, seed, method, reuse, timeout = job
    path = result_path(ratio, seed, method, reuse)
    if valid(path):
        print(f"[ran{ratio} seed{seed} {method} reuse {path}]")
        return
    env = dict(os.environ, VRAM_CASE=f"ran{ratio}", PEAK6_REPRO_SEED=str(seed))
    subprocess.run(["timeout", "--kill-after=30s", f"{timeout}s", "bash", str(ROOT/"scripts/run_worker.sh"), method, "6"], env=env, check=True)

def analyze(ratios, seeds, reuse):
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = []
    for ratio in ratios:
        for seed in seeds:
            for method in METHODS:
                path = result_path(ratio, seed, method, reuse)
                if not valid(path):
                    raise ValueError(f"Missing or incomplete {path}")
                with path.open(newline="") as f:
                    data = list(csv.DictReader(f))
                ttft = np.array([float(r["e2e_ttft_ns"]) for r in data])/1e6
                tbt = np.array([float(v) for r in data for v in ast.literal_eval(r["ITL"])])/1e6
                wait = np.array([float(r["router_capacity_wait_ns"]) for r in data])/1e6
                if not len(tbt) or not all(np.isfinite(a).all() and (a>=0).all() for a in (ttft,tbt,wait)):
                    raise ValueError(f"Invalid metrics: {path}")
                rows.append(dict(ran_percent=ratio, ai_vram_gib=capacity(ratio), seed=seed, method=method,
                                 source=str(path.relative_to(ROOT.parent)), mean_ttft_ms=ttft.mean(),
                                 p95_ttft_ms=np.percentile(ttft,95), p99_ttft_ms=np.percentile(ttft,99),
                                 ttft_2s_percent=100*(ttft<=2000).mean(), median_tbt_ms=np.median(tbt),
                                 p99_tbt_ms=np.percentile(tbt,99), mean_capacity_wait_ms=wait.mean(),
                                 capacity_wait_percent=100*(wait>0).mean()))
    out = ROOT/"analysis"
    out.mkdir(exist_ok=True)
    with (out/"by_seed.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    colors=["#666666","#D55E00","#0072B2"]*2
    labels=["Local only","Recompute","KV migration","Local + PP","Recompute + PP","Proposed"]
    for metric in ("mean_ttft_ms","p95_ttft_ms","p99_ttft_ms","median_tbt_ms","p99_tbt_ms","mean_capacity_wait_ms","capacity_wait_percent","ttft_2s_percent"):
        fig,ax=plt.subplots(figsize=(5.5,3.4))
        for j,method in enumerate(METHODS):
            ys=[np.array([r[metric] for r in rows if r["method"]==method and r["ran_percent"]==ratio]) for ratio in ratios]
            ax.errorbar(ratios,[y.mean() for y in ys],yerr=[[y.mean()-y.min() for y in ys],[y.max()-y.mean() for y in ys]],
                        label=labels[j],color=colors[j],linestyle="--" if j<3 else "-",marker=["o","s","^","D","v","P"][j],lw=2 if j==5 else 1.2)
        ax.set_xticks(ratios); ax.set_xlabel("RAN VRAM reservation (%)"); ax.set_ylabel(metric)
        ax.axvline(75,color="gray",ls=":"); ax.grid(axis="y",alpha=.2)
        ax.legend(fontsize=7,ncol=2); fig.tight_layout()
        for ext in ("pdf","png"): fig.savefig(out/f"{metric}.{ext}",dpi=300)
        plt.close(fig)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("plan","preflight","run","analyze"))
    p.add_argument("--ratios",nargs="+",type=int,choices=RATIOS,default=list(RATIOS))
    p.add_argument("--seeds",nargs="+",type=int,choices=(1,2,3),default=[1])
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--timeout",type=int,default=14400,help="Per-run timeout in seconds (GNU timeout, Docker)")
    p.add_argument("--reuse-network-baseline",action="store_true",help="Opt in only if the prior baseline used identical inputs and simulator/profile revisions")
    a=p.parse_args()
    ratios=sorted(set(a.ratios)); seeds=sorted(set(a.seeds))
    if a.workers<1 or a.timeout<1: p.error("workers and timeout must be positive")
    jobs=[(r,s,m,a.reuse_network_baseline,a.timeout) for r in ratios for s in seeds for m in METHODS]
    remaining=[j for j in jobs if not valid(result_path(*j[:4]))]
    print(json.dumps(dict(cases=[dict(ran_percent=r,ai_vram_gib=capacity(r)) for r in ratios],runs=len(jobs),remaining=len(remaining)),indent=2))
    if a.action in ("preflight","run"):
        preflight(ratios,seeds)
    if a.action=="run":
        for r in ratios: prepare(r)
        with ThreadPoolExecutor(max_workers=a.workers) as pool: list(pool.map(run,jobs))
    elif a.action=="analyze": analyze(ratios,seeds,a.reuse_network_baseline)

if __name__=="__main__":
    main()
