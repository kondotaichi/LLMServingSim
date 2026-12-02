#!/usr/bin/env python3
"""Arrival-rate and geographical-demand sensitivity (one factor at a time)."""
import argparse
import ast
import csv
import json
import math
import os
import random
from pathlib import Path
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent / "re-evaluation"
NETWORK = ROOT.parent / "rebuttal-network-analysis"
METHODS = ("local_only", "redirect_cold", "kv_redirect_only", "pp_only", "redirect_cold_pp", "kv_redirect_pp")
CASES = {"baseline": (6,70), "peak3_ai70_30": (3,70), "peak6_ai50_50": (6,50)}

def read_rows(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if len(rows)!=600: raise ValueError(f"{path}: expected 600 requests")
    return rows

def workload(seed, case):
    rows=read_rows(BASE/f"inputs/workloads/seed{seed}/pp1.jsonl")
    assert Counter(r["ai_request_site"] for r in rows)=={"tokyo":420,"kagoshima":180}
    peak,tokyo=CASES[case]
    if peak==3:
        for r in rows:
            r["request_send_time_ns"]=2*int(r["request_send_time_ns"])
            r["arrival_time_ns"]=r["request_send_time_ns"]+int(r["uplink_latency_ns"])
    if tokyo==50:
        # Move exactly 120 Tokyo requests while keeping entire sessions together.
        sites={}
        for r in rows:
            sites.setdefault(r["session_id"],set()).add(r["ai_request_site"])
        if any(len(v)!=1 for v in sites.values()): raise ValueError("Baseline session spans sites")
        counts=Counter(r["session_id"] for r in rows if r["ai_request_site"]=="tokyo")
        subsets={0:()}
        items=list(counts.items())
        random.Random(seed+4000).shuffle(items)
        for sid,n in items:
            for total,ss in list(subsets.items()):
                if total+n<=120: subsets.setdefault(total+n,ss+(sid,))
        if 120 not in subsets: raise ValueError("Cannot move exactly 120 whole-session requests")
        move=set(subsets[120])
        with (BASE/"inputs/placements/hongo_gh200_gpus.csv").open() as f:
            pos={int(r["gpu_id"]):r for r in csv.DictReader(f)}
        loads=Counter(int(r["assigned_instance_id"]) for r in rows if r["ai_request_site"]=="kagoshima")
        for r in rows:
            if r["session_id"] not in move: continue
            gpu_id=min(range(4,8),key=lambda i:(loads[i],i))
            loads[gpu_id]+=1
            second_id=4+(gpu_id-4+1)%4
            gpu,second=pos[gpu_id],pos[second_id]
            x,y=float(r["user_x_m"]),float(r["user_y_m"])
            gx,gy=float(gpu["gpu_x_m"]),float(gpu["gpu_y_m"])
            r.update(gpu_id=gpu_id, nearest_gpu_id=gpu_id, assigned_instance_id=gpu_id,
                     gpu_x_m=gx,gpu_y_m=gy,second_nearest_gpu_id=second_id,
                     second_nearest_distance_m=math.hypot(x-float(second["gpu_x_m"]),y-float(second["gpu_y_m"])),
                     ai_request_site="kagoshima",distance_m=math.hypot(x-gx,y-gy))
    assert Counter(r["ai_request_site"] for r in rows)=={"tokyo":tokyo*6,"kagoshima":600-tokyo*6}
    pp2=[]
    for r in rows:
        s=dict(r); home,second=int(r["assigned_instance_id"]),int(r["second_nearest_gpu_id"])
        s.update(physical_assigned_instance_id=home,physical_second_nearest_gpu_id=second,
                 pp_group_id=home//2,pp_stage_id=home%2,assigned_instance_id=home//2,second_nearest_gpu_id=second//2)
        pp2.append(s)
    # Preserve exact baseline PP2 dataset when regenerating baseline.
    if case=="baseline": pp2=read_rows(BASE/f"inputs/workloads/seed{seed}/pp2.jsonl")
    return rows,pp2

def prepare(seed,case):
    for pp,rows in enumerate(workload(seed,case),1):
        p=ROOT/f"workloads/{case}/seed{seed}/pp{pp}.jsonl"
        p.parent.mkdir(parents=True,exist_ok=True)
        payload="".join(json.dumps(r,separators=(",",":"))+"\n" for r in rows)
        if p.exists() and p.read_text()!=payload: raise ValueError(f"Existing workload differs: {p}")
        p.write_text(payload)
    print(f"{case} seed{seed}: {CASES[case]}, 600 requests")

def valid(path):
    if not path.is_file(): return False
    with path.open() as f:
        reader=csv.DictReader(f)
        return {"e2e_ttft_ns","ITL","router_capacity_wait_ns","rerouted","kv_migration_latency_ns","gpu_inference_ns","pp_transfer_ns"}.issubset(reader.fieldnames or ()) and sum(1 for _ in reader)==600

def result_path(case,seed,method,reuse):
    own=ROOT/f"results/{case}/seed{seed}/{method}/requests.csv"
    if valid(own): return own
    if case=="baseline" and reuse:
        pp=2 if method in METHODS[3:] else 1
        cfg=NETWORK/f"configs/baseline/pp{pp}.json"
        old=NETWORK/f"results/baseline/seed{seed}/{method}/requests.csv"
        if cfg.is_file() and json.loads(cfg.read_text())==json.loads((BASE/f"inputs/configs/pp{pp}.json").read_text()) and valid(old): return old
    return own

def run(job):
    case,seed,method,reuse,timeout=job
    path=result_path(case,seed,method,reuse)
    if valid(path):
        print(f"[{case} seed{seed} {method} reuse {path}]")
        return
    env=dict(os.environ,LOAD_CASE=case,PEAK6_REPRO_SEED=str(seed))
    subprocess.run(["timeout","--kill-after=30s",f"{timeout}s","bash",str(ROOT/"scripts/run_worker.sh"),method,"6"],env=env,check=True)

def analyze(cases,seeds,reuse):
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows=[]
    def as_bool(v):
        if v.lower() in ("true","1","1.0"): return True
        if v.lower() in ("false","0","0.0"): return False
        raise ValueError(f"Unexpected rerouted value: {v}")
    for case in cases:
        for seed in seeds:
            for method in METHODS:
                path=result_path(case,seed,method,reuse)
                if not valid(path): raise ValueError(f"Missing/incomplete {path}")
                with path.open() as f: data=list(csv.DictReader(f))
                ttft=np.array([float(r["e2e_ttft_ns"]) for r in data])/1e6
                tbt=np.array([float(v) for r in data for v in ast.literal_eval(r["ITL"])])/1e6
                wait=np.array([float(r["router_capacity_wait_ns"]) for r in data])/1e6
                if not len(tbt) or not all(np.isfinite(a).all() and (a>=0).all() for a in (ttft,tbt,wait)): raise ValueError(f"Invalid metrics: {path}")
                rows.append(dict(case=case,peak=CASES[case][0],tokyo_percent=CASES[case][1],seed=seed,method=method,source=str(path.relative_to(ROOT.parent)),mean_ttft_ms=ttft.mean(),p95_ttft_ms=np.percentile(ttft,95),p99_ttft_ms=np.percentile(ttft,99),ttft_2s_percent=100*(ttft<=2000).mean(),median_tbt_ms=np.median(tbt),p99_tbt_ms=np.percentile(tbt,99),mean_capacity_wait_ms=wait.mean(),capacity_wait_percent=100*(wait>0).mean(),redirected_requests=sum(as_bool(r["rerouted"]) for r in data),kv_migrated_requests=sum(float(r["kv_migration_latency_ns"])>0 for r in data)))
    out=ROOT/"analysis";out.mkdir(exist_ok=True)
    with (out/"by_seed.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    for metric in ("mean_ttft_ms","p95_ttft_ms","p99_ttft_ms","mean_capacity_wait_ms","redirected_requests","kv_migrated_requests","ttft_2s_percent","median_tbt_ms","p99_tbt_ms"):
        fig,ax=plt.subplots(figsize=(6,3.5))
        for j,m in enumerate(METHODS):
            vals=[np.mean([r[metric] for r in rows if r["case"]==c and r["method"]==m]) for c in cases]
            ax.bar([i+(j-2.5)*.13 for i in range(len(cases))],vals,width=.13,label=m)
        ax.set_xticks(range(len(cases)),[f"{CASES[c][0]}x / {CASES[c][1]}:{100-CASES[c][1]}" for c in cases]);ax.set_ylabel(metric)
        ax.legend(fontsize=7,ncol=2);fig.tight_layout()
        for ext in ("pdf","png"): fig.savefig(out/f"{metric}.{ext}",dpi=300)
        plt.close(fig)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("plan","prepare","run","analyze"))
    p.add_argument("--cases",nargs="+",choices=CASES,default=list(CASES))
    p.add_argument("--seeds",nargs="+",type=int,choices=(1,2,3),default=[1])
    p.add_argument("--workers",type=int,default=6)
    p.add_argument("--timeout",type=int,default=14400)
    p.add_argument("--reuse-network-baseline",action="store_true")
    a=p.parse_args()
    cases=list(dict.fromkeys(a.cases));seeds=sorted(set(a.seeds))
    if a.workers<1 or a.timeout<1: p.error("positive workers and timeout required")
    jobs=[(c,s,m,a.reuse_network_baseline,a.timeout) for c in cases for s in seeds for m in METHODS]
    print(json.dumps(dict(cases=cases,runs=len(jobs),remaining=sum(not valid(result_path(*j[:4])) for j in jobs)),indent=2))
    if a.action in ("prepare","run"):
        for c in cases:
            for s in seeds: prepare(s,c)
    if a.action=="run":
        with ThreadPoolExecutor(max_workers=a.workers) as pool: list(pool.map(run,jobs))
    elif a.action=="analyze": analyze(cases,seeds,a.reuse_network_baseline)

if __name__=="__main__": main()
