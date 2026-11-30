#!/usr/bin/env python3
"""Matched BF16/FP8-KV Peak6x comparison; optional GH200 memory-budget sensitivity."""
import argparse
import csv
import hashlib
import json
import math
import os
import shlex
import statistics as st
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
BASE = HERE.parent
ROOT = next(p for p in BASE.parents if (p/"serving").is_dir())
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(BASE/"scripts"))
sys.path.insert(0, str(BASE/"STEP_05_CPU_OFFLOAD_SIMULATION/scripts"))
from common import run
from run import spec
from analyze import read_run
from summarize import write

MODEL = "meta-llama/Llama-3.1-8B-Instruct"
PROFILES = ROOT/"profiler/perf/GH200"/MODEL
PRECISIONS = {"q0": ("auto", "bf16", 131072),
              "q1": ("fp8", "bf16-kvfp8", 65536)}
METHODS = ("local_only", "pp_only", "kv_redirect_only", "kv_redirect_pp")
DEFAULT_VRAM = 23.89425
INPUTS = BASE.parent/"re-evaluation/inputs"
USERS = INPUTS/"placements/hongo_users_8gpu.csv"
GPUS = INPUTS/"placements/hongo_gh200_gpus.csv"
FILES = ("meta.yaml", "tp1/dense.csv", "tp1/per_sequence.csv",
         "tp1/attention.csv", "tp1/skew.csv", "tp1/skew_fit.csv")

def tag(vram):
    return "vram_"+format(vram, ".12g")

def profile_check():
    from serving.core.memory_model import MemoryModel, full_cluster_kv_bytes_per_token
    from serving.core.trace_generator import resolve_variant, _load_perf_db, _lookup_per_sequence
    samplers = {}
    weights = {}
    cwd = Path.cwd()
    try:
        # Same relative profile lookup as serving/__main__.py.
        os.chdir(ROOT/"astra-sim")
        for q, (dtype, variant, bpt) in PRECISIONS.items():
            for name in FILES:
                path = PROFILES/variant/name
                if not path.is_file() or not path.stat().st_size:
                    raise FileNotFoundError(path)
            if resolve_variant("bfloat16", dtype) != variant:
                raise RuntimeError("Unexpected profile variant")
            db = _load_perf_db("GH200", MODEL, variant, {1}, "llama")
            effective = db["meta"]["engine_effective"]
            if effective["dtype"] != "bfloat16" or effective["kv_cache_dtype"] != dtype:
                raise RuntimeError(f"Profile metadata mismatch: {q}")
            if full_cluster_kv_bytes_per_token(MODEL, 16, dtype) != bpt:
                raise RuntimeError(f"Incorrect migration bytes/token: {q}")
            for pp in (1, 2):
                mem = MemoryModel(MODEL, 0, 0, pp, 1, DEFAULT_VRAM, 128,
                                  16, 16, False, False, None, None,
                                  pp_size=pp, kv_cache_dtype=dtype)
                if mem.get_kv(1)*pp != bpt or mem.get_kv(16)*pp != 16*bpt:
                    raise RuntimeError(f"Incorrect KV capacity: {q}, PP{pp}")
                if weights.setdefault(pp, mem.weight) != mem.weight:
                    raise RuntimeError("Weight size changed with KV dtype")
            with (PROFILES/variant/"tp1/per_sequence.csv").open() as f:
                rows = list(csv.DictReader(f))
            samplers[q] = {r["sequences"]: r["time_us"] for r in rows if r["layer"]=="sampler"}
            if len(samplers[q]) != 32:
                raise RuntimeError(f"Missing sampler grid: {q}")
            for n in (1, 16, 128):
                for layer in ("sampler", "lm_head"):
                    if _lookup_per_sequence(db, layer, 1, n) <= 0:
                        raise RuntimeError(f"Invalid {layer}: {q}")
            print(f"PASS {q}: {variant}, {bpt} bytes/token, PP1/PP2 capacity and sampler lookup")
        if samplers["q0"] != samplers["q1"]:
            raise RuntimeError("Sampler fallback differs from BF16")
    finally:
        os.chdir(cwd)

def destination(vram, q, seed, method):
    return HERE/"results"/tag(vram)/q/f"seed{seed}"/method

def execute(vram, q, seed, method, dest):
    dtype, variant, _ = PRECISIONS[q]
    pp, policy, factor, cpu_seed, swap = spec(method)
    if factor != 1 or cpu_seed or swap:
        raise RuntimeError("Only unrelaxed GPU-resident methods are in this matrix")
    config_path = INPUTS/"configs"/f"{pp}.json"
    config = json.loads(config_path.read_text())
    for node in config["nodes"]:
        for inst in node["instances"]:
            inst["dtype"], inst["kv_cache_dtype"] = "bfloat16", dtype
            inst["npu_mem"]["mem_size"] = vram
    dataset = INPUTS/"workloads"/f"seed{seed}"/f"{pp}.jsonl"
    extra = [
        "--max-num-seqs", "1024", "--request-routing-policy", policy,
        "--gpu-backbone-bandwidth-gbps", "10.7", "--apn-fixed-propagation-ns", "300500",
        "--kv-staging-bandwidth-gbytes-per-s", "297.8", "--kv-staging-latency-ns", "2650",
        "--geographic-users-csv", str(USERS), "--geographic-gpus-csv", str(GPUS),
        "--geographic-user-output", str(dest/"users.csv"),
        "--geographic-gpu-output", str(dest/"gpus.csv"),
        "--geographic-metadata-output", str(dest/"metadata.json"),
        "--kv-stall-diagnostic-output", str(dest/"stall.json"),
        "--run-id", f"fp8-{tag(vram)}-{q}-seed{seed}-{method}",
    ]
    print(f"START {tag(vram)} {q} seed{seed} {method}", flush=True)
    run(dest, config, dataset, 600, extra, False, (config_path, USERS, GPUS),
        kv_cache_dtype=dtype)
    print(f"COMPLETE {tag(vram)} {q} seed{seed} {method}", flush=True)

def analyze(vram, seeds, methods, precisions, no_plots):
    rows, fingerprints, input_hashes, profile_hashes, versions = [], {}, {}, {}, set()
    diffs = []
    provenance_profiles = {q: {} for q in precisions}
    for seed in seeds:
        for q in precisions:
            dtype, variant, bpt = PRECISIONS[q]
            for method in methods:
                dest = destination(vram,q,seed,method)
                row, fp, _, prov, ph, ih = read_run(dest, method)
                if fingerprints.setdefault(seed,fp) != fp:
                    raise RuntimeError(f"Workload mismatch: {dest}")
                versions.add(prov)
                if len(versions) != 1:
                    raise RuntimeError("Code/submodule provenance differs across runs")
                for k,v in ih.items():
                    if input_hashes.setdefault(k,v) != v:
                        raise RuntimeError(f"Input changed: {k}")
                if provenance_profiles[q] and provenance_profiles[q] != ph:
                    raise RuntimeError(f"Profile changed within {q}: {dest}")
                provenance_profiles[q] = ph
                for k,v in ph.items():
                    if profile_hashes.setdefault(k,v) != v:
                        raise RuntimeError(f"Model/profile hash changed: {k}")
                expected_paths = {str((PROFILES/variant/n).relative_to(ROOT)) for n in FILES}
                found = {k for k in ph if k.startswith("profiler/perf/")}
                if not expected_paths <= found or any(not k.startswith(str((PROFILES/variant).relative_to(ROOT))+"/") for k in found):
                    raise RuntimeError(f"Incorrect profile provenance: {dest}")
                cfg = json.loads((dest/"cluster.json").read_text())
                for n in cfg["nodes"]:
                    for i in n["instances"]:
                        if (i.get("dtype"), i.get("kv_cache_dtype"), i["npu_mem"]["mem_size"]) != ("bfloat16",dtype,vram):
                            raise RuntimeError(f"Precision/VRAM mismatch: {dest}")
                cmd = shlex.split((dest/"command.txt").read_text())
                if cmd[cmd.index("--kv-cache-dtype")+1] != dtype:
                    raise RuntimeError(f"Incorrect precision CLI: {dest}")
                with (dest/"requests.csv").open() as f:
                    requests = list(csv.DictReader(f))
                payload, recorded_tokens, recorded_requests, actual_bytes, actual_tokens, actual_requests = (0,)*6
                for r in requests:
                    t, b = int(r["kv_migration_tokens"] or 0), int(r["kv_migration_bytes"] or 0)
                    if t < 0 or b != t*bpt:
                        raise RuntimeError(f"KV payload size mismatch: {dest}, request {r['request id']}: {t} tokens, {b} bytes")
                    # Records include free local seed reuse. Separate physically
                    # charged positive-time migration from local reuse.
                    recorded_tokens += t
                    payload += b
                    recorded_requests += int(b > 0)
                    if float(r["kv_migration_latency_ns"] or 0) > 0 and b > 0:
                        actual_bytes += b
                        actual_tokens += t
                        actual_requests += 1
                row.update(precision=q, variant=variant, vram_gib=vram,
                           kv_bytes_per_token=bpt, recorded_kv_tokens=recorded_tokens,
                           recorded_kv_bytes=payload, recorded_kv_requests=recorded_requests,
                           migration_payload_bytes=actual_bytes, migration_tokens=actual_tokens,
                           migration_requests=actual_requests)
                rows.append(row)
    out = HERE/"analysis"/tag(vram)/("seeds_"+"_".join(map(str,seeds)))
    if tuple(methods)!=METHODS or list(precisions)!=list(PRECISIONS):
        out /= "selected_"+hashlib.sha256(",".join(methods+list(precisions)).encode()).hexdigest()[:12]
    out.mkdir(parents=True,exist_ok=True)
    write(out/"by_seed.csv",rows)
    groups = {(q,m): [r for r in rows if r["precision"]==q and r["method"]==m] for q in precisions for m in methods}
    aggregated = []
    for (q,m),group in groups.items():
        a = dict(precision=q,method=m,seeds=len(group),variant=PRECISIONS[q][1],vram_gib=vram)
        for k in group[0]:
            if k=="vram_gib":
                continue
            vals = [r[k] for r in group]
            if all(isinstance(v,(float,int)) for v in vals):
                a[k+"_mean"] = st.mean(vals)
                a[k+"_sd"] = st.stdev(vals) if len(vals)>1 else ""
        aggregated.append(a)
    # Use the union of keys, retaining missing (not applicable) values.
    keys = list(dict.fromkeys(k for a in aggregated for k in a))
    write(out/"by_method.csv",[{k:a.get(k,"") for k in keys} for a in aggregated])
    index = {(r["seed"],r["precision"],r["method"]):r for r in rows}
    pairs = [(("q0",m),("q1",m)) for m in methods if set(precisions)==set(PRECISIONS)]
    if "local_only" in methods:
        pairs += [((q,"local_only"),(q,m)) for q in precisions for m in methods if m!="local_only"]
    for (bq,bm),(cq,cm) in pairs:
        for seed in seeds:
            b,c = index[f"seed{seed}",bq,bm],index[f"seed{seed}",cq,cm]
            for metric in ("ttft_mean_ms","ttft_p95_ms","ttft_p99_ms","router_wait_mean_ms",
                           "ttft_after_router_mean_ms","ttft_slo_pct","tbt_mean_ms",
                           "tbt_p99_ms","tbt_slo_pct","generation_tok_s"):
                diffs.append(dict(seed=seed,baseline_precision=bq,baseline_method=bm,
                                  candidate_precision=cq,candidate_method=cm,
                                  metric=metric,baseline=b[metric],candidate=c[metric],
                                  delta=c[metric]-b[metric],
                                  delta_percent=100*(c[metric]-b[metric])/b[metric] if b[metric] else ""))
    if diffs:
        write(out/"paired_comparisons.csv",diffs)
    (out/"provenance.json").write_text(json.dumps(dict(code_submodules=list(versions)[0],
        profile_hashes=profile_hashes,input_hashes=input_hashes,seeds=seeds,
        methods=methods,precisions=precisions,vram_gib=vram),indent=2)+"\n")
    if not no_plots:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1,len(precisions),sharey=True,squeeze=False,figsize=(5.5*len(precisions),4.8))
        for ax,q in zip(axes[0],precisions):
            x = list(range(len(methods)))
            groups_q = [groups[q,m] for m in methods]
            wait = [st.mean(r["router_wait_mean_ms"] for r in g) for g in groups_q]
            rest = [st.mean(r["ttft_after_router_mean_ms"] for r in g) for g in groups_q]
            mean = [st.mean(r["ttft_mean_ms"] for r in g) for g in groups_q]
            ax.bar(x,wait,label="Router capacity wait")
            ax.bar(x,rest,bottom=wait,label="Remaining TTFT")
            if len(seeds)>1:
                ax.errorbar(x,mean,yerr=[st.stdev(r["ttft_mean_ms"] for r in g) for g in groups_q],fmt="none",ecolor="black",capsize=3,label="Seed SD")
            ax.set_xticks(x,[m.replace("_","\n") for m in methods])
            ax.set_title(f"{q.upper()} — {PRECISIONS[q][1]}")
            ax.legend(fontsize=8)
        axes[0][0].set_ylabel("Mean TTFT (ms)")
        fig.suptitle(f"Peak 6x, {vram:g} GiB/GPU, {len(seeds)} seed(s)")
        fig.tight_layout()
        for ext in ("png","pdf"):
            fig.savefig(out/f"fp8_ttft.{ext}",dpi=180)
        plt.close(fig)
    print(f"COMPLETE {len(rows)} runs: {out}")

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("check","run","analyze"))
    p.add_argument("--seeds",nargs="+",type=int,choices=(1,2,3),default=[1])
    p.add_argument("--methods",nargs="+",choices=METHODS,default=list(METHODS))
    p.add_argument("--precisions",nargs="+",choices=PRECISIONS,default=list(PRECISIONS))
    p.add_argument("--vram-gib",type=float,default=DEFAULT_VRAM)
    p.add_argument("--max-parallel",type=int,choices=(1,2,3,4),default=4)
    p.add_argument("--dry-run",action="store_true")
    p.add_argument("--no-plots",action="store_true")
    a=p.parse_args()
    if not math.isfinite(a.vram_gib) or a.vram_gib<=0:
        p.error("Invalid VRAM")
    if any(len(v)!=len(set(v)) for v in (a.seeds,a.methods,a.precisions)):
        p.error("Duplicate selections")
    if a.action=="check":
        profile_check()
        return
    if a.action=="analyze":
        analyze(a.vram_gib,a.seeds,a.methods,a.precisions,a.no_plots)
        return
    jobs=[(a.vram_gib,q,s,m,destination(a.vram_gib,q,s,m))
          for s in a.seeds for m in a.methods for q in a.precisions]
    for _,q,s,m,dest in jobs:
        print(q,s,m,dest,flush=True)
    if a.dry_run:
        return
    profile_check()
    for _,q,s,m,dest in jobs:
        if dest.exists():
            raise FileExistsError(f"Preserve existing run or select unrun conditions: {dest}")
        pp=spec(m)[0]
        for path in (USERS,GPUS,INPUTS/"configs"/f"{pp}.json",INPUTS/"workloads"/f"seed{s}"/f"{pp}.jsonl"):
            if not path.is_file():
                raise FileNotFoundError(path)
    failures=[]
    with ThreadPoolExecutor(max_workers=a.max_parallel) as pool:
        futures={pool.submit(execute,*job):job for job in jobs}
        for f in as_completed(futures):
            try:
                f.result()
            except Exception as exc:
                failures.append(futures[f][1:4])
                print(f"FAILED {futures[f][1:4]}: {exc}",flush=True)
    if failures:
        raise SystemExit(f"Incomplete: {failures}")
    print(f"COMPLETE {len(jobs)} runs",flush=True)

if __name__=="__main__":
    main()
