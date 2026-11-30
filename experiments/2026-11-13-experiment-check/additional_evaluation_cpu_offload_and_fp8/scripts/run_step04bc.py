#!/usr/bin/env python3
"""Peak 6x, seed1; four independent PP1 experiments, max four workers."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from common import BASE, ROOT, run

METHODS = {
    "local_relaxed_recompute": "b",
    "local_relaxed_swap": "b",
    "local_gpu_seed": "c",
    "local_cpu_seed": "c",
}
FOLDERS = {"b": "STEP_04B_ACTIVE_KV_SWAP", "c": "STEP_04C_CPU_PREFIX_OFFLOAD"}

def destination(method, factor):
    step = METHODS[method]
    result = "results_factor2" if step == "b" and factor == 2 else "results"
    return BASE / FOLDERS[step] / result / "seed1" / method

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--step", choices=("b", "c", "both"), default="both")
    p.add_argument("--multiplier", type=float, choices=(1.5, 2.0), default=1.5)
    p.add_argument("--methods", nargs="+", choices=tuple(METHODS))
    p.add_argument("--max-parallel", type=int, choices=(1, 2, 3, 4), default=4)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    methods = a.methods or [m for m,s in METHODS.items() if a.step in (s,"both")]
    if any(a.step not in (METHODS[m], "both") for m in methods):
        p.error("--methods must belong to --step")
    if len(set(methods)) != len(methods):
        p.error("Duplicate methods")
    inputs = BASE.parent / "re-evaluation/inputs"
    cfg = inputs / "configs/pp1.json"
    dataset = inputs / "workloads/seed1/pp1.jsonl"
    users = inputs / "placements/hongo_users_8gpu.csv"
    gpus = inputs / "placements/hongo_gh200_gpus.csv"
    jobs = [(m, destination(m,a.multiplier)) for m in methods]
    for m,dest in jobs:
        print(m, dest, "multiplier", a.multiplier if METHODS[m]=="b" else 1.0, flush=True)
    if a.dry_run:
        return
    for path in (cfg,dataset,users,gpus):
        if not path.is_file():
            raise FileNotFoundError(path)
    for _,dest in jobs:
        if dest.exists():
            raise FileExistsError(f"Preserve existing run, or select only unrun --methods: {dest}")

    def one(method, dest):
        extra = [
            "--max-num-seqs", "1024", "--request-routing-policy", "NEAREST_KV",
            "--gpu-backbone-bandwidth-gbps", "10.7", "--apn-fixed-propagation-ns", "300500",
            "--intra-site-kv-propagation-ns", "50000", "--inter-site-kv-propagation-ns", "5000000",
            "--kv-staging-bandwidth-gbytes-per-s", "297.8", "--kv-staging-latency-ns", "2650",
            "--geographic-users-csv", str(users), "--geographic-gpus-csv", str(gpus),
            "--geographic-user-output", str(dest/"users.csv"),
            "--geographic-gpu-output", str(dest/"gpus.csv"),
            "--geographic-metadata-output", str(dest/"metadata.json"),
            "--run-id", f"cpu-offload-step04bc-{method}-{a.multiplier if METHODS[method]=='b' else 1}",
            "--kv-stall-diagnostic-output", str(dest/"stall.json"),
        ]
        if METHODS[method] == "b":
            extra += ["--nearest-kv-admission-multiplier", str(a.multiplier)]
        if method == "local_cpu_seed":
            extra += ["--local-kv-seed-device", "cpu"]
        print("START", method, flush=True)
        run(dest,json.loads(cfg.read_text()),dataset,600,extra,method=="local_relaxed_swap",
            (cfg,users,gpus),cpu_prefix_tier=method=="local_cpu_seed")
        print("COMPLETE", method, flush=True)

    failed = []
    with ThreadPoolExecutor(max_workers=a.max_parallel) as pool:
        futures = {pool.submit(one,m,d):m for m,d in jobs}
        for f in as_completed(futures):
            try:
                f.result()
            except Exception as exc:
                failed.append(futures[f])
                print("FAILED", futures[f], str(exc), flush=True)
    if failed:
        raise SystemExit("Incomplete: " + ", ".join(failed))

if __name__ == "__main__":
    main()
