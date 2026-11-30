#!/usr/bin/env python3
"""Peak 6x final evaluation; bounded, completion-driven worker queue."""
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parent / "scripts"))
from common import run

BASELINE = ("local_only", "pp_only", "redirect_cold", "redirect_cold_pp",
            "kv_redirect_only", "kv_redirect_pp")
PILOT = BASELINE + ("local_only_swap", "kv_redirect_pp_swap")
MAIN = PILOT + ("local_cpu_seed", "local_relaxed_recompute_125",
                "local_relaxed_swap_125", "local_relaxed_recompute",
                "local_relaxed_swap")
# PP+offload is a separately gated extension, not a substitute for either
# the validated PP1 comparison or the original PP-only baseline.
EXTENSION = ("pp_cpu_seed", "pp_relaxed_recompute", "pp_relaxed_swap")
METHODS = MAIN + EXTENSION

def spec(method):
    if method in PILOT:
        base = method.removesuffix("_swap")
        factor, cpu_seed = 1.0, False
    else:
        base = "pp_only" if method.startswith("pp_") else "local_only"
        cpu_seed = method.endswith("_cpu_seed")
        factor = 1.0 if cpu_seed else 1.25 if method.endswith("_125") else 1.5
    pp = "pp2" if base == "pp_only" or base.endswith("_pp") else "pp1"
    policy = ("NEAREST_KV" if base in ("local_only", "pp_only") else
              "NEAREST_CAPACITY_MULTI_PRESSURE_COLD_RESERVE" if "cold" in base else
              "NEAREST_CAPACITY_MULTI_PRESSURE_KV_RESERVE")
    swap = method.endswith("_swap") or method.endswith("_swap_125")
    return pp, policy, factor, cpu_seed, swap

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pilot", action="store_true", help="Retain STEP04 legacy pilot output and method set")
    ap.add_argument("--seeds", nargs="+", type=int, choices=(1, 2, 3), default=None)
    ap.add_argument("--methods", nargs="+", choices=METHODS)
    ap.add_argument("--max-parallel", type=int, choices=(1, 2, 3, 4), default=4)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    seeds = a.seeds or ([1] if a.pilot else [1, 2, 3])
    methods = a.methods or ([PILOT[i] for i in (0, 6, 5, 7)] if a.pilot else MAIN)
    if len(set(seeds)) != len(seeds) or len(set(methods)) != len(methods):
        ap.error("Duplicate seeds or methods")
    if a.pilot and (seeds != [1] or any(m not in PILOT for m in methods)):
        ap.error("--pilot only supports the original eight methods and seed1")

    target = HERE.parent / "STEP_04_CPU_OFFLOAD_VALIDATION" if a.pilot else HERE
    inputs = HERE.parent.parent / "re-evaluation" / "inputs"
    users = inputs / "placements/hongo_users_8gpu.csv"
    gpus = inputs / "placements/hongo_gh200_gpus.csv"
    jobs = [(seed, method, target/"results"/f"seed{seed}"/method)
            for seed in seeds for method in methods]
    for seed, method, dest in jobs:
        pp, policy, factor, cpu_seed, swap = spec(method)
        print(f"{dest} {pp} {policy} admission={factor} seed_device={'cpu' if cpu_seed else 'gpu'} swap={swap}", flush=True)
    if a.dry_run:
        return
    for seed, method, dest in jobs:
        pp = spec(method)[0]
        for path in (inputs/"configs"/f"{pp}.json", inputs/"workloads"/f"seed{seed}"/f"{pp}.jsonl", users, gpus):
            if not path.is_file():
                raise FileNotFoundError(path)
        if dest.exists():
            raise FileExistsError(f"Preserve existing run or select unrun --seeds/--methods: {dest}")

    def execute(seed, method, dest):
        pp, policy, factor, cpu_seed, swap = spec(method)
        cfg = inputs/"configs"/f"{pp}.json"
        dataset = inputs/"workloads"/f"seed{seed}"/f"{pp}.jsonl"
        extra = [
            "--max-num-seqs", "1024", "--request-routing-policy", policy,
            "--gpu-backbone-bandwidth-gbps", "10.7", "--apn-fixed-propagation-ns", "300500",
            "--kv-staging-bandwidth-gbytes-per-s", "297.8", "--kv-staging-latency-ns", "2650",
            "--geographic-users-csv", str(users), "--geographic-gpus-csv", str(gpus),
            "--geographic-user-output", str(dest/"users.csv"),
            "--geographic-gpu-output", str(dest/"gpus.csv"),
            "--geographic-metadata-output", str(dest/"metadata.json"),
            "--kv-stall-diagnostic-output", str(dest/"stall.json"),
            "--run-id", f"cpu-offload-{target.name}-{seed}-{method}",
        ]
        if factor != 1:
            extra += ["--nearest-kv-admission-multiplier", str(factor)]
        if cpu_seed:
            extra += ["--local-kv-seed-device", "cpu"]
        print(f"START seed{seed} {method}", flush=True)
        run(dest, json.loads(cfg.read_text()), dataset, 600, extra, swap,
            (cfg, users, gpus), cpu_prefix_tier=cpu_seed)
        print(f"COMPLETE seed{seed} {method}", flush=True)

    failures = []
    with ThreadPoolExecutor(max_workers=a.max_parallel) as pool:
        futures = {pool.submit(execute, *job): job[:2] for job in jobs}
        for future in as_completed(futures):
            try:
                future.result()
            except Exception as exc:
                seed, method = futures[future]
                failures.append((seed, method))
                print(f"FAILED seed{seed} {method}: {exc}", flush=True)
    if failures:
        raise SystemExit(f"Incomplete: {failures}")
    print(f"COMPLETE {len(jobs)} runs", flush=True)

if __name__ == "__main__":
    main()
