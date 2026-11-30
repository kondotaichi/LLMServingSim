#!/usr/bin/env python3
"""Repeat the two STEP 04 swap methods with the CPU prefix tier enabled."""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[3]
sys.path.insert(0, str(HERE.parents[0] / "scripts"))
from common import run

METHODS = ("local_only_swap", "kv_redirect_pp_swap")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-parallel", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    inputs = ROOT / "experiments/2026-11-13-experiment-check/re-evaluation/inputs"
    target = HERE / "results_cpu_prefix_tier"
    cfg_root = inputs / "configs"
    placements = inputs / "placements"

    def run_one(method):
        base = method.removesuffix("_swap")
        pp = "pp2" if base.endswith("_pp") else "pp1"
        policy = "NEAREST_KV" if base == "local_only" else "NEAREST_CAPACITY_MULTI_PRESSURE_KV_RESERVE"
        cfg_path = cfg_root / f"{pp}.json"
        config = json.loads(cfg_path.read_text())
        destination = target / "seed1" / method
        run(destination, config, inputs / "workloads/seed1" / f"{pp}.jsonl", 600, [
            "--max-num-seqs", "1024", "--request-routing-policy", policy,
            "--gpu-backbone-bandwidth-gbps", "10.7", "--apn-fixed-propagation-ns", "300500",
            "--intra-site-kv-propagation-ns", "50000", "--inter-site-kv-propagation-ns", "5000000",
            "--kv-staging-bandwidth-gbytes-per-s", "297.8", "--kv-staging-latency-ns", "2650",
            "--geographic-users-csv", str(placements / "hongo_users_8gpu.csv"),
            "--geographic-gpus-csv", str(placements / "hongo_gh200_gpus.csv"),
            "--geographic-user-output", str(destination / "users.csv"),
            "--geographic-gpu-output", str(destination / "gpus.csv"),
            "--geographic-metadata-output", str(destination / "metadata.json"),
            "--run-id", f"cpu-prefix-tier-STEP04-1-{method}",
        ], True, [cfg_path, placements / "hongo_users_8gpu.csv", placements / "hongo_gh200_gpus.csv"], cpu_prefix_tier=True)

    if args.max_parallel == 1:
        for method in METHODS:
            run_one(method)
    else:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=args.max_parallel) as pool:
            list(pool.map(run_one, METHODS))
    print(f"COMPLETE {len(METHODS)} CPU prefix tier runs under {target}")


if __name__ == "__main__":
    main()
