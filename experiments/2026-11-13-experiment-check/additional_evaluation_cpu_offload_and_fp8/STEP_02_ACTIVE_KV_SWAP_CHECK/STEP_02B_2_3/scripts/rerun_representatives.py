#!/usr/bin/env python3
"""Rerun four seed-1 evaluation conditions in isolated output directories."""

import argparse
import os
from pathlib import Path
import signal
import subprocess
import sys


HERE = Path(__file__).resolve().parents[1]
ROOT = next(parent for parent in HERE.parents if (parent / "serving/core").is_dir())
EVALUATION = ROOT / "experiments/2026-11-13-experiment-check/re-evaluation"
OUTPUT = HERE / "results/representative_after_fix"
METHODS = {
    "local_only": ("pp1", "NEAREST_KV"),
    "pp_only": ("pp2", "NEAREST_KV"),
    "kv_redirect_only": ("pp1", "NEAREST_CAPACITY_MULTI_PRESSURE_KV_RESERVE"),
    "kv_redirect_pp": ("pp2", "NEAREST_CAPACITY_MULTI_PRESSURE_KV_RESERVE"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=METHODS, action="append")
    parser.add_argument("--timeout-seconds", type=int, default=1200)
    parser.add_argument("--output-root", type=Path, default=OUTPUT)
    parser.add_argument("--diagnose-stall", action="store_true")
    args = parser.parse_args()
    failed = []
    for method, (parallelism, policy) in METHODS.items():
        if args.method and method not in args.method:
            continue
        destination = args.output_root / method
        destination.mkdir(parents=True, exist_ok=True)
        run_id = f"step02b3-seed1-peak6-{method}"
        command = [
            sys.executable, "-m", "serving",
            "--cluster-config", str((EVALUATION / f"inputs/configs/{parallelism}.json").relative_to(ROOT)),
            "--dataset", str((EVALUATION / f"inputs/workloads/seed1/{parallelism}.jsonl").relative_to(ROOT)),
            "--request-routing-policy", policy,
            "--num-reqs", "600",
            "--max-num-seqs", "1024",
            "--max-num-batched-tokens", "8192",
            "--block-size", "16",
            "--dtype", "bfloat16",
            "--kv-cache-dtype", "auto",
            "--enable-chunked-prefill",
            "--enable-prefix-caching",
            "--gpu-backbone-bandwidth-gbps", "10.7",
            "--apn-fixed-propagation-ns", "300500",
            "--intra-site-kv-propagation-ns", "50000",
            "--inter-site-kv-propagation-ns", "5000000",
            "--kv-staging-bandwidth-gbytes-per-s", "297.8",
            "--kv-staging-latency-ns", "2650",
            "--inputs-root", str(destination / "inputs"),
            "--output", str(destination / "requests.csv"),
            "--geographic-user-output", str(destination / "users.csv"),
            "--geographic-gpu-output", str(destination / "gpus.csv"),
            "--geographic-metadata-output", str(destination / "metadata.json"),
            "--kv-offload-summary-output", str(destination / "kv_summary.json"),
            "--geographic-users-csv", str((EVALUATION / "inputs/placements/hongo_users_8gpu.csv").relative_to(ROOT)),
            "--geographic-gpus-csv", str((EVALUATION / "inputs/placements/hongo_gh200_gpus.csv").relative_to(ROOT)),
            "--run-id", run_id,
            "--log-level", "WARNING",
        ]
        if args.diagnose_stall:
            command.extend(["--kv-stall-diagnostic-output",
                            str(destination / "stall_snapshot.json")])
        print(f"[{method} start]", flush=True)
        environment = dict(os.environ, TEMPORARILY_DISABLE_PROTOBUF_VERSION_CHECK="true")
        with (destination / "command.txt").open("w") as stream:
            stream.write(" ".join(command) + "\n")
        with (destination / "run.log").open("w") as stream:
            process = subprocess.Popen(command, cwd=ROOT, env=environment,
                                       stdout=stream, stderr=subprocess.STDOUT,
                                       start_new_session=True)
            try:
                returncode = process.wait(timeout=args.timeout_seconds)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                returncode = 124
        (destination / "exit_code.txt").write_text(f"{returncode}\n")
        print(f"[{method} exit={returncode}]", flush=True)
        if returncode:
            failed.append(method)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
