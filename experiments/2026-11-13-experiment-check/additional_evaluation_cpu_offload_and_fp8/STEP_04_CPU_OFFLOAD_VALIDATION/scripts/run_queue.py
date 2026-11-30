#!/usr/bin/env python3
"""Run STEP 04 methods with a bounded, completion-driven worker queue."""

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
import subprocess
import sys


HERE = Path(__file__).resolve().parents[1]
RUNNER = HERE.parent / "STEP_05_CPU_OFFLOAD_SIMULATION" / "scripts" / "run.py"
METHODS = [
    "local_only",
    "pp_only",
    "redirect_cold",
    "redirect_cold_pp",
    "kv_redirect_only",
    "kv_redirect_pp",
    "local_only_swap",
    "kv_redirect_pp_swap",
]


def run_method(method, log_path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, str(RUNNER), "--pilot", "--methods", method]
    with log_path.open("w") as log:
        result = subprocess.run(command, cwd=HERE.parents[3], stdout=log,
                                stderr=subprocess.STDOUT, check=False)
    return result.returncode


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-parallel", type=int, default=4, choices=range(1, 5))
    args = parser.parse_args()

    destinations = [HERE / "results" / "seed1" / method for method in METHODS]
    existing = [path for path in destinations if path.exists()]
    if existing:
        raise FileExistsError("Refusing to overwrite existing runs: "
                              + ", ".join(str(path) for path in existing))
    if not RUNNER.is_file():
        raise FileNotFoundError(RUNNER)

    pending = list(METHODS)
    running = {}
    failures = []
    log_root = HERE / "logs" / "pilot_seed1"

    with ThreadPoolExecutor(max_workers=args.max_parallel) as pool:
        while pending or running:
            while pending and len(running) < args.max_parallel:
                method = pending.pop(0)
                print(f"START {method}", flush=True)
                future = pool.submit(run_method, method, log_root / f"{method}.log")
                running[future] = method

            completed, _ = wait(running, return_when=FIRST_COMPLETED)
            for future in completed:
                method = running.pop(future)
                return_code = future.result()
                print(f"DONE {method} exit={return_code}", flush=True)
                if return_code:
                    failures.append((method, return_code))

    if failures:
        raise RuntimeError(f"STEP 04 runs failed: {failures}")
    print(f"COMPLETE {len(METHODS)} methods", flush=True)


if __name__ == "__main__":
    main()
