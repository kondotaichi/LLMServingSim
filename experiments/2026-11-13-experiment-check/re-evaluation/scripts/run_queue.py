"""Run all seed/method pairs with up to six concurrent workers."""

import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import subprocess


METHODS = (
    "local_only", "redirect_cold", "kv_redirect_only",
    "pp_only", "redirect_cold_pp", "kv_redirect_pp",
)
WORKER = Path(__file__).resolve().with_name("run_worker.sh")


def run_job(seed, method):
    print(f"[seed {seed}: {method} starting]", flush=True)
    env = dict(os.environ, PEAK6_REPRO_SEED=str(seed))
    result = subprocess.run(["bash", str(WORKER), method, "6"], env=env)
    status = "complete" if result.returncode == 0 else f"failed ({result.returncode})"
    print(f"[seed {seed}: {method} {status}]", flush=True)
    return result.returncode


def main():
    failed = False
    with ThreadPoolExecutor(max_workers=6) as executor:
        jobs = {
            executor.submit(run_job, seed, method): (seed, method)
            for seed in (1, 2, 3)
            for method in METHODS
        }
        for job in as_completed(jobs):
            seed, method = jobs[job]
            try:
                if job.result() != 0:
                    failed = True
            except Exception as exc:
                print(f"[seed {seed}: {method} failed: {exc}]", flush=True)
                failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
