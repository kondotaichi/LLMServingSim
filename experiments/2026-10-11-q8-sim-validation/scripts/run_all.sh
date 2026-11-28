#!/usr/bin/env bash
# Run every Q8 validation case (inside the simulator container, from the repo root).
# usage: run_all.sh [parallelism]   (FORCE=1 to overwrite existing results)
set -euo pipefail
EXP="experiments/2026-10-11-q8-sim-validation"
JOBS="${1:-8}"
MEASURED="${PP_MEASURED:-$EXP/data/measured/pp2/pp2-benchmark.csv}"

run_cases() {
  awk -F, 'NR > 1 {print $5}' "$EXP/results/cases.csv" \
    | xargs -P "$JOBS" -I{} bash "$EXP/scripts/run_case.sh" {}
}

# Pass 1: a priori, sensitivity and KV cases.
rm -f "$EXP/results/pp2_calibration.json"
python3 "$EXP/scripts/prepare.py"
run_cases
# Pass 2: fit the effective PP latency on concurrency=1 rows, then run pp2_calibrated.
python3 "$EXP/scripts/calibrate_pp.py" "$MEASURED"
python3 "$EXP/scripts/prepare.py"
run_cases
