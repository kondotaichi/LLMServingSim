#!/usr/bin/env bash
set -euo pipefail
ROOT="$(git rev-parse --show-toplevel)"
STEP=experiments/2026-11-13-experiment-check/additional_evaluation_cpu_offload_and_fp8/STEP_02_ACTIVE_KV_SWAP_CHECK
docker run --rm --pull never --network none \
  -v "$ROOT:/app/LLMServingSim:ro" \
  -v "$ROOT/$STEP:/app/LLMServingSim/$STEP" \
  -w /app/LLMServingSim \
  llmservingsim-sim:local bash "$STEP/scripts/run.sh" "$@"
