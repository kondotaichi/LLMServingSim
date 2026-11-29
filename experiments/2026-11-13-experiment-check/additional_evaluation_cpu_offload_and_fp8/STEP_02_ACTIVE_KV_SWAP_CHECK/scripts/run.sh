#!/usr/bin/env bash
set -euo pipefail
STEP=experiments/2026-11-13-experiment-check/additional_evaluation_cpu_offload_and_fp8/STEP_02_ACTIVE_KV_SWAP_CHECK
python3 "$STEP/scripts/prepare.py"
MODES=("$@")
if [ "${#MODES[@]}" -eq 0 ]; then MODES=(no_swap prefix_only active_swap cpu_small cpu_zero); fi
for MODE in "${MODES[@]}"; do
  FLAGS=()
  CONFIG=pp1_bf16.json
  case "$MODE" in
    prefix_only) FLAGS=(--cpu-prefix-tier) ;;
    active_swap) FLAGS=(--cpu-kv-swap) ;;
    cpu_small) FLAGS=(--cpu-kv-swap); CONFIG=pp1_bf16_cpu_small.json ;;
    cpu_zero) FLAGS=(--cpu-kv-swap); CONFIG=pp1_bf16_cpu_zero.json ;;
  esac
  mkdir -p "$STEP/results/$MODE"
  set +e
  timeout 30s python3 -m serving --cluster-config "$STEP/configs/$CONFIG" --dataset "$STEP/configs/decode_growth.jsonl" --num-reqs 4 --request-routing-policy RR --max-num-seqs 4 --max-num-batched-tokens 64 --block-size 16 --dtype bfloat16 --kv-cache-dtype auto --enable-chunked-prefill --enable-prefix-caching --kv-transfer-accounting physical "${FLAGS[@]}" --no-cleanup-inputs --inputs-root "$PWD/$STEP/results/$MODE/inputs" --output "$PWD/$STEP/results/$MODE/requests.csv" --kv-offload-summary-output "$PWD/$STEP/results/$MODE/kv_offload.json" --log-level INFO > "$STEP/results/$MODE/run.log" 2>&1
  STATUS=$?
  set -e
  echo "$STATUS" > "$STEP/results/$MODE/exit_status.txt"
done
