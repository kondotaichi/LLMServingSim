#!/usr/bin/env bash
# Run one Q8 validation case inside the simulator container.
# usage: run_case.sh <run_name>   (run from the repository root, inside the container)
set -euo pipefail

RUN_NAME="$1"
EXP="experiments/2026-10-11-q8-sim-validation"
ROW="$(awk -F, -v r="$RUN_NAME" 'NR > 1 && $5 == r' "$EXP/results/cases.csv")"
if [ -z "$ROW" ]; then
  echo "unknown run_name: $RUN_NAME" >&2
  exit 2
fi
IFS=, read -r TRACK CASE INPUT CONC _ CONFIG DATASET NUM_REQS MAX_SEQS MAX_TOKENS EXTRA <<< "$ROW"

OUT_DIR="$EXP/results/sim/$TRACK"
mkdir -p "$OUT_DIR" "$EXP/logs"
OUTPUT="$OUT_DIR/$RUN_NAME.csv"
if [ -f "$OUTPUT" ] && [ "${FORCE:-0}" != "1" ]; then
  echo "[$RUN_NAME skip: exists]"
  exit 0
fi

export TEMPORARILY_DISABLE_PROTOBUF_VERSION_CHECK=true
# shellcheck disable=SC2086
python3 -m serving \
  --cluster-config "$CONFIG" \
  --dataset "$DATASET" \
  --num-reqs "$NUM_REQS" \
  --max-num-seqs "$MAX_SEQS" \
  --max-num-batched-tokens "$MAX_TOKENS" \
  --block-size 16 \
  --dtype bfloat16 \
  --kv-cache-dtype auto \
  --enable-chunked-prefill \
  $EXTRA \
  --inputs-root "/tmp/astra_runs/q8_$RUN_NAME" \
  --run-id "q8-$RUN_NAME" \
  --output "$OUTPUT" \
  --log-level WARNING \
  > "$EXP/logs/$RUN_NAME.log" 2>&1
echo "[$RUN_NAME done]"
