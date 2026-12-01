#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -ne 2 ]; then
  echo "usage: $0 <local_only|redirect_cold|kv_redirect_only|pp_only|redirect_cold_pp|kv_redirect_pp> <peak: 6>" >&2
  exit 2
fi

METHOD="$1"
PEAK="$2"
case "$METHOD" in local_only|redirect_cold|kv_redirect_only|pp_only|redirect_cold_pp|kv_redirect_pp) ;; *) exit 2 ;; esac
case "$PEAK" in 6) ;; *) exit 2 ;; esac

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXP_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd "$EXP_ROOT/../../.." && pwd)"
SEED="${PEAK6_REPRO_SEED:-1}"
case "$SEED" in 1|2|3) ;; *) echo "Unsupported seed: $SEED" >&2; exit 2 ;; esac
case "$METHOD" in
  local_only|pp_only) POLICY="NEAREST_KV" ;;
  redirect_cold|redirect_cold_pp) POLICY="NEAREST_CAPACITY_MULTI_PRESSURE_COLD_RESERVE" ;;
  kv_redirect_only|kv_redirect_pp) POLICY="NEAREST_CAPACITY_MULTI_PRESSURE_KV_RESERVE" ;;
esac

BASE="$(cd "$EXP_ROOT/../re-evaluation" && pwd)"
: "${NETWORK_CASE:?NETWORK_CASE required}"
CONFIG="$EXP_ROOT/configs/$NETWORK_CASE/pp1.json"
DATASET="$BASE/inputs/workloads/seed${SEED}/pp1.jsonl"
case "$METHOD" in
  pp_only|redirect_cold_pp|kv_redirect_pp)
    CONFIG="$EXP_ROOT/configs/$NETWORK_CASE/pp2.json"
    DATASET="$BASE/inputs/workloads/seed${SEED}/pp2.jsonl"
    ;;
esac
OUTPUT_ROOT="$EXP_ROOT/results/$NETWORK_CASE/seed${SEED}"
LOG_ROOT="$EXP_ROOT/logs/$NETWORK_CASE/seed${SEED}"

RUN_NAME="${NETWORK_CASE}_peak_${PEAK}x_${METHOD}_ran75_fixed"
if [ "$SEED" != 1 ]; then
  RUN_NAME="${RUN_NAME}_seed${SEED}"
fi
OUTPUT="$OUTPUT_ROOT/$METHOD"
LOG="$LOG_ROOT/$METHOD.log"
mkdir -p "$OUTPUT" "$LOG_ROOT"

if [ -f "$OUTPUT/requests.csv" ]; then
  ROWS="$(awk 'END {print NR - 1}' "$OUTPUT/requests.csv")"
  HEADER="$(head -n 1 "$OUTPUT/requests.csv")"
  if [ "$ROWS" -eq 600 ] && [[ "$HEADER" == *gpu_inference_ns* ]] && [[ "$HEADER" == *pp_transfer_ns* ]]; then
    echo "[$RUN_NAME skip complete]"
    exit 0
  fi
fi

cd "$REPO_ROOT"
export TEMPORARILY_DISABLE_PROTOBUF_VERSION_CHECK=true
echo "[$RUN_NAME start]"
if python3 -m serving \
  --cluster-config "${CONFIG#"$REPO_ROOT/"}" \
  --dataset "${DATASET#"$REPO_ROOT/"}" \
  --request-routing-policy "$POLICY" \
  --num-reqs 600 \
  --max-num-seqs 1024 \
  --max-num-batched-tokens 8192 \
  --block-size 16 \
  --dtype bfloat16 \
  --kv-cache-dtype auto \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --gpu-backbone-bandwidth-gbps "${WAN_GBPS:?}" \
  --apn-fixed-propagation-ns 300500 \
  --intra-site-kv-propagation-ns 50000 \
  --inter-site-kv-propagation-ns "${WAN_NS:?}" \
  --kv-staging-bandwidth-gbytes-per-s 297.8 \
  --kv-staging-latency-ns 2650 \
  --inputs-root "$EXP_ROOT/astra_inputs/$NETWORK_CASE/seed${SEED}/$METHOD" \
  --output "$OUTPUT/requests.csv" \
  --geographic-user-output "$OUTPUT/users.csv" \
  --geographic-gpu-output "$OUTPUT/gpus.csv" \
  --geographic-metadata-output "$OUTPUT/metadata.json" \
  --geographic-users-csv "$BASE/inputs/placements/hongo_users_8gpu.csv" \
  --geographic-gpus-csv "$BASE/inputs/placements/hongo_gh200_gpus.csv" \
  --run-id "storyline-04-ran75-fixed-${RUN_NAME}" \
  --log-level WARNING \
  > "$LOG" 2>&1; then
  :
else
  status=$?
  echo "[$RUN_NAME failed: exit $status] Log: $LOG" >&2
  tail -n 60 "$LOG" >&2
  exit "$status"
fi
echo "[$RUN_NAME complete]"
