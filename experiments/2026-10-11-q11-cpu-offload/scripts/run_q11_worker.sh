#!/usr/bin/env bash
# Q11 600-request comparison: Local Only / CPU KV Offload / Local PP / KV Redirect + PP.
# Every method runs with --kv-transfer-accounting physical so they share the
# same KV transfer semantics; only the CPU tier / swap flags differ.
set -euo pipefail

if [ "$#" -lt 2 ] || [ "$#" -gt 3 ]; then
  echo "usage: $0 <local_only|cpu_offload|cpu_offload_swap|pp_only|kv_redirect_pp|cpu_offload_pp> <peak: 1-6> [c2c_gbytes_per_s: 450|150|50]" >&2
  exit 2
fi

METHOD="$1"
PEAK="$2"
BW="${3:-450}"
case "$METHOD" in local_only|cpu_offload|cpu_offload_swap|pp_only|kv_redirect_pp|cpu_offload_pp) ;; *) exit 2 ;; esac
case "$PEAK" in 1|2|3|4|5|6) ;; *) exit 2 ;; esac
case "$BW" in 450|150|50) ;; *) exit 2 ;; esac

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXP_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd "$EXP_ROOT/../.." && pwd)"
EXP_REL="experiments/2026-10-11-q11-cpu-offload"
STORYLINE_03="experiments/2026-08-25-storyline/03_geographical_offload_merit"
STORYLINE_04="experiments/2026-08-25-storyline/04_proposed_method"
SOURCE_EXP="experiments/2026-08-21-local-hongo-workload-gh200-test"
PP1_DATASET="$STORYLINE_03/workloads_ai_70_30/hongo_peak_${PEAK}x_repeat600_seed1_ai70_30.jsonl"
PP2_DATASET="$STORYLINE_04/workloads_ran75_fixed_pp2/hongo_peak_${PEAK}x_repeat600_seed1_ai70_30_pp2.jsonl"
OFFLOAD_FLAGS=()

case "$METHOD" in
  local_only)
    POLICY="NEAREST_KV"; PP=1; DATASET="$PP1_DATASET" ;;
  cpu_offload)
    POLICY="NEAREST_KV"; PP=1; DATASET="$PP1_DATASET"
    OFFLOAD_FLAGS=(--cpu-prefix-tier) ;;
  cpu_offload_swap)
    POLICY="NEAREST_KV"; PP=1; DATASET="$PP1_DATASET"
    OFFLOAD_FLAGS=(--cpu-prefix-tier --cpu-kv-swap) ;;
  pp_only)
    POLICY="NEAREST_KV"; PP=2; DATASET="$PP2_DATASET" ;;
  kv_redirect_pp)
    POLICY="NEAREST_CAPACITY_MULTI_PRESSURE_KV_RESERVE"; PP=2; DATASET="$PP2_DATASET" ;;
  cpu_offload_pp)
    POLICY="NEAREST_KV"; PP=2; DATASET="$PP2_DATASET"
    OFFLOAD_FLAGS=(--cpu-prefix-tier --cpu-kv-swap) ;;
esac
CONFIG="$EXP_REL/configs/airan_ran75_c2c${BW}_pp${PP}.json"

RUN_NAME="peak_${PEAK}x_${METHOD}_c2c${BW}"
OUTPUT="$EXP_ROOT/results_600/$RUN_NAME"
LOG="$EXP_ROOT/logs_600/$RUN_NAME.log"
mkdir -p "$OUTPUT" "$EXP_ROOT/logs_600"

if [ -f "$OUTPUT/kv_offload.json" ] && [ -f "$OUTPUT/requests.csv" ]; then
  ROWS="$(awk 'END {print NR - 1}' "$OUTPUT/requests.csv")"
  if [ "$ROWS" -eq 600 ]; then
    echo "[$RUN_NAME skip complete]"
    exit 0
  fi
fi

cd "$REPO_ROOT"
export TEMPORARILY_DISABLE_PROTOBUF_VERSION_CHECK=true
echo "[$RUN_NAME start]"
python3 -m serving \
  --cluster-config "$CONFIG" \
  --dataset "$DATASET" \
  --request-routing-policy "$POLICY" \
  --num-reqs 600 \
  --max-num-seqs 1024 \
  --max-num-batched-tokens 8192 \
  --block-size 16 \
  --dtype bfloat16 \
  --kv-cache-dtype auto \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --kv-transfer-accounting physical \
  "${OFFLOAD_FLAGS[@]}" \
  --gpu-backbone-bandwidth-gbps 10.7 \
  --apn-fixed-propagation-ns 300500 \
  --intra-site-kv-propagation-ns 50000 \
  --inter-site-kv-propagation-ns 5000000 \
  --kv-staging-bandwidth-gbytes-per-s 297.8 \
  --kv-staging-latency-ns 2650 \
  --inputs-root "/tmp/astra_runs/q11_${RUN_NAME}" \
  --output "$OUTPUT/requests.csv" \
  --kv-offload-summary-output "$OUTPUT/kv_offload.json" \
  --geographic-user-output "$OUTPUT/users.csv" \
  --geographic-gpu-output "$OUTPUT/gpus.csv" \
  --geographic-metadata-output "$OUTPUT/metadata.json" \
  --geographic-users-csv "$SOURCE_EXP/placements/hongo_users_8gpu.csv" \
  --geographic-gpus-csv "$SOURCE_EXP/placements/hongo_gh200_gpus.csv" \
  --run-id "q11-${RUN_NAME}" \
  --log-level WARNING \
  > "$LOG" 2>&1
echo "[$RUN_NAME complete]"
