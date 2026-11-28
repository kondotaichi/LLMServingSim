#!/usr/bin/env bash
# Small CPU-offload smoke runs: smoke.sh <name> <peak> <num_reqs> [extra serving args...]
set -euo pipefail
NAME="$1"; PEAK="$2"; NREQ="$3"; shift 3
# PEAK may carry a workload variant, e.g. 5:tok4x -> hongo_peak_5x_..._ai70_30_tok4x.jsonl
WL_SUFFIX=""
case "$PEAK" in *:*) WL_SUFFIX="_${PEAK#*:}"; PEAK="${PEAK%%:*}" ;; esac
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXP_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd "$EXP_ROOT/../.." && pwd)"
S03="experiments/2026-08-25-storyline/03_geographical_offload_merit"
S04="experiments/2026-08-25-storyline/04_proposed_method"
SRC="experiments/2026-08-21-local-hongo-workload-gh200-test"
OUT="$EXP_ROOT/results_smoke/$NAME"
mkdir -p "$OUT" "$EXP_ROOT/logs_smoke"
cd "$REPO_ROOT"
export TEMPORARILY_DISABLE_PROTOBUF_VERSION_CHECK=true
python3 -m serving \
  --cluster-config "${CONFIG:-$S04/configs/airan_ran29_2_pp1.json}" \
  --dataset "${DATASET:-$S03/workloads_ai_70_30/hongo_peak_${PEAK}x_repeat600_seed1_ai70_30${WL_SUFFIX}.jsonl}" \
  --request-routing-policy "${POLICY:-NEAREST_KV}" \
  --num-reqs "$NREQ" \
  --max-num-seqs 1024 \
  --max-num-batched-tokens 8192 \
  --block-size 16 \
  --dtype bfloat16 \
  --kv-cache-dtype auto \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --gpu-backbone-bandwidth-gbps 10.7 \
  --apn-fixed-propagation-ns 300500 \
  --intra-site-kv-propagation-ns 50000 \
  --inter-site-kv-propagation-ns 5000000 \
  --kv-staging-bandwidth-gbytes-per-s 297.8 \
  --kv-staging-latency-ns 2650 \
  --inputs-root "/tmp/astra_runs/q11_smoke_${NAME}" \
  --output "$OUT/requests.csv" \
  --geographic-user-output "$OUT/users.csv" \
  --geographic-gpu-output "$OUT/gpus.csv" \
  --geographic-metadata-output "$OUT/metadata.json" \
  --geographic-users-csv "$SRC/placements/hongo_users_8gpu.csv" \
  --geographic-gpus-csv "$SRC/placements/hongo_gh200_gpus.csv" \
  --run-id "q11-smoke-${NAME}" \
  --kv-offload-summary-output "$OUT/kv_offload.json" \
  --log-level WARNING \
  "$@" > "$EXP_ROOT/logs_smoke/$NAME.log" 2>&1
echo "[$NAME done]"
