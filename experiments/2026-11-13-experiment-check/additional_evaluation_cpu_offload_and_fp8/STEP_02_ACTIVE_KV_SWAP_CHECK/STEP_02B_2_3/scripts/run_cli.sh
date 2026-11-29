#!/usr/bin/env bash
# Run inside an existing Linux simulator environment; preserve STEP 02B outputs.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FOLLOWUP="$(cd "$SCRIPT_DIR/.." && pwd)"
STEP="$(cd "$FOLLOWUP/.." && pwd)"
ROOT="$(cd "$STEP/../../../.." && pwd)"
STEP_REL="${STEP#"$ROOT/"}"
cd "$ROOT"
export TEMPORARILY_DISABLE_PROTOBUF_VERSION_CHECK=true
LIMIT="${LIMIT_SECONDS:-30}"
OUT="$FOLLOWUP/results/cli_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$OUT"
failed=0
MODES=("$@")
if [ "${#MODES[@]}" -eq 0 ]; then
    MODES=(no_swap prefix_only active_swap cpu_small cpu_zero)
fi
for mode in "${MODES[@]}"; do
    config=pp1_bf16.json
    flags=()
    case "$mode" in
        no_swap) ;;
        prefix_only) flags=(--cpu-prefix-tier) ;;
        active_swap) flags=(--cpu-kv-swap) ;;
        cpu_small) flags=(--cpu-kv-swap); config=pp1_bf16_cpu_small.json ;;
        cpu_zero) flags=(--cpu-kv-swap); config=pp1_bf16_cpu_zero.json ;;
        *) echo "Unknown mode: $mode" >&2; exit 2 ;;
    esac
    mkdir -p "$OUT/$mode"
    status=0
    timeout --kill-after=5s "${LIMIT}s" python3 -m serving \
        --cluster-config "$STEP_REL/configs/$config" \
        --dataset "$STEP_REL/configs/decode_growth.jsonl" \
        --num-reqs 4 --request-routing-policy RR \
        --max-num-seqs 4 --max-num-batched-tokens 64 --block-size 16 \
        --dtype bfloat16 --kv-cache-dtype auto \
        --enable-chunked-prefill --enable-prefix-caching \
        --kv-transfer-accounting physical "${flags[@]}" \
        --no-cleanup-inputs --inputs-root "$OUT/$mode/inputs" \
        --run-id "step02b-followup-$(basename "$OUT")-$mode" \
        --output "$OUT/$mode/requests.csv" \
        --kv-offload-summary-output "$OUT/$mode/kv_offload.json" \
        --log-level INFO > "$OUT/$mode/run.log" 2>&1 || status=$?
    if [ "$status" -eq 0 ]; then
        python3 -c 'import csv, sys
with open(sys.argv[1]) as handle:
    rows = list(csv.DictReader(handle))
assert len(rows) == 4 and len({row["request id"] for row in rows}) == 4
' "$OUT/$mode/requests.csv" \
            >> "$OUT/$mode/run.log" 2>&1 || status=$?
        if [ "$mode" = active_swap ] && [ "$status" -eq 0 ]; then
            python3 "$STEP/scripts/check_swaps.py" "$OUT/$mode/requests.csv" \
                --expected-requests 4 --expect swap \
                >> "$OUT/$mode/run.log" 2>&1 || status=$?
        fi
    fi
    printf '%s\n' "$status" > "$OUT/$mode/exit_status.txt"
    printf '[%s exit=%s] %s\n' "$mode" "$status" "$OUT/$mode"
    if [ "$status" -ne 0 ]; then failed=1; fi
done
exit "$failed"
