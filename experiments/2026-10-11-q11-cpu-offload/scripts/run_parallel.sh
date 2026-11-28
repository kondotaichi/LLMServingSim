#!/usr/bin/env bash
# Run smoke.sh jobs in parallel; one job per line of the spec file:
#   <name> <peak> <num_reqs> <CONFIG path> [extra serving args...]
set -uo pipefail
SPEC="$1"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
while read -r name peak nreq config rest; do
  [ -z "$name" ] && continue
  case "$name" in \#*) continue ;; esac
  # shellcheck disable=SC2086
  ( start=$(date +%s); CONFIG="$config" "$SCRIPT_DIR/smoke.sh" "$name" "$peak" "$nreq" $rest; \
    echo "[$name exit=$? $(( $(date +%s) - start ))s]" ) &
done < "$SPEC"
wait
echo "[all done]"
