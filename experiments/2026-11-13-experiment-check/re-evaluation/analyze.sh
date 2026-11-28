#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python3 "$ROOT/scripts/summarize_peak6_repro.py"
python3 "$ROOT/scripts/plot_peak6_repro.py"
python3 "$ROOT/scripts/plot_peak6_breakdown_seed_ranges.py"
