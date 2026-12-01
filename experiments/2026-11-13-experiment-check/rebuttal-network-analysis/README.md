# Rebuttal: network sensitivity (INFOCOM issue #2)

Existing re-evaluation inputs and policies are reused (GH200 x8, RAN 75%, Peak 6x, 600 requests, 70:30, BF16, all six methods). No modifications to previous experiment outputs.

| Axis | Values | Baseline |
|---|---|---|
| Router GPU backbone bandwidth (Gbps) | 1, 5, 10.7, 25, 100 | 10.7 |
| Inter-site KV propagation (ms) | 1, 5, 10, 20 | 5 |
| PP link bandwidth (Gbps) | 10, 25, 50, 128, 200 | 128 |
| PP link latency (us) | 10, 20, 50, 100, 500, 1000 | 20 |

One-factor-at-a-time; all other settings remain fixed. The original re-evaluation JSON uses 20 us PP link latency; the manuscript states 50 us. Both are explicitly tested. The router backbone CLI may affect more than inter-region KV transfers; do not interpret this as an isolated physical WAN link until routing implementation is checked. Intra-site KV propagation remains 50 us and APN fixed propagation remains 300.5 us. This does not model additional bandwidth contention.

## Run

Inside the existing Docker container, from repository root:
```bash
D=experiments/2026-11-13-experiment-check/rebuttal-network-analysis
python3 "$D/sweep.py" plan
python3 "$D/sweep.py" run --axes wan_gbps pp_gbps --seeds 1
python3 "$D/sweep.py" analyze --axes wan_gbps pp_gbps --seeds 1
# Full sweep (17 configurations x 6 methods x 3 seeds = 306 runs)
python3 "$D/sweep.py" run
python3 "$D/sweep.py" analyze
```

Existing inputs under sibling re-evaluation/inputs must exist. Results, logs, ASTRA inputs and generated configs are isolated per condition. Completed runs use the original worker resume logic. Do not run overlapping sweeps simultaneously. Analyze requires all selected runs, NumPy and Matplotlib. Error bars are min/max across seeds, not confidence intervals. Results are not yet executed or validated on the actual simulator.

Output: analysis/by_seed.csv (mean/p95/p99 TTFT, 2s attainment, token-level median/p99 TBT, VRAM wait, PP transfer, GPU inference), PDF/PNG line plots for each axis and metric. Compare matched PP/non-PP and migration/recompute methods to identify crossover points. Start with one seed and both bandwidth axes, then confirm with three seeds; the paper's five-seed protocol requires additional inputs before final publication.
