# #4 Arrival-rate and regional-demand sensitivity

Fixed RAN reserve 75% (23.89425 GiB/GPU), eight GH200 GPUs, all six methods, 600 requests per case, seed 1. WAN 10.7 Gbps, PP 128 Gbps, same scheduler and model configuration as #2.

| Case | Peak | Tokyo:Kagoshima |
|---|---:|---:|
| baseline | 6x | 70:30 |
| peak3_ai70_30 | 3x | 70:30 |
| peak6_ai50_50 | 6x | 50:50 |

Peak3 doubles baseline send times and recomputes arrival time using the original uplink delay, preserving all other request characteristics. The balanced case deterministically selects whole Tokyo sessions totaling exactly 120 requests and reassigns them to Kagoshima GPUs, following the existing workload generation convention (synthetic site assignment, original user coordinates and uplink delay, recalculated GPU distance fields). The arrival schedule and request token lengths/reuse remain unchanged. PP2 maps physical GPUs to groups. The preparation fails if exact whole-session reassignment is impossible; no partial sessions are moved.

```bash
D=experiments/2026-11-13-experiment-check/rebuttal-load-analysis
python3 "$D/sweep.py" prepare --seeds 1 --reuse-network-baseline
python3 "$D/sweep.py" run --seeds 1 --workers 6 --reuse-network-baseline
python3 "$D/sweep.py" analyze --seeds 1 --reuse-network-baseline
cat "$D/analysis/by_seed.csv"
```

With a complete #2 baseline, 12 new runs; otherwise 18. Opt into reuse only when simulator/profile/workload provenance matches. The script checks baseline config equality and CSV completeness, not historical code provenance. Run and analyze with identical flags. Six parallel runs, two waves nominally; runtime depends on hardware and workload, not guaranteed under an hour. Local outputs are isolated; existing completed runs are skipped. Per-run timeout defaults to 4 hours. Generated workload files are protected from differing overwrite.

Mean/p95/p99 TTFT, TBT, mean VRAM wait, wait occurrence, 2s attainment, redirected request count (rerouted flag), and actual KV transfer count (positive kv_migration_latency_ns; local prefix seeding has zero migration latency) are collected. Redirection count includes intra- and inter-site redirects. Nine PDF/PNG plots are generated. Single-seed results do not establish statistical robustness. The preparation was tested with synthetic fixtures, not a full simulator run.
