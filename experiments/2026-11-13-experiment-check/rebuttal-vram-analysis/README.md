# #3 VRAM reservation sensitivity

Compare all six methods at RAN reservation 50/60/70/75/80% (95.577 GiB physical GPU memory; 75% exactly matches the existing 23.89425 GiB config). Peak 6x, existing seed workloads, GH200 BF16, eight GPUs, WAN 10.7 Gbps, PP 128 Gbps, identical networking and scheduling settings to #2. Only the per-GPU memory capacity changes.

Run from repository root inside the existing rebuttal Docker container:

```bash
D=experiments/2026-11-13-experiment-check/rebuttal-vram-analysis
python3 "$D/sweep.py" preflight --seeds 1 --reuse-network-baseline
python3 "$D/sweep.py" run --seeds 1 --workers 2 --reuse-network-baseline
python3 "$D/sweep.py" analyze --seeds 1 --reuse-network-baseline
```

The reuse flag is opt-in: use it only if the network baseline used the same simulator, profiles, and workload inputs. Config equality and 600-row CSV completeness are checked automatically; these checks alone do not prove provenance. Without the flag, all 30 runs are performed. With a complete matching #2 baseline, 24 new runs are needed. Use identical options for run and analyze. Existing complete local runs are skipped. Outputs and logs are isolated. No raw logs are committed.

Preflight checks estimated largest individual request memory using block-rounded BF16 KV and approximate baseline non-KV overhead, not exact simulator allocation. If a ratio fails this screening, use --ratios 50 60 70 75 and investigate 80% separately; do not treat unservable requests as zero latency. Each run has a configurable 4-hour timeout, and a timeout is not a measured TTFT. Capture logs for failed runs. Full simulation has not been executed by the author of these scripts.

Analysis writes analysis/by_seed.csv and eight PDF/PNG graphs (mean/p95/p99 TTFT, median/p99 TBT, mean capacity wait, capacity-wait occurrence rate, and TTFT <=2s). Error bars, if multiple seeds, show min/max, not confidence intervals.
