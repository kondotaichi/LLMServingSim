# Bandwidth sensitivity (seed 1)

Snapshot of the 54 completed runs (600 requests each), from the provided `sweep.py analyze --axes wan_gbps pp_gbps --seeds 1` terminal output. The final pasted CSV row was truncated after the TBT metrics; its three latency breakdown fields are deliberately blank, not zero. All TTFT and TBT metrics are complete. Raw request logs are not included.

- WAN sweep: 1, 5, 10.7, 25, 100 Gbps; PP bandwidth fixed at 128 Gbps.
- PP sweep: 10, 25, 50, 128, 200 Gbps; WAN bandwidth fixed at 10.7 Gbps.
- WAN latency 5 ms, PP latency 20 us, RAN reservation 75%, peak 6x.
- The proposed method has the lowest mean TTFT at tested WAN bandwidths >=5 Gbps and all tested PP bandwidths. At WAN 1 Gbps, recomputation + PP outperforms it.
- Single seed; no claim of statistical robustness. PP transfer metric is zero in the pasted rows; its accounting requires verification.

Regenerate the two-panel graph with `python3 plot_network_sensitivity.py` (matplotlib).
