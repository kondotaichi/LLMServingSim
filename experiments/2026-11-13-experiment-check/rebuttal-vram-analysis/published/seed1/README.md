# VRAM reservation sensitivity, seed 1

30 conditions (24 new simulations and six reused network-baseline runs at 75%), 600 requests per run. All entries are from the supplied complete terminal CSV. Physical VRAM 95.577 GiB, peak 6x, WAN 10.7 Gbps, PP 128 Gbps; see parent README.

The proposed method has the smallest mean TTFT at 75% and 80%, but not at 50–70%. At 50% no capacity waiting occurs, and PP increases TTFT. At 70% load balancing alone largely eliminates VRAM waiting. At 80% the proposed method remains best but only 83.83% of requests meet 2 s. Signs of PP advantage depend on the redirection policy. This is a single-seed evaluation and does not establish an exact crossover or statistical robustness.

Run python3 plot_vram_sensitivity.py to regenerate the two-panel graph (matplotlib). Raw request traces are not included.
