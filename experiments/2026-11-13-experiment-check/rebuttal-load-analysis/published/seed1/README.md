# Load sensitivity (seed 1)

18 conditions, 600 requests per run: 12 new simulations and six reused network baseline runs. CSV transcribed from complete terminal output. See parent README for fixed configuration. No raw request traces included.

- At 3x / 70:30, PP eliminates capacity waiting and no redirects occur with PP; all six methods meet 2 s for all requests.
- At 6x / 50:50, PP alone improves substantially; the proposed method still has the lowest mean TTFT (141.6 ms vs 173.0 ms for PP alone).
- Proposed KV migrations: 178 at 6x / 70:30, 0 at 3x / 70:30, 97 at 6x / 50:50. Counts include intra- and inter-site transfers.
- At 6x / 50:50, cold redirection has worse mean TTFT than local-only; capacity-triggered redirection need not improve latency when aggregate resources are pressured. A causal attribution requires deeper trace analysis.
- Single seed and three conditions only; not a statistical robustness claim.

Regenerate the figure with python3 plot_load_sensitivity.py (matplotlib).
