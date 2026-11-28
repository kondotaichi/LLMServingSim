# Phase A: idle CPU–GPU copies

Source: user-provided Miyabi output, job 4319829.opbs, mg0038, NVIDIA GH200 120GB, PyTorch 2.10.0+cu130, CUDA 13.0. 12 sizes from 4 KiB to 1 GiB; 30 repetitions per condition. Host wall clock includes copy submission and synchronization. Raw samples remain on Miyabi; no raw data reconstructed.

| Memory | Direction | Fit BW (GB/s) | Intercept (ns) | Max relative error |
|---|---|---:|---:|---:|
| pinned | H2D | 425.2006 | 17108.77 | 8.32% |
| pinned | D2H | 298.0972 | 16274.41 | 2.31% |
| pageable | H2D | 424.9712 | 20439.51 | 28.32% |
| pageable | D2H | 298.1405 | 19053.30 | 2.45% |

At 1 GiB per direction, pinned H2D alone 2.541652 ms, D2H alone 3.6184125 ms, duplex 4.093264 ms (524.638 GB/s aggregate); pageable duplex 6.165904 ms (348.284 GB/s aggregate). The pinned duplex completion is 13.1% slower than D2H alone; independent full-duplex devices may underestimate contention. The fitted intercept is an effective host operation overhead, not physical C2C latency. Directional bandwidth and overhead are provisional; do not update simulator defaults until Phase B and transfer granularity are checked.


# Phase B: CUDA events and synthetic compute overlap

Source: user-provided summary.csv and meta.json from job 4320663.opbs, mg0038, same GH200 and PyTorch/CUDA versions as Phase A. Pinned memory, nine sizes 4 KiB–1 GiB, 20 repetitions, 5 warmups. Synthetic 16 BF16 GEMMs per compute trial (M=1024/16, K=N=8192), eight copies per overlap trial; not actual vLLM inference.

## Idle one-copy linear fits
Unweighted least squares on the nine reported per-size medians, T_ns=L_ns+S_bytes/BW_GB/s.

| Workload label | Direction | CUDA event BW | CUDA event L (us) | Wall BW | Wall L (us) | Event max relative error |
|---|---|---:|---:|---:|---:|---:|
| decode_like | H2D | 424.47 | 10.23 | 424.22 | 33.73 | 17.2% |
| decode_like | D2H | 298.20 | 8.86 | 298.06 | 32.13 | 23.1% |
| prefill_like | H2D | 425.16 | 14.80 | 424.99 | 38.92 | 49.4% |
| prefill_like | D2H | 298.72 | 16.02 | 298.61 | 39.82 | 73.6% |

Bandwidth is reproducible (~425/298 GB/s). Fixed intercept is timing-path dependent; event intervals may contain enqueue gaps, and Phase B wall timings include extra event instrumentation and synchronization. Do not subtract Phase A and Phase B intercepts to infer physical latency.

## Concurrent copies and synthetic GEMMs
Copy slowdown relative to eight idle copies, compute slowdown relative to compute-only trial. Overlap fraction = median reported stream interval overlap / median copy interval (not physical hardware utilization).

| Copy size | Decode H2D | Decode D2H | Prefill H2D | Prefill D2H | Decode H2D overlap fraction |
|---|---:|---:|---:|---:|---:|
| 1 MiB | 1.783 | 1.953 | 1.117 | 1.181 | 100% |
| 16 MiB | 1.507 | 1.249 | 1.009 | 0.982 | 86.5% |
| 64 MiB | 1.140 | 1.056 | 1.009 | 1.030 | 31.0% |
| 128 MiB | 1.071 | 1.028 | 1.008 | 1.005 | 16.7% |
| 512 MiB | 1.018 | 1.007 | 1.000 | 1.001 | 4.4% |

Large transfers have a smaller overlap fraction, so their lower overall slowdown does not establish negligible instantaneous contention. Decode compute slowdown reaches ~1.065 H2D and ~1.041 D2H. Prefill compute ratios below one (e.g. 0.83) are not evidence of a beneficial copy effect; uncontrolled timing/order/clock effects may explain them. Stream interval overlap is not proof of simultaneous hardware execution.

## Decision for next step
- GPU microbenchmark phases A/B completed. Use directional 425/298 GB/s for provisional transfer modeling. For explicit synchronized transfer operations use Phase A effective intercepts 17109/16274 ns as candidates; retain original 2650 ns as a sensitivity case, checking for double-counting and actual copy granularity before adoption.
- Existing single-bandwidth config cannot express both directions. Consider directional config in subsequent simulator work; if temporarily using 298 GB/s for both, label conservative for standalone H2D only, not a bound on simultaneous/contended copies.
- Keep independent transfer/compute baseline first; do not extrapolate synthetic slowdown factors directly to vLLM or claim no contention. Duplex and compute sensitivity/real-vLLM validation remain relevant in STEP 04.
- Proceed to STEP 02 Active KV Swap functionality with existing settings as needed; no simulator defaults have been modified. Actual KV block/packing costs and PP2/real-inference validation remain open.
