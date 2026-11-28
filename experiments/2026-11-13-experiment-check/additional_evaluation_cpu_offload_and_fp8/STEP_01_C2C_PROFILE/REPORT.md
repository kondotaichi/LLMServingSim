# Phase A: idle CPU–GPU copies

Source: user-provided Miyabi output, job 4319829.opbs, mg0038, NVIDIA GH200 120GB, PyTorch 2.10.0+cu130, CUDA 13.0. 12 sizes from 4 KiB to 1 GiB; 30 repetitions per condition. Host wall clock includes copy submission and synchronization. Raw samples remain on Miyabi; no raw data reconstructed.

| Memory | Direction | Fit BW (GB/s) | Intercept (ns) | Max relative error |
|---|---|---:|---:|---:|
| pinned | H2D | 425.2006 | 17108.77 | 8.32% |
| pinned | D2H | 298.0972 | 16274.41 | 2.31% |
| pageable | H2D | 424.9712 | 20439.51 | 28.32% |
| pageable | D2H | 298.1405 | 19053.30 | 2.45% |

At 1 GiB per direction, pinned H2D alone 2.541652 ms, D2H alone 3.6184125 ms, duplex 4.093264 ms (524.638 GB/s aggregate); pageable duplex 6.165904 ms (348.284 GB/s aggregate). The pinned duplex completion is 13.1% slower than D2H alone; independent full-duplex devices may underestimate contention. The fitted intercept is an effective host operation overhead, not physical C2C latency. Directional bandwidth and overhead are provisional; do not update simulator defaults until Phase B and transfer granularity are checked.
