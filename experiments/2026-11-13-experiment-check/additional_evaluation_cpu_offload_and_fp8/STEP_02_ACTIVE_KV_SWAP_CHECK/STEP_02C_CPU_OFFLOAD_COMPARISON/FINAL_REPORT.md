# STEP 02C Final Run

## Scope and conditions

Compared GPU-only + Recompute with Active KV Swap at 16, 20, 24, and 28 KV blocks (8 runs total). Each run used the same four-request deterministic workload, BF16 weights/KV, TP1/PP1, and the same profile. Active Swap used the STEP 01 equivalent CPU link parameters: 350.5 GB/s and 2650 ns fixed latency. This is the agreed symmetric approximation from the H2D/D2H harmonic mean; ASTRA-Sim was not extended for directional bandwidth.

## kv20 request #3 accounting diagnosis

The request-specific ledger is `results/final/active_swap/kv20/ownership_trace.jsonl`. For request #3 at computed token 80:

| Stage | Tree bytes | Resident prefix | Private | Inflight reservation | CPU bytes |
|---|---:|---:|---:|---:|---:|
| Before reservation | 32 MiB | 2 MiB | 0 | 0 | 10 MiB |
| After reservation/eviction | 28 MiB | 0 | 0 | 12 MiB | 10 MiB |
| Immediately before swap-in | 28 MiB | 0 | 0 | 12 MiB | 10 MiB |
| After swap-in staging | 28 MiB | 0 | 0 | 12 MiB | 10 MiB pending H2D |
| After commit | 28 MiB | 0 | 12 MiB | 0 | 0 |
| After Prefix tree ownership transfer at computed token 81 | 38 MiB | 10 MiB | 2 MiB | 0 | 0 |

The missing 2 MiB came from a stale capacity estimate: the reservation accounted for a 2 MiB resident prefix, then admission eviction removed that prefix before the reservation was committed. The prior reservation therefore undercounted the request's physical need by 2 MiB. This was an eviction/reservation ordering bug, not a Prefix tree transfer loss. `reserve_prefix_batch()` now recomputes each request's reservation after every eviction and only allocates once the recalculated demand fits. The capacity check remains strict. `prefix_reservation_bytes()` also reserves at least one token when the scheduler passes zero scheduled tokens, consistent with the decode page calculation.

## Validation

- Focused Active Swap kv20: exit code 0; all four requests completed; request #3 retains its 2 MiB private tail after tree insertion.
- Existing fixed gate: all 16 correctness checks passed (`results/final/regression_gate/reproduction.json`).
- GPU-only + Recompute: kv16/20/24/28 all exited 0.
- Active KV Swap: kv16/20/24/28 all exited 0.
- kv16 repeat: both methods exactly matched the original run for mean/p95 TTFT, mean TPOT, p95 TBT, throughput, preemption/swap/recompute counts, and transfer bytes (`analysis/final/kv16_reproducibility.json`).

## Results

Latency values below are milliseconds; throughput counts prompt and generated tokens. TBT is calculated from the per-token ITL values in `requests.csv`.

| KV blocks | Method | Mean TTFT | Mean TPOT | p95 TBT | Total token tok/s | Recompute preemptions / tokens | Swap out / in | D2H / H2D MiB |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 16 | GPU-only + Recompute | 5.656 | 6.143 | 5.349 | 648.80 | 2 / 128 | 0 / 0 | 0 / 0 |
| 16 | Active KV Swap | 5.656 | 6.607 | 5.349 | 572.60 | 0 / 0 | 1 / 1 | 8 / 8 |
| 20 | GPU-only + Recompute | 5.656 | 5.616 | 5.359 | 748.18 | 1 / 48 | 0 / 0 | 0 / 0 |
| 20 | Active KV Swap | 5.656 | 5.598 | 5.360 | 756.54 | 0 / 0 | 1 / 1 | 10 / 10 |
| 24 | GPU-only + Recompute | 5.656 | 5.347 | 5.365 | 897.12 | 0 / 0 | 0 / 0 | 0 / 0 |
| 24 | Active KV Swap | 5.656 | 5.347 | 5.365 | 897.12 | 0 / 0 | 0 / 0 | 0 / 0 |
| 28 | GPU-only + Recompute | 5.656 | 5.347 | 5.365 | 897.12 | 0 / 0 | 0 / 0 | 0 / 0 |
| 28 | Active KV Swap | 5.656 | 5.347 | 5.365 | 897.12 | 0 / 0 | 0 / 0 | 0 / 0 |

The small fixture shows both methods completing at every capacity. At 16 blocks Active Swap transfers 8 MiB each way but is slower than recompute in throughput; at 20 blocks it transfers 10 MiB each way and slightly exceeds recompute throughput. At 24 and 28 blocks neither method preempts, so their results match. These are directional observations from this four-request fixture, not a broad performance characterization.

Artifacts:

- Full metrics: `analysis/final/summary.csv`
- kv16 repeat comparison: `analysis/final/kv16_reproducibility.json`
- Figure: `figures/final/step02c_comparison.svg`
- Runner: `scripts/run_matrix.py`
- Aggregator: `scripts/summarize_final.py`
