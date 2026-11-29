# STEP 02B-4: Active KV Swap transfer ownership

## Current findings

The baseline synthetic Active Swap fixture completes 4/4 requests and emits one D2H and one H2D batch.

- Before the fix, scheduler admission called `MemoryModel.swap_out()`, which freed request-owned GPU bytes and unlocked its radix prefix before the batch's `kv_evict` transfer completed. In the baseline capture, GPU ownership fell from 32 MiB tree pages to 26 MiB and made pages evictable while D2H was pending.
- Before the fix, `swap_in()` freed CPU bytes when scheduling H2D. The baseline capture showed CPU usage fall 8 MiB to zero before the `kv_load` batch completed.
- Chakra converter `convert_common()` makes every compute node depend on the batch's `kv_load` and `kv_evict` nodes. The compute dependency exists. It does not protect the memory ownership counters from unrelated inflight batches.
- During PP2, `Scheduler.add_done()` only finishes a batch after all pipeline ranks report completion. Ownership completion is tied to that callback.
- CPU Prefix tier and Active Swap share `cpu_used`; prefix writes were tracked in a separate pending counter and could be evicted before the asynchronous store finished.

## Changes in progress

`MemoryModel` now retains GPU pages scheduled for D2H in pending ownership, reserves replacement pages conditionally against that pending amount, and retains CPU pages scheduled for H2D until completion. Swap source prefix nodes are pinned for the D2H interval. CPU prefix store nodes are pinned until their batch completes, and a pending store is not offered as a CPU prefix hit.

The current implementation needs further PP2 and mixed CPU tier/Active Swap integration testing before it is considered complete. No STEP 01 C2C measurement parameters are applied.

## Artifacts

- `preservation/before/`: source snapshot before STEP 02B-4.
- `results/baseline_swap_ownership.json`: ownership race captured before changes.
- `results/latest_swap_ownership.json`: ownership after pending transfer accounting.
- `results/baseline_fixed/reproduction.json`, `results/after_staging_gate/reproduction.json`: 02B-2/02B-3 regression gate.

## Open work

1. Add deterministic D2H/H2D ownership lifecycle and rollback tests.
2. Exercise CPU prefix store racing with Active Swap under a shared CPU capacity limit.
3. Exercise PP2 with two inflight batches and verify state does not commit on first-rank completion.
4. Add graph assertions that all compute nodes depend on transfer nodes for same-batch mixed swap.
5. Run D2H-charge-only A/B repeatedly with fixed seed and compare routing, batch composition, TTFT/TBT.
6. Quantify whether `time.monotonic()` LRU changes simulation results.
7. Run the complete 02B-2/02B-3 functional gate after final changes.

Do not proceed to STEP 02C until those checks pass.
