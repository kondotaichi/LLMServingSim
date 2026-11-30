# STEP 06 — Workload sensitivity (CPU Prefix Offload / Active KV Swap)

## Purpose

STEP 05 Peak 6x uses an offered-load multiplier (compressed timestamps), not
necessarily a transient burst. Seed 2/3 use exponential interarrival intervals.
Separate mean offered load from arrival regularity while retaining the request
contents, session order, prefix reuse, 70:30 site split, 8 GH200s, fixed 75% RAN
VRAM, BF16 profiles, link settings and simulator mechanisms from STEP 05.

The first pilot is seed 1, 3 profiles × 5 methods = 15 runs. The original Peak 6x
result is kept separately (STEP 05), not silently pooled across code versions.

| Arrival profile | Mean offered load | Arrival intervals |
|---|---|---|
| scaled_3x | half Peak 6x | preserves original timing pattern, stretched ×2 |
| uniform_3x | half Peak 6x | evenly spaced |
| uniform_6x | same as Peak 6x | evenly spaced |
| uniform_4x / uniform_5x (optional) | intermediate | evenly spaced |
| original_6x (optional) | same as STEP 05 | original timestamps |

Here "uniform" means deterministic equal spacing, not independent uniform random
arrival times. The input generator changes only request_send_time_ns and
arrival_time_ns, preserving the original per-request access delay. Both PP
variants are validated against each other. The manifest reports offered RPS,
interarrival CV, maximum requests in a fixed 250 ms bin and original/generated
SHA-256 hashes. Nominal multipliers are relative to the existing 6x input.

| Method | Admission | Placement / mechanism |
|---|---:|---|
| local_only | 1.0 | GPU seed |
| local_cpu_seed | 1.0 | CPU-only warm-prefix bank, H2D read, no writeback |
| local_relaxed_recompute | 1.5 | GPU seed, recompute on preemption |
| local_relaxed_swap | 1.5 | GPU seed, CPU swap on active KV memory pressure |
| kv_redirect_pp | 1.0 | KV migration + intra-site PP2 |

The last two local relaxed methods use identical logical admission limits and
physical VRAM. Swap is triggered by the existing memory-pressure preemption
logic, not by an actual OOM or a newly introduced proactive policy. Comparisons
to strict admission combine the effects of the admission policy and mechanism.
The read-only CPU prefix seed is not a general real-world write-through cache.

## Run (existing Docker container, repository root)

```bash
BASE=experiments/2026-11-13-experiment-check/additional_evaluation_cpu_offload_and_fp8
S="$BASE/STEP_06_WORKLOAD_SENSITIVITY"
python3 "$S/scripts/evaluate.py" prepare --seeds 1
python3 "$S/scripts/evaluate.py" run --seeds 1 --max-parallel 4 --dry-run
python3 "$S/scripts/evaluate.py" run --seeds 1 --max-parallel 4
python3 "$S/scripts/evaluate.py" analyze --seeds 1
```

The worker queue starts the next job when any worker finishes. Results are in
results/<profile>/seedN/<method>. Generated data are in inputs/<profile>/seedN.
Original data and STEP 05 are never overwritten. Existing output directories
are refused before running; for failures inspect run.log and exit_code.txt,
preserve the failed directory, and rerun only its --profiles/--seeds/--methods.

The analysis verifies completion, unique requests, within-profile matched
content and times across methods, hashes of source/generated inputs, physical
capacity, expected flags, and code/submodule/profile provenance. It shows
mechanism observations, TTFT, router wait, TBT, throughput, cache hits,
swap/recompute counters, transfer bytes and seed-level paired changes.
Outputs are in analysis/seeds_<seeds>__<profiles>__<method hash>, including
workload_ttft.png/pdf (comparison panels), each profile's mean_ttft and
ttft_cdf PNG/PDF, by_seed.csv, by_method.csv and paired_comparisons.csv.
Run analysis on the Mac host if matplotlib is unavailable inside Docker.

Inspect seed 1 before expanding. If the default load conditions do not cause
any preemption, use the optional intermediate profiles as necessary; report
no-swap regimes rather than treating them as evidence against swap. For the
same selected profiles across three seeds, run only seeds 2 and 3 after seed 1:

```bash
python3 "$S/scripts/evaluate.py" run --seeds 2 3 --max-parallel 4
python3 "$S/scripts/evaluate.py" analyze --seeds 1 2 3
```

## Interpretation

- Compare scaled_3x versus uniform_3x to isolate regularity at equal mean load.
- Compare uniform_3x versus uniform_6x to isolate the offered-load rate under
  the same arrival shape.
- Compare local_relaxed_swap versus local_relaxed_recompute to identify the
  impact of swap, and also report strict local and the proposed method.
- CPU prefix offload may not reduce execution-capacity waiting when the same
  prefix hits are already provided by an oracle GPU seed. A distinct repeated
  prefix working-set experiment is needed to evaluate long-term cache capacity.
- Report whether swaps were actually observed, and report TBT alongside TTFT.
  No unconditional superiority is assumed.

Preparation code and synthetic invariants/dry-run checked; full simulation
must be executed in the existing simulator environment. No STEP 06 measured
results are claimed here.
