# match09b: PP1 snapshot prediction results

2026-12-14. External adapter/predictor implemented; 32 unit tests pass.
Source: unchanged `results/gh200match09a`, 16 archived PP1 cases.
Output: [reported-results/match09b_snapshot_v1](reported-results/match09b_snapshot_v1/metrics.json).
No simulator run, coefficient refit, or online routing change was performed.

## Comparison contract

All three methods use the same fixed GH200 coefficients, visible active request
population, known output lengths, block16 dynamic KV accounting, decode-first
chunked scheduling, and target insertion at the actual decision time. They predict
**decision-to-first-token**, not nominal-arrival-to-first-token. They differ only
in the state used to initialize forward simulation:

| Method | Initial state |
|---|---|
| Static | Reset progress of every snapshot-visible background request to zero; make all visible requests schedulable at decision |
| Progress-aware | Use raw committed progress, but make in-flight requests schedulable immediately; ignore their scheduled work, elapsed service, and pending completion |
| Full asynchronous | Apply the received completion exactly once; preserve true running batches and estimate their remaining service; retain known readiness constraints |

Static is a static-state ablation of the same incremental-KV engine, **not** the
original equal-length v1 formula or fixed-wave model. It does not restore already
completed/invisible background requests from the manifest. Progress-aware is a
deliberately incomplete pre-add_done-state ablation; it does not receive the
current completion update. On a fully normalized, idle snapshot Progress-aware
and Full would coincide. These definitions were fixed before the comparison;
no evaluated TTFT is used to initialize any method.

Fixed calibration (read from Phase 1 `multi.py::FROZEN`, not copied/refitted):
alpha=0.02032981640625 ms/token; gamma1=5.651123858713064 ms/iteration;
gamma2=5.676767775784311 ms/iteration (stored for provenance, PP2 unsupported).

## Accuracy and coverage

| Method | Coverage | MAE (ms) | RMSE (ms) | Bias (ms) | MAPE (%) | R² | Max absolute error (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Static | 16/16 | 79.4416 | 103.6787 | +79.4416 | 203.7087 | 0.366629 | 325.2645 |
| Progress-aware | 16/16 | 23.6965 | 29.4288 | +23.6965 | 55.8816 | 0.948970 | 62.4007 |
| Full asynchronous | 16/16 | **7.9715** | **9.1788** | **+7.9715** | **18.3462** | **0.995036** | **20.7652** |

Common-supported results are identical to full-population results. There are no
unsupported cases in this archive, no fallback predictions, and no observed
preemptions or swaps. Risk-classification sensitivity cannot be evaluated without
positive events. Full MAE is 89.97% below Static and 66.36% below
Progress-aware **on this development dataset**. High R² does not imply small
relative error for short TTFTs: the ~5.4ms mixed-batch error is about 26% of a
~21ms observation.

| Full asynchronous subgroup | n | MAE (ms) |
|---|---:|---:|
| K=4096 | 8 | 10.2978 |
| K=8192 | 8 | 5.6452 |
| Burst background | 8 | 10.1928 |
| Staggered background | 8 | 5.7502 |
| Arrival=10ms | 4 | 10.0898 |
| Arrival=50ms | 4 | 7.9540 |
| Arrival=100ms | 4 | 7.6687 |
| Arrival=300ms | 4 | 6.1734 |

Complete per-method subgroup metrics and the 48 individual predictions are in
[metrics.json](reported-results/match09b_snapshot_v1/metrics.json) and
[predictions.csv](reported-results/match09b_snapshot_v1/predictions.csv).

## Error causes

Static replays already processed prompts/decode work, producing large positive
bias, particularly late arrivals. Progress-aware removes much of this obsolete
work but still sees the current batch's uncommitted pre-add_done progress.
Full uses only the immediately preceding controller event at the decision
timestamp to commit its scheduled deltas. Its normalized queue uses completed
batch survivors followed by the existing waiting queue, then the target.

Outcome-only diagnostics compare every post-decision batch through target TTFT:
request order, total tokens, and per-request scheduled token counts (prefill
chunks from MATCHING_PREFILL; decode contributes one token). Batch sequences
match in 0/16 Static, 6/16 Progress-aware, and **16/16 Full** cases. Diagnostics
are computed after prediction and never passed into the model.

For Full, all 221 predicted batches align with observed batches, so accumulated
batch duration error accounts for total TTFT error (difference below 2e-13ms).
This supports a timing-model explanation for the remaining error in these cases,
without claiming structural correctness for other workloads.

| Aligned Full batches | Count | Mean observed duration (ms) | Mean predicted duration (ms) | Mean bias (ms/batch) | Share of accumulated bias |
|---|---:|---:|---:|---:|---:|
| Mixed prefill/decode | 20 | 21.7085 | 26.4689 | +4.7603 | 74.65% |
| Decode-only | 201 | 5.4902 | 5.6511 | +0.1609 | 25.35% |

The additive `alpha * prefill_tokens + gamma1 * any_decode` approximation
overestimates mixed batches; adding a full decode step on top of prefill is a
plausible source, but this analysis does not separately identify alpha versus
gamma contributions or fit a correction. The smaller decode-only bias accumulates
during capacity waiting. Batch observations are correlated within 16 cases and
are not 221 independent accuracy samples.

Full queue MAE is 2.3425ms, target prefill-service MAE 5.6290ms. These are
accounting components from the target CSV, not a causal Weak/Strong decomposition.
For `k4096_t10_burst_background`, predicted decision latency=408.958515ms versus
388.193279ms observed: +20.765236ms = +15.290005ms queue +5.475231ms service.
The request's arrival latency is 418.769668ms; routing lag is 30.576389ms.
Subtracting lag changes the evaluation origin, not the simulator's performance.

## Adapter, isolation, and domain limits

- `snapshot_ttft.py` imports no simulator code and reads no files. Inputs use
  frozen dataclasses and tuples. Predictions mutate only local copies.
- The streaming log adapter stops at MATCHING_09A. It cannot read future
  completion/TTFT records. Missing/wrong-rank/wrong-batch/future boundary events
  are rejected. Raw snapshot hash, exact observed completion, normalized phase,
  and snapshot hash are retained.
- v1 target output length is normalized once from total sequence length; v2 is
  already generated output length. Background lengths are unchanged.
- Memory conservation checks match block-rounded committed+scheduled KV to
  recorded usage; in-flight reservations are not charged twice. Completion
  threshold is L+O-1, including O=1 prefill completion/release.
- Genuine in-flight service uses fixed estimated duration minus elapsed time.
  If duration is exhausted without observed completion, return overdue_inflight,
  with no invented completion or fallback. Deadlock is predicted_risk; numerical
  bounds, PP2, missing future queue details, eviction/swap and unsupported modes
  have explicit reasons.
- **16/16 snapshots are boundary-adapted; native running snapshots=0/16.** Thus
  this dataset tests boundary normalization and subsequent simulation, not the
  real-world accuracy of residual-time estimation during GPU execution. Residual
  prefill/decode handling is covered only by hand-computed unit tests.
- Known output lengths and no future unassigned arrivals are ideal-information
  assumptions. State staleness, unknown output lengths, WAN, PP2, dynamic routing,
  and async worker acceptance/versioning remain unimplemented.
- This is reuse of match09a for development, not independent holdout. Original
  dirty-run provenance limitations remain. There is no multi-server selection
  accuracy/regret claim and no evidence yet of a routing-lag reduction.

Single local invocation prediction-runtime medians were 126.25us / 105.38us /
92.19us for Static / Progress-aware / Full; maxima 683.50us / 690.54us / 707.83us.
These Python wall-clock timings include hashing/trace creation and are diagnostic,
not a routing CPU model or stable benchmark. More repeats/hardware control would
be needed for runtime comparisons.

## Reproduction

From the repository root (Python 3.9+, standard library only):

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s experiments/2026-12-matching-system/phase2-matching/scripts -p test_snapshot_ttft.py -v
PYTHONDONTWRITEBYTECODE=1 python3 experiments/2026-12-matching-system/phase2-matching/scripts/evaluate_snapshot_ttft.py --output experiments/2026-12-matching-system/phase2-matching/reported-results/match09b_snapshot_v1
```

The second command was used to produce this result. It intentionally refuses to
overwrite it; for reproduction choose a new output directory, e.g.:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 experiments/2026-12-matching-system/phase2-matching/scripts/evaluate_snapshot_ttft.py --output /tmp/match09b-snapshot-reproduction
```

Output contains predictions.csv, metrics.json, normalized snapshots.json,
event_traces.json (modeled events), batch_diagnostics.json (outcome-only),
prediction_runtime.json, and provenance.json (source/code/profile-manifest hashes).
Runtime and output path are invocation-dependent; predictions and normalized
snapshots are deterministic. Output inside the source campaign is rejected.

Next: collect decision-time snapshots truly inside running batches in a separately
authorized simulator task, test fresh offsets/lengths/K/seeds with frozen
coefficients, then evaluate whether the additive time model needs independent
calibration/design work. Do not silently fit away this evaluation's residuals.
