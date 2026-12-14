# match09b: Routing Lag investigation and snapshot prediction design

2026-12-14 initial design, preserved below. Subsequent authorized work implemented
the external PP1 adapter/predictor and completed the 16-case reanalysis:
[MATCH09B_RESULTS.md](MATCH09B_RESULTS.md). Simulator routing remains unchanged.
Investigation base: `971a416e6f1b63ad3e5f589550e404c8be1394af`.
Execution/evidence summary: [PROGRESS.md](../PROGRESS.md).

## 1. Cause and evidence

`serving/__main__.py:985-1037` executes:

```text
read_wait -> parse_output -> current = cycle
  -> route_arrived_requests(current) -> snapshot before target insertion
  -> add_done -> completion notification -> schedule -> submit workload
```

`Controller.read_wait` blocks on stdout until a Waiting marker. The router's
arrival filter (`arrival_time_ns > current_time_ns`) is correct, but only runs
when the main loop invokes it. There is no independently scheduled arrival
event while the backend executes a batch. This is simulated-time event
granularity, not a measured 30ms Python inference or wall-clock IPC overhead.

For `k4096_t10_burst_background`, run.log lines 36/40/41/43-44 show:

| Event | Simulation time (ms) | State |
|---|---:|---|
| Initial backend report | 0.000001 | Background batch starts |
| Target nominal arrival | 10 | No routing callback |
| Iteration 1 report | 40.576389 | Backend has completed the batch |
| Target snapshot/routing | 40.576389 | Background computed_tokens still 0 |
| add_done | 40.576389 | Applies 1536 and 512 scheduled tokens |

Lag = **30.576389ms**. The snapshot lists batch 0, start_ns=1,
scheduled_tokens={0:1536,1:512}, fired=[0], ended=[]. This is consistent with
capture before add_done, not evidence of GPU execution continuing past that
timestamp. The same case at K=8192 has the same initial delay.

Archived 16 cases: lag mean 10.28645075ms, median 4.769096ms, max
30.576389ms. Mean arrival-to-first-token is 106.3932619375ms; subtracting
each case's lag gives mean decision-to-first-token **96.1068111875ms**.
This subtraction is a metric decomposition, NOT an estimate of performance
after fixing routing: earlier insertion can change batching, memory, and TTFT.

The isolated replay extracts the actual main-loop AST through the routing
call and supplies mocked completion events at 1ns, 40.576389ms, 61.902430ms.
It reproduces the 10ms delay and checks arrivals exactly at / 1ns before /
1ns after the completion boundary. It also verifies route precedes add_done.
IPC, scheduling, and routing side effects are mocked; no full ASTRA-Sim rerun
or arrival-aware simulator implementation is claimed.

Additional issue: the `new_req is None` branch at main.py:1373-1378 advances
current to the next arrival without testing that *all* instances are idle,
despite its comment. A later backend report can overwrite current. This is a
multi-instance causality risk found by inspection, not reproduced by the PP1
single-instance match09a campaign. Include it in implementation regression tests.

## 2. Routing independent of GPU execution

### Recommended: one owner of simulated time, explicit arrival events

Use a discrete-event coordinator with integer ns timestamps. Logical GPU
concurrency does not require Python threads mutating live schedulers.
The coordinator merges arrival, GPU/stage completion, transfer readiness,
capacity retry, and session/tool-release events. Backend progress must stop at
the next frontend event horizon, or emit a causally ordered notification there.

At timestamp t, process all completion/state-release events at t first, then
release dependent arrivals, then route eligible requests in stable
(arrival_ns, request_id) order, and finally launch eligible batches. Target
snapshot is taken immediately before its insertion. After each accepted
assignment update queue/reservation state so the next arrival sees that choice.
This tie order is a deliberate new contract, unlike legacy route-before-done;
record an event_order_version in every new run. Apply each completion once by
(instance, batch, rank/stage), preserving the existing PP completion barrier.

An arrival at 10ms while a GPU is busy should enter its destination queue at
10ms, while the existing batch keeps running. Do not preempt or launch a second
PP1 batch. An idle destination must be able to start at 10ms, even if another
GPU remains busy until 40.576389ms. Scheduling remains constrained by PP slots,
memory, and stage availability. Never rewrite an old decision timestamp to
nominal arrival after observing future state.

### IPC options and limits

| Option | Use | Limitation |
|---|---|---|
| Buffer a future completion report; replay earlier arrivals against last committed state | Narrow prototype when every destination stays busy through the buffered event | Cannot submit work at an earlier time to an idle GPU after backend time advanced; unsafe as general fix |
| Backend advance-until(t), with ordered completion/arrival wakeup messages | Recommended general design | Needs controller + analytical/ns3 frontend integration and protocol tests |
| Reader thread / nonblocking stdout alone | Optional transport implementation | Does not create arrival events or solve causal ordering |

The current analytical frontend calls event_queue->proceed and reads stdin
after reporting finished workloads (congestion_unaware/main.cc:220-274;
congestion_aware has analogous gates). ns3 uses RunOneEvent and the same
finished-workload gate (AstraSimNetwork.cc:397-410). Existing messages are
workload path/pass/done/exit; there is no general arrival interrupt/horizon
contract. Do not inject arbitrary stdout messages into the current parser.

Proposed versioned protocol: advance_until(t), event(type,time,instance,batch,
rank,sequence), reached_horizon(t), submit(instance,launch_time,graph), ack.
Drain completions at the horizon before publishing reached_horizon. The
backend must guarantee no unreported state change <=t, reject past launches,
and allow a new horizon after session releases. Handle same-time zero-duration
events to a fixed point with progress checks. DP barriers/dummy waves, PD
handoff, sleeping instances, empty queues, and termination must remain explicit.
Do not jump time merely because one instance is idle. Roll this out opt-in,
preserving a legacy path for reproduction; design does not authorize this edit.

Record arrival, first routing attempt, accepted decision, admission, first
token, snapshot epoch, and capacity retry reason separately. The current
MATCHING_09A hook is before capacity acceptance; in this NEAREST campaign it
serves as the decision, but that interpretation must not be generalized to
retrying policies. Report event-dispatch lag separately from intentional
capacity waiting and routing computation time (wall-clock or modeled CPU).

## 3. Snapshot-based asynchronous TTFT predictor

### Scope and module boundary

First implement an external pure predictor under phase2-matching/scripts,
separate from live scheduling and from static match06/07 predictors:

```text
normalize_snapshot(raw, observed_boundary_event=None) -> Snapshot
predict_from_snapshot(snapshot, target, frozen_coefficients) -> Prediction
evaluate(predictions, observed_outcomes) -> metrics
```

First supported mode: GH200/BF16/TP1/PP1, block16, chunked prefill, known
synthetic output lengths, no prefix caching, eviction, CPU swap, WAN, or DP/PD.
Unknown lengths remain match10. PP2 follows after per-stage state is sufficient;
the static match07 two-stage approximation is a reference, not an automatic
solution for arbitrary in-flight PP2 snapshots. Server selection remains match09c.

Fixed GH200 coefficients from phase1-validation/scripts/multi.py:
alpha=0.02032981640625 ms/token, gamma1=5.651123858713064 ms/iteration,
gamma2=5.676767775784311 ms/iteration. Store coefficient/profile hashes in
prediction provenance. Do not refit on match09a or confuse these with v1's
original real-machine coefficients.

### Canonical snapshot schema (proposed matching09b_v1)

| Group | Required state |
|---|---|
| Envelope | schema, snapshot_id/hash, state_epoch, event_order_version, decision_ns, nominal_arrival_ns, snapshot_phase, state_observed_ns, known_output_length flag |
| Configuration | instance ID, PP/TP, hardware/model/variant/profile hash, block size, B/max sequences, per-rank KV budgets and bytes/token, scheduler flags |
| Requests | stable ID/order, original input, expected output, committed computed tokens, arrival/readiness, state, recompute/swap flags |
| Queues | exact eligible order; already assigned but not ready requests with release times; target absent |
| In-flight | batch ID, launch time, scheduled tokens by ID, prefill/decode composition, committed progress, reserved KV by request/rank, acknowledged stage transitions |
| PP extension | stage start/observed completion times, stage occupancy, outstanding transitions; not future measured completion times |

Use deep immutable values, never references to scheduler/Request/MemoryModel.
Reject duplicate requests and inconsistent memory conservation. Keep committed
token progress separate from in-flight reservations; charging both aggregate
used_bytes and the same scheduled tokens again would double-count KV.
For PP1 compute R(p)=16*ceil(p/16); in-flight occupancy uses R(p+q), waiting
resident occupancy uses R(p). Validate against recorded KV usage, excluding
weights. Preserve actual reservations explicitly when a different accounting
mode makes this identity invalid; otherwise return unsupported.

Legacy matching09a_v1 target output_tokens is *total sequence length*, whereas
background output_tokens is generated output length. Subtract target input
once (v2 already has generated output). Never normalize both indiscriminately.
Current snapshots lack block size, explicit per-request reservations, and full
PP stage times. The match09a adapter can use the frozen manifest/config for
block16 and PP1 and validate memory reconstruction. future_queued_count>0
without request details is unsupported, not an empty future queue.

### Completion boundary and residual execution

Current match09a captures at pre_add_done. A snapshot-only consumer cannot
assume the listed in-flight batch has a full batch duration remaining.
For archival analysis, a separate adapter may attach ONLY the controller
completion record immediately preceding capture, with time <= decision_ns and
matching batch/rank identifiers (controller iteration = batch_id + 1). Applying
its scheduled-token delta once yields a post-completion state. This is observed
information at decision time, not a future finish-time oracle. Validate that
all required ranks have completed before releasing the batch. Missing or
ambiguous boundary metadata returns unsupported_boundary. Keep raw and
normalized snapshot hashes and report this cohort separately from native new
post-completion snapshots; do not overwrite the archive.

For a truly running PP1 batch, estimate full duration
D = alpha * scheduled_prefill_tokens + gamma1 * I(any decode).
Residual estimate = max(0, D - (decision_ns - launch_ns)/1e6).
This is a remaining-service approximation with fixed coefficients, not measured
future runtime. If D is already exceeded and no completion is observed, mark
overdue_inflight and exclude from primary supported results initially; do not
silently finish it, free KV, or invent a positive epsilon service time. Evaluate
such cases as a separate coverage limit before selecting a residual policy.
New predictions use only completion observations <= decision time; evaluation
logs after that boundary are inaccessible to the predictor.

### Local forward simulation

1. Validate/normalize snapshot, freeze a copy, insert target once at decision
   into the appropriate queue. Retain existing queues and in-flight work.
2. For running work, keep reservations until estimated completion; apply each
   scheduled delta exactly once. Do not regenerate or re-charge its full batch.
3. When a slot is free, reproduce the documented eligible-prefix, max-sequence,
   decode-first/chunked-prefill rules from match06/07. Check block-rounded
   incremental KV and B before launching. Use fixed alpha/gamma timing.
4. At completion update computed tokens. First token occurs when target input
   finishes; total request completion threshold is L+O-1, since prefill emits
   the first token. Release KV individually at completion, not by fixed waves.
5. Advance to the next modeled completion or known readiness event. Waiting
   for a running decode is supported capacity queueing. No legal launch and
   no future progress is predicted-risk; do not fabricate a TTFT via eviction.
6. Stop at target first token; return first_token_ns, decision_latency_ms,
   optional arrival_latency_ms=observed_lag+decision_latency_ms, status/reason,
   snapshot/coeff hashes, modeled event trace, wall-clock prediction cost.
   Bound iterations/time with an explicit numerical_limit status.

Future external arrivals are excluded unless already assigned and visible at
decision; this conditional prediction assumption must be in every result.
Mixed-batch additive timing and PP2 equal-stage timing remain approximations.
For PP2, serialize each stage, allow at most two in-flight batches, retain KV
across stages, and update request progress only at final completion. fired/ended
rank lists alone do not specify stage elapsed service; require richer state or
declare unsupported_pp_state. Do not import future ASTRA timing to fill gaps.

An eventual background worker can calculate from immutable snapshots. Return
snapshot epoch/hash with each result. The coordinator alone accepts decisions;
if epoch changed, recompute or apply an explicitly evaluated staleness policy.
Do not let OS thread timing choose routes or mutate live state. A stale-state
sweep (0/1/5/10ms) belongs to a separately labeled experiment.

## 4. Implementation and evaluation gates (not executed)

1. Adapter/pure predictor: round-trip schema, v1/v2 target lengths, target absent,
   no mutation, exact-once progress, KV conservation, O=1, partial prefill,
   decode-only/mixed batch, zero residual with observed completion, overdue
   running batch, impossible K, unknown future queue, duplicate IDs, PP rejection.
2. Reanalyze the frozen 16 snapshots into a NEW match09b campaign. Report native
   vs boundary-adapted coverage/reasons, decision-to-first-token MAE/RMSE/bias/
   MAPE/R² (undefined metrics NA), arrival-lag distribution, per K/time/mode.
   No ranking accuracy from this single-instance campaign. It is development
   reuse, not independent holdout.
3. Implement arrival-aware coordinator separately. Paired legacy/new isolated
   runs with identical config/workload/coefficients. Boundary arrivals at t-1ns,
   t, t+1ns; idle target while another GPU is busy; all busy; simultaneous
   requests; deferred tool release; capacity retry; multi-instance monotonic
   time; PP1/PP2; DP/PD unsupported guards or regression coverage.
4. Require arrival decision at nominal arrival when no routing cost/intentional
   deferral is modeled, no early GPU launch, no future-state leakage, no double
   completion/KV release, stable repeated runs, and no empty-loop deadlock.
   The old 40.576389ms decision is the reproduction baseline, not a target for
   new behavior. Zero-arrival workloads need explicit tie-order comparison.
5. Then run fresh arrival offsets, lengths, occupancy and seeds fixed before
   outcomes. Add PP2 only after stage-state tests. Advance to match09c only when
   prediction coverage/error and event correctness are characterized; evaluate
   all-candidate and safe-only oracle regret separately. Preserve all-risk cases.

Open work: backend horizon protocol implementation and analytical/ns3 validation,
PP stage-state observability, overdue residual policy, asynchronous inference
cost, and stale-result policy. At design completion no accuracy or routing-improvement
claim was made; subsequent limited-domain accuracy is in MATCH09B_RESULTS.md.

## 5. Implemented external subset (2026-12-14 follow-up)

- `scripts/snapshot_ttft.py`: frozen `matching09b_pp1_v1` dataclasses,
  `normalize_snapshot`, streaming `read_decision_prefix`, and pure `predict`.
  The canonical object records raw hash, normalized phase, observed completion,
  raw state for ablations, and current queue/running state. Run hardware/profile
  constraints and hashes are validated/stored by the evaluation harness.
- PP1 known-length forward simulation, exact-once boundary updates, residual
  prefill/decode time, block reservation validation, O=1 release, readiness,
  explicit overdue/risk/unsupported/numerical-limit results are implemented.
- `evaluate_snapshot_ttft.py` compares Static (progress reset), Progress-aware
  (raw committed progress, no in-flight handling), Full asynchronous (normalized
  state/residual service) on decision latency. It writes new directories only.
- 32 unit tests and unchanged match09a reanalysis are complete. Coverage is 16/16
  for all methods; Full MAE=7.9715ms. All 16 snapshots are completion-boundary
  adapted, so real running-batch residual accuracy remains unverified.
- The proposed richer PP2/state-epoch worker protocol is not implemented. No
  simulator change, new arrival-time routing, stale-worker acceptance, unknown
  output-length prediction, or matching evaluation is included.
