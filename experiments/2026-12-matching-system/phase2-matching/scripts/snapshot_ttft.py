"""Pure PP1 snapshot predictor; no simulator imports or outcome access."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
import re


METHODS = ("static", "progress_aware", "full_asynchronous")


class Unsupported(ValueError):
    """A snapshot lies outside the explicitly supported model domain."""


def require(condition, reason):
    if not condition:
        raise Unsupported(reason)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class Coefficients:
    alpha: float
    gamma1: float
    gamma2: float

    def __post_init__(self):
        if not all(math.isfinite(v) and v > 0 for v in asdict(self).values()):
            raise ValueError("Coefficients must be finite and positive")


@dataclass(frozen=True)
class RequestState:
    id: int
    input_tokens: int
    output_tokens: int
    computed: int
    ready_ns: int


@dataclass(frozen=True)
class BatchState:
    id: int
    start_ns: int
    scheduled: tuple


@dataclass(frozen=True)
class Completion:
    rank: int
    iteration: int
    time_ns: int


@dataclass(frozen=True)
class Snapshot:
    decision_ns: int
    arrival_ns: int
    target: RequestState
    batch_tokens: int
    max_num_seqs: int
    capacity_tokens: int
    block_size: int
    requests: tuple
    queue: tuple
    inflight: BatchState | None
    raw_requests: tuple
    raw_queue: tuple
    raw_hash: str
    boundary_applied: bool
    boundary_completed: tuple
    snapshot_phase: str
    observed_completion: Completion | None
    schema: str = "matching09b_pp1_v1"


def read_decision_prefix(lines):
    """Stop reading at capture. Never inspect subsequent completion/TTFT logs."""
    latest = None
    for line in lines:
        match = re.search(r"\[Controller\].*NPU\[(\d+)\] iteration (\d+) finished, (\d+) cycles", line)
        if match:
            latest = Completion(*(int(v) for v in match.groups()))
        if "MATCHING_09A " in line:
            raw = json.JSONDecoder().raw_decode(line.split("MATCHING_09A ", 1)[1].lstrip())[0]
            return raw, latest
    raise Unsupported("missing_snapshot")


def rounded(tokens, block):
    return ((tokens + block - 1) // block) * block


def normalize_snapshot(raw, completion=None, *, block_size=16,
                       phase="pre_add_done", long_prefill_threshold=0,
                       prioritize_prefill=False):
    """Validate legacy snapshots and apply an already observed PP1 completion.

    block_size/threshold/order must come from the recorded run configuration.
    phase='post_events' also supports genuinely running native PP1 snapshots.
    Raw committed state is retained only for the controlled ablations.
    """
    try:
        return _normalize(raw, completion, block_size, phase,
                          long_prefill_threshold, prioritize_prefill)
    except (KeyError, TypeError, IndexError) as exc:
        raise Unsupported("invalid_schema") from exc


def _normalize(raw, completion, block, phase, threshold, priority):
    require(raw["schema"] in ("matching09a_v1", "matching09a_v2"), "unsupported_schema")
    require(phase in ("pre_add_done", "post_events"), "unsupported_phase")
    require(block == 16 and threshold == 0 and not priority, "unsupported_scheduler_config")
    require(len(raw["instances"]) == 1, "unsupported_instance_count")
    m = raw["instances"][0]
    require(m["pp"] == 1 and m["tp"] == 1, "unsupported_parallelism")
    require(not m["prefix_caching"] and not m["cpu_kv_swap"] and m["chunked_prefill"],
            "unsupported_scheduler_mode")
    require(m["future_queued_count"] == 0, "unknown_future_queue")
    require(len(m["inflight"]) <= 1, "invalid_pp1_inflight")
    now, arrival = raw["decision_ns"], raw["nominal_arrival_ns"]
    require(isinstance(now, int) and isinstance(arrival, int) and 0 <= arrival <= now,
            "invalid_time")
    require(m["batch_tokens"] > 0 and m["max_num_seqs"] > 0, "invalid_budget")
    output = raw["output_tokens"] - (raw["input_tokens"] if raw["schema"] == "matching09a_v1" else 0)
    require(raw["input_tokens"] > 0 and output > 0, "invalid_target_length")
    target = RequestState(raw["target_id"], raw["input_tokens"], output, 0, now)

    def request(r):
        require(not r["evicted"] and r["swap_state"] is None and not r["recompute_target_tokens"],
                "unsupported_eviction_or_swap")
        l, o, p = r["input_tokens"], r["output_tokens"], r["computed_tokens"]
        require(all(isinstance(v, int) for v in (l, o, p)) and l > 0 and o > 0
                and 0 <= p < l + o - 1, "invalid_progress")
        require(r["prefill"] == (p < l), "inconsistent_phase")
        require(0 <= r["arrival_ns"] <= now and r["kv_ready_ns"] >= 0, "invalid_request_time")
        return RequestState(r["id"], l, o, p, max(r["arrival_ns"], r["kv_ready_ns"]))

    waiting = tuple(request(r) for r in m["waiting"])
    batch = None
    running = ()
    if m["inflight"]:
        b = m["inflight"][0]
        running = tuple(request(r) for r in b["requests"])
        amounts = {int(i): q for i, q in b["scheduled_tokens"].items()}
        require(set(amounts) == {r.id for r in running}, "invalid_scheduled_ids")
        require(0 <= b["start_ns"] <= now, "invalid_batch_start")
        require(b["fired"] == [m["first_npu"]] and not b["ended"], "invalid_stage_state")
        for r in running:
            q = amounts[r.id]
            require(isinstance(q, int) and q > 0 and
                    (q <= r.input_tokens-r.computed if r.computed < r.input_tokens else q == 1),
                    "invalid_scheduled_tokens")
            require(r.ready_ns <= b["start_ns"], "invalid_running_readiness")
        require(len(running) <= m["max_num_seqs"] and
                0 < sum(amounts.values()) == b["total_tokens"] <= m["batch_tokens"], "invalid_batch_budget")
        require(b["num_prefill"] == sum(r.computed < r.input_tokens for r in running)
                and b["num_decode"] == sum(r.computed >= r.input_tokens for r in running),
                "invalid_batch_composition")
        batch = BatchState(b["batch_id"], b["start_ns"], tuple((r.id, amounts[r.id]) for r in running))
    requests = running + waiting
    require(len({r.id for r in requests}) == len(requests), "duplicate_request")
    require(target.id not in {r.id for r in requests}, "target_already_present")
    per_token = m["kv_bytes_per_token"]
    require(per_token > 0 and m["kv_budget_bytes"] % (per_token*block) == 0, "invalid_kv_budget")
    capacity = m["kv_budget_bytes"] // per_token
    scheduled = dict(batch.scheduled) if batch else {}
    occupied = sum(rounded(r.computed+scheduled.get(r.id, 0), block) for r in requests)
    require(m["kv_budget_bytes"] == m["capacity_bytes"]-m["weight_bytes"] and
            m["free_bytes"] == m["capacity_bytes"]-m["used_bytes"] and
            m["used_bytes"]-m["weight_bytes"] == occupied*per_token and
            0 <= occupied <= capacity, "inconsistent_memory")
    raw_requests = requests
    raw_queue = tuple(r.id for r in requests)
    queue = tuple(r.id for r in waiting)
    applied, completed = False, ()
    if phase == "pre_add_done" and batch:
        require(completion is not None and completion.time_ns == now and
                completion.rank == m["first_npu"] and completion.iteration == batch.id+1,
                "unsupported_boundary")
        progressed = tuple(replace(r, computed=r.computed+scheduled[r.id]) for r in running)
        completed = tuple(r.id for r in progressed if r.computed >= r.input_tokens+r.output_tokens-1)
        pool = tuple(r for r in progressed if r.id not in completed)
        requests, queue = pool+waiting, tuple(r.id for r in pool)+queue
        batch, applied = None, True
    elif phase == "post_events":
        require(completion is None, "duplicate_boundary")
    return Snapshot(now, arrival, target, m["batch_tokens"], m["max_num_seqs"], capacity,
                    block, requests, queue, batch, raw_requests, raw_queue,
                    fingerprint(raw), applied, completed,
                    "post_completion_boundary_adapted" if applied else phase, completion)


def predict(snapshot, coefficients, method="full_asynchronous", max_steps=100000):
    """Return a conditional decision-to-first-token estimate or an explicit reason.

    Static resets visible active requests to zero progress; progress-aware uses
    committed raw progress but ignores in-flight work. Both make that work
    immediately schedulable. Full uses normalized state and residual service.
    """
    if method not in METHODS:
        raise ValueError("Unknown prediction method")
    s, c = snapshot, coefficients
    full = method == "full_asynchronous"
    states = s.requests if full else s.raw_requests
    requests = {r.id: r for r in states}
    if method == "static":
        requests = {i: replace(r, computed=0) for i, r in requests.items()}
    requests[s.target.id] = s.target
    pos = {i: r.computed for i, r in requests.items()}
    queue = list(s.queue if full else s.raw_queue) + [s.target.id]
    batch = s.inflight if full else None
    t = service = 0.0
    first_schedule = None
    trace = []

    def result(status, reason=None):
        return dict(method=method, status=status, reason=reason,
                    decision_latency_ms=t if status == "supported" else None,
                    arrival_latency_ms=t+(s.decision_ns-s.arrival_ns)/1e6 if status == "supported" else None,
                    first_token_ns=s.decision_ns+round(t*1e6) if status == "supported" else None,
                    first_schedule_ms=first_schedule, service_ms=service,
                    queue_ms=t-service if status == "supported" else None,
                    snapshot_hash=fingerprint(asdict(s)), coefficients_hash=fingerprint(asdict(c)),
                    trace=trace)

    def duration(chosen):
        prefill = sum(q for i, q in chosen if pos[i] < requests[i].input_tokens)
        decoding = any(pos[i] >= requests[i].input_tokens for i, q in chosen)
        return c.alpha*prefill+c.gamma1*decoding

    def finish(chosen, elapsed, kind):
        nonlocal t, queue, service, first_schedule
        prefill_tokens = sum(q for i, q in chosen if pos[i] < requests[i].input_tokens)
        num_decode = sum(pos[i] >= requests[i].input_tokens for i, q in chosen)
        reserved = sum(rounded(p+dict(chosen).get(i, 0), s.block_size) for i, p in pos.items())
        if reserved > s.capacity_tokens:
            raise AssertionError("Prediction exceeded KV capacity")
        if s.target.id in dict(chosen):
            if first_schedule is None:
                first_schedule = t
            service += elapsed
        t += elapsed
        for i, q in chosen:
            pos[i] += q
        completed = [i for i, q in chosen if pos[i] >= requests[i].input_tokens+requests[i].output_tokens-1]
        target_done = pos[s.target.id] >= s.target.input_tokens
        for i in completed:
            del pos[i]
        selected = {i for i, q in chosen}
        queue = [i for i, q in chosen if i not in completed] + [i for i in queue if i not in selected]
        trace.append(dict(kind=kind, end_ms=t, duration_ms=elapsed, scheduled=list(chosen),
                          prefill_tokens=prefill_tokens, num_decode=num_decode,
                          completed=completed, reserved_tokens=reserved,
                          used_after=sum(rounded(p, s.block_size) for p in pos.values())))
        return target_done

    if batch:
        residual = duration(batch.scheduled)-(s.decision_ns-batch.start_ns)/1e6
        if residual <= 0:
            return result("unsupported", "overdue_inflight")
        finish(batch.scheduled, residual, "residual")
    for step in range(max_steps):
        eligible = [i for i in queue if not full or
                    pos[i] >= requests[i].input_tokens or requests[i].ready_ns <= s.decision_ns+t*1e6]
        eligible = eligible[:s.max_num_seqs]
        ordered = [i for i in eligible if pos[i] >= requests[i].input_tokens]
        ordered += [i for i in eligible if pos[i] < requests[i].input_tokens]
        free = s.capacity_tokens-sum(rounded(p, s.block_size) for p in pos.values())
        budget = s.batch_tokens
        chosen = []
        for i in ordered:
            q = min(requests[i].input_tokens-pos[i] if pos[i] < requests[i].input_tokens else 1, budget)
            if q <= 0:
                break
            delta = rounded(pos[i]+q, s.block_size)-rounded(pos[i], s.block_size)
            if delta > free:
                break
            chosen.append((i, q))
            budget -= q
            free -= delta
        if chosen:
            if finish(chosen, duration(chosen), "batch"):
                return result("supported")
        else:
            readiness = [(requests[i].ready_ns-s.decision_ns)/1e6 for i in queue
                         if full and requests[i].ready_ns > s.decision_ns+t*1e6]
            if readiness:
                next_t = min(readiness)
                trace.append(dict(kind="readiness_wait", end_ms=next_t, duration_ms=next_t-t))
                t = next_t
            else:
                return result("predicted_risk", "no_legal_progress")
    return result("unsupported", "numerical_limit")
