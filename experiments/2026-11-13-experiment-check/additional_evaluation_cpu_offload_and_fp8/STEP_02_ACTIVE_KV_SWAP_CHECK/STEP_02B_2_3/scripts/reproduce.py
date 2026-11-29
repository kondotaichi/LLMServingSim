#!/usr/bin/env python3
"""Characterize existing bugs or check the future correctness contract.

Uses real Scheduler/MemoryModel objects, synthetic completion times, and no
ASTRA-Sim. This is a bounded functional reproducer, not a performance benchmark.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys


FOLLOWUP = Path(__file__).resolve().parents[1]
STEP = FOLLOWUP.parent
ROOT = next(parent for parent in FOLLOWUP.parents if (parent / "serving/core").is_dir())
sys.path.insert(0, str(ROOT))

from serving.core.memory_model import Device, MemoryModel
from serving.core.request import Request
from serving.core.scheduler import Scheduler


MODEL = "meta-llama/Llama-3.1-8B-Instruct"
BOUNDARIES = (1, 15, 16, 17, 31, 32, 33)
MODES = ("no_swap", "prefix_only", "active_swap", "cpu_small", "cpu_zero")


def make_scheduler(mode="no_swap", count=4, kv_blocks=16, physical=True, pp=1, prefix=True):
    options = dict(
        model=MODEL, node_id=0, instance_id=0, num_npus=pp, tp_size=1,
        pp_size=pp, npu_mem=80, cpu_mem={"cpu_small": 2 / 1024, "cpu_zero": 0}.get(mode, 1),
        fp=16, block_size=16, enable_prefix_caching=prefix,
        enable_prefix_sharing=False, prefix_pool=None,
        prefix_storage=Device.CPU if mode == "prefix_only" else None,
        physical_kv_accounting=physical, cpu_prefix_tier=mode == "prefix_only",
    )
    probe = MemoryModel(**options)
    options["npu_mem"] = (probe.weight + kv_blocks * probe.get_kv(16)) / 2**30
    return Scheduler(
        **options, max_num_seqs=4, max_num_batched_tokens=64,
        start_npu=0, pd_type=None, req_num=count, prioritize_prefill=False,
        enable_chunked_prefill=True,
        cpu_kv_swap=mode in ("active_swap", "cpu_small", "cpu_zero"),
    )


def request(request_id, input_tokens, output_tokens=80, token_ids=None):
    tokens = token_ids if token_ids is not None else list(
        range(request_id * 1000, request_id * 1000 + input_tokens + output_tokens)
    )
    return Request(
        request_id, MODEL, input_tokens, input_tokens + output_tokens,
        0, 0, tokens[:input_tokens], tokens[input_tokens:],
    )


def finish(scheduler, batch, now):
    # Complete all ranks explicitly; PP2 here checks accounting, not PP timing.
    prompt = generated = 0
    for rank in range(scheduler.num_npus):
        prompt_rank, generated_rank, _ = scheduler.add_done(batch.batch_id + 1, rank, now)
        prompt += prompt_rank
        generated += generated_rank
    return prompt, generated


def snapshot(scheduler):
    memory = scheduler.memory
    memory.assert_kv_ownership()
    tree = memory.npu_prefix_cache
    requests = scheduler.request + [r for b in scheduler.inflight for r in b.requests]
    unique = {r.id: r for r in requests}
    return {
        "gpu_kv_counter_bytes": memory.npu_used - memory.weight,
        "physical_ownership_bytes": memory.kv_ownership_bytes(),
        "gpu_kv_capacity_bytes": memory.mem_for_kv,
        "tree_tokens": tree.total_size(),
        "tree_protected_tokens": tree.protected_size(),
        "tree_evictable_tokens": tree.evictable_size(),
        "tree_extra_stored_bytes": tree.kv_stored,
        "allocator_free_bytes": memory.npu_mem - memory.npu_used,
        "admission_free_bytes": memory.avail_size(Device.NPU),
        "cpu_used_bytes": memory.cpu_used,
        "inflight": len(scheduler.inflight),
        "done_ids": sorted(r.id for r in scheduler.done),
        "requests": [
            {"id": r.id, "computed": r.num_computed_tokens,
             "evict": r.evict, "swap_state": r.swap_state,
             "locked": r._prefix_locked,
             "next_block_bytes": memory.get_block_kv([r], 1, {r.id: 1}),
             "logical_kv_bytes": memory.get_kv(r.num_computed_tokens),
             "required_block_bytes": memory.get_total_kv(r)}
            for r in sorted(unique.values(), key=lambda r: r.id)
        ],
    }


def deadlock_case(mode):
    scheduler = make_scheduler(mode)
    for line in (STEP / "configs/decode_growth.jsonl").read_text().splitlines():
        row = json.loads(line)
        scheduler.request.append(request(
            row["request_id"], row["input_toks"], row["output_toks"],
            row["input_tok_ids"] + row["output_tok_ids"],
        ))
    events = []
    now = 0
    prompt_tokens = generated_tokens = 0
    for step in range(512):
        before = snapshot(scheduler)
        batch = scheduler.schedule(now, 0)
        if batch is None:
            after = snapshot(scheduler)
            # A transient None is legitimate with inflight work/future arrivals.
            # In this fixture every request arrived at zero and PP1 is drained.
            retries = []
            for _ in range(3):
                repeated = scheduler.schedule(now, 0)
                retries.append({"returned_none": repeated is None,
                                "state": snapshot(scheduler)})
                if repeated is not None:
                    prompt, generated = finish(scheduler, repeated, now + 100000)
                    prompt_tokens += prompt
                    generated_tokens += generated
                    break
            return {
                "mode": mode, "step": step, "completed": len(scheduler.done),
                "stalled": not scheduler.inflight and len(scheduler.done) < 4
                and all(r["returned_none"] for r in retries),
                "before": before, "after": after, "retries": retries,
                "stats": scheduler.kv_offload_stats, "batches": events,
                "prompt_tokens": prompt_tokens, "generated_tokens": generated_tokens,
            }
        events.append({"batch_id": batch.batch_id,
                       "requests": [r.id for r in batch.requests],
                       "d2h_bytes": batch.evict, "h2d_bytes": batch.load,
                       "replay_request_ids": [r.id for r in batch.requests
                                              if r.recompute_target_tokens > 0],
                       "prefill_tokens": sum(batch.prefill_q_list),
                       "num_prefill": batch.num_prefill})
        now += 100000
        prompt, generated = finish(scheduler, batch, now)
        prompt_tokens += prompt
        generated_tokens += generated
        if len(scheduler.done) == 4:
            return {"mode": mode, "completed": 4, "stalled": False,
                    "stats": scheduler.kv_offload_stats,
                    "final": snapshot(scheduler), "batches": events,
                    "prompt_tokens": prompt_tokens, "generated_tokens": generated_tokens,
                    "finished_requests": [
                        {"id": req.id, "ttft_ns": req.ttft,
                         "itl_count": len(req.itl), "computed": req.num_computed_tokens,
                         "recompute_count": req.recompute_count,
                         "recomputed_tokens": req.recomputed_tokens}
                        for req in scheduler.done],
                    }
    return {"mode": mode, "completed": len(scheduler.done),
            "stalled": True, "reason": "512-batch limit", "final": snapshot(scheduler)}


def boundary_cases(physical, pp, decode=False, migrated=False):
    cases = []
    for tokens in BOUNDARIES:
        scheduler = make_scheduler(count=1, physical=physical, pp=pp)
        req = request(0, 1 if decode else tokens)
        scheduler.request.append(req)
        # Leave at least one uncached input token; a full-input hit takes the
        # separate first-token/decode path and cannot measure this prefill point.
        seed_tokens = max(0, (tokens - 1) // 16 * 16)
        seeded = scheduler.memory.seed_migrated_prefix(req.input_hash_ids, seed_tokens) if migrated else 0
        before = snapshot(scheduler)
        steps = tokens if decode else 1
        for index in range(steps):
            batch = scheduler.schedule(index * 100000, 0)
            if batch is None:
                raise AssertionError("Unexpected stall in unconstrained boundary case")
            admitted = snapshot(scheduler)
            admitted["batch_incremental_kv_demand_bytes"] = batch.kv_size
            finish(scheduler, batch, (index + 1) * 100000)
        state = snapshot(scheduler)
        expected = scheduler.memory._block_aligned_kv(tokens)
        cases.append({
            "physical": physical, "pp": pp, "path": "migration" if migrated else "decode" if decode else "prefill",
            "tokens": tokens, "seeded_tokens": seeded,
            "block_bytes_per_rank": scheduler.memory.get_kv(16),
            "before": before, "after_admission": admitted, "after_completion": state,
            "expected_reserved_bytes_per_rank": expected,
            "underaccounted_bytes_per_rank": expected - state["gpu_kv_counter_bytes"],
        })
    return cases


def overadmission_case():
    scheduler = make_scheduler(count=2, kv_blocks=2)
    scheduler.request.extend([request(0, 17), request(1, 1)])
    first = scheduler.schedule(0, 0)
    first_ids = [r.id for r in first.requests]
    finish(scheduler, first, 100000)
    second = scheduler.schedule(100000, 0)
    second_ids = [r.id for r in second.requests] if second is not None else []
    if second is not None:
        finish(scheduler, second, 200000)
    state = snapshot(scheduler)
    # Request prefixes are disjoint, so a sum of rounded blocks is valid here.
    expected = sum(scheduler.memory.get_total_kv(r) for r in scheduler.request
                   if r.num_computed_tokens > 0)
    return {"first_batch_ids": first_ids, "second_batch_ids": second_ids,
            "expected_physical_kv_bytes": expected,
            "over_capacity": expected > scheduler.memory.mem_for_kv, "state": state}


def base_boundary_cases():
    cases = []
    for physical in (False, True):
        for pp in (1, 2):
            for tokens in BOUNDARIES:
                scheduler = make_scheduler(count=1, physical=physical, pp=pp, prefix=False)
                scheduler.request.append(request(0, tokens))
                batch = scheduler.schedule(0, 0)
                finish(scheduler, batch, 100000)
                cases.append({
                    "physical": physical, "pp": pp, "tokens": tokens,
                    "expected_reserved_bytes_per_rank": scheduler.memory._block_aligned_kv(tokens),
                    "gpu_kv_counter_bytes": scheduler.memory.npu_used - scheduler.memory.weight,
                })
    return cases


def shared_prefix_case():
    scheduler = make_scheduler(count=2, kv_blocks=4)
    prefix = list(range(16))
    scheduler.request.extend([
        request(0, 17, token_ids=prefix + list(range(100, 181))),
        request(1, 17, token_ids=prefix + list(range(1000, 1081))),
    ])
    batch = scheduler.schedule(0, 0)
    finish(scheduler, batch, 100000)
    state = snapshot(scheduler)
    # One shared complete page and two private, incomplete pages.
    return {"expected_unique_blocks": 3,
            "expected_physical_kv_bytes": 3 * scheduler.memory.get_kv(16),
            "state": state}


def ownership_lifecycle_cases():
    scheduler = make_scheduler(count=3, kv_blocks=8)
    memory = scheduler.memory
    block = memory.get_kv(16)
    initial = snapshot(scheduler)
    reqs = [request(i, 17) for i in range(3)]
    scheduler.request.extend(reqs)
    batch = scheduler.schedule(0, 0)
    reserved = snapshot(scheduler)
    finish(scheduler, batch, 100000)
    committed = snapshot(scheduler)
    for req in reqs:
        req.output = req.num_computed_tokens + 1
        req.output_hash_ids = [100000 + req.id]
    batch = scheduler.schedule(100000, 0)
    if batch is not None:
        finish(scheduler, batch, 200000)
    completed = snapshot(scheduler)
    memory.evict_prefix_cache(memory.evictable_size(Device.NPU), Device.NPU)
    evicted = snapshot(scheduler)

    rollback_scheduler = make_scheduler(count=1)
    rollback_memory = rollback_scheduler.memory
    rollback_req = request(99, 17)
    rollback_memory.reserve_prefix_batch([rollback_req], {99: 17})
    rollback_reserved = snapshot(rollback_scheduler)
    rollback_memory.rollback_prefix_reservation(rollback_req)
    rolled_back = snapshot(rollback_scheduler)
    return {
        "block_bytes": block, "initial": initial, "reserved": reserved,
        "committed": committed, "completed": completed, "evicted": evicted,
        "rollback_reserved": rollback_reserved, "rolled_back": rolled_back,
    }


def full_prefix_hit_case(physical):
    scheduler = make_scheduler(count=1, kv_blocks=3, physical=physical)
    req = request(0, 16)
    scheduler.memory.seed_migrated_prefix(req.input_hash_ids, 16)
    scheduler.request.append(req)
    batch = scheduler.schedule(0, 0)
    if batch is None:
        return {"physical": physical, "admitted": False, "state": snapshot(scheduler)}
    admitted = snapshot(scheduler)
    finish(scheduler, batch, 100000)
    return {"physical": physical, "admitted": True, "after_admission": admitted,
            "state": snapshot(scheduler)}


def shared_recompute_release_case():
    scheduler = make_scheduler(count=2, kv_blocks=3)
    prefix = list(range(16))
    first = request(0, 17, token_ids=prefix + list(range(100, 181)))
    second = request(1, 17, token_ids=prefix + list(range(1000, 1081)))
    scheduler.request.append(first)
    batch = scheduler.schedule(0, 0)
    finish(scheduler, batch, 100000)
    scheduler.request.append(second)
    batch = scheduler.schedule(100000, 0)
    finish(scheduler, batch, 200000)
    before = snapshot(scheduler)
    released = scheduler.memory.release_for_recompute(second)
    after = snapshot(scheduler)
    return {"before": before, "after": after, "released_bytes": released,
            "block_bytes": scheduler.memory.get_kv(16),
            "remaining_owner_locked": first._prefix_locked}


def impossible_capacity_case():
    scheduler = make_scheduler(count=1, kv_blocks=1)
    scheduler.request.append(request(0, 32))
    try:
        scheduler.schedule(0, 0)
    except RuntimeError as error:
        return {"raised": True, "message": str(error)}
    return {"raised": False, "message": ""}


def shared_only_recompute_case():
    scheduler = make_scheduler(count=2, kv_blocks=1)
    tokens = list(range(16))
    first = request(0, 16, token_ids=tokens + list(range(100, 180)))
    second = request(1, 16, token_ids=tokens + list(range(1000, 1080)))
    scheduler.request.append(first)
    batch = scheduler.schedule(0, 0)
    finish(scheduler, batch, 100000)
    scheduler.memory.prefix_match(second)
    scheduler.memory.lock_prefix(second, Device.NPU)
    second._prefix_locked = True
    before = snapshot(scheduler)
    first_release = scheduler.memory.release_for_recompute(second)
    middle = snapshot(scheduler)
    second_release = scheduler.memory.release_for_recompute(first)
    after = snapshot(scheduler)
    return {
        "before": before, "middle": middle, "after": after,
        "first_release": first_release, "second_release": second_release,
        "block_bytes": scheduler.memory.get_kv(16),
        "second_unlocked": not second._prefix_locked,
    }


def source_hashes():
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((ROOT / "serving").rglob("*.py"))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", choices=("current", "fixed", "kv_accounting"), default="current")
    parser.add_argument("--output-dir", type=Path, default=FOLLOWUP / "results/current")
    args = parser.parse_args()
    before = source_hashes()
    deadlocks = [deadlock_case(mode) for mode in MODES]
    boundaries = [case for physical in (False, True) for pp in (1, 2)
                  for decode in (False, True)
                  for case in boundary_cases(physical, pp, decode=decode)]
    migrations = boundary_cases(True, 1, migrated=True) + boundary_cases(True, 2, migrated=True)
    base_controls = base_boundary_cases()
    overadmission = overadmission_case()
    shared = shared_prefix_case()
    lifecycle = ownership_lifecycle_cases()
    full_hits = [full_prefix_hit_case(physical) for physical in (False, True)]
    shared_recompute = shared_recompute_release_case()
    impossible_capacity = impossible_capacity_case()
    shared_only_recompute = shared_only_recompute_case()
    assert before == source_hashes(), "Shared source was modified during reproduction"
    expected_stalls = {r["mode"] for r in deadlocks if r["stalled"]}
    stable_stalls = all(
        r["after"]["inflight"] == 0
        and r["after"]["admission_free_bytes"] == 0
        and r["after"]["tree_evictable_tokens"] == 0
        and all(q["computed"] == 64 and q["locked"] and q["next_block_bytes"] > 0
                for q in r["after"]["requests"])
        and all(retry["returned_none"] and retry["state"] == r["after"] for retry in r["retries"])
        for r in deadlocks if r["stalled"] and "after" in r
    )
    checks = {
        "all_modes_complete_4_requests": all(r["completed"] == 4 and not r["stalled"] for r in deadlocks),
        "all_boundaries_reserved": all(r["underaccounted_bytes_per_rank"] == 0 for r in boundaries),
        "admission_reserves_before_completion": all(
            r["after_admission"]["gpu_kv_counter_bytes"] == r["expected_reserved_bytes_per_rank"]
            for r in boundaries + migrations
        ),
        "migration_tail_reserved": all(r["underaccounted_bytes_per_rank"] == 0 for r in migrations),
        "no_overadmission": not overadmission["over_capacity"],
        "shared_prefix_private_tails_reserved": shared["state"]["gpu_kv_counter_bytes"] == shared["expected_physical_kv_bytes"],
        "base_path_boundaries_reserved": all(r["expected_reserved_bytes_per_rank"] == r["gpu_kv_counter_bytes"] for r in base_controls),
        "private_tail_lifecycle": (
            lifecycle["reserved"]["physical_ownership_bytes"] ==
            {"tree": 0, "private": 0, "inflight": 6 * lifecycle["block_bytes"]}
            and lifecycle["committed"]["physical_ownership_bytes"] ==
            {"tree": 3 * lifecycle["block_bytes"],
             "private": 3 * lifecycle["block_bytes"], "inflight": 0}
            and lifecycle["completed"]["physical_ownership_bytes"]["private"] == 0
            and lifecycle["evicted"]["gpu_kv_counter_bytes"] == 0
        ),
        "reservation_rollback": (
            lifecycle["rollback_reserved"]["physical_ownership_bytes"]["inflight"] ==
            2 * lifecycle["block_bytes"]
            and lifecycle["rolled_back"]["gpu_kv_counter_bytes"] == 0
        ),
        "active_swap_regression": (
            next(r for r in deadlocks if r["mode"] == "active_swap")["completed"] == 4
            and next(r for r in deadlocks if r["mode"] == "active_swap")["stats"]["swap_outs"] > 0
            and next(r for r in deadlocks if r["mode"] == "active_swap")["stats"]["swap_ins"] > 0
        ),
        "full_prefix_hit_tail_reserved": all(
            case["admitted"]
            and case["after_admission"]["physical_ownership_bytes"]["inflight"] ==
            case["state"]["physical_ownership_bytes"]["private"] ==
            lifecycle["block_bytes"] for case in full_hits
        ),
        "recompute_preserves_generated_progress": all(
            row["prompt_tokens"] == 64
            and row["generated_tokens"] == 320
            and all(req["ttft_ns"] == 100000 and req["itl_count"] == 79
                    and req["computed"] == 95 for req in row["finished_requests"])
            for row in deadlocks if row["completed"] == 4
        ),
        "recompute_prefill_compute_charged": all(
            sum(event["prefill_tokens"] for event in row["batches"]
                if event["replay_request_ids"]) == row["stats"]["recomputed_tokens"]
            for row in deadlocks if row["completed"] == 4
        ),
        "recompute_keeps_shared_prefix_locked": (
            shared_recompute["released_bytes"] == shared_recompute["block_bytes"]
            and shared_recompute["remaining_owner_locked"]
            and shared_recompute["after"]["tree_protected_tokens"] == 16
            and shared_recompute["after"]["tree_evictable_tokens"] == 0
            and shared_recompute["after"]["physical_ownership_bytes"]["private"] ==
            shared_recompute["block_bytes"]
        ),
        "impossible_capacity_fails_explicitly": (
            impossible_capacity["raised"]
            and "KV admission cannot make progress" in impossible_capacity["message"]
        ),
        "shared_only_owners_release_in_sequence": (
            shared_only_recompute["first_release"] == 0
            and shared_only_recompute["middle"]["tree_protected_tokens"] == 16
            and shared_only_recompute["second_release"] == shared_only_recompute["block_bytes"]
            and shared_only_recompute["after"]["tree_evictable_tokens"] == 16
            and shared_only_recompute["second_unlocked"]
        ),
    }
    current_matches = (
        expected_stalls == {"no_swap", "prefix_only", "cpu_small", "cpu_zero"}
        and stable_stalls
        and next(r for r in deadlocks if r["mode"] == "active_swap")["completed"] == 4
        and all(r["underaccounted_bytes_per_rank"] == (r["block_bytes_per_rank"] if r["tokens"] % 16 else 0)
                for r in boundaries + migrations)
        and overadmission["over_capacity"]
        and shared["state"]["gpu_kv_counter_bytes"] == shared["expected_physical_kv_bytes"] // 3
        and checks["base_path_boundaries_reserved"]
    )
    report = {"check": args.check, "synthetic_clock": True, "performance_result": False,
              "source_sha256": before, "known_bugs_reproduced": current_matches,
              "stalled_states_repeat_unchanged": stable_stalls,
              "correctness_checks": checks, "deadlocks": deadlocks,
              "boundaries": boundaries, "migrations": migrations,
              "base_controls": base_controls,
              "overadmission": overadmission, "shared_prefix": shared,
              "ownership_lifecycle": lifecycle, "full_prefix_hits": full_hits,
              "shared_recompute_release": shared_recompute,
              "impossible_capacity": impossible_capacity,
              "shared_only_recompute": shared_only_recompute}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / "reproduction.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"known_bugs_reproduced": current_matches, "correctness_checks": checks}, indent=2))
    print(path)
    # The current check validates the reproducer; it does not certify correctness.
    if args.check == "current":
        passed = current_matches
    elif args.check == "kv_accounting":
        passed = all(value for key, value in checks.items()
                     if key != "all_modes_complete_4_requests")
    else:
        passed = all(checks.values())
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
