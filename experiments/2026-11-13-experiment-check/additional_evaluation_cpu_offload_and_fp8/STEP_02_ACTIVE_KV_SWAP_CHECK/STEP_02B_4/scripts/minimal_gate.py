#!/usr/bin/env python3
"""Small PP2 and transfer ownership gate for STEP 02B-4."""

import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parents[1]
PREV = HERE.parent / "STEP_02B_2_3"
sys.path.insert(0, str(PREV / "scripts"))
import reproduce as gate


def main():
    scheduler = gate.make_scheduler("active_swap", pp=2)
    for line in (HERE.parent / "configs/decode_growth.jsonl").read_text().splitlines():
        row = json.loads(line)
        scheduler.request.append(gate.request(
            row["request_id"], row["input_toks"], row["output_toks"],
            row["input_tok_ids"] + row["output_tok_ids"],
        ))
    now = 0
    checks = []
    for _ in range(512):
        batch = scheduler.schedule(now, 0)
        if batch is None:
            break
        if batch.evict:
            before = scheduler.memory.npu_used
            scheduler.add_done(batch.batch_id + 1, 0, now + 100000)
            after_first_rank = scheduler.memory.npu_used
            pending_first = scheduler.memory.pending_transfer_ownership_bytes()
            scheduler.add_done(batch.batch_id + 1, 1, now + 100000)
            after_last_rank = scheduler.memory.npu_used
            checks.append({
                "first_rank_holds_gpu_pages": before == after_first_rank,
                "d2h_pending_until_all_ranks": pending_first["pending_d2h_gpu"] > 0,
                "last_rank_commits_transfer": scheduler.memory.pending_transfer_ownership_bytes()["pending_d2h_gpu"] == 0,
                "d2h_pending_cleared_after_last_rank": scheduler.memory.pending_transfer_ownership_bytes()["pending_d2h_gpu"] == 0,
            })
        elif batch.load:
            before_cpu = scheduler.memory.cpu_used
            scheduler.add_done(batch.batch_id + 1, 0, now + 100000)
            after_first_rank = scheduler.memory.cpu_used
            pending_first = scheduler.memory.pending_transfer_ownership_bytes()
            scheduler.add_done(batch.batch_id + 1, 1, now + 100000)
            after_last_rank = scheduler.memory.cpu_used
            checks.append({
                "first_rank_holds_cpu_pages": before_cpu == after_first_rank,
                "h2d_pending_until_all_ranks": pending_first["pending_h2d_cpu"] > 0,
                "last_rank_releases_cpu": after_last_rank < before_cpu,
            })
        else:
            gate.finish(scheduler, batch, now + 100000)
        now += 100000
        if len(scheduler.done) == 4:
            break
    # Prefix-tier bytes and Active Swap use the same CPU allocator.
    mixed = gate.make_scheduler("prefix_only")
    mixed.cpu_kv_swap = True
    mixed.memory.cpu_mem = mixed.memory._block_aligned_kv(64) * 2
    for line in (HERE.parent / "configs/decode_growth.jsonl").read_text().splitlines():
        row = json.loads(line)
        mixed.request.append(gate.request(
            row["request_id"], row["input_toks"], row["output_toks"],
            row["input_tok_ids"] + row["output_tok_ids"],
        ))
    now = 0
    for _ in range(512):
        batch = mixed.schedule(now, 0)
        if batch is None:
            break
        gate.finish(mixed, batch, now + 100000)
        now += 100000
        if len(mixed.done) == 4:
            break
    mixed_state = {
        "completed": len(mixed.done),
        "cpu_used": mixed.memory.cpu_used,
        "cpu_capacity": mixed.memory.cpu_mem,
        "swap_outs": mixed.kv_offload_stats["swap_outs"],
        "swap_ins": mixed.kv_offload_stats["swap_ins"],
    }
    mixed_state["error"] = None
    checks.append({
        "cpu_prefix_and_swap_share_bounded_capacity":
            mixed_state["completed"] == 4
            and mixed_state["cpu_used"] <= mixed_state["cpu_capacity"]
            and mixed_state["swap_outs"] > 0
            and mixed_state["swap_ins"] > 0,
    })
    report = {"completed": len(scheduler.done), "checks": checks,
              "mixed_cpu_tier": mixed_state}
    report["passed"] = len(checks) >= 2 and all(
        all(result.values()) for result in checks
    )
    out = HERE / "results/minimal_pp2_gate.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
