#!/usr/bin/env python3
"""Capture ownership around the first synthetic Active Swap transfers."""

import argparse
import json
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parents[1]
PREVIOUS = HERE.parent / "STEP_02B_2_3"
sys.path.insert(0, str(PREVIOUS / "scripts"))
import reproduce as gate


def state(scheduler):
    memory = scheduler.memory
    return {
        "npu_used": memory.npu_used,
        "cpu_used": memory.cpu_used,
        "ownership": memory.kv_ownership_bytes(),
        "pending_transfer": memory.pending_transfer_ownership_bytes(),
        "evictable_npu": memory.evictable_size(gate.Device.NPU),
        "requests": [{
            "id": req.id,
            "computed": req.num_computed_tokens,
            "swap_state": req.swap_state,
            "cpu_bytes": req.swapped_cpu_bytes,
            "private_bytes": memory._private_kv_bytes.get(req.id, 0),
            "locked": req._prefix_locked,
        } for req in scheduler.request],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    scheduler = gate.make_scheduler("active_swap")
    for line in (HERE.parent / "configs/decode_growth.jsonl").read_text().splitlines():
        row = json.loads(line)
        scheduler.request.append(gate.request(
            row["request_id"], row["input_toks"], row["output_toks"],
            row["input_tok_ids"] + row["output_tok_ids"],
        ))
    events = []
    now = 0
    for _ in range(512):
        before = state(scheduler)
        batch = scheduler.schedule(now, 0)
        if batch is None:
            break
        if batch.evict or batch.load:
            events.append({
                "batch_id": batch.batch_id,
                "before_schedule": before,
                "after_schedule_before_transfer": state(scheduler),
                "d2h_bytes_per_rank": batch.evict,
                "h2d_bytes_per_rank": batch.load,
                "inflight_requests": [req.id for req in batch.requests],
            })
        now += 100000
        gate.finish(scheduler, batch, now)
        if len(scheduler.done) == 4:
            break
    report = {
        "events": events,
        "completed": len(scheduler.done),
        "stats": scheduler.kv_offload_stats,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
