#!/usr/bin/env python3
"""CPU seed-only summary regression; synthetic scheduler clock, not performance."""
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

from common import ROOT
sys.path.insert(0, str(ROOT))
from serving.core.memory_model import Device
from serving.core.request import Request
from serving.core.scheduler import Scheduler
from serving.__main__ import _cpu_seed_only_prefix_counts, _write_kv_offload_summary

MODEL = "meta-llama/Llama-3.1-8B-Instruct"


def main():
    s = Scheduler(MODEL, 0, 0, 8, 64, 1, 1, 1, 23.89425, 1, 0,
                  None, 16, 16, 3, False, True, False, None, Device.CPU,
                  enable_chunked_prefill=True, physical_kv_accounting=True,
                  cpu_prefix_tier=True)
    m = s.memory
    m.cpu_seed_only = True
    # First CPU-only hit; a cold request; then a GPU hit with a CPU-only suffix.
    inputs = [list(range(64)), list(range(1000, 1064)),
              list(range(16)) + list(range(2000, 2048))]
    current = 0
    for i, tokens in enumerate(inputs):
        if i != 1:
            assert m.seed_local_cpu_prefix(tokens, 32) == 32
        req = Request(i, MODEL, 64, 68, current, 0, input_hash_ids=tokens,
                      output_hash_ids=list(range(3000+i*100, 3004+i*100)))
        s.request.append(req)
        for _ in range(16):
            b = s.schedule(current, 0)
            assert b is not None
            current += 100
            s.add_done(b.batch_id+1, 0, current)
            m.assert_kv_ownership()
            if len(s.done) == i+1:
                break
        assert len(s.done) == i+1
    assert m.return_prefix_info() == ((192, 16), (0, 0))
    assert _cpu_seed_only_prefix_counts(s) == (192, 16, 48)
    assert s.kv_offload_stats["prefix_load_bytes"] == m.get_kv(48)
    assert s.kv_offload_stats["prefix_store_bytes"] == 0
    assert m.cpu_used == m.get_kv(48)
    m.free_prefix_cache()
    assert m.cpu_used == 0 and m.npu_used == m.weight
    with tempfile.TemporaryDirectory() as td:
        path = Path(td)/"kv_offload.json"
        args = SimpleNamespace(kv_transfer_accounting="physical",
                               cpu_prefix_tier=True, cpu_kv_swap=False,
                               nearest_kv_admission_multiplier=1.0,
                               local_kv_seed_device="cpu")
        _write_kv_offload_summary(str(path), args,
                                  {"nodes":[{"cpu_mem":{"mem_bw":350.5,
                                                        "mem_latency":2650}}]},
                                  [s])
        totals = json.loads(path.read_text())["totals"]
        assert totals["prefill_requested_tokens"] == 192
        assert totals["gpu_hit_tokens"] == 16
        assert totals["cpu_hit_tokens"] == 48
        assert totals["cpu_hit_rate_pct"] == 25.0
        assert totals["h2d_bytes"] == m.get_kv(48)
        assert totals["d2h_bytes"] == 0
    print("PASS: CPU-only seed report after all requests finish; 192 prompt / 16 GPU / 48 CPU")


if __name__ == "__main__":
    main()
