#!/usr/bin/env python3
"""Small preflight on the real MemoryModel and Router, not a performance run."""
import sys
from types import SimpleNamespace
from common import ROOT

sys.path.insert(0,str(ROOT))
from serving.core.memory_model import MemoryModel, Device
from serving.core.router import Router
from serving.core.request import Request

MODEL="meta-llama/Llama-3.1-8B-Instruct"

def memory(cpu=False):
    return MemoryModel(MODEL,0,0,1,1,23.89425,1,16,16,True,False,None,
                       Device.CPU if cpu else None,physical_kv_accounting=True,cpu_prefix_tier=cpu)

def main():
    cpu=memory(True); cpu.cpu_seed_only=True
    gpu=memory()
    tokens=list(range(80))
    cpu_npu=cpu.npu_used
    assert cpu.seed_local_cpu_prefix(tokens,35)==32
    assert cpu.npu_used==cpu_npu
    assert cpu.cpu_used==cpu.get_kv(32)
    assert cpu.pending_cpu_store_bytes==cpu.stats["cpu_tier_store_bytes"]==0
    assert cpu.seed_local_cpu_prefix(tokens,35)==32
    assert cpu.cpu_used==cpu.get_kv(32)
    assert cpu.stats["cpu_tier_seeded_tokens"]==32
    assert gpu.seed_migrated_prefix(tokens,35)==32
    for m, expected_gpu, expected_cpu in ((cpu,0,32),(gpu,32,0)):
        req=Request(0,MODEL,80,96,0,0,input_hash_ids=tokens)
        m.prefix_match(req)
        assert req.npu_cache_hit==expected_gpu
        assert req.pending_cpu_load_tokens==expected_cpu
        assert req.num_computed_tokens==32
        assert m.prefix_reservation_bytes(req,48)==m.get_kv(80-expected_gpu)
    cpu_small=memory(True); cpu_small.cpu_seed_only=True; cpu_small.cpu_mem=0
    try:
        cpu_small.seed_local_cpu_prefix(tokens,32)
    except RuntimeError as exc:
        assert "CPU prefix bank exceeds" in str(exc)
    else:
        raise AssertionError("Capacity overflow accepted")
    assert cpu_small.cpu_used==0
    # Router's future reservation changes, its physical capacity does not.
    router=Router.__new__(Router)
    router.routing_policy="NEAREST_KV"; router._adaptive_reservations={}
    active_tokens=(gpu.mem_for_kv//gpu.get_kv(16)*16)*3//4
    need_tokens=(gpu.mem_for_kv//gpu.get_kv(16)*16)//2
    sched=SimpleNamespace(instance_id=0,memory=gpu,max_num_seqs=10,
                          request=[SimpleNamespace(id=0,output=active_tokens)],inflight=[])
    r={"index":1,"input_toks":64,"output_toks":need_tokens,"reuse_prefix_toks":32}
    router.nearest_kv_admission_multiplier=1.0
    strict=router._capacity_snapshot(sched,r)
    router.nearest_kv_admission_multiplier=1.5
    relaxed=router._capacity_snapshot(sched,r)
    assert not strict["admissible"] and relaxed["admissible"]
    assert strict["kv_budget_bytes"]==relaxed["kv_budget_bytes"]
    assert strict["available_kv_bytes"]==relaxed["available_kv_bytes"]
    print("PASS: CPU-only warm seed, GPU control, H2D credit, capacity bound, logical admission")

if __name__=="__main__":
    main()
