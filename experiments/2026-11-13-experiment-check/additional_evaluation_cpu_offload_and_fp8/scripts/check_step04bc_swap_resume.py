"""Regression checks for swap-in reservation; functional synthetic clock only."""
import sys
from common import ROOT
sys.path.insert(0,str(ROOT))
from serving.core.scheduler import Scheduler
from serving.core.request import Request
from serving.core.memory_model import Device

MODEL="meta-llama/Llama-3.1-8B-Instruct"

def make_scheduler(pages):
    s=Scheduler(MODEL,0,0,8,64,1,1,1,23.89425,1,0,None,16,16,3,
                False,True,False,None,None,enable_chunked_prefill=True,
                physical_kv_accounting=True,cpu_kv_swap=True)
    m=s.memory
    page=m.get_kv(16)
    m.npu_mem=m.weight+pages*page
    m.mem_for_kv=pages*page
    m.npu_prefix_cache.capacity=pages*page
    return s,page

def request(i, tokens, computed=0):
    r=Request(i,MODEL,16,80,0,0,input_hash_ids=list(range(tokens,tokens+16)),
              output_hash_ids=list(range(tokens+16,tokens+80)),is_init=computed==0)
    r.num_computed_tokens=computed
    if computed: r.ttft=0
    return r

def test_resident_swap_hit_not_double_counted():
    s,page=make_scheduler(2)
    m=s.memory
    swapped=request(0,0,16)
    m.seed_migrated_prefix(swapped.input_hash_ids,16)
    m.prefix_match(swapped)
    m.lock_prefix(swapped,Device.NPU)
    swapped._prefix_locked=True
    assert m.swap_out(swapped)==page
    swapped.swap_state='swapped'
    swapped.evict=True
    other=request(1,1000)
    s.request=[swapped,other]
    assert m.avail_size(Device.NPU)==page and m.evictable_size(Device.NPU)==page
    batch=s.schedule(0,0)
    assert [r.id for r in batch.requests]==[0]
    assert batch.kv_size==page and batch.load==0
    assert m.cpu_used==page
    s.add_done(batch.batch_id+1,0,100)
    assert m.cpu_used==0 and swapped.swap_state is None
    assert swapped.npu_last_node.lock_ref==1
    m.assert_kv_ownership()
    print('PASS: restored prefix is counted once and locked once')

def test_resident_progress_before_unfit_swap():
    s,page=make_scheduler(3)
    m=s.memory
    swapped=request(0,0,32)
    m.allocate(2*page,Device.CPU)
    swapped.swap_state='swapped'
    swapped.swapped_cpu_bytes=2*page
    swapped.evict=True
    resident=request(1,1000,16)
    m.seed_migrated_prefix(resident.input_hash_ids,16)
    m.prefix_match(resident)
    m.lock_prefix(resident,Device.NPU)
    resident._prefix_locked=True
    s.request=[swapped,resident]
    batch=s.schedule(0,0)
    assert [r.id for r in batch.requests]==[1]
    assert m.cpu_used==2*page
    assert swapped.swap_state=='swapped' and swapped.swapped_cpu_bytes==2*page
    assert s.kv_offload_stats['swap_outs']==0
    assert not swapped._prefix_locked
    s.add_done(batch.batch_id+1,0,100)
    m.assert_kv_ownership()
    print('PASS: blocked swapped request waits without duplicate CPU allocation')

def test_decode_growth():
    s,page=make_scheduler(16)
    s.request=[request(i,i*1000) for i in range(4)]
    for i in range(512):
        b=s.schedule(i*100,0)
        assert b is not None
        s.memory.assert_kv_ownership()
        s.add_done(b.batch_id+1,0,(i+1)*100)
        s.memory.assert_kv_ownership()
        if len(s.done)==4:
            break
    assert len(s.done)==4
    assert s.kv_offload_stats['swap_outs']>0
    assert s.kv_offload_stats['swap_outs']==s.kv_offload_stats['swap_ins']
    assert s.memory.cpu_used==0
    print('PASS: all 4 complete, swap out/in',s.kv_offload_stats['swap_outs'],s.kv_offload_stats['swap_ins'])

def test_warm_prefix_churn():
    import random
    rng=random.Random(13)
    s,page=make_scheduler(40)
    m=s.memory
    waiting=[]
    for i in range(60):
        inp=rng.randrange(32,129)
        out=inp+rng.randrange(16,97)
        start=i*1000
        req=Request(i,MODEL,inp,out,0,0,input_hash_ids=list(range(start,start+inp)),
                    output_hash_ids=list(range(start+inp,start+out)))
        waiting.append(req)
    for tick in range(10000):
        while waiting:
            req=waiting[0]
            projected=sum(m._block_aligned_kv(r.output) for r in s.request)
            warm=req.input//32*16
            if projected+m._block_aligned_kv(req.output)>1.5*m.mem_for_kv or m.get_kv(warm)>m.avail_size(Device.NPU)+m.evictable_size(Device.NPU):
                break
            waiting.pop(0)
            m.seed_migrated_prefix(req.input_hash_ids,warm,safe_admission=True)
            s.request.append(req)
        b=s.schedule(tick*100,0)
        assert b is not None
        m.assert_kv_ownership()
        s.add_done(b.batch_id+1,0,(tick+1)*100)
        m.assert_kv_ownership()
        if len(s.done)==60: break
    assert len(s.done)==60
    assert m.cpu_used==0
    assert s.kv_offload_stats['swap_outs']==s.kv_offload_stats['swap_ins']>0
    print('PASS: warm-prefix churn',len(s.done),'requests, swap out/in',s.kv_offload_stats['swap_outs'],s.kv_offload_stats['swap_ins'])

if __name__=='__main__':
    test_resident_swap_hit_not_double_counted()
    test_resident_progress_before_unfit_swap()
    test_decode_growth()
    test_warm_prefix_churn()
