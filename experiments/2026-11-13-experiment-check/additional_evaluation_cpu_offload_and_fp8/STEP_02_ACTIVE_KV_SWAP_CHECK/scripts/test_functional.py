#!/usr/bin/env python3
"""Bounded real-scheduler tests; synthetic batch clock is not a performance result."""
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0,str(ROOT))
from serving.core.scheduler import Scheduler
from serving.core.memory_model import MemoryModel, Device
from serving.core.request import Request
STEP = Path(__file__).resolve().parents[1]
MODEL = 'meta-llama/Llama-3.1-8B-Instruct'

def make(mode, count=4):
    kw=dict(model=MODEL,node_id=0,instance_id=0,num_npus=1,tp_size=1,pp_size=1,npu_mem=80,cpu_mem=0 if mode=='cpu_zero' else (2/1024 if mode=='cpu_small' else 1),fp=16,block_size=16,enable_prefix_caching=True,enable_prefix_sharing=False,prefix_pool=None,prefix_storage=Device.CPU if mode=='prefix_only' else None,physical_kv_accounting=True,cpu_prefix_tier=mode=='prefix_only')
    m=MemoryModel(**kw)
    kw['npu_mem']=(m.weight+16*m.get_kv(16))/2**30
    s=Scheduler(**kw,max_num_seqs=4,max_num_batched_tokens=64,start_npu=0,pd_type=None,req_num=count,prioritize_prefill=False,enable_chunked_prefill=True,cpu_kv_swap=mode in ('active_swap','cpu_small','cpu_zero'))
    # Direct Request construction also permits running these tests on Python 3.9.
    for row in [json.loads(line) for line in (STEP/'configs/decode_growth.jsonl').read_text().splitlines()][:count]:
        s.request.append(Request(row['request_id'],MODEL,row['input_toks'],row['input_toks']+row['output_toks'],0,0,row['input_tok_ids'],row['output_tok_ids']))
    return s

def run(mode):
    s=make(mode); events=[]; current=0
    for name in ('swap_out','swap_in','allocate','free','evict_prefix_cache'):
        original=getattr(s.memory,name)
        def wrapped(*args,_name=name,_original=original,**kwargs):
            before=[s.memory.npu_used,s.memory.cpu_used]
            result=_original(*args,**kwargs)
            events.append(dict(event=_name,logical_time_ns=current,before=before,after=[s.memory.npu_used,s.memory.cpu_used],result=result if isinstance(result,(int,float)) else None,request_id=getattr(args[0],'id',None)))
            return result
        setattr(s.memory,name,wrapped)
    batches=[]; stalled=False
    for step in range(512):
        b=s.schedule(current,0)
        if b is None:
            stalled=True; break
        assert all(r.num_computed_tokens>=16 for r in b.requests) if b.evict else True
        assert b.evict % s.memory.get_kv(16)==0 and b.load % s.memory.get_kv(16)==0
        batches.append(dict(batch_id=b.batch_id,start=current,requests=[r.id for r in b.requests],computed=[r.num_computed_tokens for r in b.requests],d2h_bytes=b.evict,h2d_bytes=b.load,npu_used=s.memory.npu_used,cpu_used=s.memory.cpu_used))
        current+=100000
        s.add_done(b.batch_id+1,0,current)
        assert s.memory.weight<=s.memory.npu_used<=s.memory.npu_mem
        assert 0<=s.memory.cpu_used<=s.memory.cpu_mem
        if len(s.done)==4: break
    else: raise AssertionError('Unbounded retry')
    if mode=='active_swap':
        assert len(s.done)==4 and not stalled
        assert s.kv_offload_stats['swap_out_bytes']==8388608
        assert s.kv_offload_stats['swap_in_bytes']==8388608
        assert s.memory.cpu_used==0
        assert all(not r._prefix_locked and r.swapped_cpu_bytes==0 for r in s.done)
    else:
        # Existing resident-defer fallback cannot progress when every request
        # needs a new block and all GPU blocks remain locked.
        assert stalled and len(s.done)==0
        assert s.kv_offload_stats['swap_outs']==0
    return dict(mode=mode,completed=len(s.done),stalled=stalled,stats=s.kv_offload_stats,batches=batches,events=events)

out=STEP/'results/functional'; out.mkdir(parents=True,exist_ok=True)
reports=[]
for mode in ('no_swap','prefix_only','active_swap','cpu_small','cpu_zero'):
    r=run(mode); (out/(mode+'.json')).write_text(json.dumps(r,indent=2)+'\n')
    reports.append({k:r[k] for k in ('mode','completed','stalled','stats')})
s=make('active_swap',1)
b=s.schedule(0,0); s.add_done(b.batch_id+1,0,100000)
r=s.request[0]; cpu_before=s.memory.cpu_used; npu_before=s.memory.npu_used
assert s.memory.swap_out(r)==s.memory.get_kv(16)
assert not r._prefix_locked
assert s.memory.swap_in(r)==0
assert r._prefix_locked and s.memory.cpu_used==cpu_before and s.memory.npu_used==npu_before
reports.append(dict(case='resident_gpu_prefix',d2h_bytes=s.memory.get_kv(16),h2d_bytes=0,pass_test=True))
# Audit the distinction between block admission and actual cache counters.
s=make('active_swap',1)
for step in range(2):
    b=s.schedule(step*100000,0)
    s.add_done(b.batch_id+1,0,(step+1)*100000)
r=s.request[0]
reports.append(dict(case='partial_block_accounting_audit',computed_tokens=r.num_computed_tokens,block_rounded_bytes=s.memory._block_aligned_kv(r.num_computed_tokens),gpu_accounted_kv_bytes=s.memory.npu_used-s.memory.weight,fully_block_reserved=(s.memory.npu_used-s.memory.weight==s.memory._block_aligned_kv(r.num_computed_tokens))))
(out/'summary.json').write_text(json.dumps(reports,indent=2)+'\n')
print(json.dumps(reports,indent=2))
