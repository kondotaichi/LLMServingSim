#!/usr/bin/env python3
"""Derive a decode-growth fixture from the real BF16 memory model."""
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT))
from serving.core.memory_model import MemoryModel
STEP = Path(__file__).resolve().parents[1]
MODEL = 'meta-llama/Llama-3.1-8B-Instruct'
m = MemoryModel(MODEL, 0, 0, 1, 1, 80, 1, 16, 16, True, False, None, None, physical_kv_accounting=True)
block = m.get_kv(16)
budget = 16 * block
config = dict(num_nodes=1, link_bw=16, link_latency=20000, nodes=[dict(num_instances=1, cpu_mem=dict(mem_size=1,mem_bw=450,mem_latency=2650),instances=[dict(model_name=MODEL, hardware='GH200', npu_mem=dict(mem_size=(m.weight+budget)/2**30,mem_bw=3850,mem_latency=0),pd_type=None,num_npus=1,tp_size=1,pp_size=1)])])
(STEP/'configs/pp1_bf16.json').write_text(json.dumps(config,indent=2)+'\n')
config['nodes'][0]['cpu_mem']['mem_size'] = block / 2**30
(STEP/'configs/pp1_bf16_cpu_small.json').write_text(json.dumps(config,indent=2)+'\n')
config['nodes'][0]['cpu_mem']['mem_size'] = 0
(STEP/'configs/pp1_bf16_cpu_zero.json').write_text(json.dumps(config,indent=2)+'\n')
rows=[]
for i in range(4):
 rows.append(dict(request_id=i,input_toks=16,output_toks=80,input_tok_ids=list(range(1000*i,1000*i+16)),output_tok_ids=list(range(1000*i+16,1000*i+96)),arrival_time_ns=0))
(STEP/'configs/decode_growth.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
(STEP/'configs/capacity.json').write_text(json.dumps(dict(model=MODEL,weight_bytes=m.weight,kv_bytes_per_block=block,kv_budget_bytes=budget,kv_blocks=16,prefill_blocks=4,max_individual_blocks=6,all_requests_final_blocks=24),indent=2)+'\n')
print((STEP/'configs/capacity.json').read_text())
