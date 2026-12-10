"""Read-only snapshot of the router-visible scheduler state for match09a.

Capture at routing, before insertion, not at nominal arrival if the event loop
routes late. Main loop routes before applying the current completion event.
No future batch finish times or target outcomes are read.
"""


def request_state(req):
    return dict(id=req.id, arrival_ns=req.arrival,
                input_tokens=req.original_input,
                output_tokens=req.output-req.original_input,
                computed_tokens=req.num_computed_tokens,
                prefill=req.is_prefill(), evicted=req.evict,
                swap_state=req.swap_state,
                kv_ready_ns=req.kv_ready_time_ns,
                recompute_target_tokens=req.recompute_target_tokens)


def capture(schedulers, target, now):
    instances=[]
    for s in schedulers:
        m=s.memory
        instances.append(dict(instance_id=s.instance_id, pp=s.pp_size,
            tp=s.tp_size, batch_tokens=s.max_num_batched_tokens,
            max_num_seqs=s.max_num_seqs, first_npu=s.start_npu,
            capacity_bytes=m.npu_mem, used_bytes=m.npu_used,
            free_bytes=m.npu_mem-m.npu_used, weight_bytes=m.weight,
            kv_budget_bytes=m.mem_for_kv, kv_bytes_per_token=m.get_kv(1),
            prefix_caching=s.enable_prefix_caching, cpu_kv_swap=s.cpu_kv_swap,
            chunked_prefill=s.enable_chunked_prefill,
            waiting=[request_state(r) for r in s.request if r.arrival<=now],
            future_queued_count=sum(r.arrival>now for r in s.request),
            inflight=[dict(batch_id=b.batch_id,start_ns=b.batch_time,
                fired=list(b.fired),ended=list(b.end),
                total_tokens=b.total_len,num_prefill=b.num_prefill,
                num_decode=b.num_decode,kv_bytes=b.kv_size,
                scheduled_tokens=dict(b.scheduled_tokens or {}),
                requests=[request_state(r) for r in b.requests])
                for b in s.inflight]))
    return dict(schema="matching09a_v1",decision_ns=now,
                nominal_arrival_ns=target["arrival_time_ns"],
                target_id=target["index"],input_tokens=target["input_toks"],
                output_tokens=target["output_toks"],instances=instances)
