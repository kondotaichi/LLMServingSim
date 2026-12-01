"""Step08: nominal decode-aware batch packing; no simulator measurements as inputs."""
from dataclasses import dataclass
from math import isfinite

@dataclass(frozen=True)
class Batch:
    slot: int
    prefill: tuple[tuple[int,int], ...]  # nominal rank, chunk tokens
    decode: tuple[int, ...]
    tokens: int

def plan_burst(pp, batch_tokens, input_tokens, output_tokens, concurrency):
    """Ideal PP slots; request becomes eligible again after P slots.
    Decode first, then eligible prefill in nominal FCFS order.
    Stop when all prompts are scheduled; assumes sufficient KV and seq slots.
    """
    if any(type(v) is not int or v<=0 for v in
           (pp,batch_tokens,input_tokens,output_tokens,concurrency)):
        raise ValueError("Positive integer inputs required")
    if pp not in (1,2) or concurrency>=batch_tokens or concurrency>128:
        raise ValueError("Restricted to PP1/2, C<B, C<=128")
    left=[input_tokens]*concurrency
    dec=[output_tokens-1]*concurrency
    ready=[0]*concurrency
    batches=[]
    slot=0
    while any(left):
        budget=batch_tokens
        d=[]
        chunks=[]
        for i in range(concurrency):
            if left[i]==0 and dec[i]>0 and ready[i]<=slot:
                d.append(i+1)
                dec[i]-=1
                ready[i]=slot+pp
                budget-=1
        for i in range(concurrency):
            if not budget:
                break
            if left[i] and ready[i]<=slot:
                n=min(left[i],budget)
                chunks.append((i+1,n))
                left[i]-=n
                ready[i]=slot+pp
                budget-=n
        if chunks or d:
            batches.append(Batch(slot,tuple(chunks),tuple(d),batch_tokens-budget))
        slot+=1
    return batches

def predict_prefill(pp, batch_tokens, input_tokens, output_tokens, concurrency, alpha):
    """Sum nominal batch service for each prompt's participating batches.
    Equal service coefficient for prefill and decode tokens is a first approximation.
    Does not predict queueing or TTFT; no KV-constrained scheduling.
    """
    if not isfinite(alpha) or alpha<=0:
        raise ValueError("Positive finite alpha required")
    batches=plan_burst(pp,batch_tokens,input_tokens,output_tokens,concurrency)
    times=[0.0]*concurrency
    visits=[0]*concurrency
    for b in batches:
        for rank,_ in b.prefill:
            times[rank-1]+=alpha*b.tokens
            visits[rank-1]+=1
    return times,visits,batches
