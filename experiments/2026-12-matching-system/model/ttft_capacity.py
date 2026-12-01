"""Step11 candidate: capacity-limited prefill only; v1 queueing unchanged."""
from dataclasses import replace
from ttft_v1 import predict_burst

def predict_capacity_prefill(**kwargs):
    """Same v1 inputs; ideal equal-length, full-sequence KV reservation waves.

    Change prefill only when M < H and C > M. Keep both queue terms
    unchanged for a controlled comparison, not a new joint queue model.
    """
    base = predict_burst(**kwargs)
    b,l,o,k,c = (kwargs[x] for x in ("batch_tokens","input_tokens",
                                     "output_tokens","kv_tokens","concurrency"))
    h,m=b//l,k//(l+o)
    if m>=h or c<=m:
        return base
    # Each nominal KV wave occupies one prefill batch (M < H).
    # The last wave may have fewer requests. No runtime inputs.
    from ttft_v1 import ALPHA
    alpha=kwargs.get("alpha",ALPHA)
    return [replace(v,prefill_ms=alpha*l*min(m,c-((v.rank-1)//m)*m))
            for v in base]
