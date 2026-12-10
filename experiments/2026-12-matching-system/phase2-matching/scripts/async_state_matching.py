"""match09a: validate pre-routing snapshots in PP1 asynchronous workloads.
No TTFT predictor, scheduler changes, or routing-performance claims yet.
"""
import argparse
import csv
import json
import statistics as st

import static_matching as sm
from eviction_tradeoff import workload
from eviction_matching import event_labels

DESIGN="async_state_v1"


def cases():
    for k in (4096,8192):
        for t in (10,50,100,300):
            for mode,seq,arr in (
                ("burst_background",[[1536,256],[1536,64],[1024,64]],[0,0,t]),
                ("staggered_background",[[1536,256],[1024,128],[1024,64]],[0,t//2,t]),
            ):
                yield dict(case_id=f"k{k}_t{t}_{mode}",pp=1,kv_tokens=k,
                    batch_tokens=2048,concurrency=3,input_tokens=1024,output_tokens=64,
                    target_id=2,assigned_instances=[0]*3,routing_policy="NEAREST",
                    category=mode,request_lengths=seq,arrivals=[v*1000000 for v in arr])


def prepare(path):
    sm.prepare(path,cases())
    manifest=json.loads((path/"cases.json").read_text())
    for c in manifest:
        f=path/c["case_id"]/"workload.jsonl"
        f.write_text(workload(c))
        c["workload_sha256"]=sm.digest(f)
    sm.write_json(path/"cases.json",manifest)
    sm.write_json(path/"design.json",dict(design=DESIGN,cases=len(manifest)))


def validate(path):
    manifest=json.loads((path/"cases.json").read_text())
    expected=list(cases())
    if json.loads((path/"design.json").read_text())!=dict(design=DESIGN,cases=len(expected)):
        raise ValueError("Wrong design")
    if len(manifest)!=len(expected): raise ValueError("Wrong manifest size")
    for c,e in zip(manifest,expected):
        if any(c.get(k)!=v for k,v in e.items()) or c["effective_k"]!=c["kv_tokens"]:
            raise ValueError("Manifest mismatch")
        f=path/c["case_id"]/"workload.jsonl"
        if f.read_text()!=workload(c) or sm.digest(f)!=c["workload_sha256"]:
            raise ValueError("Workload mismatch")
        if sm.digest(path/c["case_id"]/"cluster.json")!=c["cluster_sha256"]:
            raise ValueError("Cluster mismatch")
    return manifest


def snapshot(log):
    marker="MATCHING_09A "
    rows=[json.JSONDecoder().raw_decode(line.split(marker,1)[1].lstrip())[0]
          for line in log.splitlines() if marker in line]
    if len(rows)!=1: raise ValueError("Expected exactly one snapshot")
    return rows[0]


def check_state(c,s):
    if s["schema"] not in ("matching09a_v1","matching09a_v2") or s["target_id"]!=c["target_id"]:
        raise ValueError("Wrong snapshot schema/target")
    l,o=c["request_lengths"][c["target_id"]]
    # v1 logged the router's total sequence length for the target only.
    # Background request_state already logged generated output length.
    output = s["output_tokens"] - s["input_tokens"] if s["schema"]=="matching09a_v1" else s["output_tokens"]
    observed = (s["input_tokens"],output,s["nominal_arrival_ns"])
    expected = (l,o,c["arrivals"][c["target_id"]])
    if observed != expected:
        raise ValueError(f"Target metadata mismatch: observed={observed}, expected={expected}, schema={s['schema']}")
    now=s["decision_ns"]
    if now<s["nominal_arrival_ns"] or len(s["instances"])!=1:
        raise ValueError("Invalid decision time or instance count")
    m=s["instances"][0]
    if (m["instance_id"],m["pp"],m["tp"],m["batch_tokens"])!=(0,1,1,c["batch_tokens"]):
        raise ValueError("Instance mismatch")
    if m["prefix_caching"] or m["cpu_kv_swap"] or not m["chunked_prefill"]:
        raise ValueError("Unexpected scheduler mode")
    if (m["capacity_bytes"]!=c["vram_bytes_per_rank"] or
        m["weight_bytes"]!=c["weight_bytes_per_rank"] or
        m["kv_bytes_per_token"]!=c["kv_bytes_per_token_per_rank"] or
        m["kv_budget_bytes"]!=m["capacity_bytes"]-m["weight_bytes"] or
        m["free_bytes"]!=m["capacity_bytes"]-m["used_bytes"] or
        not m["weight_bytes"]<=m["used_bytes"]<=m["capacity_bytes"]):
        raise ValueError("Memory accounting mismatch")
    if m["future_queued_count"]!=0 or len(m["inflight"])>1:
        raise ValueError("Unexpected future queue or PP1 batch count")
    reqs=list(m["waiting"])
    for b in m["inflight"]:
        if b["start_ns"]>now or set(b["scheduled_tokens"])!={str(r["id"]) for r in b["requests"]}:
            raise ValueError("Invalid in-flight batch")
        if any(v<=0 for v in b["scheduled_tokens"].values()):
            raise ValueError("Invalid scheduled token count")
        reqs+=b["requests"]
    ids=[r["id"] for r in reqs]
    if len(ids)!=len(set(ids)) or any(i not in (0,1) for i in ids):
        raise ValueError("Duplicate request or target present before routing")
    for r in reqs:
        i=r["id"]; l,o=c["request_lengths"][i]
        if (r["input_tokens"],r["output_tokens"],r["arrival_ns"])!=(l,o,c["arrivals"][i]):
            raise ValueError("Background metadata mismatch")
        if r["arrival_ns"]>now or not 0<=r["computed_tokens"]<l+o:
            raise ValueError("Invalid request progress")
    return dict(decision_ns=now,nominal_arrival_ns=s["nominal_arrival_ns"],
        routing_lag_ms=(now-s["nominal_arrival_ns"])/1e6,
        waiting_count=len(m["waiting"]),inflight_count=len(m["inflight"]),
        active_count=len(reqs),decode_count=sum(not r["prefill"] for r in reqs),
        computed_tokens=sum(r["computed_tokens"] for r in reqs),
        remaining_prefill_tokens=sum(max(0,r["input_tokens"]-r["computed_tokens"]) for r in reqs),
        kv_used_bytes=m["used_bytes"]-m["weight_bytes"],
        kv_free_bytes=m["free_bytes"],evicted_count=sum(r["evicted"] for r in reqs))


def measure(c,folder):
    if json.loads((folder/"attempt.json").read_text())["status"]!="complete":
        raise ValueError("Simulation incomplete")
    log=(folder/"run.log").read_text()
    s=snapshot(log)
    row=check_state(c,s)
    with (folder/"requests.csv").open(newline="") as f: raw=list(csv.DictReader(f))
    ids={int(r["request id"]):r for r in raw}
    if len(raw)!=3 or set(ids)!={0,1,2}: raise ValueError("Wrong request IDs")
    for i,r in ids.items():
        l,o=c["request_lengths"][i]
        if (int(r["input"]),int(r["output"]),int(r["arrival"]),int(r["instance id"]))!=(l,o,c["arrivals"][i],0):
            raise ValueError("Observed workload mismatch")
    r=ids[c["target_id"]]
    tt=int(r["TTFT"])
    if tt<0 or tt!=int(r["simulator_ttft_ns"]): raise ValueError("Invalid TTFT")
    first=c["arrivals"][c["target_id"]]+tt
    if first<s["decision_ns"]: raise ValueError("First token precedes decision")
    row.update(obs_ttft_ms=tt/1e6,obs_decision_to_ttft_ms=(first-s["decision_ns"])/1e6)
    row.update(event_labels(log,c["target_id"],c["input_tokens"]))
    return row,s


def analyze(path):
    rows=[]; snapshots={}
    for c in validate(path):
        row=dict(c)
        try:
            data,s=measure(c,path/c["case_id"])
            row.update(data,status="complete")
            snapshots[c["case_id"]]=s
        except (OSError,ValueError,KeyError,TypeError,IndexError) as e:
            row.update(status="missing_or_failed",reason=str(e))
        rows.append(row)
    good=[r for r in rows if r["status"]=="complete"]
    report=dict(note="Read-only router-visible state before target insertion and before the current event's add_done. Nominal arrival and actual decision may differ. No TTFT prediction yet.",
        planned=len(rows),complete=len(good),
        failures=[dict(case_id=r["case_id"],reason=r["reason"]) for r in rows if r["status"]!="complete"],
        active_state_cases=sum(r["active_count"]>0 for r in good),
        inflight_cases=sum(r["inflight_count"]>0 for r in good),
        decode_cases=sum(r["decode_count"]>0 for r in good),
        nonzero_kv_cases=sum(r["kv_used_bytes"]>0 for r in good),
        delayed_routing_cases=sum(r["routing_lag_ms"]>0 for r in good),
        routing_lag_ms=sm.distribution([r["routing_lag_ms"] for r in good]) if good else {},
        observed_ttft_ms=sm.distribution([r["obs_ttft_ms"] for r in good]) if good else {})
    out=path/"analysis";out.mkdir(exist_ok=True)
    sm.save_csv(out/"candidates.csv",rows)
    sm.write_json(out/"snapshots.json",snapshots)
    sm.write_json(out/"metrics.json",report)
    print(json.dumps(report,indent=2))


def self_test():
    cs=list(cases())
    assert len(cs)==16 and len({c["case_id"] for c in cs})==16
    for c in cs:
        assert sorted(c["arrivals"])==c["arrivals"] and c["arrivals"][-1]>0
        assert len(workload(c).splitlines())==3
    example={"schema":"matching09a_v1"}
    assert snapshot("prefix MATCHING_09A "+json.dumps(example)+" suffix")==example
    print("match09a design and parser self-test passed: 16 cases")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("self-test","prepare","run","analyze"))
    p.add_argument("campaign",nargs="?",default="gh200match09a")
    p.add_argument("--only");p.add_argument("--workers",type=int,default=1)
    p.add_argument("--timeout",type=int,default=600)
    a=p.parse_args()
    if a.action=="self-test": self_test();return
    path=sm.resolve_campaign(a.campaign,root=sm.PHASE/"results")
    if a.action=="prepare": prepare(path)
    elif a.action=="run":
        validate(path)
        sm.run(path,a.only,a.timeout,a.workers,case_env=lambda c:{
            "MATCHING_09A_TARGET":str(c["target_id"]),
            "MATCHING_TRACE_PREFILL":"1",
            "MATCHING_06C_POLICY":""})
    else: analyze(path)


if __name__=="__main__": main()
