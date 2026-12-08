"""Phase 2A: paired heterogeneous-length burst matching (match05).

All lengths, including output lengths, are known to every predictor/baseline.
This is an offline known-length experiment, not a deployable output estimator.
No arrival-time or initial-state generalization is attempted here.
"""
import argparse
from collections import defaultdict
import csv
import json
import math
import os
import random
import re
import statistics as st

import static_matching as sm
import extended_matching as ext

CATEGORIES=("uniform_control","input_variable","output_variable","both_variable")


def cases(trials,seed):
    if trials<4 or trials%4:
        raise ValueError("trials must be a positive multiple of four")
    rng=random.Random(seed)
    for start in range(0,trials,4):
        b=(4096,8192)[(start//4)%2]
        loads=rng.sample([1,2,3,4,6,8,12,16,24,32],8)
        slots=rng.sample([3,4,5,6,8,12,16,24,32,40],8)
        tie=rng.sample(range(8),8)
        # Keep absolute K, target length, loads and random draws fixed in a quartet.
        ks=[max(3584,m*1152)+16*rng.randrange(0,36) for m in slots]
        inputs=[]; outputs=[]
        for i,n in enumerate(loads):
            # Alternate independent draws and long/short skew across candidates.
            ilens=([512,1024,1536,2048,3072] if start//4%2==0 else
                   ([512,512,1024] if n>=8 else [1536,2048,3072]))
            olens=([64,128,256,512] if start//4%2==0 else
                   ([64,128] if n>=8 else [256,512]))
            inputs.append([rng.choice(ilens) for _ in range(n)])
            outputs.append([rng.choice(olens) for _ in range(n)])
        for j,category in enumerate(CATEGORIES):
            t=start+j
            for i,n in enumerate(loads):
                seq=[[inputs[i][r] if j&1 else 1024,
                      outputs[i][r] if j&2 else 128] for r in range(n)]+[[1024,128]]
                yield dict(case_id=f"t{t:04d}_g{i}",trial=t,candidate=i,seed=seed,
                    category=category,tie_priority=tie.index(i),pp=1,batch_tokens=b,
                    input_tokens=1024,output_tokens=128,kv_tokens=ks[i],
                    concurrency=n+1,background=n,target_id=n,
                    assigned_instances=[0]*(n+1),routing_policy="NEAREST",
                    request_lengths=seq)


def waves(seq,k):
    """Consecutive FIFO full-sequence reservation waves (not actual admission)."""
    result=[]; current=[]; used=0
    for l,o in seq:
        need=16*((l+o+15)//16)
        if need>k: raise ValueError("A request exceeds KV capacity")
        if used+need>k:
            result.append(current); current=[]; used=0
        current.append((l,o)); used+=need
    if current: result.append(current)
    return result


def features(c):
    seq=c["request_lengths"]
    return dict(pending_input_tokens=sum(l for l,o in seq[:-1]),
                pending_output_tokens=sum(o for l,o in seq[:-1]),
                total_reserved_tokens=sum(16*((l+o+15)//16) for l,o in seq),
                capacity_wave_count=len(waves(seq,c["effective_k"]))-1)


def predict(c,coeff):
    """Fixed alpha/gamma; additive workload and full-reservation wave approximation."""
    seq=c["request_lengths"]
    if all(v==seq[-1] for v in seq):
        return ext.predict_case(c,coeff)
    b,k=c["batch_tokens"],c["effective_k"]
    alpha,gamma=coeff["alpha"],coeff["gamma"]["1"]
    total=sum(l for l,o in seq)
    batch=(total+b-1)//b
    pf=alpha*(total-(batch-1)*b)
    weak=alpha*b*(batch-1)
    w=waves(seq,k)
    strong=gamma*sum(max(o-1 for l,o in wave) for wave in w[:-1])
    # Analog of existing capacity-limited prefill: a final wave fitting
    # in one batch occupies only its own prompt tokens.
    if len(w)>1 and all(sum(l for l,o in wave)<=b for wave in w):
        pf=alpha*sum(l for l,o in w[-1])
    return dict(pred_prefill_ms=pf,pred_weak_ms=weak,pred_strong_ms=strong,
                pred_ttft_ms=pf+weak+strong)


def workload(c):
    return "".join(json.dumps(dict(input_toks=l,output_toks=o,arrival_time_ns=0,
                    assigned_instance_id=0))+"\n" for l,o in c["request_lengths"])


def prepare(path,source,trials,seed):
    coeff=json.loads((source/"coefficients.json").read_text())
    if any(coeff[k]!=v for k,v in sm.FROZEN.items()):
        raise ValueError("Unexpected calibration coefficients")
    sm.prepare(path,cases(trials,seed))
    if coeff["profile_hashes"]!=json.loads((path/"provenance/inputs.json").read_text()):
        raise ValueError("Profile mismatch")
    manifest=json.loads((path/"cases.json").read_text())
    # The shared preparer writes uniform rows; replace them before any run,
    # recording the actual heterogeneous workload hashes.
    for c in manifest:
        f=path/c["case_id"]/"workload.jsonl"
        f.write_text(workload(c))
        c["workload_sha256"]=sm.digest(f)
    sm.write_json(path/"cases.json",manifest)
    sm.write_json(path/"frozen_coefficients.json",coeff)
    sm.write_json(path/"frozen_coefficients_manifest.json",dict(
        sha256=sm.digest(path/"frozen_coefficients.json"),source=sm.campaign_id(source)))
    sm.write_json(path/"design.json",dict(design="heterogeneous_v1",trials=trials,seed=seed))
    sm.write_json(path/"predictions.json",{c["case_id"]:predict(c,coeff) for c in manifest})


def validate(path):
    d=json.loads((path/"design.json").read_text())
    if d["design"]!="heterogeneous_v1": raise ValueError("Unknown design")
    expected=list(cases(d["trials"],d["seed"]))
    manifest=json.loads((path/"cases.json").read_text())
    if len(manifest)!=len(expected): raise ValueError("Wrong manifest size")
    for c,e in zip(manifest,expected):
        if any(c.get(k)!=v for k,v in e.items()) or c["effective_k"]!=c["kv_tokens"]:
            raise ValueError("Manifest mismatch")
        f=path/c["case_id"]/"workload.jsonl"
        if f.read_text()!=workload(c) or sm.digest(f)!=c["workload_sha256"]:
            raise ValueError(f"Workload changed: {c['case_id']}")
        if sm.digest(path/c["case_id"]/"cluster.json")!=c["cluster_sha256"]:
            raise ValueError(f"Cluster changed: {c['case_id']}")
    coeff=sm.coefficients(path)
    p=json.loads((path/"predictions.json").read_text())
    if p!={c["case_id"]:predict(c,coeff) for c in manifest}:
        raise ValueError("Prediction mismatch")
    return manifest,p


def measure(c,folder,p):
    if json.loads((folder/"attempt.json").read_text())["status"]!="complete":
        raise ValueError("Simulation incomplete")
    with (folder/"requests.csv").open(newline="") as f: raw=list(csv.DictReader(f))
    ids={int(r["request id"]):r for r in raw}
    if len(raw)!=c["concurrency"] or set(ids)!=set(range(c["concurrency"])):
        raise ValueError("Wrong request IDs")
    for i,(l,o) in enumerate(c["request_lengths"]):
        r=ids[i]
        if (int(r["input"]),int(r["output"]),int(r["instance id"]),int(r["arrival"]),
            int(r["scheduler_token_budget_at_first_schedule"]))!=(l,o,0,0,c["batch_tokens"]):
            raise ValueError("Observed workload mismatch")
        if int(r["TTFT"])<0 or int(r["TTFT"])!=int(r["simulator_ttft_ns"]):
            raise ValueError("Invalid TTFT")
    r=ids[c["target_id"]]
    pf,q,tt=(int(r[k])/1e6 for k in ("prefill_service_ns","queueing_before_ttft_ns","TTFT"))
    if abs(pf+q-tt)>1e-5: raise ValueError("TTFT decomposition not closed")
    times=[int(x["first_schedule_time_ns"]) for x in raw]
    if min(times)<0: raise ValueError("Invalid schedule time")
    target=int(r["first_schedule_time_ns"])
    log=(folder/"run.log").read_text()
    chunks=defaultdict(list)
    for req,tokens in re.findall(r"MATCHING_PREFILL req=(\d+) tokens=(\d+)",log):
        chunks[int(req)].append(int(tokens))
    split=(sum(len(v)>1 for v in chunks.values()) if set(chunks)==set(ids) and
        all(sum(chunks[i])==l and min(chunks[i])>0 for i,(l,o) in enumerate(c["request_lengths"])) else None)
    return dict(**p,obs_prefill_ms=pf,obs_queue_ms=q,obs_ttft_ms=tt,
                clean=sm.clean(raw,folder),split_requests=split,rank_ok=target==max(times),
                target_first_schedule_ns=target,first_schedule_ties=times.count(target))


def methods():
    # Override only the heterogeneous definitions; same tie and oracle protocol.
    m=dict(ext.METHODS)
    m["load_ratio"]=("Load/KV ratio","#4f83c2",lambda r:(r["total_reserved_tokens"]/r["effective_k"],))
    m["capacity_waves"]=("FIFO KV waves then load","#8a8178",lambda r:(r["capacity_wave_count"],r["background"]))
    m["least_pending_tokens"]=("Least pending input","#ba7441",lambda r:(r["pending_input_tokens"],))
    return m


def errors(rows):
    if not rows:return {}
    e=[r["pred_ttft_ms"]-r["obs_ttft_ms"] for r in rows]
    y=[r["obs_ttft_ms"] for r in rows]
    mean_y=st.mean(y)
    sst=sum((v-mean_y)**2 for v in y)
    return dict(n=len(rows),mae_ms=st.mean(map(abs,e)),rmse_ms=math.sqrt(st.mean(v*v for v in e)),
        bias_ms=st.mean(e),mape=st.mean(abs(v)/t for v,t in zip(e,y) if t>0),
        r2=1-sum(v*v for v in e)/sst if sst else None)


def analyze(path):
    manifest,p=validate(path)
    candidates=[]
    for c in manifest:
        row={k:v for k,v in c.items() if k!="assigned_instances"}
        row.update(features(c)); row.update(p[c["case_id"]])
        try: row.update(measure(c,path/c["case_id"],p[c["case_id"]]),status="complete")
        except (OSError,ValueError,KeyError,TypeError,IndexError) as e:
            row.update(status="missing_or_failed",reason=str(e))
        candidates.append(row)
    # Reporting helpers use module-level METHODS; scoped to this call and restored.
    prior=ext.METHODS
    ext.METHODS=methods()
    try:
        selected=[]
        for t in sorted({r["trial"] for r in candidates}):
            g=[r for r in candidates if r["trial"]==t]
            if all(r["status"]=="complete" for r in g): selected.extend(ext.select(g))
        out=path/"extended_analysis"; out.mkdir(exist_ok=True)
        sm.save_csv(out/"candidates.csv",candidates)
        sm.save_csv(out/"selections.csv",selected)
        complete=[r for r in candidates if r["status"]=="complete"]
        clean=[r for r in selected if r["clean"]]
        report=dict(inference_note="Known output lengths; matched quartets are dependent. Pooled trial-bootstrap intervals are descriptive only.",planned_trials=len(manifest)//8,completed_trials=len(selected)//len(ext.METHODS),
            failed_candidates=[r["case_id"] for r in candidates if r["status"]!="complete"],
            all_complete=ext.summarize(selected),clean=ext.summarize(clean),
            by_category={k:ext.summarize([r for r in selected if r["category"]==k]) for k in CATEGORIES},
            clean_by_category={k:ext.summarize([r for r in clean if r["category"]==k]) for k in CATEGORIES},
            prediction_errors=dict(all=errors(complete),clean=errors([r for r in complete if r["clean"]]),
                by_category={k:errors([r for r in complete if r["category"]==k]) for k in CATEGORIES}))
        sm.write_json(out/"metrics.json",report)
        for key,rows in [("all_complete",selected),("clean",clean)]+[
            (k,[r for r in selected if r["category"]==k]) for k in CATEGORIES]:
            ext.figures(out/"figures"/key,rows,candidates,f"{key} | n={len(rows)//len(ext.METHODS)} trials")
        print(json.dumps(report,indent=2))
    finally: ext.METHODS=prior


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("prepare","run","analyze"))
    p.add_argument("campaign")
    p.add_argument("--source",default="gh200cal01")
    p.add_argument("--trials",type=int,default=48)
    p.add_argument("--seed",type=int,default=20261212)
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--timeout",type=int,default=600)
    p.add_argument("--only")
    a=p.parse_args()
    path=sm.resolve_campaign(a.campaign,root=sm.PHASE/"results")
    if a.action=="prepare": prepare(path,sm.resolve_campaign(a.source),a.trials,a.seed)
    elif a.action=="run":
        validate(path)
        os.environ["MATCHING_TRACE_PREFILL"]="1"
        sm.run(path,a.only,a.timeout,a.workers)
    else: analyze(path)


if __name__=="__main__": main()
