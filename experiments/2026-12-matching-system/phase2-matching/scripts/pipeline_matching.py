"""match07: independent PP1/PP2 dynamic KV validation, known-length bursts.

PP2 is a two-stage event approximation, not a calibrated stage-level trace model.
No eviction timing prediction; no WAN or bandwidth sweep.
"""
import argparse
import json
import os
from pathlib import Path

import static_matching as sm
import heterogeneous_matching as hm
from dynamic_kv_matching import predict_dynamic
from eviction_matching import event_labels, confusion


def cases():
    workloads = (
        [[1024,64]]*5,
        [[1024,512],[1024,256],[1024,256],[1024,512],[1024,128]],
        [[2048,128],[512,64],[1536,256],[512,512],[1024,128]],
        [[512,64],[2048,512],[1024,128],[1536,256],[512,64],[1024,128]],
    )
    pair = 0
    for category, seq in enumerate(workloads):
        for b in (2048,4096):
            for k in (3072,4096,8192):
                for pp in (1,2):
                    l,o = seq[-1]
                    yield dict(case_id=f"p{pair:02d}_pp{pp}", pair=pair,
                        category=str(category), pp=pp, batch_tokens=b, kv_tokens=k,
                        input_tokens=l, output_tokens=o, concurrency=len(seq),
                        background=len(seq)-1, target_id=len(seq)-1,
                        assigned_instances=[0]*len(seq), routing_policy="NEAREST",
                        request_lengths=seq)
                pair += 1


def predict_pp2(c, coeff):
    """Equal stage time approximation with two in-flight batches.

    Allocate block-rounded logical KV at launch, hold it across both stages,
    update computed tokens and release completed requests only at stage 2 end.
    Stage 1 and stage 2 are serialized separately. Stage 1 may launch another
    batch while stage 2 runs. Communication is absorbed/neglected in the
    frozen total-time approximation; no additional transfer is charged.
    """
    if c["pp"] != 2:
        raise ValueError("PP2 required")
    seq = c["request_lengths"]
    b,k,target = (c[x] for x in ("batch_tokens","effective_k","target_id"))
    alpha,gamma = coeff["alpha"],coeff["gamma"]["2"]
    pos=[0]*len(seq)
    reserved=pos.copy()
    queue=list(range(len(seq)))
    inflight=[]
    trace=[]
    t=stage1_free=stage2_free=0.0
    service=0.0
    first=None
    block=lambda n: ((n+15)//16)*16
    eps=1e-9
    while True:
        # Process all completions before attempting a launch at this time.
        finished=[x for x in inflight if x["end"]<=t+eps]
        for batch in finished:
            inflight.remove(batch)
            pool=[]
            for i,n,p in batch["chosen"]:
                pos[i]+=n
                if i==target and pos[i]>=seq[i][0]:
                    return dict(pred_ttft_ms=t,pred_prefill_ms=service,
                        pred_queue_ms=t-service,pred_first_schedule_ms=first,
                        trace=trace)
                if pos[i]>=sum(seq[i])-1:
                    reserved[i]=0
                else:
                    pool.append(i)
            queue=pool+queue
        if t+eps>=stage1_free and len(inflight)<2 and queue:
            # Engine caps eligible requests before decode-first ordering.
            eligible=queue[:max(0,128-sum(len(x["chosen"]) for x in inflight))]
            ordered=[i for i in eligible if pos[i]>=seq[i][0]]
            ordered += [i for i in eligible if pos[i]<seq[i][0]]
            used=sum(block(n) for n in reserved)
            free=k-used
            budget=b
            chosen=[]
            for i in ordered:
                p=pos[i]<seq[i][0]
                n=min(seq[i][0]-pos[i] if p else 1,budget)
                if not n: break
                delta=block(pos[i]+n)-block(pos[i])
                if delta>free: break
                chosen.append((i,n,p))
                free-=delta
                budget-=n
            if chosen:
                ids={i for i,_,_ in chosen}
                for i,n,p in chosen:
                    reserved[i]=pos[i]+n
                queue=[i for i in queue if i not in ids]
                pt=sum(n for _,n,p in chosen if p)
                duration=(alpha*pt+gamma*any(not p for _,_,p in chosen))/2
                stage1_free=t+duration
                second_start=max(stage1_free,stage2_free)
                stage2_free=second_start+duration
                batch=dict(chosen=chosen,start=t,stage1_end=stage1_free,
                           stage2_start=second_start,end=stage2_free)
                inflight.append(batch)
                trace.append(dict(batch,used_after=sum(block(n) for n in reserved)))
                if target in ids:
                    if first is None: first=t
                    service+=stage2_free-t
            elif any(pos[i]>=seq[i][0] for i in eligible):
                # Legacy scheduler can evict queued decodes on empty prefix.
                return None
        future=[x["end"] for x in inflight if x["end"]>t+eps]
        if stage1_free>t+eps:
            future.append(stage1_free)
        if not future:
            return None
        t=min(future)


def predict(c, coeff):
    if c["pp"]==2:
        return predict_pp2(c,coeff)
    p=predict_dynamic(c,coeff)
    if p is not None:
        p["pred_queue_ms"]=p["pred_weak_ms"]+p["pred_strong_ms"]
    return p


def prepare(path, source):
    coeff=json.loads((source/"coefficients.json").read_text())
    if any(coeff[k]!=v for k,v in sm.FROZEN.items()):
        raise ValueError("Unexpected calibration coefficients")
    sm.prepare(path,cases())
    if coeff["profile_hashes"]!=json.loads((path/"provenance/inputs.json").read_text()):
        raise ValueError("Profile mismatch")
    manifest=json.loads((path/"cases.json").read_text())
    for c in manifest:
        f=path/c["case_id"]/"workload.jsonl"
        f.write_text(hm.workload(c))
        c["workload_sha256"]=sm.digest(f)
    sm.write_json(path/"cases.json",manifest)
    sm.write_json(path/"frozen_coefficients.json",coeff)
    sm.write_json(path/"frozen_coefficients_manifest.json",dict(
        sha256=sm.digest(path/"frozen_coefficients.json"),source=sm.campaign_id(source)))
    sm.write_json(path/"predictions.json",{c["case_id"]:predict(c,coeff) for c in manifest})


def validate(path):
    coeff=sm.coefficients(path)
    manifest=json.loads((path/"cases.json").read_text())
    expected=list(cases())
    if len(manifest)!=len(expected): raise ValueError("Wrong manifest size")
    for c,e in zip(manifest,expected):
        if any(c.get(k)!=v for k,v in e.items()) or c["effective_k"]!=c["kv_tokens"]:
            raise ValueError("Manifest mismatch")
        f=path/c["case_id"]/"workload.jsonl"
        if f.read_text()!=hm.workload(c) or sm.digest(f)!=c["workload_sha256"]:
            raise ValueError("Workload mismatch")
        if sm.digest(path/c["case_id"]/"cluster.json")!=c["cluster_sha256"]:
            raise ValueError("Cluster mismatch")
    p=json.loads((path/"predictions.json").read_text())
    # JSON normalizes tuples to arrays.
    if p!=json.loads(json.dumps({c["case_id"]:predict(c,coeff) for c in manifest})):
        raise ValueError("Prediction mismatch")
    return manifest,p


def analyze(path):
    manifest,p=validate(path)
    rows=[]
    for c in manifest:
        pred=p[c["case_id"]]
        row=dict(c,risk=pred is None)
        if pred is not None:
            row.update({k:v for k,v in pred.items() if k!="trace"})
        try:
            folder=path/c["case_id"]
            row.update(hm.measure(c,folder,{}))
            row.update(event_labels((folder/"run.log").read_text(),c["target_id"],
                                     c["input_tokens"]),status="complete")
        except (OSError,ValueError,KeyError,TypeError,IndexError) as e:
            row.update(status="missing_or_failed",reason=str(e))
        rows.append(row)
    report=dict(planned=len(rows),complete=sum(r["status"]=="complete" for r in rows),
        note="Known lengths, fixed 16 GB/s and 20 us, equal logical K (not equal GPU/VRAM budget). PP2 stage times are an approximation with frozen coefficients; risk means model unable to progress, not guaranteed eviction.",
        by_pp={})
    for pp in (1,2):
        g=[r for r in rows if r["pp"]==pp and r["status"]=="complete"]
        safe=[r for r in g if not r["risk"]]
        report["by_pp"][str(pp)]=dict(n=len(g),supported=len(safe),
            risk=confusion(g,"eviction_before_ttft"),
            post_ttft_risk=confusion(g,"eviction_after_ttft"),
            errors_supported=hm.errors(safe),
            errors_clean_supported=hm.errors([r for r in safe if r["clean"]]))
    pairs=[]
    for pair in sorted({r["pair"] for r in rows}):
        g=sorted([r for r in rows if r["pair"]==pair and r["status"]=="complete"],key=lambda r:r["pp"])
        if len(g)!=2: continue
        a,b=g
        pairs.append(dict(pair=pair,kv_tokens=a["kv_tokens"],batch_tokens=a["batch_tokens"],
            category=a["category"],obs_pp1=a["obs_ttft_ms"],obs_pp2=b["obs_ttft_ms"],
            pred_pp1=a.get("pred_ttft_ms"),pred_pp2=b.get("pred_ttft_ms"),
            obs_delta_ms=b["obs_ttft_ms"]-a["obs_ttft_ms"],
            pred_delta_ms=b["pred_ttft_ms"]-a["pred_ttft_ms"] if not a["risk"] and not b["risk"] else None))
    out=path/"analysis"; out.mkdir(exist_ok=True)
    sm.save_csv(out/"candidates.csv",rows)
    sm.save_csv(out/"paired.csv",pairs)
    report["complete_pairs"]=len(pairs)
    report["missing"]=[r["case_id"] for r in rows if r["status"]!="complete"]
    sm.write_json(out/"metrics.json",report)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(6,5),constrained_layout=True)
    for pp in (1,2):
        g=[r for r in rows if r["pp"]==pp and r["status"]=="complete" and not r["risk"]]
        if g: ax.scatter([r["obs_ttft_ms"] for r in g],[r["pred_ttft_ms"] for r in g],label=f"PP{pp}")
    lim=max([1]+[max(r["obs_ttft_ms"],r["pred_ttft_ms"]) for r in rows if r["status"]=="complete" and not r["risk"]])
    ax.plot([0,lim],[0,lim],"k--")
    ax.set(xlabel="Observed TTFT (ms)",ylabel="Predicted TTFT (ms)",title="match07: supported cases")
    if ax.get_legend_handles_labels()[0]: ax.legend()
    for ext in ("png","pdf"): fig.savefig(out/f"prediction.{ext}",dpi=180)
    plt.close(fig)
    print(json.dumps(report,indent=2))


def self_test():
    coeff=sm.FROZEN
    c=dict(pp=2,batch_tokens=1024,effective_k=8192,target_id=2,
           request_lengths=[[1024,1]]*3)
    p=predict(c,coeff)
    assert p is not None
    assert abs(p["pred_ttft_ms"]-2*1024*coeff["alpha"])<1e-6
    assert predict(dict(c,effective_k=1024,request_lengths=[[1024,64]]*3),coeff) is None
    assert len(list(cases()))==48
    print("match07 self-test passed: 24 pairs, 48 cases")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("self-test","prepare","run","analyze"))
    parser.add_argument("campaign",nargs="?",default="gh200match07")
    parser.add_argument("--source",default="gh200cal01")
    parser.add_argument("--only")
    parser.add_argument("--workers",type=int,default=1)
    parser.add_argument("--timeout",type=int,default=600)
    a=parser.parse_args()
    if a.action=="self-test": self_test(); return
    path=sm.resolve_campaign(a.campaign,root=sm.PHASE/"results")
    if a.action=="prepare": prepare(path,sm.resolve_campaign(a.source))
    elif a.action=="run":
        validate(path)
        os.environ["MATCHING_TRACE_PREFILL"]="1"
        sm.run(path,a.only,a.timeout,a.workers)
    else: analyze(path)


if __name__=="__main__":
    main()
