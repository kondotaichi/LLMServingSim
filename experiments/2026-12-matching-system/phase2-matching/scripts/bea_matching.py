"""BEA-inspired PP1 baseline (Patel et al., arXiv:2607.18253v2, Sec. 4.1).

Static, equal-length, simultaneous arrival only. Replays a decode-first
scheduler with block accounting; eviction/preemption is unsupported. This is
an adaptation, not the authors' implementation. No observed evaluation
batch duration is used as a prediction feature.
"""
import argparse
import json
import os
import re
from pathlib import Path
import statistics as st
import time

import static_matching as sm
import extended_matching as em

TRACE = re.compile(r"MATCHING_BEA batch=(\d+) duration_ns=(\d+) tokens=(\d+) decode=(\d+) prefill=(\d+)")


def calibration_cases():
    for l in (256,768,1536):
        for b in (2048,4096):
            for n in (1,5,12):
                for o in (32,96):
                    yield dict(case_id=f"l{l}_b{b}_n{n}_o{o}", pp=1,
                        batch_tokens=b,input_tokens=l,output_tokens=o,
                        concurrency=n,kv_tokens=65536,category="holdout" if l==768 else "fit")


def fit(path):
    import numpy as np
    manifest=json.loads((path/"cases.json").read_text())
    expected=list(calibration_cases())
    if len(manifest)!=len(expected) or any(any(c.get(k)!=v for k,v in e.items())
            for c,e in zip(manifest,expected)):
        raise ValueError("Calibration case manifest mismatch")
    records=[]
    for c in manifest:
        folder=path/c["case_id"]
        raw=sm.read_case(c,folder)
        if not sm.clean(raw,folder):
            raise ValueError(f"Nonclean calibration case {c['case_id']}")
        matches=TRACE.findall((folder/"run.log").read_text())
        if not matches or len({m[0] for m in matches})!=len(matches):
            raise ValueError(f"Missing/duplicate batch trace {c['case_id']}")
        for bid,ns,tok,dec,pf in matches:
            records.append(dict(case_id=c["case_id"],category=c["category"],
                batch_id=int(bid),duration_ms=int(ns)/1e6,tokens=int(tok),
                decode=int(dec),prefill=int(pf)))
    def matrix(rs):
        return np.array([[1,r["tokens"],r["decode"],r["prefill"]] for r in rs],dtype=float)
    train=[r for r in records if r["category"]=="fit"]
    held=[r for r in records if r["category"]=="holdout"]
    x=matrix(train); y=np.array([r["duration_ms"] for r in train])
    scale=np.maximum(1,np.max(abs(x),axis=0))
    beta,_,rank,_=np.linalg.lstsq(x/scale,y,rcond=None)
    if rank!=4:
        raise ValueError("Calibration features are rank deficient")
    beta=beta/scale
    for r,pred in zip(records,matrix(records)@beta):
        r["predicted_ms"]=float(pred)
    sm.save_csv(path/"bea_batch_calibration.csv",records)
    def metrics(rs):
        return dict(n=len(rs),mae_ms=st.mean(abs(r["duration_ms"]-r["predicted_ms"]) for r in rs),
                    nonpositive=sum(r["predicted_ms"]<=0 for r in rs))
    result=dict(beta=beta.tolist(),fit=metrics(train),holdout=metrics(held),
        calibration_campaign=sm.campaign_id(path),
        profile_hashes=json.loads((path/"provenance/inputs.json").read_text()))
    sm.write_json(path/"bea_coefficients.json",result)
    print(json.dumps(result,indent=2))


def replay(c,beta):
    """Predict from initial state; fail closed if the replay requires eviction."""
    if c["pp"]!=1:
        raise ValueError("PP1 only")
    l,o,b,k,n=(c[x] for x in ("input_tokens","output_tokens","batch_tokens","effective_k","concurrency"))
    if min(l,o,b,k,n)<=0 or len(beta)!=4 or k%16:
        raise ValueError("Invalid replay input")
    target=c["target_id"]
    order=list(range(n)); computed=[0]*n; elapsed=0.; steps=0
    def blocks(tokens): return (tokens+15)//16
    while order:
        # Scheduler caps candidate count before decode-first ordering.
        candidates=order[:128]
        candidates=sorted(candidates,key=lambda i:computed[i]<l)
        budget=b; batch=[]
        for i in candidates:
            if not budget:break
            q=min(budget,l-computed[i]) if computed[i]<l else 1
            batch.append((i,q));budget-=q
        occupied=sum(blocks(computed[i]) for i in order)
        while batch and occupied+sum(blocks(computed[i]+q)-blocks(computed[i]) for i,q in batch)>k//16:
            batch.pop()
        if not batch:
            raise ValueError("Replay would require eviction or cannot progress")
        tokens=sum(q for i,q in batch)
        decode=sum(computed[i] for i,q in batch if computed[i]>=l)
        prefill=sum(computed[i]*q+q*(q+1)//2 for i,q in batch if computed[i]<l)
        duration=sum(a*v for a,v in zip(beta,(1,tokens,decode,prefill)))
        if not 0<duration<float("inf"):
            raise ValueError("Nonpositive/nonfinite predicted batch duration")
        elapsed+=duration;steps+=1
        active=[]
        for i,q in batch:
            before=computed[i];computed[i]+=q
            if i==target and before<l<=computed[i]:
                return elapsed,steps
            if computed[i]<l+o-1:
                active.append(i)
        done={i for i,q in batch}
        order=active+[i for i in order if i not in done]
    raise ValueError("Target did not produce first token")


def compare(path, calibration):
    coeff=json.loads((calibration/"bea_coefficients.json").read_text())
    if coeff["profile_hashes"]!=json.loads((path/"provenance/inputs.json").read_text()):
        raise ValueError("Calibration/evaluation profile mismatch")
    manifest,pred=em.validate(path)
    rows=[]
    for c in manifest:
        r={k:v for k,v in c.items() if k!="assigned_instances"}
        try:
            start=time.perf_counter_ns()
            estimate,steps=replay(c,coeff["beta"])
            r.update(bea_ms=estimate,bea_steps=steps,bea_compute_us=(time.perf_counter_ns()-start)/1e3)
        except ValueError as ex:
            r.update(bea_error=str(ex))
        try:
            r.update(sm.measure(c,path/c["case_id"],pred[c["case_id"]]),status="complete")
        except (OSError,ValueError,KeyError,TypeError,IndexError) as ex:
            r.update(status="missing_or_failed",reason=str(ex))
        rows.append(r)
    selections=[]
    for t in sorted({r["trial"] for r in rows}):
        g=[r for r in rows if r["trial"]==t]
        if len(g)!=8 or not all(r["status"]=="complete" and "bea_ms" in r for r in g):
            continue
        best=min(r["obs_ttft_ms"] for r in g)
        for method,key in [("bea","bea_ms"),("proposed","pred_ttft_ms")]:
            chosen=min(g,key=lambda r:(r[key],r["tie_priority"]))
            selections.append(dict(trial=t,method=method,candidate=chosen["candidate"],
                ttft_ms=chosen["obs_ttft_ms"],regret_ms=chosen["obs_ttft_ms"]-best,
                match=chosen["obs_ttft_ms"]==best,clean=all(r["clean"] for r in g)))
    out=path/"bea_analysis";out.mkdir(exist_ok=True)
    sm.save_csv(out/"candidates.csv",rows);sm.save_csv(out/"selections.csv",selections)
    def metrics(rr):
        return {m:dict(n=len(z),accuracy=st.mean(r["match"] for r in z),
            mean_ttft_ms=st.mean(r["ttft_ms"] for r in z),mean_regret_ms=st.mean(r["regret_ms"] for r in z))
            for m in ("bea","proposed") if (z:=[r for r in rr if r["method"]==m])}
    result=dict(planned_trials=len(manifest)//8,comparable_trials=len(selections)//2,
        replay_failures=[r["case_id"] for r in rows if "bea_error" in r],
        all_complete=metrics(selections),clean=metrics([r for r in selections if r["clean"]]),
        calibration_sha256=sm.digest(calibration/"bea_coefficients.json"))
    sm.write_json(out/"metrics.json",result);print(json.dumps(result,indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("prepare","run","fit","compare"))
    p.add_argument("campaign")
    p.add_argument("--calibration",default="gh200bea01")
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--timeout",type=int,default=600)
    p.add_argument("--only")
    a=p.parse_args()
    path=sm.resolve_campaign(a.campaign,root=sm.PHASE/"results")
    if a.action=="prepare":sm.prepare(path,calibration_cases())
    elif a.action=="run":
        os.environ["MATCHING_TRACE_BEA"]="1"
        sm.run(path,a.only,a.timeout,a.workers)
    elif a.action=="fit":fit(path)
    else:compare(path,sm.resolve_campaign(a.calibration,root=sm.PHASE/"results"))


if __name__=="__main__":
    main()
