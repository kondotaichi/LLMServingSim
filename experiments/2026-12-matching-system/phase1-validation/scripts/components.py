"""Component diagnostics: measured prefill and aggregate queue, matched KV controls."""
from campaign_paths import resolve_campaign, campaign_id
import argparse
import csv
import json
import statistics as st
from pathlib import Path
from smoke import EXP, prepare, run, read_case, write_json, digest, predict_burst
from multi import read_multi, FROZEN
from heldout import coefficients

def avg(rows,key):
    return st.mean(int(r[key])/1e6 for r in rows)

def component(c,rows,coeff):
    p=predict_burst(pp=c["pp"],batch_tokens=c["batch_tokens"],kv_tokens=c["effective_k"],
                    input_tokens=c["input_tokens"],output_tokens=c["output_tokens"],
                    concurrency=len(rows),alpha=coeff["alpha"],gamma=coeff["gamma"][str(c["pp"])])
    pf=avg(rows,"prefill_service_ns")
    q=avg(rows,"queueing_before_ttft_ns")
    tt=avg(rows,"TTFT")
    if abs(pf+q-tt)>1e-5:
        raise ValueError("Measured TTFT does not close")
    a,w,s=(st.mean(getattr(x,k) for x in p) for k in ("prefill_ms","weak_ms","strong_ms"))
    return dict(n=len(rows),pp=c["pp"],k=c["effective_k"],
                slots=c["effective_k"]//(c["input_tokens"]+c["output_tokens"]),
                pred_prefill_ms=a,pred_weak_ms=w,pred_strong_ms=s,
                sim_prefill_ms=pf,sim_queue_ms=q,sim_ttft_ms=tt,
                prefill_bias_ms=a-pf,queue_bias_ms=w+s-q,total_bias_ms=a+w+s-tt)

def clean(rows,folder):
    return not any(int(r["preempt_count"]) or int(r["swap_out_count"]) for r in rows) and "Eviction of the request" not in (folder/"run.log").read_text()

def save(out,name,rows):
    out.mkdir(exist_ok=True)
    if rows:
        with (out/(name+".csv")).open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def report(rows):
    result={}
    for pp in (1,2):
        rr=[r for r in rows if r["pp"]==pp and r["clean"]]
        if rr:
            result[str(pp)]={k:sum(r[k]*r["n"] for r in rr)/sum(r["n"] for r in rr)
                             for k in ("prefill_bias_ms","queue_bias_ms","total_bias_ms")}
    return result

def existing(path):
    coeff=coefficients(path)
    rows=[]
    for c in json.loads((path/"cases.json").read_text()):
        folder=path/c["case_id"]
        groups=read_multi(c,folder)
        for i,g in enumerate(groups):
            rows.append(dict(case_id=c["case_id"],instance_id=i,category=c["category"],
                             clean=clean(g,folder),**component(c,g,coeff)))
    out=path/"analysis"
    save(out,"components",rows)
    summary=dict(weighted_bias_ms=report(rows),by_category={cat:report([r for r in rows if r["category"]==cat]) for cat in sorted({r["category"] for r in rows})},nonclean=sum(not r["clean"] for r in rows))
    write_json(out/"component_metrics.json",summary)
    print(json.dumps(summary,indent=2))
    return rows

def control_cases(source):
    specs=set()
    for c in json.loads((source/"cases.json").read_text()):
        for n in set(c["instance_loads"]):
            specs.add((c["pp"],n,c["effective_k"],c["batch_tokens"],c["input_tokens"],c["output_tokens"]))
    for p,n,k,b,l,o in sorted(specs):
        # At least one full sequence per concurrent request; ensure a true no-K-pressure reference.
        high=max(k,n*(l+o))
        for role,capacity in (("target",k),("reference",high)):
            yield dict(case_id=f"p{p}_c{n}_k{k}_{role}",pp=p,concurrency=n,
                       kv_tokens=capacity,batch_tokens=b,input_tokens=l,output_tokens=o,
                       category=role,pair=f"p{p}_c{n}_k{k}")

def prepare_controls(path,source):
    coeff=coefficients(source)
    if any(coeff[k]!=v for k,v in FROZEN.items()):
        raise ValueError("Unexpected frozen coefficients")
    prepare(path,control_cases(source))
    if coeff["profile_hashes"]!=json.loads((path/"provenance/inputs.json").read_text()):
        raise ValueError("Profile mismatch")
    write_json(path/"frozen_coefficients.json",coeff)
    write_json(path/"frozen_coefficients_manifest.json",dict(sha256=digest(path/"frozen_coefficients.json"),source=campaign_id(source)))

def analyze_controls(path):
    coeff=coefficients(path)
    rows=[]
    for c in json.loads((path/"cases.json").read_text()):
        folder=path/c["case_id"]
        raw=read_case(c,folder)
        rows.append(dict(case_id=c["case_id"],pair=c["pair"],role=c["category"],
                         clean=clean(raw,folder),**component(c,raw,coeff)))
    pairs=[]
    for pair in sorted({r["pair"] for r in rows}):
        t,ref=(next(r for r in rows if r["pair"]==pair and r["role"]==role) for role in ("target","reference"))
        if not t["clean"] or not ref["clean"]:
            continue
        if ref["slots"]<ref["n"] or ref["pred_strong_ms"]!=0:
            raise ValueError("Reference has nominal KV pressure")
        # Operational decomposition, not direct attribution of individual wait intervals.
        strong=t["sim_queue_ms"]-ref["sim_queue_ms"]
        weak=ref["sim_queue_ms"]
        pairs.append(dict(pair=pair,pp=t["pp"],n=t["n"],slots=t["slots"],target_k=t["k"],
                          reference_k=ref["k"],pred_prefill_ms=t["pred_prefill_ms"],
                          sim_prefill_ms=t["sim_prefill_ms"],prefill_bias_ms=t["prefill_bias_ms"],
                          pred_weak_ms=t["pred_weak_ms"],reference_queue_ms=weak,
                          weak_bias_ms=t["pred_weak_ms"]-weak,
                          pred_strong_ms=t["pred_strong_ms"],kv_queue_delta_ms=strong,
                          strong_bias_ms=t["pred_strong_ms"]-strong,
                          prefill_delta_ms=t["sim_prefill_ms"]-ref["sim_prefill_ms"],
                          total_bias_ms=t["total_bias_ms"]))
    out=path/"analysis"
    save(out,"control_components",rows)
    save(out,"component_pairs",pairs)
    summary=dict(planned_pairs=len(rows)//2,clean_pairs=len(pairs),by_pp={})
    for p in (1,2):
        rr=[r for r in pairs if r["pp"]==p]
        if rr:
            summary["by_pp"][str(p)]={k:dict(bias=st.mean(r[k] for r in rr),mae=st.mean(abs(r[k]) for r in rr))
                              for k in ("prefill_bias_ms","weak_bias_ms","strong_bias_ms","total_bias_ms")}
    write_json(out/"component_metrics.json",summary)
    print(json.dumps(summary,indent=2))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("existing","prepare","run","analyze"))
    p.add_argument("campaign")
    p.add_argument("--source",default="gh200skew01")
    p.add_argument("--only")
    p.add_argument("--timeout",type=int,default=600)
    a=p.parse_args()
    def path(label):
        if not label or not all(ch.isalnum() or ch in "_-" for ch in label):
            p.error("Invalid campaign name")
        return resolve_campaign(label)
    target=path(a.campaign)
    if a.action=="existing":
        existing(target)
    elif a.action=="prepare":
        prepare_controls(target,path(a.source))
    elif a.action=="run":
        coefficients(target)
        run(target,a.only,a.timeout)
    else:
        analyze_controls(target)

if __name__=="__main__":
    main()
