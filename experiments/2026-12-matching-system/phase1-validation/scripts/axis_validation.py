"""Step11 final: controlled one-factor sweeps for seminar figures."""
import argparse
import copy
import csv
import json
import os
import statistics as st
from campaign_paths import resolve_campaign, campaign_id
from smoke import config_for, prepare, run, write_json, digest
from multi import read_multi, FROZEN
from heldout import coefficients
from ideal import trace_counts
from components import clean
from prefill_diagnostic import nominal
from ttft_capacity import predict_capacity_prefill

AXES={
    "gpu":("Number of GPUs",["1","2","4","8"]),
    "pp":("Pipeline stages",["1","2"]),
    "batch":("Batch token budget",["2048","4096","8192"]),
    "input":("Input tokens",["512","1024","2048"]),
    "output":("Output tokens",["1","64","128","256"]),
    "kv":("KV capacity (tokens)",["1088","2176","4352","8704"]),
    "skew":("Load distribution",["Uniform","Moderate","Strong"]),
    "queue":("Nominal queueing category",["None","Weak","Strong","Both"]),
}

def case(axis,level,series,pp=1,g=1,b=4096,l=1024,o=64,k=65536,n=4,loads=None):
    assert g%pp==0
    if loads is None:
        assert n%(g//pp)==0
        loads=[n//(g//pp)]*(g//pp)
    assert len(loads)==g//pp and sum(loads)==n and min(loads)>0
    assignments=[i for i,num in enumerate(loads) for _ in range(num)]
    return dict(case_id=f"{axis}_{level}_{series}".replace(" ","_").lower(),
        axis=axis,level=str(level),series=series,pp=pp,gpu_count=g,
        instance_count=g//pp,batch_tokens=b,input_tokens=l,output_tokens=o,
        kv_tokens=k,concurrency=n,instance_loads=loads,assigned_instances=assignments,
        routing_policy="NEAREST",category=axis)

def cases():
    # Total demand and per-instance K fixed; local load is a consequence of G.
    for g in (1,2,4,8):
        yield case("gpu",g,"PP1",g=g,l=512,n=8)
    # One logical instance, fixed logical K; physical GPU count changes with P.
    for p in (1,2):
        yield case("pp",p,"Pure prefill",pp=p,g=p,o=1,n=8)
        yield case("pp",p,"Decode 64",pp=p,g=p,o=64,n=4)
        for b in (2048,4096,8192):
            yield case("batch",b,f"PP{p}",pp=p,g=p,b=b,o=1,n=8)
        for l in (512,1024,2048):
            yield case("input",l,f"PP{p}",pp=p,g=p,l=l,b=8192,n=4)
        for o in (1,64,128,256):
            yield case("output",o,f"PP{p} ample KV",pp=p,g=p,o=o,l=512,n=4)
        # Output effect on capacity waves; O=1 excluded from low-K series.
        for o in (64,128,256):
            yield case("output",o,f"PP{p} low KV",pp=p,g=p,o=o,l=512,n=8,k=2304)
        for k in (1088,2176,4352,8704):
            yield case("kv",k,f"PP{p}",pp=p,g=p,k=k,n=4)
        # A 2x2 factorial, not an independent numeric parameter.
        for label,n,k in (("None",3,8704),("Weak",8,8704),
                          ("Strong",3,2176),("Both",8,2176)):
            yield case("queue",label,f"PP{p}",pp=p,g=p,k=k,n=n)
    for label,loads in (("Uniform",[2]*8),("Moderate",[4,4,2,2,1,1,1,1]),
                        ("Strong",[8,2,1,1,1,1,1,1])):
        yield case("skew",label,"PP1",g=8,l=512,n=16,loads=loads)

def config(c,factory):
    cluster,meta=config_for(c,factory)
    node=cluster["nodes"][0]
    node["instances"]=[copy.deepcopy(node["instances"][0]) for _ in range(c["instance_count"])]
    node["num_instances"]=c["instance_count"]
    meta["expected_requests_per_instance"]=c["concurrency"]//c["instance_count"]
    return cluster,meta

def prepare_cases(path,source):
    coeff=json.loads((source/"coefficients.json").read_text())
    if any(coeff[k]!=v for k,v in FROZEN.items()):raise ValueError("Unexpected coefficients")
    prepare(path,cases(),config)
    if coeff["profile_hashes"]!=json.loads((path/"provenance/inputs.json").read_text()):
        raise ValueError("Profile mismatch")
    write_json(path/"frozen_coefficients.json",coeff)
    write_json(path/"frozen_coefficients_manifest.json",dict(
        sha256=digest(path/"frozen_coefficients.json"),source=campaign_id(source)))

def measure(c,folder,coeff):
    groups=read_multi(c,folder)
    raw=[r for group in groups for r in group]
    p,b,l,o,k=(c[x] for x in ("pp","batch_tokens","input_tokens","output_tokens","effective_k"))
    pred,obs,rank_errors=[],[],[]
    for group in groups:
        n=len(group)
        if o==1:
            if k<n*((l+15+o)//16)*16:raise ValueError("O1 requires sufficient KV")
            # Existing pure-prefill equivalent, no capacity waiting.
            ps=[(a,w,0) for a,w in nominal(dict(c,concurrency=n),coeff["alpha"])]
        else:
            ps=[(v.prefill_ms,v.weak_ms,v.strong_ms) for v in predict_capacity_prefill(
                pp=p,batch_tokens=b,kv_tokens=k,input_tokens=l,output_tokens=o,
                concurrency=n,alpha=coeff["alpha"],gamma=coeff["gamma"][str(p)])]
        os_=[(int(r["prefill_service_ns"])/1e6,int(r["queueing_before_ttft_ns"])/1e6,
              int(r["TTFT"])/1e6) for r in group]
        if any(abs(a+w-t)>1e-5 for a,w,t in os_):raise ValueError("TTFT closure failed")
        pred.extend([(a,w+s,a+w+s) for a,w,s in ps]);obs.extend(os_)
        rank_errors.extend(abs(a-z) for a,z in zip(sorted(sum(x) for x in ps),sorted(x[2] for x in os_)))
    log=(folder/"run.log").read_text()
    split=trace_counts(log,raw,l)
    row={key:c[key] for key in ("case_id","axis","level","series","pp","gpu_count",
                             "instance_count","batch_tokens","input_tokens","output_tokens","concurrency")}
    row.update(k=k,instance_loads=str(c["instance_loads"]),clean=clean(raw,folder),
               split_requests=split,split_fraction=None if split is None else split/len(raw),
               sorted_ttft_mae_ms=st.mean(rank_errors))
    for i,key in enumerate(("prefill","queue","ttft")):
        row["pred_"+key+"_ms"]=st.mean(x[i] for x in pred)
        row["obs_"+key+"_ms"]=st.mean(x[i] for x in obs)
        row[key+"_bias_ms"]=row["pred_"+key+"_ms"]-row["obs_"+key+"_ms"]
    return row

def metric(rr):
    if not rr:return dict(n=0)
    vals=[r["ttft_bias_ms"] for r in rr]
    actual=[r["obs_ttft_ms"] for r in rr]
    den=sum((x-st.mean(actual))**2 for x in actual)
    return dict(n=len(rr),mae_ms=st.mean(map(abs,vals)),rmse_ms=st.mean(x*x for x in vals)**.5,
                bias_ms=st.mean(vals),r2=1-sum(x*x for x in vals)/den if den>1e-12 else None,
                sorted_mae_ms=st.mean(r["sorted_ttft_mae_ms"] for r in rr))

def plot_axis(rows,axis,folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    xlabel,levels=AXES[axis]
    fig,axs=plt.subplots(1,2,figsize=(10,4.5),constrained_layout=True)
    series=sorted({r["series"] for r in rows})
    for j,name in enumerate(series):
        rr=sorted([r for r in rows if r["series"]==name],key=lambda r:levels.index(r["level"]))
        x=[levels.index(r["level"]) for r in rr]
        color=f"C{j}"
        # Filled markers: clean & unsplit. Open markers highlight split/unknown.
        for key,style,marker,label in (("obs_ttft_ms","-","o","Simulator"),("pred_ttft_ms","--","s","Model")):
            axs[0].plot(x,[r[key] for r in rr],style,color=color,alpha=.8,label=f"{name}: {label}")
            for xx,r in zip(x,rr):
                axs[0].scatter(xx,r[key],marker=marker,edgecolors=color,
                    facecolors=color if r["clean"] and r["split_requests"]==0 else "none")
        for r in rr:
            axs[1].scatter(r["obs_ttft_ms"],r["pred_ttft_ms"],marker="o" if r["clean"] else "x",
                edgecolors=color,facecolors=color if r["split_requests"]==0 else "none")
        axs[1].scatter([],[],color=color,label=name)
    limit=max([1]+[r[k] for r in rows for k in ("obs_ttft_ms","pred_ttft_ms")])*1.05
    axs[1].plot([0,limit],[0,limit],"k:",lw=1)
    axs[0].set(xlabel=xlabel,ylabel="Mean TTFT (ms)",xticks=range(len(levels)),xticklabels=levels)
    axs[1].set(xlabel="Simulator TTFT (ms)",ylabel="Predicted TTFT (ms)",xlim=(0,limit),ylim=(0,limit))
    for ax in axs:ax.grid(alpha=.18);ax.legend(fontsize=7)
    m=metric([r for r in rows if r["clean"]])
    stat=f" | MAE={m['mae_ms']:.2f} ms" if m["n"] else " | No clean results"
    fig.suptitle(f"{xlabel} — fixed GH200 model{stat}")
    fig.text(.5,.005,"Filled: clean & unsplit; open: split/unknown or nonclean (see CSV)",ha="center",fontsize=8)
    for ext in ("png","pdf"):fig.savefig(folder/f"report_{axis}.{ext}",dpi=200)
    plt.close(fig)

def analyze(path):
    coeff=coefficients(path)
    manifest=json.loads((path/"cases.json").read_text())
    expected=list(cases())
    if len(manifest)!=len(expected) or any(any(c.get(k)!=v for k,v in e.items()) for c,e in zip(manifest,expected)):
        raise ValueError("Manifest mismatch")
    rows,failures=[],[]
    for c in manifest:
        try:rows.append(measure(c,path/c["case_id"],coeff))
        except (OSError,ValueError,KeyError,TypeError,IndexError) as e:
            failures.append(dict(case_id=c["case_id"],error=str(e)))
    out=path/"analysis";out.mkdir(exist_ok=True)
    if rows:
        with (out/"comparison.csv").open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    metrics={}
    figdir=path/"figures";figdir.mkdir(exist_ok=True)
    doc=["# Step11 final: controlled sensitivity sweeps","","Fixed GH200 coefficients; candidate prefill correction. Each curve changes one parameter except queue (2x2 C/K). PP uses one logical instance and fixed logical K; GPU count follows P. GPU-count sweep fixes total requests and per-instance K. Open markers flag split/unknown or nonclean; no selective omission.","",
         "| Axis | Planned | Completed | Clean | Clean unsplit MAE (ms) | All clean MAE (ms) |","|---|---:|---:|---:|---:|---:|"]
    for axis in AXES:
        rr=[r for r in rows if r["axis"]==axis]
        ok=[r for r in rr if r["clean"]]
        ideal=[r for r in ok if r["split_requests"]==0]
        metrics[axis]=dict(planned=sum(c["axis"]==axis for c in manifest),completed=len(rr),
                           clean=metric(ok),clean_unsplit=metric(ideal),
                           split=metric([r for r in ok if r["split_requests"] not in (0,None)]),
                           by_series={s:metric([r for r in ok if r["series"]==s]) for s in sorted({r["series"] for r in rr})})
        plot_axis(rr,axis,figdir)
        m=metrics[axis]
        doc.append(f"| {axis} | {m['planned']} | {len(rr)} | {len(ok)} | {m['clean_unsplit'].get('mae_ms','N/A')} | {m['clean'].get('mae_ms','N/A')} |")
    result=dict(planned=len(manifest),completed=len(rows),failures=failures,
                nonclean=[r["case_id"] for r in rows if not r["clean"]],
                split=[r["case_id"] for r in rows if r["split_requests"] not in (0,None)],
                trace_unknown=[r["case_id"] for r in rows if r["split_requests"] is None],metrics=metrics)
    write_json(out/"metrics.json",result)
    for axis in AXES:doc.extend(["",f"## {axis}",f"![{axis}](figures/report_{axis}.png)"])
    doc.extend(["","Nonclean: "+str(result["nonclean"]),"Split: "+str(result["split"]),"Trace unknown: "+str(result["trace_unknown"]),"Failures: "+str(failures)])
    (path/"README.md").write_text("\n".join(doc)+"\n",encoding="utf-8")
    print(json.dumps(result,indent=2))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("prepare","run","analyze"))
    parser.add_argument("campaign",nargs="?",default="gh200axes01")
    parser.add_argument("--source",default="gh200cal01")
    parser.add_argument("--only");parser.add_argument("--timeout",type=int,default=600)
    parser.add_argument("--workers",type=int,default=1,help="Maximum simultaneous simulator subprocesses")
    a=parser.parse_args();path=resolve_campaign(a.campaign)
    if a.action=="prepare":prepare_cases(path,resolve_campaign(a.source))
    elif a.action=="run":
        coefficients(path);os.environ["MATCHING_TRACE_PREFILL"]="1";run(path,a.only,a.timeout,workers=a.workers)
    else:analyze(path)

if __name__=="__main__":main()
