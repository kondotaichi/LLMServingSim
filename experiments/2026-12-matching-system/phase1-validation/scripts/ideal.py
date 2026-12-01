"""Step10: fixed v1 accuracy versus observed prefill splitting."""
import argparse
import csv
import json
import os
import re
import statistics as st
from collections import defaultdict
from campaign_paths import resolve_campaign, campaign_id
from smoke import prepare, run, read_case, write_json, digest, predict_burst
from prefill_diagnostic import config, nominal
from heldout import coefficients
from multi import FROZEN
from components import clean

def cases():
    for p in (1,2):
        for l in (512,1024):
            h=4096//l
            for o in (1,64):
                for label,n in (("half",h//2),("full",h),("multi",3*h)):
                    yield dict(case_id=f"p{p}_l{l}_o{o}_{label}",pp=p,input_tokens=l,
                               output_tokens=o,concurrency=n,batch_tokens=4096,
                               kv_tokens=65536,link_bw=16,category=label)
            yield dict(case_id=f"p{p}_l{l}_o64_lowkv",pp=p,input_tokens=l,
                       output_tokens=64,concurrency=h,batch_tokens=4096,
                       kv_tokens=(h//2)*(l+64),link_bw=16,category="lowkv")

def prepare_cases(path,source):
    coeff=json.loads((source/"coefficients.json").read_text())
    if any(coeff[k]!=v for k,v in FROZEN.items()):
        raise ValueError("Unexpected frozen coefficients")
    prepare(path,cases(),config)
    if coeff["profile_hashes"]!=json.loads((path/"provenance/inputs.json").read_text()):
        raise ValueError("Profile mismatch")
    write_json(path/"frozen_coefficients.json",coeff)
    write_json(path/"frozen_coefficients_manifest.json",
               dict(sha256=digest(path/"frozen_coefficients.json"),source=campaign_id(source)))

def trace_counts(log, raw, l):
    chunks=defaultdict(list)
    for req,tokens in re.findall(r"MATCHING_PREFILL req=(\d+) tokens=(\d+)",log):
        chunks[int(req)].append(int(tokens))
    ids={int(r["request id"]) for r in raw}
    if set(chunks)!=ids or any(sum(v)!=l or min(v)<=0 for v in chunks.values()):
        return None
    return sum(len(v)>1 for v in chunks.values())

def measure(c,folder,coeff):
    raw=read_case(c,folder)
    p,l,o,n=(c[k] for k in ("pp","input_tokens","output_tokens","concurrency"))
    if o==1:
        if c["effective_k"]<n*((l+o+15)//16)*16:
            raise ValueError("Pure-prefill control needs sufficient KV")
        pred=[(a,w,0) for a,w in nominal(c,coeff["alpha"])]
    else:
        pred=[(v.prefill_ms,v.weak_ms,v.strong_ms) for v in predict_burst(
            pp=p,batch_tokens=c["batch_tokens"],kv_tokens=c["effective_k"],
            input_tokens=l,output_tokens=o,concurrency=n,
            alpha=coeff["alpha"],gamma=coeff["gamma"][str(p)])]
    obs=[(int(r["prefill_service_ns"])/1e6,int(r["queueing_before_ttft_ns"])/1e6,
          int(r["TTFT"])/1e6) for r in raw]
    if any(abs(a+b-t)>1e-5 for a,b,t in obs):
        raise ValueError("TTFT decomposition not closed")
    split=trace_counts((folder/"run.log").read_text(),raw,l)
    ok=clean(raw,folder)
    row=dict(case_id=c["case_id"],pp=p,l=l,o=o,n=n,category=c["category"],
             k=c["effective_k"],clean=ok,split_requests=split,
             split_fraction=None if split is None else split/n,
             observed_group="unknown" if split is None else ("split" if split else "unsplit"),
             first_mixed_fraction=st.mean(int(r["scheduler_scheduled_decode_tokens"])>0 for r in raw))
    for key,a,b in (
        ("prefill",[x[0] for x in pred],[x[0] for x in obs]),
        ("queue",[x[1]+x[2] for x in pred],[x[1] for x in obs]),
        ("ttft",[sum(x) for x in pred],[x[2] for x in obs])):
        row.update({f"pred_{key}_ms":st.mean(a),f"obs_{key}_ms":st.mean(b),
                    f"{key}_bias_ms":st.mean(a)-st.mean(b),
                    f"{key}_sorted_mae_ms":st.mean(abs(x-y) for x,y in zip(sorted(a),sorted(b)))})
    row["pred_weak_ms"]=st.mean(x[1] for x in pred)
    row["pred_strong_ms"]=st.mean(x[2] for x in pred)
    return row

def summarize(rows):
    if not rows:return dict(n=0)
    result=dict(n=len(rows))
    for k in ("prefill","queue","ttft"):
        e=[r[k+"_bias_ms"] for r in rows]
        obs=[r["obs_"+k+"_ms"] for r in rows]
        sst=sum((v-st.mean(obs))**2 for v in obs)
        result[k]=dict(mae_ms=st.mean(map(abs,e)),bias_ms=st.mean(e),
                       rmse_ms=st.mean(x*x for x in e)**.5,
                       r2=1-sum(x*x for x in e)/sst if sst else None,
                       sorted_mae_ms=st.mean(r[k+"_sorted_mae_ms"] for r in rows))
    return result

def analyze(path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    coeff=coefficients(path)
    manifest=json.loads((path/"cases.json").read_text())
    rows,failures=[],[]
    for c in manifest:
        folder=path/c["case_id"]
        try:
            r=measure(c,folder,coeff)
            rows.append(r)
        except (OSError,ValueError,KeyError,TypeError) as e:
            failures.append(dict(case_id=c["case_id"],error=str(e)))
            continue
        fig,ax=plt.subplots(figsize=(6,4),constrained_layout=True)
        keys=("prefill","queue","ttft")
        x=range(3)
        ax.bar([i-.18 for i in x],[r["obs_"+k+"_ms"] for k in keys],.36,label="Simulator")
        ax.bar([i+.18 for i in x],[r["pred_"+k+"_ms"] for k in keys],.36,label="v1")
        ax.set(xticks=list(x),xticklabels=keys,ylabel="Mean ms",title=c["case_id"]);ax.legend()
        fig.savefig(folder/"report_ideal.png",dpi=160);plt.close(fig)
        (folder/"README.md").write_text("# "+c["case_id"]+"\n\n| Item | Value |\n|---|---|\n"+
            "\n".join(f"| {k} | {v} |" for k,v in r.items())+"\n\n![Comparison](report_ideal.png)\n",encoding="utf-8")
    out=path/"analysis";out.mkdir(exist_ok=True)
    if rows:
        with (out/"comparison.csv").open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    # Keep low-K cases separate so large capacity waits cannot mask prefill error.
    high=[r for r in rows if r["clean"] and r["category"]!="lowkv"]
    metrics={str(p):dict(
        all_completed=summarize([r for r in rows if r["pp"]==p]),
        by_observed_split={g:summarize([r for r in high if r["pp"]==p and r["observed_group"]==g])
                           for g in ("unsplit","split","unknown")},
        by_planned_case={f"{cat}_o{o}":summarize([r for r in high if r["pp"]==p and r["category"]==cat and r["o"]==o])
                         for cat in ("half","full","multi") for o in (1,64)},
        lowkv=summarize([r for r in rows if r["pp"]==p and r["clean"] and r["category"]=="lowkv"]))
        for p in (1,2)}
    result=dict(planned=len(manifest),completed=len(rows),failures=failures,
                nonclean=[r["case_id"] for r in rows if not r["clean"]],
                trace_unknown=[r["case_id"] for r in rows if r["split_requests"] is None],
                metrics=metrics)
    write_json(out/"metrics.json",result)
    fig,axes=plt.subplots(2,3,figsize=(12,8),constrained_layout=True)
    for p in (1,2):
        for ax,k in zip(axes[p-1],("prefill","queue","ttft")):
            rr=[r for r in high if r["pp"]==p]
            lim=max([1]+[r[a+"_"+k+"_ms"] for r in rr for a in ("obs","pred")])*1.05
            ax.plot([0,lim],[0,lim],"k--",lw=1)
            for g,color,marker in (("unsplit","C0","o"),("split","C1","s"),("unknown","gray","x")):
                group=[r for r in rr if r["observed_group"]==g]
                ax.scatter([r["obs_"+k+"_ms"] for r in group],[r["pred_"+k+"_ms"] for r in group],
                           label=g,color=color,marker=marker)
            ax.set(title=f"PP{p} {k}",xlabel="Observed (ms)",ylabel="Predicted (ms)");ax.legend(fontsize=8)
    fig.savefig(path/"report_ideal.png",dpi=180);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(10,7),constrained_layout=True)
    for ax,(p,l) in zip(axes.flat,((p,l) for p in (1,2) for l in (512,1024))):
        for o in (1,64):
            rr=sorted([r for r in high if (r["pp"],r["l"],r["o"])==(p,l,o)],key=lambda r:r["n"])
            ax.plot([r["n"] for r in rr],[r["prefill_sorted_mae_ms"] for r in rr],"o-",label=f"O={o}")
        ax.set(title=f"PP{p}, L={l}",xlabel="Concurrent requests",ylabel="Prefill sorted MAE (ms)");ax.legend()
    fig.savefig(path/"report_load_error.png",dpi=180);plt.close(fig)
    doc=["# Step10: ideal environment versus split prefill","",
         "GH200, single logical instance, B4096, PP1/2, L512/1024, O1/64, C=H/2,H,3H, H=B/L. K65536; four additional low-K controls (O64, C=H, M=H/2).",
         "All predictions use frozen v1; O1 uses its algebraically equivalent prefill/weak terms with strong=0 under sufficient KV. Chunked prefill remains enabled. Trace counts are diagnostics only, not model inputs. Sorted MAE compares distributions, not IDs.",
         "", "![Accuracy](report_ideal.png)","","![Load error](report_load_error.png)","",
         f"Completed {len(rows)}/{len(manifest)}; nonclean {len(result['nonclean'])}; trace unknown {len(result['trace_unknown'])}.",
         "", "| PP | Observed group (high KV, clean) | n | Prefill MAE | TTFT MAE |","|---|---|---:|---:|---:|"]
    for p,v in metrics.items():
        for g,m in v["by_observed_split"].items():
            if m["n"]:doc.append(f"| {p} | {g} | {m['n']} | {m['prefill']['mae_ms']:.3f} | {m['ttft']['mae_ms']:.3f} |")
    doc+=["","Nonclean: "+str(result["nonclean"]),"Trace unknown: "+str(result["trace_unknown"]),"Failures: "+str(failures)]
    (path/"README.md").write_text("\n".join(doc)+"\n",encoding="utf-8")
    print(json.dumps(result,indent=2))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("prepare","run","analyze"))
    p.add_argument("campaign",nargs="?",default="gh200ideal01")
    p.add_argument("--source",default="gh200cal01")
    p.add_argument("--only")
    p.add_argument("--timeout",type=int,default=600)
    a=p.parse_args()
    path=resolve_campaign(a.campaign)
    if a.action=="prepare":prepare_cases(path,resolve_campaign(a.source))
    elif a.action=="run":
        coefficients(path)
        os.environ["MATCHING_TRACE_PREFILL"]="1"
        run(path,a.only,a.timeout)
    else:analyze(path)

if __name__=="__main__":
    main()
