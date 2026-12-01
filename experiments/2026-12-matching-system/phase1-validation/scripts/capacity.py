"""Step11: offline evaluation of KV capacity-limited prefill candidate."""
import argparse
import csv
import json
import statistics as st
from campaign_paths import resolve_campaign, campaign_id
from smoke import read_case, write_json, predict_burst
from heldout import coefficients
from prefill_diagnostic import nominal
from ideal import trace_counts, summarize
from components import clean
from multi import FROZEN
from ttft_capacity import predict_capacity_prefill

def measure(c,folder,coeff,source):
    p,b,l,o,n,k=(c[x] for x in ("pp","batch_tokens","input_tokens","output_tokens","concurrency","effective_k"))
    h,m=b//l,k//(l+o)
    raw=read_case(c,folder)
    if o==1:
        if k<n*((l+o+15)//16)*16: raise ValueError("Pure-prefill control requires sufficient KV")
        before=after=[(a,w,0) for a,w in nominal(c,coeff["alpha"])]
    else:
        args=dict(pp=p,batch_tokens=b,input_tokens=l,output_tokens=o,kv_tokens=k,concurrency=n,
                  alpha=coeff["alpha"],gamma=coeff["gamma"][str(p)])
        before=[(v.prefill_ms,v.weak_ms,v.strong_ms) for v in predict_burst(**args)]
        after=[(v.prefill_ms,v.weak_ms,v.strong_ms) for v in predict_capacity_prefill(**args)]
    if any(a[1:]!=z[1:] for a,z in zip(before,after)):
        raise ValueError("Queue prediction changed")
    obs=[(int(r["prefill_service_ns"])/1e6,int(r["queueing_before_ttft_ns"])/1e6,int(r["TTFT"])/1e6) for r in raw]
    if any(abs(a+b-t)>1e-5 for a,b,t in obs):raise ValueError("TTFT decomposition not closed")
    affected=before!=after
    split=trace_counts((folder/"run.log").read_text(),raw,l)
    row=dict(source=source,case_id=c["case_id"],pp=p,b=b,l=l,o=o,n=n,k=k,h=h,m=m,
             h_eff=min(h,m),category=c["category"],clean=clean(raw,folder),
             affected=affected,split_requests=split,
             first_prefill_tokens=st.mean(int(r["scheduler_scheduled_prefill_tokens"]) for r in raw),
             first_mixed_fraction=st.mean(int(r["scheduler_scheduled_decode_tokens"])>0 for r in raw))
    for i,key in enumerate(("prefill","queue","ttft")):
        observed=[x[i] for x in obs]
        row["obs_"+key+"_ms"]=st.mean(observed)
        for label,pred in (("v1",before),("candidate",after)):
            vals=([x[0] for x in pred] if i==0 else [sum(x[1:]) for x in pred] if i==1 else [sum(x) for x in pred])
            row[label+"_"+key+"_ms"]=st.mean(vals)
            row[label+"_"+key+"_bias_ms"]=st.mean(vals)-st.mean(observed)
            row[label+"_"+key+"_sorted_mae_ms"]=st.mean(abs(a-b) for a,b in zip(sorted(vals),sorted(observed)))
    return row

def metrics(rows):
    return {label:summarize([dict(**{k+"_bias_ms":r[label+"_"+k+"_bias_ms"] for k in ("prefill","queue","ttft")},
                                      **{k+"_sorted_mae_ms":r[label+"_"+k+"_sorted_mae_ms"] for k in ("prefill","queue","ttft")},
                                      **{"obs_"+k+"_ms":r["obs_"+k+"_ms"] for k in ("prefill","queue","ttft")})
                              for r in rows]) for label in ("v1","candidate")}

def analyze(target,sources):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows,failures=[],[]
    planned=0
    for source in sources:
        coeff=coefficients(source)
        if any(coeff[k]!=v for k,v in FROZEN.items()):raise ValueError("Unexpected frozen coefficients")
        if coeff["profile_hashes"]!=json.loads((source/"provenance/inputs.json").read_text()):
            raise ValueError("Profile mismatch")
        manifest=json.loads((source/"cases.json").read_text())
        planned+=len(manifest)
        for c in manifest:
            try:rows.append(measure(c,source/c["case_id"],coeff,campaign_id(source)))
            except (OSError,ValueError,KeyError,TypeError) as e:
                failures.append(dict(source=campaign_id(source),case_id=c["case_id"],error=str(e)))
    target.mkdir(parents=True,exist_ok=False)
    out=target/"analysis";out.mkdir()
    if rows:
        with (out/"comparison.csv").open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    for r in rows:
        folder=target/r["source"]/r["case_id"];folder.mkdir(parents=True)
        keys=("prefill","queue","ttft")
        fig,ax=plt.subplots(figsize=(6,4),constrained_layout=True)
        for offset,label in ((-.25,"obs"),(0,"v1"),(.25,"candidate")):
            ax.bar([i+offset for i in range(3)],[r[label+"_"+k+"_ms"] for k in keys],.25,label=label)
        ax.set(xticks=list(range(3)),xticklabels=keys,ylabel="Mean ms",title=r["case_id"]);ax.legend()
        fig.savefig(folder/"report_capacity.png",dpi=160);plt.close(fig)
        (folder/"README.md").write_text("# "+r["case_id"]+"\n\n| Item | Value |\n|---|---|\n"+
            "\n".join(f"| {k} | {v} |" for k,v in r.items())+"\n\n![Comparison](report_capacity.png)\n",encoding="utf-8")
    groups={}
    for source in sources:
        name=campaign_id(source)
        groups[name]={str(p):{g:metrics([r for r in rows if r["source"]==name and r["pp"]==p and r["clean"] and
                     (g=="all" or (g=="affected" and r["affected"]) or (g=="unchanged" and not r["affected"]))])
                     for g in ("all","affected","unchanged")} for p in (1,2)}
    result=dict(planned=planned,completed=len(rows),failures=failures,
                nonclean=[(r["source"],r["case_id"]) for r in rows if not r["clean"]],metrics=groups)
    write_json(out/"metrics.json",result)
    fig,axes=plt.subplots(len(sources),3,figsize=(12,4*len(sources)),squeeze=False,constrained_layout=True)
    for axs,source in zip(axes,sources):
        rr=[r for r in rows if r["clean"] and r["affected"] and r["source"]==campaign_id(source)]
        for ax,k in zip(axs,("prefill","queue","ttft")):
            lim=max([1]+[r[a+"_"+k+"_ms"] for r in rr for a in ("obs","v1","candidate")])*1.05
            ax.plot([0,lim],[0,lim],"k--",lw=1)
            for p in (1,2):
                group=[r for r in rr if r["pp"]==p]
                for label,marker in (("v1","x"),("candidate","o")):
                    ax.scatter([r["obs_"+k+"_ms"] for r in group],[r[label+"_"+k+"_ms"] for r in group],
                               marker=marker,label=f"PP{p} {label}",color=f"C{p-1}",alpha=.8)
            ax.set(title=campaign_id(source)+" "+k,xlabel="Observed (ms)",ylabel="Predicted (ms)")
            ax.legend(fontsize=7)
    fig.savefig(target/"report_capacity.png",dpi=180);plt.close(fig)
    doc=["# Step11: KV容量によるPrefill補正","","既存観測データのみ使用。新規シミュレーション・再fitなし。",
         "M < H かつ C > M のとき、容量波ごとのPrefill件数 min(M,C-wave*M) を使用。弱・強Queueingはv1のまま。容量波の厳密な時刻モデルではない。",
         "Step10は仮説形成データ、heldoutは追加の既存条件（完全な新規未観測検証ではない）。分割ログがないケースは不明。順位MAEは分布比較。",
         "","![Comparison](report_capacity.png)","","| Source | PP | Affected clean n | Prefill MAE v1 | Candidate | TTFT MAE v1 | Candidate |","|---|---|---:|---:|---:|---:|---:|"]
    for name,ps in groups.items():
        for p,gs in ps.items():
            a,z=gs["affected"]["v1"],gs["affected"]["candidate"]
            if a["n"]:doc.append(f"| {name} | {p} | {a['n']} | {a['prefill']['mae_ms']:.3f} | {z['prefill']['mae_ms']:.3f} | {a['ttft']['mae_ms']:.3f} | {z['ttft']['mae_ms']:.3f} |")
    doc+=["",f"Completed {len(rows)}/{planned}","Nonclean: "+str(result["nonclean"]),"Failures: "+str(failures)]
    (target/"README.md").write_text("\n".join(doc)+"\n",encoding="utf-8")
    print(json.dumps(result,indent=2))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("campaign",nargs="?",default="gh200capacity01")
    p.add_argument("--sources",nargs="+",default=["gh200ideal01","gh200held01"])
    a=p.parse_args()
    target=resolve_campaign(a.campaign)
    sources=[resolve_campaign(s) for s in a.sources]
    if target.exists() or len(set(sources))!=len(sources):raise ValueError("Choose a new target and unique sources")
    analyze(target,sources)

if __name__=="__main__":main()
