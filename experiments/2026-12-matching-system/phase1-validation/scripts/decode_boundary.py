"""Step09: held-out prompt lengths; compare pure-packing vs decode-aware packing."""
import argparse
import csv
import json
import statistics as st
from pathlib import Path
from campaign_paths import resolve_campaign, campaign_id
from smoke import prepare, run, read_case, write_json, digest
from prefill_diagnostic import config
from heldout import coefficients
from components import clean
from ttft_decode import predict_prefill

def cases():
    for p in (1,2):
        for l in (960,1008):
            for o in (1,64):
                for n in (12,36):
                    yield dict(case_id=f"p{p}_bw16_l{l}_o{o}_c{n}",pp=p,
                               input_tokens=l,output_tokens=o,concurrency=n,
                               batch_tokens=4096,kv_tokens=65536,link_bw=16,
                               category="boundary_heldout")

def prepare_cases(target,source):
    coeff=coefficients(source)
    prepare(target,cases(),config)
    if coeff["profile_hashes"]!=json.loads((target/"provenance/inputs.json").read_text()):
        raise ValueError("Profile mismatch")
    write_json(target/"frozen_coefficients.json",coeff)
    write_json(target/"frozen_coefficients_manifest.json",dict(
        sha256=digest(target/"frozen_coefficients.json"),source=campaign_id(source)))
    write_json(target/"decode_boundary.json",dict(reference=campaign_id(source)))

def measure(c,folder,alpha,heldout):
    raw=read_case(c,folder)
    p,b,l,o,n=(c[k] for k in ("pp","batch_tokens","input_tokens","output_tokens","concurrency"))
    if c["effective_k"]<n*((l+o+15)//16)*16:
        raise ValueError("KV capacity not sufficient")
    base,base_visits,_=predict_prefill(p,b,l,1,n,alpha)
    pred,visits,_=predict_prefill(p,b,l,o,n,alpha)
    actual=[int(r["prefill_service_ns"])/1e6 for r in raw]
    if any(abs(int(r["TTFT"])-int(r["prefill_service_ns"])-int(r["queueing_before_ttft_ns"]))>10 for r in raw):
        raise ValueError("TTFT decomposition not closed")
    obs=st.mean(actual)
    return dict(case_id=c["case_id"],heldout=heldout,pp=p,l=l,o=o,n=n,
                clean=clean(raw,folder),observed_ms=obs,
                baseline_ms=st.mean(base),candidate_ms=st.mean(pred),
                baseline_bias_ms=st.mean(base)-obs,candidate_bias_ms=st.mean(pred)-obs,
                baseline_split=sum(v>1 for v in base_visits),candidate_split=sum(v>1 for v in visits),
                baseline_sorted_mae_ms=st.mean(abs(a-b) for a,b in zip(sorted(base),sorted(actual))),
                candidate_sorted_mae_ms=st.mean(abs(a-b) for a,b in zip(sorted(pred),sorted(actual))),
                first_mixed_fraction=st.mean(int(r["scheduler_scheduled_decode_tokens"])>0 for r in raw))

def analyze(target,source):
    coeff=coefficients(target)
    if coeff!=coefficients(source):
        raise ValueError("Frozen coefficients differ from reference")
    rows,failures=[],[]
    for path,heldout in ((target,True),(source,False)):
        for c in json.loads((path/"cases.json").read_text()):
            if not heldout and not (c["link_bw"]==16 and c["concurrency"] in (12,36) and c["input_tokens"]==1024):
                continue
            try:
                r=measure(c,path/c["case_id"],coeff["alpha"],heldout)
                rows.append(r)
                if heldout:
                    folder=path/c["case_id"]
                    (folder/"README.md").write_text("# "+r["case_id"]+"\n\n| Item | Value |\n|---|---|\n"+"\n".join(f"| {k} | {v} |" for k,v in r.items())+"\n",encoding="utf-8")
                    import matplotlib
                    matplotlib.use("Agg")
                    import matplotlib.pyplot as plt
                    fig,ax=plt.subplots(figsize=(5,4),constrained_layout=True)
                    ax.bar(["Observed","No-decode packing","Decode-aware"],[r[k] for k in ("observed_ms","baseline_ms","candidate_ms")])
                    ax.set(ylabel="Mean prefill (ms)",title=r["case_id"])
                    fig.savefig(folder/"report_boundary.png",dpi=160)
                    plt.close(fig)
                    with (folder/"README.md").open("a") as f:f.write("\n![Comparison](report_boundary.png)\n")
            except (OSError,ValueError,KeyError,TypeError) as e:
                failures.append(dict(case_id=c["case_id"],heldout=heldout,error=str(e)))
    out=target/"analysis";out.mkdir(exist_ok=True)
    if rows:
        with (out/"comparison.csv").open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    summary={}
    for p in (1,2):
        for o in (1,64):
            rr=[r for r in rows if r["clean"] and r["heldout"] and r["pp"]==p and r["o"]==o]
            if rr:
                summary[f"p{p}_o{o}"]=dict(n=len(rr),
                    baseline_mae_ms=st.mean(abs(r["baseline_bias_ms"]) for r in rr),
                    candidate_mae_ms=st.mean(abs(r["candidate_bias_ms"]) for r in rr),
                    candidate_bias_ms=st.mean(r["candidate_bias_ms"] for r in rr),
                    baseline_sorted_mae_ms=st.mean(r["baseline_sorted_mae_ms"] for r in rr),
                    candidate_sorted_mae_ms=st.mean(r["candidate_sorted_mae_ms"] for r in rr))
    result=dict(planned_heldout=16,completed_heldout=sum(r["heldout"] for r in rows),completed_reference=sum(not r["heldout"] for r in rows),nonclean=[r["case_id"] for r in rows if not r["clean"]],failures=failures,metrics=summary)
    write_json(out/"metrics.json",result)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(11,8),constrained_layout=True)
    for ax,(p,n) in zip(axes.flat,((p,n) for p in (1,2) for n in (12,36))):
        for o,color in ((1,"C0"),(64,"C1")):
            rr=sorted((r for r in rows if r["clean"] and r["pp"]==p and r["n"]==n and r["o"]==o),key=lambda r:r["l"])
            for key,style,label in (("observed_ms","o-","Simulator"),("baseline_ms","x:","No-decode packing"),("candidate_ms","s--","Decode-aware")):
                ax.plot([r["l"] for r in rr],[r[key] for r in rr],style,color=color,label=f"O={o} {label}")
        ax.set(title=f"PP{p}, C={n}",xlabel="Input tokens L",ylabel="Mean prefill (ms)",xticks=[960,1008,1024])
        ax.legend(fontsize=7)
    fig.savefig(target/"report_boundary.png",dpi=180);plt.close(fig)
    doc=["# Step09: held-out input lengths","", "GH200 / B4096 / K65536 / PP1,2 / C12,36 / O1,64 / 16 GB/s.",
         "L960/1008: 16 held-out cases; L1024: 8 reused Step07 controls, excluded from held-out metrics.",
         "L does not divide B: v1 is out of scope. Baseline is the identical Step08 packing model with O=1, candidate uses actual O. Chunked prefill may consume nominal slack with another prompt, so slack is not reserved decode capacity.",
         "Frozen alpha; no target timings are prediction inputs. Sorted MAE compares distributions, not IDs.","","![Boundary comparison](report_boundary.png)","","| Group | n | Baseline MAE | Candidate MAE | Candidate bias |","|---|---:|---:|---:|---:|"]
    for k,v in summary.items():
        doc.append(f"| {k} | {v['n']} | {v['baseline_mae_ms']:.3f} | {v['candidate_mae_ms']:.3f} | {v['candidate_bias_ms']:.3f} |")
    doc+=["","Failures: "+str(failures),"Nonclean: "+str(result["nonclean"])]
    (target/"README.md").write_text("\n".join(doc)+"\n",encoding="utf-8")
    print(json.dumps(result,indent=2))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("prepare","run","analyze"))
    p.add_argument("campaign",nargs="?",default="gh200boundary01")
    p.add_argument("--source",default="gh200prefill01")
    p.add_argument("--only")
    p.add_argument("--timeout",type=int,default=600)
    a=p.parse_args()
    target,source=resolve_campaign(a.campaign),resolve_campaign(a.source)
    if target==source:raise ValueError("Separate campaign required")
    if a.action=="prepare":prepare_cases(target,source)
    elif a.action=="run":
        coefficients(target);run(target,a.only,a.timeout)
    else:analyze(target,source)

if __name__=="__main__":
    main()
