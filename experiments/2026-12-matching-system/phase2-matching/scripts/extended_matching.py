"""Extended static matching: distinct capacities and stronger baselines."""
import argparse
import csv
import json
from pathlib import Path
import random
import statistics as st
import os

import static_matching as sm

METHODS = {
    "free_kv": ("Max-free-KV", "#2f5f9f", lambda r: (-r["effective_k"],)),
    "least_requests": ("Least-requests", "#8c6bb1", lambda r: (r["background"],)),
    "kv_then_load": ("KV then load", "#e79b37", lambda r: (-r["effective_k"], r["background"])),
    "load_ratio": ("Load/KV ratio", "#4f83c2", lambda r: (r["concurrency"]*(r["input_tokens"]+r["output_tokens"])/r["effective_k"],)),
    "capacity_waves": ("KV waves then load", "#8a8178", lambda r: ((r["concurrency"]-1)//(r["effective_k"]//(r["input_tokens"]+r["output_tokens"])), r["background"])),
    "proposed": ("Predicted TTFT", "#31866f", lambda r: (r["pred_ttft_ms"],)),
}


def cases(trials, seed):
    rng = random.Random(seed)
    for t in range(trials):
        l, o, b = [(512,64,2048),(1024,64,4096),(512,128,4096),
                   (1024,128,8192),(2048,64,8192)][t%5]
        mode = ("distinct_mixed", "distinct_positive", "distinct_negative", "distinct_cross")[t%4]
        slots = rng.sample([3,4,5,6,8,10,12,16,20,24],8)
        if mode == "distinct_cross":
            # Small request count need not imply short capacity waiting.
            slots = rng.sample([3,4,5,6,8,10,12,16],8)
            loads = [m+1 if m<=5 else rng.randint(5, min(24,m-1)) for m in slots]
        else:
            loads = rng.sample([1,2,3,4,6,8,12,16,20,24,32],8)
            if mode != "distinct_mixed":
                order = sorted(range(8),key=lambda i:slots[i],reverse=mode=="distinct_negative")
                loads = [sorted(loads)[order.index(i)] for i in range(8)]
        tie = rng.sample(range(8),8)
        for i,(n,m) in enumerate(zip(loads,slots)):
            yield dict(case_id=f"t{t:04d}_g{i}",trial=t,candidate=i,seed=seed,
                category=mode,tie_priority=tie.index(i),pp=1,batch_tokens=b,
                input_tokens=l,output_tokens=o,kv_tokens=m*(l+o),concurrency=n+1,
                background=n,target_id=n,assigned_instances=[0]*(n+1),routing_policy="NEAREST")


def inversion_cases(trials, seed):
    """Eight-candidate trials: fixed mechanism sweep then independent random cases."""
    rng = random.Random(seed)
    sweep = [32, 1, 2, 4, 8, 12, 16, 24]
    for t in range(trials):
        if t < len(sweep):
            l, o, b = 1024, 64, 4096
            # A: no capacity wave, B: one wave. Other candidates are fixed controls.
            pairs = [(sweep[t], 40), (2, 2), (12, 2), (16, 3),
                     (24, 4), (32, 4), (24, 5), (32, 6)]
            mode = "weak_strong_sweep"
        else:
            l, o, b = [(512,64,2048),(1024,64,4096),(512,128,4096),
                       (1024,128,8192),(2048,64,8192)][(t-len(sweep))%5]
            pairs = [(rng.choice([1,2,4,8,16,24,32]),
                      rng.choice([2,4,8,16,32,40])) for _ in range(8)]
            mode = "independent_random"
        tie = rng.sample(range(8),8)
        for i,(n,m) in enumerate(pairs):
            yield dict(case_id=f"t{t:04d}_g{i}", trial=t, candidate=i, seed=seed,
                category=mode, tie_priority=tie.index(i), pp=1, batch_tokens=b,
                input_tokens=l, output_tokens=o, kv_tokens=m*(l+o), concurrency=n+1,
                background=n, target_id=n, assigned_instances=[0]*(n+1),
                routing_policy="NEAREST")


def alignment_cases(trials, seed):
    """Matched quartets: independently relax batch and KV alignment."""
    rng = random.Random(seed)
    for start in range(0, trials, 4):
        b, aligned, unaligned, o = [(4096,1024,1536,64),
            (4096,1024,2000,128),(4096,2048,3072,64),
            (8192,2048,3008,128)][(start//4)%4]
        # Same nominal slot counts, background loads and tie order in each quartet.
        loads = rng.sample([1,2,3,4,6,8,12,16,20,24,32],8)
        slots = rng.sample([2,3,4,5,6,8,12,16,24,40],8)
        fractions = [rng.choice([.25,.5,.75]) for _ in range(8)]
        tie = rng.sample(range(8),8)
        for j in range(min(4,trials-start)):
            t = start+j
            l = unaligned if j & 1 else aligned
            mode = ("aligned_control","batch_unaligned","kv_unaligned","both_unaligned")[j]
            for i,(n,m,f) in enumerate(zip(loads,slots,fractions)):
                seq=l+o
                k=m*seq+(16*int(f*seq/16) if j & 2 else 0)
                yield dict(case_id=f"t{t:04d}_g{i}",trial=t,candidate=i,seed=seed,
                    category=mode,tie_priority=tie.index(i),pp=1,batch_tokens=b,
                    input_tokens=l,output_tokens=o,kv_tokens=k,concurrency=n+1,
                    background=n,target_id=n,assigned_instances=[0]*(n+1),
                    routing_policy="NEAREST")


def predict_case(c, coeff):
    """Frozen coefficients; extrapolate the burst formula only off its domain.

    The completion-batch approximation counts earlier chunks as weak waiting;
    it does not explicitly simulate interleaved decode or partial KV admission.
    """
    b,l,o,k,n = (c[x] for x in ("batch_tokens","input_tokens","output_tokens",
                                "effective_k","concurrency"))
    if b%l == 0:
        return sm.predict(c,coeff)
    if not (0<l<=b and (l+o)%16==0 and k%16==0 and k>=l+o):
        raise ValueError("Unsupported alignment case")
    rank=c["target_id"]+1
    alpha=coeff["alpha"]
    gamma=coeff["gamma"]["1"]
    batch=(rank*l+b-1)//b
    slots=k//(l+o)
    pf=alpha*min(b,n*l-(batch-1)*b)
    weak=alpha*b*(batch-1)
    strong=gamma*(o-1)*((rank-1)//slots)
    if slots<b//l and n>slots:
        pf=alpha*l*min(slots,n-((rank-1)//slots)*slots)
    return dict(pred_prefill_ms=pf,pred_weak_ms=weak,pred_strong_ms=strong,
                pred_ttft_ms=pf+weak+strong)


DESIGNS = {"distinct_v1": cases, "weak_strong_v1": inversion_cases,
           "alignment_v1": alignment_cases}


def prepare(path, source, trials, seed, design='distinct_v1'):
    coeff = json.loads((source/"coefficients.json").read_text())
    if any(coeff[k]!=v for k,v in sm.FROZEN.items()):
        raise ValueError("Unexpected calibration coefficients")
    sm.prepare(path,DESIGNS[design](trials,seed))
    if coeff["profile_hashes"]!=json.loads((path/"provenance/inputs.json").read_text()):
        raise ValueError("Profile mismatch")
    sm.write_json(path/"frozen_coefficients.json",coeff)
    sm.write_json(path/"frozen_coefficients_manifest.json",dict(
        sha256=sm.digest(path/"frozen_coefficients.json"),source=sm.campaign_id(source)))
    sm.write_json(path/"design.json",dict(trials=trials,seed=seed,design=design))
    manifest=json.loads((path/"cases.json").read_text())
    sm.write_json(path/"predictions.json",{c["case_id"]:predict_case(c,coeff) for c in manifest})


def validate(path):
    design=json.loads((path/"design.json").read_text())
    if "design" not in design:
        return sm.validate_design(path)
    if design["design"] not in DESIGNS:
        raise ValueError("Unknown design")
    expected=list(DESIGNS[design["design"]](design["trials"],design["seed"]))
    manifest=json.loads((path/"cases.json").read_text())
    if len(manifest)!=len(expected) or any(
        any(c.get(k)!=v for k,v in e.items()) or c["effective_k"]!=c["kv_tokens"]
        for c,e in zip(manifest,expected)):
        raise ValueError("Case manifest mismatch")
    coeff=sm.coefficients(path)
    predictions=json.loads((path/"predictions.json").read_text())
    if predictions!={c["case_id"]:predict_case(c,coeff) for c in manifest}:
        raise ValueError("Prediction mismatch")
    return manifest,predictions


def select(group):
    if len(group)!=8 or {r["candidate"] for r in group}!=set(range(8)):
        raise ValueError("Eight candidates required")
    oracle=min(group,key=lambda r:(r["obs_ttft_ms"],r["tie_priority"]))
    best=oracle["obs_ttft_ms"]
    rows=[]
    for method,(_,_,key) in METHODS.items():
        chosen=min(group,key=lambda r:(*key(r),r["tie_priority"]))
        tt=chosen["obs_ttft_ms"]
        rows.append(dict(trial=oracle["trial"],seed=oracle["seed"],category=oracle["category"],
            method=method,candidate=chosen["candidate"],oracle=oracle["candidate"],
            oracle_ms=best,ttft_ms=tt,regret_ms=tt-best,match=tt==best,within_1ms=tt-best<=1,
            ties=sum(key(r)==key(chosen) for r in group),
            clean=all(r["clean"] for r in group),
            unsplit_rank=all(r["split_requests"]==0 and r["rank_ok"] for r in group),
            unique_capacity_max=sum(r["effective_k"]==max(s["effective_k"] for s in group) for r in group)==1,
            spearman=sm.spearman([r["pred_ttft_ms"] for r in group],[r["obs_ttft_ms"] for r in group])))
    return rows


def summarize(rows):
    if not rows:return {}
    proposed={r["trial"]:r for r in rows if r["method"]=="proposed"}
    out={}
    for method in METHODS:
        rr=[r for r in rows if r["method"]==method]
        if not rr:continue
        tt=[r["ttft_ms"] for r in rr]
        delta=[r["ttft_ms"]-proposed[r["trial"]]["ttft_ms"] for r in rr]
        rng=random.Random(0)
        boot=[st.mean(rng.choices(delta,k=len(delta))) for _ in range(2000)]
        out[method]=dict(n=len(rr),accuracy=st.mean(r["match"] for r in rr),
            within_1ms=st.mean(r["within_1ms"] for r in rr),tie_rate=st.mean(r["ties"]>1 for r in rr),
            ttft_ms=sm.distribution(tt),regret_ms=sm.distribution([r["regret_ms"] for r in rr]),
            over_2s=st.mean(v>2000 for v in tt),paired_delta_vs_proposed_ms=st.mean(delta),
            trial_bootstrap_95_ci=[sm.quantile(boot,.025),sm.quantile(boot,.975)])
    return out


def figures(folder, rows, candidates, title):
    if not rows:return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    folder.mkdir(parents=True,exist_ok=True)
    def style(ax):
        ax.set_facecolor("#ffffff")
        ax.set_axisbelow(True)
        ax.grid(color="#d9d2c8",linewidth=.8)
        for side in ("top","right"):ax.spines[side].set_visible(False)
    def save(fig,name):
        for ext in ("png","pdf"):
            fig.savefig(folder/f"{name}.{ext}",dpi=180,bbox_inches="tight",facecolor="white")
        plt.close(fig)
    summary=summarize(rows)
    labels=[METHODS[m][0] for m in METHODS]
    colors=[METHODS[m][1] for m in METHODS]
    fig,axes=plt.subplots(1,3,figsize=(15,5),constrained_layout=True)
    for ax,key,label in zip(axes,("accuracy","ttft_ms","regret_ms"),("Top-1 accuracy (%)","Mean TTFT (ms)","Mean regret (ms)")):
        values=[100*summary[m][key] if key=="accuracy" else summary[m][key]["mean"] for m in METHODS]
        ax.barh(labels,values,color=colors)
        ax.invert_yaxis()
        ax.set_xlabel(label)
        style(ax)
    fig.suptitle(title)
    save(fig,"selection_summary")
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),constrained_layout=True)
    for ax,key,label in zip(axes,("ttft_ms","regret_ms"),("Target TTFT (ms)","Regret (ms)")):
        for method,(name,color,_) in METHODS.items():
            vals=sorted(r[key] for r in rows if r["method"]==method)
            ax.step([vals[0]]+vals,[0]+[(i+1)/len(vals) for i in range(len(vals))],where="post",color=color,label=name,lw=2.3)
        vals=sorted(r["oracle_ms"] for r in rows if r["method"]=="proposed") if key=="ttft_ms" else [0]*summary["proposed"]["n"]
        ax.step([vals[0]]+vals,[0]+[(i+1)/len(vals) for i in range(len(vals))],where="post",ls="--",color="#262421",label="Oracle")
        ax.set(xlabel=label,ylabel="CDF",ylim=(0,1.01))
        style(ax)
        ax.legend(frameon=False,fontsize=8)
    fig.suptitle(title)
    save(fig,"selection_cdf")
    trial_ids={r["trial"] for r in rows}
    cand=[r for r in candidates if r["trial"] in trial_ids and r["status"]=="complete"]
    fig,axes=plt.subplots(1,2,figsize=(10,4.5),constrained_layout=True)
    for good in (True,False):
        rr=[r for r in cand if r["clean"]==good]
        if rr:
            axes[0].scatter([r["obs_ttft_ms"] for r in rr],[r["pred_ttft_ms"] for r in rr],
                s=25,alpha=.7,c="#31866f" if good else "#c74b3a",label="Clean" if good else "Nonclean")
    limit=max(1,max(max(r["obs_ttft_ms"],r["pred_ttft_ms"]) for r in cand))
    axes[0].plot([0,limit],[0,limit],"k:",lw=1)
    axes[0].set(xlabel="Observed TTFT (ms)",ylabel="Predicted TTFT (ms)")
    axes[0].legend(frameon=False)
    v=[r["spearman"] for r in rows if r["method"]=="proposed" and r["spearman"] is not None]
    axes[1].scatter(range(1,len(v)+1),v,color="#31866f")
    axes[1].set(xlabel="Trial (defined correlations)",ylabel="Spearman rank correlation",ylim=(-1.05,1.05))
    for ax in axes:style(ax)
    fig.suptitle(title)
    save(fig,"prediction_accuracy")


def analyze(path):
    manifest,pred=validate(path)
    candidates=[]
    for c in manifest:
        row={k:v for k,v in c.items() if k!="assigned_instances"}
        row.update(pred[c["case_id"]])
        try:
            row.update(sm.measure(c,path/c["case_id"],pred[c["case_id"]]),status="complete")
        except (OSError,ValueError,KeyError,TypeError,IndexError) as e:
            row.update(status="missing_or_failed",reason=str(e))
        candidates.append(row)
    selected=[]
    for t in sorted({r["trial"] for r in candidates}):
        group=[r for r in candidates if r["trial"]==t]
        if all(r["status"]=="complete" for r in group):
            selected.extend(select(group))
    subsets={"all_complete":selected,"clean":[r for r in selected if r["clean"]],
             "clean_unsplit_rank":[r for r in selected if r["clean"] and r["unsplit_rank"]],
             "unique_capacity_max":[r for r in selected if r["unique_capacity_max"]]}
    out=path/"extended_analysis"
    out.mkdir(exist_ok=True)
    sm.save_csv(out/"candidates.csv",candidates)
    sm.save_csv(out/"selections.csv",selected)
    report=dict(planned_trials=len(manifest)//8,completed_trials=len(selected)//len(METHODS),
        failed_candidates=[r["case_id"] for r in candidates if r["status"]!="complete"],
        **{k:summarize(v) for k,v in subsets.items()},
        by_category={cat:summarize([r for r in selected if r["category"]==cat])
                     for cat in sorted({r["category"] for r in selected})},
        clean_by_category={cat:summarize([r for r in subsets["clean"] if r["category"]==cat])
                     for cat in sorted({r["category"] for r in selected})})
    sm.write_json(out/"metrics.json",report)
    for key in ("all_complete","clean","clean_unsplit_rank"):
        figures(out/"figures"/key,subsets[key],candidates,f"{key} | n={len(subsets[key])//len(METHODS)} trials")
    if any(r["category"]=="weak_strong_sweep" for r in candidates):
        inversion_diagnostics(out, candidates, selected)
    print(json.dumps(report,indent=2))


def inversion_diagnostics(out, candidates, selected):
    """Analyze the predeclared A/B contrast even when other six runs are absent."""
    pairs=[]
    for t in sorted({r["trial"] for r in candidates if r["category"]=="weak_strong_sweep"}):
        g={r["candidate"]:r for r in candidates if r["trial"]==t}
        a,b=g[0],g[1]
        if a["status"]!="complete" or b["status"]!="complete":
            continue
        pd=a["pred_ttft_ms"]-b["pred_ttft_ms"]
        od=a["obs_ttft_ms"]-b["obs_ttft_ms"]
        pairs.append(dict(trial=t,background_a=a["background"],pred_a_ms=a["pred_ttft_ms"],
            pred_b_ms=b["pred_ttft_ms"],obs_a_ms=a["obs_ttft_ms"],obs_b_ms=b["obs_ttft_ms"],
            pred_delta_ms=pd,obs_delta_ms=od,kv_waves_prefers_a=True,
            observed_prefers_b=od>0,sign_match=(pd>0)==(od>0) and (pd<0)==(od<0),
            clean=a["clean"] and b["clean"],rank_ok=a["rank_ok"] and b["rank_ok"]))
    sm.save_csv(out/"mechanism_pairs.csv",pairs)
    changes=[]
    for t in sorted({r["trial"] for r in selected}):
        g={r["method"]:r for r in selected if r["trial"]==t}
        w,p=g["capacity_waves"],g["proposed"]
        changes.append(dict(trial=t,category=p["category"],clean=p["clean"],
            waves_candidate=w["candidate"],proposed_candidate=p["candidate"],
            disagree=w["candidate"]!=p["candidate"],delta_ms=w["ttft_ms"]-p["ttft_ms"]))
    sm.save_csv(out/"waves_vs_proposed.csv",changes)
    sm.write_json(out/"mechanism_metrics.json",dict(
        pairs_completed=len(pairs),pairs_clean=sum(r["clean"] for r in pairs),
        observed_inversions=sum(r["observed_prefers_b"] for r in pairs),
        sign_matches=sum(r["sign_match"] for r in pairs),
        complete_trials=len(changes),disagreements=sum(r["disagree"] for r in changes),
        proposed_wins=sum(r["delta_ms"]>0 for r in changes),
        waves_wins=sum(r["delta_ms"]<0 for r in changes)))
    if not pairs and not changes:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),constrained_layout=True)
    pairs.sort(key=lambda r:r["background_a"])
    for key,label,style in (("pred_a_ms","A predicted","--"),("obs_a_ms","A observed","-"),
                            ("pred_b_ms","B predicted","--"),("obs_b_ms","B observed","-")):
        axes[0].plot([r["background_a"] for r in pairs],[r[key] for r in pairs],style,
                     marker="o",label=label)
    axes[0].set(xlabel="Background requests on A",ylabel="Target TTFT (ms)")
    if pairs: axes[0].legend(fontsize=8)
    axes[1].bar(range(len(changes)),[r["delta_ms"] for r in changes],
                color=["#31866f" if r["delta_ms"]>=0 else "#c74b3a" for r in changes])
    axes[1].axhline(0,color="black",lw=1)
    axes[1].set(xlabel="Complete trial index",ylabel="Waves - Proposed TTFT (ms)")
    for ax in axes: ax.grid(alpha=.25)
    folder=out/"figures"
    folder.mkdir(exist_ok=True)
    for ext in ("png","pdf"):
        fig.savefig(folder/f"weak_strong_mechanism.{ext}",dpi=180)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("prepare","run","analyze"))
    p.add_argument("campaign")
    p.add_argument("--source",default="gh200cal01")
    p.add_argument("--design",choices=tuple(DESIGNS),default="distinct_v1",help="prepare only; stored design is used for run/analyze")
    p.add_argument("--trials",type=int,default=20)
    p.add_argument("--seed",type=int,default=20261209)
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--timeout",type=int,default=600)
    p.add_argument("--only")
    a=p.parse_args()
    if a.trials<1:p.error("Positive trials required")
    path=sm.resolve_campaign(a.campaign,root=sm.PHASE/"results")
    if a.action=="prepare":prepare(path,sm.resolve_campaign(a.source),a.trials,a.seed,a.design)
    elif a.action=="run":
        validate(path)
        os.environ["MATCHING_TRACE_PREFILL"]="1"
        sm.run(path,a.only,a.timeout,a.workers)
    else:analyze(path)


if __name__=="__main__":
    main()
