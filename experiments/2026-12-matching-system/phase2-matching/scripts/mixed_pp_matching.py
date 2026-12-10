"""match08: fixed mixed-PP placement, independent counterfactual routing.

Four PP1 and two PP2 candidates (eight GPUs). Known lengths, simultaneous
arrival, common per-rank VRAM, no WAN. No fitting or eviction-time prediction.
"""
import argparse
import json
import os
import random
import statistics as st
from collections import defaultdict

import static_matching as sm
import heterogeneous_matching as hm
import pipeline_matching as pm
from eviction_matching import event_labels, confusion
from smoke import memory_factory, GIB, BLOCK, config_for

DESIGN = "mixed_pp_v1"
PPS = (1, 1, 1, 1, 2, 2)


def geometry(pp, vram):
    m = memory_factory(pp, vram)
    unit = m.get_kv(1)
    k = m.mem_for_kv // (BLOCK * unit) * BLOCK
    return k, m.npu_mem, m.weight, unit


def cases(trials, seed):
    if trials < 1:
        raise ValueError("positive trials required")
    rng = random.Random(seed)
    # Choose shared physical budgets from PP1 logical capacity anchors.
    probe = memory_factory(1, 95.577)
    for t in range(trials):
        anchor = (4096, 8192, 16384)[t % 3]
        vram = (probe.weight + anchor * probe.get_kv(1)) / GIB
        mode = ("balanced", "pp2_busy", "pp1_busy", "random")[t % 4]
        target = ((512,64),(1024,128),(1536,256),(2048,128))[(t//4)%4]
        tie = rng.sample(range(6), 6)
        for i, pp in enumerate(PPS):
            loads = ([4,6,8,12] if mode=="balanced" else
                     [12,16,24,32] if (mode=="pp2_busy" and pp==2 or
                                       mode=="pp1_busy" and pp==1) else
                     [2,4,6,8] if mode!="random" else [1,2,4,8,12,16,24,32])
            n = rng.choice(loads)
            seq = [[rng.choice((512,1024,1536,2048)),
                    rng.choice((64,128,256,512))] for _ in range(n)] + [list(target)]
            k, _, _, _ = geometry(pp,vram)
            yield dict(case_id=f"t{t:04d}_g{i}",trial=t,candidate=i,seed=seed,
                category=mode,tie_priority=tie.index(i),pp=pp,
                batch_tokens=rng.choice((2048,4096)),kv_tokens=k,
                common_vram_gib=vram,pp1_anchor_k=anchor,
                input_tokens=target[0],output_tokens=target[1],concurrency=n+1,
                background=n,target_id=n,assigned_instances=[0]*(n+1),
                routing_policy="NEAREST",request_lengths=seq)


def common_config(c, factory):
    # config_for would round each candidate to its logical K and thus give
    # different physical memory budgets. Override with the exact shared budget.
    cfg, _ = config_for(c, factory)
    v = c["common_vram_gib"]
    cfg["nodes"][0]["instances"][0]["npu_mem"]["mem_size"] = v
    m = factory(c["pp"],v)
    unit = m.get_kv(1)
    k = m.mem_for_kv // (BLOCK*unit)*BLOCK
    if k != c["kv_tokens"]:
        raise ValueError("KV geometry mismatch")
    return cfg, dict(effective_k=k,weight_bytes_per_rank=m.weight,
                     kv_bytes_per_token_per_rank=unit,vram_bytes_per_rank=m.npu_mem)


def prepare(path, source, trials, seed):
    coeff = json.loads((source/"coefficients.json").read_text())
    if any(coeff[k]!=v for k,v in sm.FROZEN.items()):
        raise ValueError("Unexpected coefficients")
    sm.prepare(path,cases(trials,seed),config_factory=common_config)
    if coeff["profile_hashes"]!=json.loads((path/"provenance/inputs.json").read_text()):
        raise ValueError("Profile mismatch")
    manifest=json.loads((path/"cases.json").read_text())
    for c in manifest:
        f=path/c["case_id"]/"workload.jsonl"
        f.write_text(hm.workload(c))
        c["workload_sha256"]=sm.digest(f)
    sm.write_json(path/"cases.json",manifest)
    sm.write_json(path/"design.json",dict(design=DESIGN,trials=trials,seed=seed))
    sm.write_json(path/"frozen_coefficients.json",coeff)
    sm.write_json(path/"frozen_coefficients_manifest.json",dict(
        sha256=sm.digest(path/"frozen_coefficients.json"),source=sm.campaign_id(source)))
    sm.write_json(path/"predictions.json",{c["case_id"]:pm.predict(c,coeff) for c in manifest})


def validate(path):
    d=json.loads((path/"design.json").read_text())
    if d["design"]!=DESIGN: raise ValueError("Wrong design")
    manifest=json.loads((path/"cases.json").read_text())
    expected=list(cases(d["trials"],d["seed"]))
    if len(manifest)!=len(expected): raise ValueError("Wrong case count")
    for c,e in zip(manifest,expected):
        if any(c.get(k)!=v for k,v in e.items()):
            raise ValueError("Manifest mismatch")
        cfg,meta=common_config(c,memory_factory)
        if any(c.get(k)!=v for k,v in meta.items()):
            raise ValueError("Geometry mismatch")
        f=path/c["case_id"]/"workload.jsonl"
        g=path/c["case_id"]/"cluster.json"
        if f.read_text()!=hm.workload(c) or sm.digest(f)!=c["workload_sha256"]:
            raise ValueError("Workload mismatch")
        if json.loads(g.read_text())!=cfg or sm.digest(g)!=c["cluster_sha256"]:
            raise ValueError("Cluster mismatch")
    coeff=sm.coefficients(path)
    p=json.loads((path/"predictions.json").read_text())
    if p!=json.loads(json.dumps({c["case_id"]:pm.predict(c,coeff) for c in manifest})):
        raise ValueError("Prediction mismatch")
    return manifest,p


def features(c):
    seq=c["request_lengths"]
    total=sum(BLOCK*((l+o+BLOCK-1)//BLOCK) for l,o in seq)
    return dict(pending_input_tokens=sum(l for l,o in seq[:-1]),
                pending_output_tokens=sum(o for l,o in seq[:-1]),
                total_reserved_tokens=total,
                capacity_wave_count=len(hm.waves(seq,c["effective_k"]))-1)


BASELINES = {
    "free_kv":lambda r:(-r["effective_k"],),
    "least_requests":lambda r:(r["background"],),
    "kv_then_load":lambda r:(-r["effective_k"],r["background"]),
    "load_ratio":lambda r:(r["total_reserved_tokens"]/r["effective_k"],),
    "capacity_waves":lambda r:(r["capacity_wave_count"],r["background"]),
    "least_pending_tokens":lambda r:(r["pending_input_tokens"],),
    "pp_normalized_pending":lambda r:(r["pending_input_tokens"]/r["pp"],),
}


def select(g):
    if len(g)!=6 or {r["candidate"] for r in g}!=set(range(6)):
        raise ValueError("Six complete candidates required")
    safe=[r for r in g if not r["risk"]]
    pick=lambda rows,key:min(rows,key=lambda r:(*key(r),r["tie_priority"]))
    oracle=pick(g,lambda r:(r["obs_ttft_ms"],))
    safe_oracle=pick(safe,lambda r:(r["obs_ttft_ms"],)) if safe else None
    choices={name:pick(g,key) for name,key in BASELINES.items()}
    # Explicit fallback: no eviction TTFT prediction is fabricated.
    choices["proposed"]=pick(safe,lambda r:(r["pred_ttft_ms"],)) if safe else choices["capacity_waves"]
    choices["oracle"]=oracle
    out=[]
    for name,r in choices.items():
        regret=r["obs_ttft_ms"]-oracle["obs_ttft_ms"]
        out.append(dict(trial=r["trial"],category=r["category"],method=name,
            candidate=r["candidate"],pp=r["pp"],ttft_ms=r["obs_ttft_ms"],
            oracle=oracle["candidate"],oracle_ms=oracle["obs_ttft_ms"],
            regret_ms=regret,match=regret==0,within_1ms=regret<=1,
            safe_candidates=len(safe),all_risky=not safe,
            fallback_used=name=="proposed" and not safe,
            safe_oracle_ms=safe_oracle["obs_ttft_ms"] if safe_oracle else None,
            safe_regret_ms=r["obs_ttft_ms"]-safe_oracle["obs_ttft_ms"] if safe_oracle and not r["risk"] else None,
            risk=r["risk"],eviction_before_ttft=r["eviction_before_ttft"],
            clean=r["clean"]))
    return out


def summarize(rows):
    out={}
    for name in sorted({r["method"] for r in rows}):
        g=[r for r in rows if r["method"]==name]
        labels=[r["eviction_before_ttft"] for r in g if r["eviction_before_ttft"] is not None]
        sr=[r["safe_regret_ms"] for r in g if r["safe_regret_ms"] is not None]
        out[name]=dict(n=len(g),accuracy=st.mean(r["match"] for r in g),
            within_1ms=st.mean(r["within_1ms"] for r in g),
            ttft_ms=sm.distribution([r["ttft_ms"] for r in g]),
            regret_ms=sm.distribution([r["regret_ms"] for r in g]),
            over_2s=st.mean(r["ttft_ms"]>2000 for r in g),
            pp2_fraction=st.mean(r["pp"]==2 for r in g),
            predicted_risk_fraction=st.mean(r["risk"] for r in g),
            pre_ttft_eviction_rate=st.mean(labels) if labels else None,
            pre_ttft_label_n=len(labels),fallback_trials=sum(r["fallback_used"] for r in g),
            safe_regret_mean_ms=st.mean(sr) if sr else None,safe_regret_n=len(sr))
    return out


def figures(out, selections):
    if not selections: return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    summary=summarize(selections)
    names=list(summary)
    fig,axes=plt.subplots(1,3,figsize=(15,5),constrained_layout=True)
    for ax,vals,label in (
        (axes[0],[100*summary[n]["accuracy"] for n in names],"Top-1 accuracy (%)"),
        (axes[1],[summary[n]["ttft_ms"]["mean"] for n in names],"Mean TTFT (ms)"),
        (axes[2],[summary[n]["regret_ms"]["mean"] for n in names],"Mean regret (ms)")):
        ax.bar(range(len(names)),vals)
        ax.set(xticks=range(len(names)),xticklabels=names,ylabel=label)
        ax.tick_params(axis="x",labelrotation=65)
    for ext in ("png","pdf"): fig.savefig(out/f"matching.{ext}",dpi=180)
    plt.close(fig)


def analyze(path):
    manifest,p=validate(path)
    rows=[]
    for c in manifest:
        pred=p[c["case_id"]]
        row=dict(c,**features(c),risk=pred is None)
        if pred is not None: row.update({k:v for k,v in pred.items() if k!="trace"})
        try:
            folder=path/c["case_id"]
            row.update(hm.measure(c,folder,{}))
            row.update(event_labels((folder/"run.log").read_text(),c["target_id"],c["input_tokens"]),status="complete")
        except (OSError,ValueError,KeyError,TypeError,IndexError) as e:
            row.update(status="missing_or_failed",reason=str(e))
        rows.append(row)
    groups=defaultdict(list)
    for r in rows: groups[r["trial"]].append(r)
    selections=[]
    for g in groups.values():
        if all(r["status"]=="complete" for r in g): selections.extend(select(g))
    complete=[r for r in rows if r["status"]=="complete"]
    chosen=[r for r in selections if r["method"]=="proposed"]
    report=dict(note="Independent counterfactuals, fixed mixed PP placement, known lengths, shared per-rank VRAM. Not online multi-user routing. All-risk fallback is capacity waves, not eviction prediction.",
        planned_candidates=len(rows),completed_candidates=len(complete),
        planned_trials=len(groups),completed_trials=len(chosen),
        missing=[r["case_id"] for r in rows if r["status"]!="complete"],
        all_risky_trials=sum(r["all_risky"] for r in chosen),
        all_complete=summarize(selections),
        at_least_one_safe=summarize([r for r in selections if not r["all_risky"]]),
        all_risky=summarize([r for r in selections if r["all_risky"]]),
        by_category={cat:summarize([r for r in selections if r["category"]==cat]) for cat in sorted({r["category"] for r in rows})},
        by_pp={str(pp):dict(risk=confusion([r for r in complete if r["pp"]==pp],"eviction_before_ttft"),
            errors_supported=hm.errors([r for r in complete if r["pp"]==pp and not r["risk"]])) for pp in (1,2)})
    out=path/"analysis"; out.mkdir(exist_ok=True)
    sm.save_csv(out/"candidates.csv",rows)
    sm.save_csv(out/"selections.csv",selections)
    sm.write_json(out/"metrics.json",report)
    figures(out,selections)
    print(json.dumps(report,indent=2))


def self_test():
    pm.self_test()
    cs=list(cases(12,20261210))
    assert len(cs)==72
    for t in range(12):
        g=cs[t*6:t*6+6]
        assert sum(c["pp"] for c in g)==8
        assert len({c["common_vram_gib"] for c in g})==1
        assert len({tuple(c["request_lengths"][-1]) for c in g})==1
        assert len({c["kv_tokens"] for c in g if c["pp"]==1})==1
        assert g[4]["kv_tokens"]>g[0]["kv_tokens"]
        for c in g:
            common_config(c,memory_factory)
            features(dict(c,effective_k=c["kv_tokens"]))
    print("match08 self-test passed: 12 trials, 72 candidates")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("self-test","prepare","run","analyze"))
    p.add_argument("campaign",nargs="?",default="gh200match08")
    p.add_argument("--source",default="gh200cal01")
    p.add_argument("--trials",type=int,default=24)
    p.add_argument("--seed",type=int,default=20261210)
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--timeout",type=int,default=600)
    p.add_argument("--only")
    a=p.parse_args()
    if a.action=="self-test": self_test(); return
    path=sm.resolve_campaign(a.campaign,root=sm.PHASE/"results")
    if a.action=="prepare": prepare(path,sm.resolve_campaign(a.source),a.trials,a.seed)
    elif a.action=="run":
        validate(path)
        os.environ["MATCHING_TRACE_PREFILL"]="1"
        sm.run(path,a.only,a.timeout,a.workers)
    else: analyze(path)


if __name__=="__main__": main()
