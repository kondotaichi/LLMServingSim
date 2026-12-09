"""match06c: independent simulator counterfactuals, PP1, two active decodes.

Wait reserves final KV, reactive uses the legacy scheduler, proactive
spills request 1 and holds it until target 2 finishes. Fixed victim, not
an optimized policy. No TTFT predictor is fitted.
"""
import argparse
import ast
import csv
import itertools
import json
import re
import statistics as st
from pathlib import Path

POLICIES = ("wait", "reactive", "proactive")
ARRIVAL = 100_000_000


def cases():
    for i, (k, o) in enumerate(itertools.product((4096, 4736, 6144), (64, 256, 512))):
        for policy in POLICIES:
            yield dict(case_id=f"p{i:02d}_{policy}", pair=i, policy=policy, pp=1,
                       kv_tokens=k, concurrency=3, batch_tokens=8192,
                       input_tokens=1536, output_tokens=o, target_id=2,
                       assigned_instances=[0]*3, routing_policy="NEAREST",
                       request_lengths=[[1536,o],[1536,o],[1536,64]],
                       arrivals=[0,0,ARRIVAL])


def workload(c):
    return "".join(json.dumps(dict(input_toks=l,output_toks=o,arrival_time_ns=t,
                                   assigned_instance_id=0))+"\n"
                   for (l,o),t in zip(c["request_lengths"],c["arrivals"]))


def prepare(path):
    import static_matching as sm
    sm.prepare(path,cases())
    manifest=json.loads((path/"cases.json").read_text())
    for c in manifest:
        f=path/c["case_id"]/"workload.jsonl"
        f.write_text(workload(c))
        c["workload_sha256"]=sm.digest(f)
    sm.write_json(path/"cases.json",manifest)
    sm.write_json(path/"design.json",dict(design="eviction_tradeoff_v1",cases=len(manifest)))


def validate(path):
    import static_matching as sm
    manifest=json.loads((path/"cases.json").read_text())
    expected=list(cases())
    if len(manifest)!=len(expected): raise ValueError("Wrong manifest size")
    if json.loads((path/"design.json").read_text())!=dict(design="eviction_tradeoff_v1",cases=len(expected)):
        raise ValueError("Wrong design")
    for c,e in zip(manifest,expected):
        if any(c.get(k)!=v for k,v in e.items()) or c["effective_k"]!=c["kv_tokens"]:
            raise ValueError("Manifest mismatch")
        f=path/c["case_id"]/"workload.jsonl"
        if f.read_text()!=workload(c) or sm.digest(f)!=c["workload_sha256"]:
            raise ValueError("Workload mismatch")
        if sm.digest(path/c["case_id"]/"cluster.json")!=c["cluster_sha256"]:
            raise ValueError("Cluster mismatch")
    return manifest


def quantile(xs,p):
    xs=sorted(xs)
    if not xs: return None
    return xs[min(len(xs)-1,int(p*(len(xs)-1)+.5))]


def measure(c, path):
    if json.loads((path/"attempt.json").read_text())["status"]!="complete":
        raise ValueError("Incomplete simulation")
    with (path/"requests.csv").open(newline="") as f:
        raw=list(csv.DictReader(f))
    ids={int(r["request id"]):r for r in raw}
    if len(raw)!=3 or set(ids)!={0,1,2}: raise ValueError("Missing/duplicate requests")
    tbt={}
    for i,r in ids.items():
        l,o=c["request_lengths"][i]
        if (int(r["input"]),int(r["output"]),int(r["arrival"]),int(r["instance id"]))!=(l,o,c["arrivals"][i],0):
            raise ValueError("Observed inputs mismatch")
        if int(r["TTFT"])<0 or int(r["latency"])<int(r["TTFT"]):
            raise ValueError("Invalid latency")
        gaps=ast.literal_eval(r["ITL"])
        if not isinstance(gaps,list) or len(gaps)!=o-1 or any(not isinstance(g,int) or g<0 for g in gaps):
            raise ValueError("Invalid ITL trace")
        tbt[i]=[g/1e6 for g in gaps]
    log=(path/"run.log").read_text()
    state=re.findall(r"MATCHING_06C_STATE time=(\d+) active=([^\n]+)",log)
    if len(state)!=1: raise ValueError("Missing or duplicate initial-state trace")
    now, active=state[0]
    state_key=f"{now}:{active.strip()}"
    evict=re.findall(r"Eviction of the request #(\d+)",log)
    proactive=re.findall(r"MATCHING_06C_PROACTIVE time=(\d+) victim=(\d+) bytes=(\d+)",log)
    reload=re.findall(r"Loading the request #(\d+)",log)
    if c["policy"]!="proactive" and proactive: raise ValueError("Unexpected proactive eviction")
    if c["policy"]=="wait" and evict: raise ValueError("Wait policy unexpectedly evicted")
    if proactive and (len(proactive)!=1 or proactive[0][1]!="1" or "1" not in reload):
        raise ValueError("Proactive victim did not reload")
    if c["policy"]=="proactive":
        expected=sum(16*((l+o+15)//16) for l,o in c["request_lengths"])>c["effective_k"]
        if bool(proactive)!=expected: raise ValueError("Expected proactive intervention missing or unexpected")
    all_tbt=[v for g in tbt.values() for v in g]
    bg_tbt=tbt[0]+tbt[1]
    ttfts=[int(r["TTFT"])/1e6 for r in raw]
    ends=[int(r["end_time"])/1e6 for r in raw]
    duration=max(ends)-min(c["arrivals"])/1e6
    return dict(initial_state=state_key,target_ttft_ms=int(ids[2]["TTFT"])/1e6,
                mean_ttft_ms=st.mean(ttfts),bg_p99_tbt_ms=quantile(bg_tbt,.99),
                bg_max_tbt_ms=max(bg_tbt),victim_max_tbt_ms=max(tbt[1]),
                all_p99_tbt_ms=quantile(all_tbt,.99),
                bg_mean_e2e_ms=st.mean(int(ids[i]["latency"])/1e6 for i in (0,1)),
                mean_e2e_ms=st.mean(int(r["latency"])/1e6 for r in raw),
                makespan_ms=duration,output_tokens_per_s=sum(o for l,o in c["request_lengths"])*1000/duration,
                ttft_slo_fraction=st.mean(v<=2000 for v in ttfts),
                tbt_slo_fraction=st.mean(v<=200 for v in all_tbt),
                evictions=len(evict),reloads=len(reload),proactive_count=len(proactive),
                proactive_bytes=sum(int(v[2]) for v in proactive))


def analyze(path):
    import static_matching as sm
    manifest=validate(path)
    rows=[]
    for c in manifest:
        row=dict(c)
        try: row.update(measure(c,path/c["case_id"]),status="complete")
        except (OSError,ValueError,TypeError,KeyError,SyntaxError,ZeroDivisionError) as e:
            row.update(status="failed_or_missing",reason=str(e))
        rows.append(row)
    pairs=[]; invalid=[]
    for i in sorted({c["pair"] for c in manifest}):
        group=[r for r in rows if r["pair"]==i and r["status"]=="complete"]
        if len(group)!=3 or len({r["initial_state"] for r in group})!=1:
            invalid.append(i); continue
        wait=next(r for r in group if r["policy"]=="wait")
        for r in group:
            pairs.append(dict(pair=i,policy=r["policy"],kv_tokens=r["kv_tokens"],
                output_tokens=r["output_tokens"],target_ttft_ms=r["target_ttft_ms"],
                ttft_gain_ms=wait["target_ttft_ms"]-r["target_ttft_ms"],
                bg_max_tbt_delta_ms=r["bg_max_tbt_ms"]-wait["bg_max_tbt_ms"],
                bg_e2e_delta_ms=r["bg_mean_e2e_ms"]-wait["bg_mean_e2e_ms"],
                evictions=r["evictions"],bg_max_tbt_ms=r["bg_max_tbt_ms"],
                bg_tbt_slo_ok=r["bg_max_tbt_ms"]<=200))
    out=path/"analysis";out.mkdir(exist_ok=True)
    sm.save_csv(out/"candidates.csv",rows);sm.save_csv(out/"paired.csv",pairs)
    report=dict(planned=len(rows),complete=sum(r["status"]=="complete" for r in rows),
                invalid_pairs=invalid,valid_pairs=len(pairs)//3,
                note="PP1 controlled known-length experiment. Initial-state equality checked from scheduler trace. 2s TTFT and 200ms TBT are reference thresholds; not universal SLOs.",
                methods={p:dict(n=len(g),ttft_improved=sum(r["ttft_gain_ms"]>0 for r in g),
                                improved_with_bg_tbt_slo=sum(r["ttft_gain_ms"]>0 and r["bg_tbt_slo_ok"] for r in g),
                                mean_ttft_gain_ms=st.mean(r["ttft_gain_ms"] for r in g) if g else None)
                         for p in POLICIES for g in [[r for r in pairs if r["policy"]==p]]})
    sm.write_json(out/"metrics.json",report)
    if pairs:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(1,2,figsize=(11,4.5),constrained_layout=True)
        for p in POLICIES:
            g=[r for r in pairs if r["policy"]==p]
            ax[0].plot([r["pair"] for r in g],[r["target_ttft_ms"] for r in g],"o-",label=p)
            ax[1].scatter([r["bg_max_tbt_delta_ms"] for r in g],[r["ttft_gain_ms"] for r in g],label=p)
        ax[0].set(xlabel="Matched scenario",ylabel="Target TTFT (ms)")
        ax[1].set(xlabel="Background max TBT increase vs wait (ms)",ylabel="Target TTFT gain vs wait (ms)")
        ax[1].axhline(0,color="gray",lw=.8); ax[1].axvline(0,color="gray",lw=.8)
        for a in ax:a.legend()
        for suffix in ("png","pdf"): fig.savefig(out/f"tradeoff.{suffix}",dpi=180)
        plt.close(fig)
    print(json.dumps(report,indent=2))


def self_test():
    cs=list(cases())
    assert len(cs)==27 and len({c["case_id"] for c in cs})==27
    for a,b,c in zip(cs[::3],cs[1::3],cs[2::3]):
        assert workload(a)==workload(b)==workload(c)
        assert all(sum(16*((l+o+15)//16) for l,o in x)<=a["kv_tokens"]
                   for x in (a["request_lengths"][:2],a["request_lengths"][::2]))
    print("Design self-test passed: 9 matched scenarios, 27 cases")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("self-test","prepare","run","analyze"))
    p.add_argument("campaign",nargs="?",default="gh200match06c")
    p.add_argument("--only");p.add_argument("--workers",type=int,default=1)
    p.add_argument("--timeout",type=int,default=1800)
    a=p.parse_args()
    if a.action=="self-test": self_test();return
    import static_matching as sm
    path=sm.resolve_campaign(a.campaign,root=sm.PHASE/"results")
    if a.action=="prepare": prepare(path)
    elif a.action=="run":
        validate(path)
        sm.run(path,a.only,a.timeout,a.workers,
               case_env=lambda c:dict(MATCHING_06C_POLICY=c["policy"]))
    else: analyze(path)


if __name__=="__main__":
    main()
