"""Phase 1B: balanced, fixed-allocation multi-instance GH200 validation."""
import argparse
import copy
import csv
import json
import statistics
from smoke import EXP, BLOCK, GIB, config_for, prepare, run, compare, write_json, digest
from heldout import coefficients, summarize

FROZEN = {"alpha": 0.02032981640625, "gamma": {"1": 5.651123858713064, "2": 5.676767775784311}}


def multi_cases():
    for g in (2,4,8):
        for slots in (3,8):
            for per_gpu in (2,4,6):
                for pp in (1,2):
                    yield dict(case_id=f"g{g}_m{slots}_c{g*per_gpu}_pp{pp}",
                               gpu_count=g, pp=pp, instance_count=g//pp,
                               concurrency=g*per_gpu, batch_tokens=4096,
                               input_tokens=1024, output_tokens=64,
                               pp1_slots=slots, category="balanced")


def multi_config(c, factory):
    # Derive a shared physical per-GPU VRAM limit using PP1 geometry.
    probe=factory(1,95.577)
    k1=c["pp1_slots"]*(c["input_tokens"]+c["output_tokens"])
    vram=(probe.weight+k1*probe.get_kv(1))/GIB
    actual=factory(c["pp"],vram)
    k=actual.mem_for_kv//(BLOCK*actual.get_kv(1))*BLOCK
    if k < c["input_tokens"]+c["output_tokens"]:
        raise ValueError("No feasible sequence capacity")
    cluster,meta=config_for(dict(c,kv_tokens=k),factory)
    # Preserve physical bytes, including any sub-block remainder.
    node=cluster["nodes"][0]
    inst=node["instances"][0]
    inst["npu_mem"]["mem_size"]=vram
    node["instances"]=[copy.deepcopy(inst) for _ in range(c["instance_count"])]
    node["num_instances"]=c["instance_count"]
    meta.update(vram_bytes_per_rank=actual.npu_mem,effective_k=k,
                expected_requests_per_instance=c["concurrency"]//c["instance_count"])
    return cluster,meta


def prepare_multi(path,source):
    coeff=json.loads((source/"coefficients.json").read_text())
    if any(coeff[k]!=v for k,v in FROZEN.items()):
        raise ValueError("Unexpected calibration coefficients")
    prepare(path,multi_cases(),config_factory=multi_config)
    if coeff["profile_hashes"]!=json.loads((path/"provenance/inputs.json").read_text()):
        raise ValueError("Profile/model mismatch")
    write_json(path/"frozen_coefficients.json",coeff)
    write_json(path/"frozen_coefficients_manifest.json",
               dict(sha256=digest(path/"frozen_coefficients.json"),source=source.name))


def read_multi(c,folder):
    if json.loads((folder/"attempt.json").read_text())["status"]!="complete":
        raise ValueError("Simulation did not complete")
    with (folder/"requests.csv").open(newline="") as f:
        rows=list(csv.DictReader(f))
    if len(rows)!=c["concurrency"] or {int(r["request id"]) for r in rows}!=set(range(c["concurrency"])):
        raise ValueError("Wrong request count or IDs")
    groups=[[] for _ in range(c["instance_count"])]
    for r in rows:
        idx=int(r["instance id"])
        if (idx!=int(r["request id"])%c["instance_count"] or int(r["arrival"])!=0
            or int(r["input"])!=c["input_tokens"] or int(r["output"])!=c["output_tokens"]
            or int(r["scheduler_token_budget_at_first_schedule"])!=c["batch_tokens"]
            or int(r["TTFT"])<0 or int(r["TTFT"])!=int(r["simulator_ttft_ns"])):
            raise ValueError("Observed assignment or request configuration mismatch")
        groups[idx].append(r)
    if any(len(g)!=c["expected_requests_per_instance"] for g in groups):
        raise ValueError("Unequal assignment")
    return groups


def analyze(path):
    coeff=coefficients(path)
    cases=json.loads((path/"cases.json").read_text())
    expected=list(multi_cases())
    if len(cases)!=len(expected) or any(any(c.get(k)!=v for k,v in e.items()) for c,e in zip(cases,expected)):
        raise ValueError("Unexpected manifest")
    results,instances,failures=[],[],[]
    for c in cases:
        try:
            folder=path/c["case_id"]
            groups=read_multi(c,folder)
            evictions=(folder/"run.log").read_text().count("Eviction of the request")
            local=[]
            for idx,group in enumerate(groups):
                r=compare(dict(c,concurrency=c["expected_requests_per_instance"]),group,evictions,coeff)
                local.append(dict(case_id=c["case_id"],instance_id=idx,pp=c["pp"],
                                  n=r["n"],status=r["status"],sim_ms=r["sim_mean_ms"],
                                  calibrated_ms=r["predicted_mean_ms"],preempts=r["preempts"],swaps=r["swaps"]))
            instances.extend(local)
            sim=statistics.mean(r["sim_ms"] for r in local)
            pred=statistics.mean(r["calibrated_ms"] for r in local)
            results.append(dict(**c,sim_ms=sim,calibrated_ms=pred,bias_ms=pred-sim,
                                status="clean" if all(r["status"]=="clean" for r in local) else "nonclean",
                                preempts=sum(r["preempts"] for r in local),swaps=sum(r["swaps"] for r in local),
                                legacy_evictions=evictions))
        except (OSError,ValueError,KeyError,TypeError,IndexError) as e:
            failures.append(dict(case_id=c["case_id"],reason=str(e)))
    pairs=[]
    for g in (2,4,8):
        for m in (3,8):
            for c in (g*2,g*4,g*6):
                r=[x for x in results if (x["gpu_count"],x["pp1_slots"],x["concurrency"])==(g,m,c)]
                if len(r)!=2 or any(x["status"]!="clean" for x in r):
                    continue
                a,b=sorted(r,key=lambda x:x["pp"])
                if a["vram_bytes_per_rank"]!=b["vram_bytes_per_rank"]:
                    raise ValueError("Unfair PP comparison")
                pred=min(r,key=lambda x:x["calibrated_ms"])
                oracle=min(r,key=lambda x:x["sim_ms"])
                pairs.append(dict(gpu_count=g,pp1_slots=m,concurrency=c,
                                  predicted_pp=pred["pp"],oracle_pp=oracle["pp"],
                                  regret_ms=pred["sim_ms"]-oracle["sim_ms"],
                                  predicted_delta_ms=b["calibrated_ms"]-a["calibrated_ms"],
                                  sim_delta_ms=b["sim_ms"]-a["sim_ms"]))
    out=path/"analysis"
    out.mkdir(exist_ok=True)
    for name,rows in (("comparison",results),("instances",instances),("pp_pairs",pairs)):
        if rows:
            with (out/f"{name}.csv").open("w",newline="") as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
    report=dict(planned=len(cases),completed=len(results),failures=failures,
                nonclean=[r["case_id"] for r in results if r["status"]!="clean"],
                metrics={str(p):summarize([r for r in results if r["pp"]==p and r["status"]=="clean"]) for p in (1,2)},
                pp_selection=dict(n=len(pairs),matches=sum(r["predicted_pp"]==r["oracle_pp"] for r in pairs),
                                  mean_regret_ms=statistics.mean(r["regret_ms"] for r in pairs) if pairs else None))
    write_json(out/"metrics.json",report)
    print(json.dumps(report,indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("prepare","run","analyze"))
    p.add_argument("campaign")
    p.add_argument("--source",default="gh200cal01")
    p.add_argument("--only")
    p.add_argument("--timeout",type=int,default=600)
    a=p.parse_args()
    def path(s):
        if not s or not all(ch.isalnum() or ch in "-_" for ch in s):
            p.error("Invalid campaign label")
        return EXP/"phase1-validation/results"/s
    target=path(a.campaign)
    if a.action=="prepare":
        prepare_multi(target,path(a.source))
    elif a.action=="run":
        coefficients(target)
        run(target,a.only,a.timeout)
    else:
        analyze(target)


if __name__=="__main__":
    main()
