"""Phase 1C: fixed unequal assignment, equal physical resources."""
from campaign_paths import resolve_campaign, campaign_id
import argparse
from multi import EXP, prepare_multi, analyze, run, coefficients

LOADS={"uniform":[6]*8,"moderate":[12,12,4,4,4,4,4,4],
       "strong":[18,18,2,2,2,2,2,2]}

def skew_cases():
    for category,loads in LOADS.items():
        for slots in (3,8):
            for pp in (1,2):
                counts=[sum(loads[i:i+pp]) for i in range(0,8,pp)]
                assigned=[i for i,n in enumerate(counts) for _ in range(n)]
                assert len(assigned)==48
                yield dict(case_id=f"{category}_m{slots}_pp{pp}",gpu_count=8,
                           pp=pp,instance_count=8//pp,concurrency=48,batch_tokens=4096,
                           input_tokens=1024,output_tokens=64,pp1_slots=slots,
                           category=category,instance_loads=counts,
                           assigned_instances=assigned,routing_policy="NEAREST")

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
        return resolve_campaign(s)
    target=path(a.campaign)
    if a.action=="prepare":
        prepare_multi(target,path(a.source),skew_cases)
    elif a.action=="run":
        coefficients(target)
        run(target,a.only,a.timeout)
    else:
        analyze(target,skew_cases)

if __name__=="__main__":
    main()
