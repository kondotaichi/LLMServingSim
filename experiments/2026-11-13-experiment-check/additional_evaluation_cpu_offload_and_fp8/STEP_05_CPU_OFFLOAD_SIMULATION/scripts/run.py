import argparse, json, sys
from pathlib import Path
HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE.parent/"scripts"))
from common import run
METHODS=["local_only","pp_only","redirect_cold","redirect_cold_pp","kv_redirect_only","kv_redirect_pp","local_only_swap","kv_redirect_pp_swap"]
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--pilot",action="store_true")
    ap.add_argument("--seeds",nargs="+",type=int,choices=[1,2,3],default=[1])
    ap.add_argument("--methods",nargs="+",choices=METHODS)
    ap.add_argument("--dry-run",action="store_true")
    a=ap.parse_args()
    target=HERE.parent/"STEP_04_CPU_OFFLOAD_VALIDATION" if a.pilot else HERE
    inputs=HERE.parent.parent/"re-evaluation/inputs"
    methods=a.methods or ([METHODS[i] for i in [0,6,5,7]] if a.pilot else METHODS)
    for seed in ([1] if a.pilot else a.seeds):
        for method in methods:
            base=method.removesuffix("_swap")
            pp="pp2" if base=="pp_only" or base.endswith("_pp") else "pp1"
            policy="NEAREST_KV" if base in ("local_only","pp_only") else "NEAREST_CAPACITY_MULTI_PRESSURE_COLD_RESERVE" if "cold" in base else "NEAREST_CAPACITY_MULTI_PRESSURE_KV_RESERVE"
            cfg=inputs/"configs"/(pp+".json")
            dataset=inputs/"workloads"/f"seed{seed}"/(pp+".jsonl")
            dest=target/"results"/f"seed{seed}"/method
            users=inputs/"placements/hongo_users_8gpu.csv"
            gpus=inputs/"placements/hongo_gh200_gpus.csv"
            print(dest,pp,policy,flush=True)
            if a.dry_run: continue
            run(dest,json.loads(cfg.read_text()),dataset,600,[
                "--max-num-seqs","1024","--request-routing-policy",policy,
                "--gpu-backbone-bandwidth-gbps","10.7","--apn-fixed-propagation-ns","300500",
                "--intra-site-kv-propagation-ns","50000","--inter-site-kv-propagation-ns","5000000",
                "--kv-staging-bandwidth-gbytes-per-s","297.8","--kv-staging-latency-ns","2650",
                "--geographic-users-csv",str(users),"--geographic-gpus-csv",str(gpus),
                "--geographic-user-output",str(dest/"users.csv"),"--geographic-gpu-output",str(dest/"gpus.csv"),
                "--geographic-metadata-output",str(dest/"metadata.json"),
                "--run-id",f"cpu-offload-{target.name}-{seed}-{method}"
            ],method.endswith("_swap"),[cfg,users,gpus])
if __name__=="__main__": main()
