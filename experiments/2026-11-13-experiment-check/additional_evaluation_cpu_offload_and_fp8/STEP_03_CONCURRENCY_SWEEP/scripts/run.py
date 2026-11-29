import argparse, copy, json, sys
from pathlib import Path
HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE.parent/"scripts"))
from common import run
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--concurrency",nargs="+",type=int,choices=[8,16,24,32],default=[8,24])
    ap.add_argument("--dry-run",action="store_true")
    a=ap.parse_args()
    base=json.loads((HERE.parent/"STEP_02_ACTIVE_KV_SWAP_CHECK/configs/pp1_bf16.json").read_text())
    for n in a.concurrency:
        for method in ("gpu_only_recompute","active_swap","resident_reference"):
            cfg=copy.deepcopy(base)
            cfg["nodes"][0]["cpu_mem"]["mem_size"]=64
            budget=23.89425
            if method=="resident_reference":
                budget=max(budget,(16060522496+(n+1)*258*2097152)/2**30)
            cfg["nodes"][0]["instances"][0]["npu_mem"]["mem_size"]=budget
            dest=HERE/"results"/f"c{n}"/method
            print(dest, budget,flush=True)
            if a.dry_run: continue
            dataset=HERE/"generated"/f"c{n}.jsonl"
            dataset.parent.mkdir(exist_ok=True)
            data="".join(json.dumps(dict(request_id=i,input_toks=3840,output_toks=288,input_tok_ids=list(range(i*10000,i*10000+3840)),output_tok_ids=list(range(i*10000+3840,i*10000+4128)),arrival_time_ns=0))+"\n" for i in range(n))
            if dataset.exists() and dataset.read_text()!=data: raise RuntimeError("Input changed")
            if not dataset.exists(): dataset.write_text(data)
            run(dest,cfg,dataset,n,["--request-routing-policy","RR","--max-num-seqs","128"],method=="active_swap")
if __name__=="__main__": main()
