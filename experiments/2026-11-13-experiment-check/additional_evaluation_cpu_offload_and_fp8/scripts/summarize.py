import argparse, ast, csv, json, math, re, statistics as st
from pathlib import Path
def quantile(xs,p):
    a=sorted(xs); i=(len(a)-1)*p; j=int(i)
    return a[j]+(a[min(j+1,len(a)-1)]-a[j])*(i-j)
def write(path, rows):
    with path.open("w",newline="") as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("root",type=Path)
    ap.add_argument("--expected",type=int,required=True)
    ap.add_argument("--requests",type=int)
    a=ap.parse_args()
    dirs=sorted(p.parent for p in a.root.glob("*/*/command.txt"))
    if len(dirs)!=a.expected: raise RuntimeError(f"Expected {a.expected}, found {len(dirs)}")
    out=[]
    ids_by_group={}
    for d in dirs:
        if (d/"exit_code.txt").read_text().strip()!="0": raise RuntimeError(d)
        with (d/"requests.csv").open() as stream: rows=list(csv.DictReader(stream))
        group=d.parent.name
        count=a.requests or int(group.removeprefix("c"))
        ids={r["request id"] for r in rows}
        if len(rows)!=count or len(ids)!=count: raise RuntimeError(d)
        if ids_by_group.setdefault(group,ids)!=ids: raise RuntimeError(f"Different IDs: {d}")
        ttft=[float(r["e2e_ttft_ns"] if a.requests else r["TTFT"])/1e6 for r in rows]
        tbt=[float(x)/1e6 for r in rows for x in ast.literal_eval(r["ITL"])]
        if not tbt or any(not math.isfinite(x) or x<0 for x in ttft+tbt): raise RuntimeError(d)
        row={"group":group,"method":d.name,"requests":count}
        for name,vals,slo in [("ttft",ttft,2000),("tbt",tbt,200)]:
            row.update({name+"_mean_ms":st.mean(vals),name+"_p95_ms":quantile(vals,.95),name+"_p99_ms":quantile(vals,.99),name+"_slo_pct":100*sum(x<=slo for x in vals)/len(vals)})
        totals=json.loads((d/"kv_offload.json").read_text())["totals"]
        for key in ("preemptions","swap_outs","swap_ins","swap_out_bytes","swap_in_bytes","recompute_preemptions","recomputed_tokens","peak_npu_used_bytes_max","peak_cpu_used_bytes_max"):
            row[key]=totals[key]
        row["router_wait_mean_ms"]=st.mean(float(r["router_capacity_wait_ns"] or 0)/1e6 for r in rows)
        m=re.search(r"Average generation throughput \(tok/s\):\s*([\d.]+)",(d/"run.log").read_text())
        if not m: raise RuntimeError(f"Missing throughput: {d}")
        row["generation_tok_s"]=float(m.group(1))
        out.append(row)
    write(a.root/"summary.csv",out)
    if a.requests:
        agg=[]
        for method in sorted({r["method"] for r in out}):
            subset=[r for r in out if r["method"]==method]
            row={"method":method,"seeds":len(subset)}
            for k in subset[0]:
                if k in ("group","method","requests"): continue
                vals=[r[k] for r in subset]
                row[k+"_mean"]=st.mean(vals); row[k+"_sd"]=st.stdev(vals) if len(vals)>1 else ""
            agg.append(row)
        write(a.root/"by_method.csv",agg)
    print(a.root/"summary.csv")
if __name__=="__main__": main()
