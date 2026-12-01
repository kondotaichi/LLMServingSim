"""Isolate prefill error: pure vs mixed prefill, PP link bandwidth, fixed high KV."""
import argparse
import csv
import json
import statistics as st
from smoke import prepare, run, read_case, config_for, write_json, digest
from heldout import coefficients
from multi import FROZEN
from campaign_paths import resolve_campaign, campaign_id
from components import clean

COUNTS = (2, 4, 8, 12, 36)
K = 65536
BASE_BW = 16
FAST_BW = 160

def cases():
    for pp, bw in ((1, BASE_BW), (2, BASE_BW), (2, FAST_BW)):
        for o in (1, 64):
            for n in COUNTS:
                yield dict(case_id=f"p{pp}_bw{bw}_o{o}_c{n}", pp=pp,
                           concurrency=n, batch_tokens=4096, input_tokens=1024,
                           output_tokens=o, kv_tokens=K, link_bw=bw,
                           category="pure" if o == 1 else "mixed")

def config(c, memory_factory):
    cluster, metadata = config_for(c, memory_factory)
    cluster["link_bw"] = c["link_bw"]
    return cluster, metadata

def prepare_cases(path, source):
    coeff = json.loads((source/"coefficients.json").read_text())
    if any(coeff[k] != v for k,v in FROZEN.items()):
        raise ValueError("Unexpected frozen coefficients")
    prepare(path, cases(), config)
    if coeff["profile_hashes"] != json.loads((path/"provenance/inputs.json").read_text()):
        raise ValueError("Profile mismatch")
    write_json(path/"frozen_coefficients.json", coeff)
    write_json(path/"frozen_coefficients_manifest.json", dict(
        sha256=digest(path/"frozen_coefficients.json"), source=campaign_id(source)))
    write_json(path/"prefill_diagnostic.json", {"purpose":"pure_vs_mixed_and_pp_bandwidth"})

def nominal(c, alpha):
    # Prefill/weak only, same algebra as v1; O=1 does not satisfy
    # v1's L+O block-alignment requirement. No strong prediction needed.
    n,b,l = (c[k] for k in ("concurrency","batch_tokens","input_tokens"))
    h = b//l
    assert b%l == 0
    return [(alpha*min(b,n*l-(i//h)*b), alpha*b/c["pp"]*(i//h)) for i in range(n)]

def measure(c, raw, alpha, folder):
    p = nominal(c, alpha)
    def avg(k):
        return st.mean(int(r[k])/1e6 for r in raw)
    pf, gpu, comm, queue, ttft = map(avg, ("prefill_service_ns","gpu_inference_ns",
        "pp_transfer_ns","queueing_before_ttft_ns","TTFT"))
    if abs(pf+queue-ttft)>1e-5:
        raise ValueError("TTFT component closure failed")
    pred, weak = map(st.mean, zip(*p))
    first = [int(r["scheduler_scheduled_prefill_tokens"]) for r in raw]
    dec = [int(r["scheduler_scheduled_decode_tokens"]) for r in raw]
    return dict(case_id=c["case_id"], pp=c["pp"], bw=c.get("link_bw",BASE_BW),
                o=c["output_tokens"], n=len(raw), k=c["effective_k"],
                clean=clean(raw,folder), pred_prefill_ms=pred, observed_prefill_ms=pf,
                gpu_ms=gpu, pp_transfer_ms=comm, residual_ms=pf-gpu-comm,
                prefill_bias_ms=pred-pf, compute_bias_ms=pred-gpu,
                pred_weak_ms=weak, observed_queue_ms=queue,
                pred_ttft_ms=pred+weak, observed_ttft_ms=ttft,
                first_prefill_tokens=st.mean(first), first_decode_tokens=st.mean(dec),
                first_mixed_fraction=sum(d>0 for d in dec)/len(dec),
                observed_makespan_ms=max(int(r["first_token_ready_time_ns"]) for r in raw)/1e6,
                pred_makespan_ms=max(a+w for a,w in p))

def plot(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2,3,figsize=(14,7),constrained_layout=True)
    for ax,(pp,bw,o) in zip(axes.flat,((p,b,o) for o in (1,64) for p,b in ((1,16),(2,16),(2,160)))):
        rr=sorted((r for r in rows if (r["pp"],r["bw"],r["o"])==(pp,bw,o) and r["clean"]),key=lambda r:r["n"])
        x=[r["n"] for r in rr]
        for k,label,style in (("pred_prefill_ms","Predicted","k--"),("observed_prefill_ms","Service","o-"),
                              ("gpu_ms","GPU compute","s-"),("pp_transfer_ms","PP transfer","^-"),
                              ("residual_ms","Residual","x-")):
            ax.plot(x,[r[k] for r in rr],style,label=label)
        ax.set(title=f"PP{pp}, {bw} GB/s, O={o}",xlabel="Concurrent requests",ylabel="Mean ms")
        ax.axhline(0,color="gray",lw=.5)
        ax.legend(fontsize=7)
    fig.savefig(path/"report_prefill_diagnostic.png",dpi=180)
    plt.close(fig)

def caseplot(r, folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6,4),constrained_layout=True)
    keys=("pred_prefill_ms","observed_prefill_ms","gpu_ms","pp_transfer_ms","residual_ms")
    ax.bar(["Predicted","Observed","GPU","PP transfer","Residual"],[r[k] for k in keys])
    ax.set(ylabel="Mean ms",title=r["case_id"])
    fig.savefig(folder/"report_prefill_diagnostic.png",dpi=180)
    plt.close(fig)

def analyze(path, existing=False):
    coeff=coefficients(path)
    rows, failures = [], []
    for c in json.loads((path/"cases.json").read_text()):
        folder=path/c["case_id"]
        try:
            if not existing and c["effective_k"] < c["concurrency"]*((c["input_tokens"]+c["output_tokens"]+15)//16)*16:
                raise ValueError("KV capacity not sufficient")
            r=measure(c,read_case(c,folder),coeff["alpha"],folder)
            rows.append(r)
            if not existing:
                doc=[f"# {c['case_id']}","","| 項目 | 値 |","|---|---|"]
                doc += [f"| {k} | {v} |" for k,v in r.items()]
                caseplot(r,folder)
                doc += ["","![Prefill内訳](report_prefill_diagnostic.png)"]
                (folder/"README.md").write_text("\n".join(doc)+"\n",encoding="utf-8")
        except (OSError, ValueError, KeyError, TypeError) as e:
            failures.append(dict(case_id=c["case_id"],reason=str(e)))
    out=path/"analysis"
    out.mkdir(exist_ok=True)
    if rows:
        with (out/"prefill_diagnostic.csv").open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    summary={}
    for pp,bw,o in sorted({(r["pp"],r["bw"],r["o"]) for r in rows}):
        rr=[r for r in rows if r["clean"] and (r["pp"],r["bw"],r["o"])==(pp,bw,o)]
        if rr:
            summary[f"p{pp}_bw{bw}_o{o}"]={k:st.mean(r[k] for r in rr) for k in
                ("prefill_bias_ms","compute_bias_ms","pp_transfer_ms","residual_ms","first_mixed_fraction")}
    paired=[]
    if not existing:
        lookup={(r["pp"],r["bw"],r["o"],r["n"]):r for r in rows if r["clean"]}
        for n in COUNTS:
            for o in (1,64):
                a,b=lookup.get((2,16,o,n)),lookup.get((2,160,o,n))
                if a and b:
                    paired.append(dict(n=n,o=o,service_reduction_ms=a["observed_prefill_ms"]-b["observed_prefill_ms"], transfer_reduction_ms=a["pp_transfer_ms"]-b["pp_transfer_ms"]))
    result=dict(bandwidth_pairs=paired,completed=len(rows),nonclean=[r["case_id"] for r in rows if not r["clean"]],failures=failures,metrics=summary)
    write_json(out/"prefill_diagnostic.json",result)
    if not existing:
        plot(rows,path)
        doc=["# Prefill誤差の切り分け","",
             "GH200 / TP1 / B4096 / L1024 / K65536 / 同時到着・単一インスタンス。PP1/2、O1/64、PP2帯域16/160 GB/s、固定遅延20us。",
             "O1は後続Decodeなし。O64は混在可能。O1はv1のブロック整合制約外なのでPrefill/弱い待ちの等価式だけを評価する。係数は固定。",
             "GPU・通信はシミュレータの計測内訳。残差=service−GPU−PP通信は会計上の差であり、bubbleの直接測定とは限らない。first mixedは初回バッチのみ。",
             "", "![成分別診断](report_prefill_diagnostic.png)","",
             f"完了 {len(rows)}、非clean {len(result['nonclean'])}、失敗 {len(failures)}。","",
             "| ケース | 予測 | 観測 | GPU | PP通信 | 残差 | Bias |",
             "|---|---:|---:|---:|---:|---:|---:|"]
        for r in rows:
            vals=" | ".join(f"{r[k]:.3f}" for k in ("pred_prefill_ms","observed_prefill_ms","gpu_ms","pp_transfer_ms","residual_ms","prefill_bias_ms"))
            doc.append(f"| [{r['case_id']}]({r['case_id']}/README.md) | {vals} |")
        doc += ["","## 失敗",*[f"- {r['case_id']}: {r['reason']}" for r in failures]]
        (path/"README.md").write_text("\n".join(doc)+"\n",encoding="utf-8")
    print(json.dumps(result,indent=2))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("prepare","run","analyze","existing"))
    p.add_argument("campaign")
    p.add_argument("--source",default="gh200cal01")
    p.add_argument("--only")
    p.add_argument("--timeout",type=int,default=600)
    a=p.parse_args()
    path=resolve_campaign(a.campaign)
    if a.action=="prepare":
        prepare_cases(path,resolve_campaign(a.source))
    elif a.action=="run":
        coefficients(path)
        run(path,a.only,a.timeout)
    else:
        analyze(path,existing=a.action=="existing")

if __name__=="__main__":
    main()
