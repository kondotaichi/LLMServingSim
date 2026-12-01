"""Step08 offline comparison against Step07; preserves v1 and simulator."""
import argparse
import csv
import json
import statistics as st
import sys
from pathlib import Path
from campaign_paths import resolve_campaign
from heldout import coefficients

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"model"))
from ttft_decode import predict_prefill

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",default="gh200prefill01")
    p.add_argument("--target",default="gh200decode01")
    a=p.parse_args()
    source=resolve_campaign(a.source)
    target=resolve_campaign(a.target)
    if target==source:
        raise ValueError("Use a separate output campaign")
    coeff=coefficients(source)
    manifest={c["case_id"]:c for c in json.loads((source/"cases.json").read_text())}
    with (source/"analysis/prefill_diagnostic.csv").open() as f:
        raw=list(csv.DictReader(f))
    rows=[]
    for r in raw:
        if r["clean"].lower()!="true":
            continue
        c=manifest[r["case_id"]]
        n=c["concurrency"]
        l,o=c["input_tokens"],c["output_tokens"]
        if c["effective_k"]<n*((l+o+15)//16)*16:
            raise ValueError("Insufficient KV for candidate")
        pred,visits,batches=predict_prefill(c["pp"],c["batch_tokens"],l,o,n,coeff["alpha"])
        pf=float(r["observed_prefill_ms"])
        old=float(r["pred_prefill_ms"])
        new=st.mean(pred)
        rows.append(dict(case_id=r["case_id"],pp=c["pp"],bw=int(r["bw"]),o=o,n=n,
                         observed_ms=pf,v1_ms=old,decode_aware_ms=new,
                         v1_bias_ms=old-pf,decode_aware_bias_ms=new-pf,
                         predicted_split_requests=sum(v>1 for v in visits),
                         predicted_batches=len(batches)))
    if not rows:
        raise ValueError("No clean source cases")
    target.mkdir(parents=True,exist_ok=False)
    with (target/"comparison.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    summary={}
    for pp,bw,o in sorted({(r["pp"],r["bw"],r["o"]) for r in rows}):
        rr=[r for r in rows if (r["pp"],r["bw"],r["o"])==(pp,bw,o)]
        summary[f"p{pp}_bw{bw}_o{o}"]={
            "n":len(rr),"v1_mae_ms":st.mean(abs(r["v1_bias_ms"]) for r in rr),
            "candidate_mae_ms":st.mean(abs(r["decode_aware_bias_ms"]) for r in rr),
            "candidate_bias_ms":st.mean(r["decode_aware_bias_ms"] for r in rr)}
    (target/"metrics.json").write_text(json.dumps(summary,indent=2)+"\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,3,figsize=(13,7),constrained_layout=True)
    for ax,(pp,bw,o) in zip(axes.flat,((p,b,o) for o in (1,64) for p,b in ((1,16),(2,16),(2,160)))):
        rr=sorted((r for r in rows if (r["pp"],r["bw"],r["o"])==(pp,bw,o)),key=lambda r:r["n"])
        for key,label,style in (("observed_ms","Simulator","ko-"),("v1_ms","v1","b--"),("decode_aware_ms","Decode-aware","C1s-")):
            ax.plot([r["n"] for r in rr],[r[key] for r in rr],style,label=label)
        ax.set(title=f"PP{pp}, {bw} GB/s, O={o}",xlabel="Concurrent requests",ylabel="Prefill ms")
        ax.legend(fontsize=8)
    fig.savefig(target/"report_decode_aware.png",dpi=180)
    plt.close(fig)
    doc=["# Step08: Decode-aware Prefill candidate","",
         f"Source: {source.name}。独立校正済みalpha固定。Step07は探索データであり未観測検証ではない。",
         "KV十分、等長同時到着。PP段数ごとの理想スロットでDecode優先・残予算にPrefillを詰める。バッチ参加時間の和のみ予測し、弱/強Queueingは変更しない。",
         "O=1はv1相当。実測のバッチ情報は予測入力にしない。帯域は候補式に入れない。",
         "", "![予測比較](report_decode_aware.png)","",
         "| 条件 | v1 MAE (ms) | 候補 MAE (ms) | 候補 Bias (ms) |","|---|---:|---:|---:|"]
    for k,v in summary.items():
        doc.append(f"| {k} | {v['v1_mae_ms']:.3f} | {v['candidate_mae_ms']:.3f} | {v['candidate_bias_ms']:.3f} |")
    (target/"README.md").write_text("\n".join(doc)+"\n",encoding="utf-8")
    print(json.dumps(summary,indent=2))

if __name__=="__main__":
    main()
