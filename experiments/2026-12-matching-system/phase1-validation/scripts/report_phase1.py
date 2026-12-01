"""Generate local READMEs and accuracy figures for every Phase 1 campaign/case.

Read-only with respect to raw results and existing analysis; outputs use report_* names.
Run in the simulator container (Python 3.10+, matplotlib).
"""
from campaign_paths import resolve_campaign, campaign_id
import argparse
import json
import math
import statistics as st
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from smoke import EXP, read_case, predict_burst, digest
from multi import read_multi

ROOT=EXP/"phase1-validation/results"
NAMES={"smoke01":"初期動作確認（旧実行）","smoke02":"実機係数の探索評価・GH200校正後の再比較",
       "gh200cal01":"GH200独立成分校正","gh200held01":"Phase 1A：未観測条件",
       "gh200multi01":"Phase 1B：複数GPU・均等割当",
       "gh200skew01":"Phase 1C：複数GPU・負荷偏在",
       "gh200comp01":"成分別対照実験（KV容量のみ変更）"}

def load(p):
    return json.loads(p.read_text())

def savefig(fig,p):
    fig.savefig(p,dpi=180,bbox_inches="tight",facecolor="white")
    plt.close(fig)

def metrics(rows):
    x=[r["sim"] for r in rows]; y=[r["pred"] for r in rows]
    err=[b-a for a,b in zip(x,y)]
    sst=sum((a-st.mean(x))**2 for a in x)
    return (len(x),st.mean(map(abs,err)),math.sqrt(st.mean(e*e for e in err)),
            st.mean(err),1-sum(e*e for e in err)/sst if sst else None)

def fitplot(rows,path):
    fig,axs=plt.subplots(1,2,figsize=(10,4.8),constrained_layout=True)
    lim=max([1]+[r[k] for r in rows for k in ("sim","pred")])*1.08
    for p,ax in zip((1,2),axs):
        for ok in (True,False):
            rr=[r for r in rows if r["pp"]==p and r["clean"]==ok]
            if rr:
                ax.scatter([r["sim"] for r in rr],[r["pred"] for r in rr],
                           marker="o" if ok else "x",label="clean" if ok else "non-clean")
        ax.plot([0,lim],[0,lim],"k--",lw=1)
        ax.set(xlim=(0,lim),ylim=(0,lim),aspect="equal",xlabel="Simulated TTFT (ms)",
               ylabel="Predicted TTFT (ms)",title=f"PP={p}")
        if any(r["pp"]==p for r in rows): ax.legend()
    savefig(fig,path)

def caseplot(groups,path):
    fig,axs=plt.subplots(1,2,figsize=(11,4.5),constrained_layout=True)
    for i,(pred,raw) in enumerate(groups):
        x=range(1,len(raw)+1)
        axs[0].plot(x,sorted(v.ttft_ms for v in pred),label=f"Inst {i} pred",ls="--")
        axs[0].plot(x,sorted(int(r["TTFT"])/1e6 for r in raw),label=f"Inst {i} sim")
    axs[0].set(xlabel="Sorted rank (not request ID)",ylabel="TTFT (ms)")
    axs[0].legend(fontsize=6,ncol=2)
    pred=[v for p,_ in groups for v in p]; raw=[r for _,g in groups for r in g]
    a=st.mean(v.prefill_ms for v in pred); w=st.mean(v.weak_ms for v in pred); s=st.mean(v.strong_ms for v in pred)
    pf=st.mean(int(r["prefill_service_ns"])/1e6 for r in raw)
    q=st.mean(int(r["queueing_before_ttft_ns"])/1e6 for r in raw)
    axs[1].bar(["Predicted","Simulated"],[a,pf],label="Prefill")
    axs[1].bar(["Predicted","Simulated"],[w,q],bottom=[a,pf],label="Weak / observed total queue")
    axs[1].bar(["Predicted"],[s],bottom=[a+w],label="Strong")
    axs[1].set(ylabel="Mean time (ms)");axs[1].legend(fontsize=8)
    savefig(fig,path)

def coefficient(path):
    fp=path/"frozen_coefficients.json"
    if fp.exists():
        if digest(fp)!=load(path/"frozen_coefficients_manifest.json")["sha256"]:
            raise ValueError("Frozen coefficients changed")
        return load(fp),"独立校正・固定係数"
    if campaign_id(path)=="smoke02":
        fp=resolve_campaign("gh200cal01",path.parent)/"coefficients.json"
        if fp.exists():
            co=load(fp)
            if co["profile_hashes"]!=load(path/"provenance/inputs.json"):
                raise ValueError("Profile mismatch")
            return co,"GH200校正後（探索データ、独立評価ではない）"
    if (path/"coefficients.json").exists():
        return load(path/"coefficients.json"),"校正データ自身への適用（独立精度評価ではない）"
    return None,"実機固定係数（未校正）"

def table(c):
    fields=[("pp","PP"),("gpu_count","GPU総数"),("instance_count","インスタンス数"),
            ("concurrency","同時要求 C"),("batch_tokens","バッチ予算 B"),
            ("input_tokens","入力 L"),("output_tokens","出力 O"),("effective_k","実効KV K"),
            ("vram_bytes_per_rank","GPU当たりVRAM bytes"),("category","分類"),
            ("instance_loads","インスタンス別要求数"),("routing_policy","ルーティング")]
    return ["| 項目 | 値 |","|---|---|"]+[f"| {label} | {c[k]} |" for k,label in fields if k in c]

def special(path,doc):
    if (path/"coefficients.json").exists():
        co=load(path/"coefficients.json")
        fig,axs=plt.subplots(1,2,figsize=(10,4.5),constrained_layout=True)
        for pp in (1,2):
            pts=[r for r in co["prefill_points"] if r["pp"]==pp]
            axs[0].scatter([r["tokens"] for r in pts],[r["observed_ms"] for r in pts],label=f"PP{pp}")
            pts=co["gamma_points"][str(pp)]
            x=[r["x"] for r in pts]
            axs[1].scatter(x,[r["observed_ms"] for r in pts],label=f"PP{pp}")
            axs[1].plot([0,max(x)],[0,max(x)*co["gamma"][str(pp)]],ls="--")
        mx=max(r["tokens"] for r in co["prefill_points"])
        axs[0].plot([0,mx],[0,mx*co["alpha"]],"k--",label="Shared alpha")
        axs[0].set(xlabel="Prefill tokens",ylabel="Observed prefill (ms)",title="Alpha calibration")
        axs[1].set(xlabel="Output length × mean wave",ylabel="Queue delta (ms)",title="Gamma calibration")
        for ax in axs: ax.legend()
        savefig(fig,path/"report_calibration.png")
        doc += ["","## 独立成分の校正","![校正](report_calibration.png)",
                f"除外した出力長: {co.get('excluded_gamma_outputs',[])}。校正点の当てはまりであり検証点ではない。"]
    import csv
    def read(name):
        f=path/"analysis"/name
        if not f.exists(): return []
        with f.open(newline="") as stream: return list(csv.DictReader(stream))
    pairs=read("pp_pairs.csv")
    if pairs:
        fig,ax=plt.subplots(figsize=(5,5))
        x=[float(r["sim_delta_ms"]) for r in pairs]; y=[float(r["predicted_delta_ms"]) for r in pairs]
        lim=max([1]+[abs(v) for v in x+y])*1.08
        ax.scatter(x,y);ax.axhline(0,color="gray");ax.axvline(0,color="gray")
        ax.plot([-lim,lim],[-lim,lim],"k--")
        ax.set(xlim=(-lim,lim),ylim=(-lim,lim),aspect="equal",xlabel="Simulated PP2 - PP1 (ms)",ylabel="Predicted PP2 - PP1 (ms)")
        savefig(fig,path/"report_pp_selection.png")
        matches=sum(r["oracle_pp"]==r["predicted_pp"] for r in pairs)
        doc += ["","## PP選択",f"一致 {matches}/{len(pairs)}、平均regret {st.mean(float(r['regret_ms']) for r in pairs):.3f} ms。","![PP選択](report_pp_selection.png)"]
    pairs=read("component_pairs.csv")
    if pairs:
        fig,axs=plt.subplots(1,3,figsize=(12,4),constrained_layout=True)
        for ax,title,actual,pred in zip(axs,("Prefill","Weak queue","KV queue delta"),
               ("sim_prefill_ms","reference_queue_ms","kv_queue_delta_ms"),
               ("pred_prefill_ms","pred_weak_ms","pred_strong_ms")):
            for pp in ("1","2"):
                rr=[r for r in pairs if r["pp"]==pp]
                ax.scatter([float(r[actual]) for r in rr],[float(r[pred]) for r in rr],label=f"PP{pp}")
            v=[float(r[k]) for r in pairs for k in (actual,pred)]
            lo=min(0,min(v)); hi=max(1,max(v)); ax.plot([lo,hi],[lo,hi],"k--")
            ax.set(xlabel="Observed (ms)",ylabel="Predicted (ms)",title=title);ax.legend()
        savefig(fig,path/"report_components.png")
        doc += ["","## 成分別対照実験","![成分別精度](report_components.png)","Weak=十分なKV容量での観測Queue、Strong=KV制約によるQueue増分（直接測定ではない）。"]
    components=read("components.csv")
    if components:
        fig,ax=plt.subplots(figsize=(8,4.5))
        for pp in ("1","2"):
            rr=[r for r in components if r["pp"]==pp and r["clean"].lower()=="true"]
            ax.scatter([int(r["n"]) for r in rr],[float(r["prefill_bias_ms"]) for r in rr],label=f"PP{pp} Prefill")
            ax.scatter([int(r["n"]) for r in rr],[float(r["queue_bias_ms"]) for r in rr],marker="x",label=f"PP{pp} Queue")
        ax.axhline(0,color="gray");ax.set(xlabel="Local concurrency",ylabel="Prediction - simulation (ms)");ax.legend()
        savefig(fig,path/"report_component_bias.png")
        doc += ["","## インスタンス別成分誤差","![成分誤差](report_component_bias.png)"]
    if campaign_id(path)=="smoke02":
        old=resolve_campaign("gh200cal01",path.parent)/"evaluation_smoke02.json"
        if old.exists():
            rr=load(old)["rows"]
            fitplot([dict(pp=r["pp"],sim=r["sim_ms"],pred=r["original_ms"],clean=r["status"]=="clean") for r in rr],path/"report_original_accuracy.png")
            doc += ["","## 実機係数のままの精度","![校正前](report_original_accuracy.png)"]

def campaign(path):
    cases=load(path/"cases.json"); coeff,source=coefficient(path)
    rows=[]; fail=[]; details=[]
    for c in cases:
        folder=path/c["case_id"]
        doc=[f"# {c['case_id']}","",*table(c),"",f"係数: {source}",""]
        try:
            groups=read_multi(c,folder) if "instance_count" in c else [read_case(c,folder)]
            ev=(folder/"run.log").read_text().count("Eviction of the request")
            raw=[r for g in groups for r in g]
            clean=not ev and not any(int(r["preempt_count"]) or int(r["swap_out_count"]) for r in raw)
            pairs=[]
            for g in groups:
                kw={} if coeff is None else dict(alpha=coeff["alpha"],gamma=coeff["gamma"][str(c["pp"])])
                p=predict_burst(pp=c["pp"],batch_tokens=c["batch_tokens"],kv_tokens=c["effective_k"],
                                input_tokens=c["input_tokens"],output_tokens=c["output_tokens"],concurrency=len(g),**kw)
                pairs.append((p,g))
            pred=st.mean(v.ttft_ms for p,_ in pairs for v in p)
            sim=st.mean(int(r["TTFT"])/1e6 for r in raw)
            rows.append(dict(pp=c["pp"],pred=pred,sim=sim,clean=clean))
            caseplot(pairs,folder/"report_accuracy.png")
            doc += [f"状態: {'clean' if clean else 'non-clean'}",f"- シミュレーション平均: {sim:.3f} ms",
                    f"- 予測平均: {pred:.3f} ms",f"- Bias: {pred-sim:+.3f} ms","",
                    "![精度・成分](report_accuracy.png)","",
                    "順位は各インスタンス内の昇順分布であり、同じリクエストIDの対応ではない。観測Queueingは弱・強の合計。"]
            details.append(f"| [{c['case_id']}]({c['case_id']}/README.md) | {c['pp']} | {c['concurrency']} | {sim:.3f} | {pred:.3f} | {pred-sim:+.3f} | {'clean' if clean else 'non-clean'} |")
        except (OSError,ValueError,KeyError,TypeError,IndexError) as e:
            fail.append((c["case_id"],str(e)))
            doc += ["状態: 分析不可",f"`{e}`"]
        (folder/"README.md").write_text("\n".join(doc)+"\n",encoding="utf-8")
    doc=[f"# {path.name}：{NAMES.get(campaign_id(path),'Phase 1実験')}","",
         f"係数: {source}","",
         "GH200 / Llama-3.1-8B-Instruct / BF16 / TP1。等長・同時到着、prefix cache・CPU swapなし。ケース固有の条件は下表・各README参照。",
         f"計画 {len(cases)}、分析可能 {len(rows)}、clean {sum(r['clean'] for r in rows)}、分析不可 {len(fail)}。",""]
    doc += ["## 条件範囲","| 項目 | 値 |","|---|---|"]
    for k in ("pp","gpu_count","instance_count","batch_tokens","input_tokens","output_tokens","concurrency","effective_k","category"):
        values=sorted({str(x[k]) for x in cases if k in x})
        if values: doc.append("| {} | {} |".format(k, ", ".join(values)))
    doc += [""]
    if coeff:
        doc += [f"alpha={coeff['alpha']}、gamma={coeff['gamma']} (ms/token)",""]
    if rows:
        fitplot(rows,path/"report_accuracy.png")
        doc += ["![ケース平均の予測精度](report_accuracy.png)","","## Cleanケースの精度",
                "| PP | n | MAE (ms) | RMSE (ms) | Bias (ms) | R² |","|---|---:|---:|---:|---:|---:|"]
        for p in (1,2):
            rr=[r for r in rows if r["pp"]==p and r["clean"]]
            if rr:
                n,mae,rmse,bias,r2=metrics(rr)
                doc.append(f"| {p} | {n} | {mae:.3f} | {rmse:.3f} | {bias:+.3f} | {r2:.4f} |" if r2 is not None else f"| {p} | {n} | {mae:.3f} | {rmse:.3f} | {bias:+.3f} | N/A |")
    doc += ["","## ケース別条件・結果","| ケース | PP | C | Sim (ms) | Pred (ms) | Bias (ms) | 状態 |","|---|---:|---:|---:|---:|---:|---|",*details]
    if fail:
        doc += ["","## 分析不可（除外せず記録）",*[f"- [{k}]({k}/README.md): {v}" for k,v in fail]]
    special(path,doc)
    (path/"README.md").write_text("\n".join(doc)+"\n",encoding="utf-8")
    print(f"{path.name}: {len(rows)}/{len(cases)} analyzed, {len(fail)} unavailable")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("campaign",nargs="*",help="Default: all existing campaigns")
    a=p.parse_args()
    if any(not x or not all(ch.isalnum() or ch in "-_" for ch in x) for x in a.campaign):
        p.error("Invalid campaign name")
    paths=[resolve_campaign(x) for x in a.campaign] if a.campaign else sorted(x.parent for x in ROOT.glob("*/cases.json"))
    for path in paths:
        if (path/"prefill_diagnostic.json").exists():
            from prefill_diagnostic import analyze
            analyze(path)
        else:
            campaign(path)
if __name__=="__main__":
    main()
