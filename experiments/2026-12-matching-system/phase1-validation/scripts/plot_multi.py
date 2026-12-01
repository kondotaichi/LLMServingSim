"""Plot clean case means and PP selection from multi/skew analysis."""
from campaign_paths import resolve_campaign, campaign_id
import argparse
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("campaign")
    a=p.parse_args()
    if not a.campaign or not all(c.isalnum() or c in "-_" for c in a.campaign):
        p.error("Invalid campaign label")
    out=resolve_campaign(a.campaign)/"analysis"
    rows=[r for r in read(out/"comparison.csv") if r["status"]=="clean"]
    metrics=json.loads((out/"metrics.json").read_text())
    pairs=read(out/"pp_pairs.csv")
    if len(pairs)!=metrics["pp_selection"]["n"] or len(rows)!=metrics["completed"]-len(metrics["nonclean"]):
        raise ValueError("Stale or incomplete analysis files")
    fig,axes=plt.subplots(1,2,figsize=(10,4.8),layout="constrained")
    lim=max(float(r[k]) for r in rows for k in ("sim_ms","calibrated_ms"))*1.05
    for pp,ax in zip(("1","2"),axes):
        for g,marker in (("2","o"),("4","s"),("8","^")):
            rr=[r for r in rows if r["pp"]==pp and r["gpu_count"]==g]
            if rr:
                ax.scatter([float(r["sim_ms"]) for r in rr],[float(r["calibrated_ms"]) for r in rr],marker=marker,label=f"{g} GPUs",alpha=.8)
        ax.plot([0,lim],[0,lim],"k--",lw=1)
        met=metrics["metrics"][pp]
        ax.set(xlim=(0,lim),ylim=(0,lim),aspect="equal",xlabel="Simulated mean TTFT (ms)",ylabel="Predicted mean TTFT (ms)",title=f"PP={pp} | n={met['n']}, MAE={met['mae_ms']:.2f} ms")
        ax.legend()
    fig.savefig(out/"predicted_vs_simulated.png",dpi=220)
    plt.close(fig)
    counts={k:{str(pp):sum(int(r[k])==pp for r in pairs) for pp in (1,2)} for k in ("oracle_pp","predicted_pp")}
    fig,ax=plt.subplots(figsize=(6,5),layout="constrained")
    x=[float(r["sim_delta_ms"]) for r in pairs]
    y=[float(r["predicted_delta_ms"]) for r in pairs]
    lim=max(.001,max(map(abs,x+y)))*1.08
    ax.scatter(x,y,alpha=.8)
    ax.axhline(0,color="gray",lw=.8)
    ax.axvline(0,color="gray",lw=.8)
    ax.plot([-lim,lim],[-lim,lim],"k--",lw=1)
    ax.set(xlim=(-lim,lim),ylim=(-lim,lim),aspect="equal",xlabel="Simulated PP2 - PP1 (ms)",ylabel="Predicted PP2 - PP1 (ms)",title="PP choice (negative = PP2 faster)")
    fig.savefig(out/"pp_selection.png",dpi=220)
    plt.close(fig)
    print(json.dumps(counts,indent=2))

if __name__=="__main__":
    main()
