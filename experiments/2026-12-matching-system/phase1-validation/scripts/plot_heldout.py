"""Plot actually observed held-out burst means; never reconstruct from metrics."""
from campaign_paths import resolve_campaign, campaign_id
import argparse
import csv
import json
from pathlib import Path
import matplotlib.pyplot as plt

p=argparse.ArgumentParser(description=__doc__)
p.add_argument("campaign")
a=p.parse_args()
if not a.campaign or not all(c.isalnum() or c in "-_" for c in a.campaign):
    p.error("Invalid campaign name")
root=Path(__file__).resolve().parents[1]
analysis=resolve_campaign(a.campaign)/"analysis"
with (analysis/"comparison.csv").open() as f:
    rows=list(csv.DictReader(f))
metrics=json.loads((analysis/"metrics.json").read_text())
if len(rows)!=metrics["completed"]:
    raise ValueError("CSV and metrics counts differ")
clean=[r for r in rows if r["status"]=="clean"]
if not clean:
    raise ValueError("No clean cases")
colors={"none":"#31866f","weak":"#e79b37","strong":"#865bd6","both":"#c74b3a"}
limit=max(max(float(r["sim_ms"]),float(r["calibrated_ms"])) for r in clean)*1.1
fig,axes=plt.subplots(1,2,figsize=(9.2,4.6),layout="constrained")
for ax,pp in zip(axes,(1,2)):
    selected=[r for r in clean if int(r["pp"])==pp]
    m=metrics["metrics"][str(pp)]["clean"]
    if len(selected)!=m["n"]:
        raise ValueError("Clean count mismatch")
    ax.plot([0,limit],[0,limit],"--",color="#8a8178",lw=1.2)
    for cat,color in colors.items():
        data=[r for r in selected if r["category"]==cat]
        ax.scatter([float(r["sim_ms"]) for r in data],
                   [float(r["calibrated_ms"]) for r in data],
                   label=cat,color=color,s=45,edgecolors="white",linewidths=.5,zorder=3)
    ax.set(xlim=(0,limit),ylim=(0,limit),aspect="equal",title=f"PP={pp}",
           xlabel="Simulated mean TTFT (ms)",ylabel="Predicted mean TTFT (ms)")
    r2="NA" if m.get("r2") is None else f"{m['r2']:.4f}"
    ax.text(.04,.96,f"$R^2$ = {r2}\nMAE = {m['mae_ms']:.2f} ms\nn = {m['n']} cases",
            transform=ax.transAxes,va="top",fontsize=10)
    ax.grid(color="#d9d2c8",linewidth=.8)
    ax.set_axisbelow(True)
    for spine in ("top","right"):
        ax.spines[spine].set_visible(False)
    ax.legend(loc="lower right",frameon=False,fontsize=9)
fig.suptitle("GH200: held-out TTFT prediction (fixed coefficients)")
out=root/"figures"/f"{a.campaign}_fit.png"
out.parent.mkdir(exist_ok=True)
fig.savefig(out,dpi=180,bbox_inches="tight",facecolor="white")
print(out)
