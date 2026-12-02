from pathlib import Path
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
rows=list(csv.DictReader((ROOT/"by_seed.csv").open()))
methods=["local_only","redirect_cold","kv_redirect_only","pp_only","redirect_cold_pp","kv_redirect_pp"]
labels=["Local only","Recompute","KV migration","Local + PP","Recompute + PP","Proposed"]
colors=["#666666","#D55E00","#0072B2"]*2
markers=["o","s","^","D","v","P"]
plt.rcParams.update({"font.family":"serif","font.size":9,"pdf.fonttype":42,"legend.fontsize":8})
fig,axs=plt.subplots(1,2,figsize=(7.05,2.75))
for ax,metric,ylab,tag in zip(axs,["mean_ttft_ms","mean_capacity_wait_ms"],["Mean TTFT (ms)","Mean VRAM waiting time (ms)"],["(a)","(b)"]):
    for j,m in enumerate(methods):
        rr=sorted([r for r in rows if r["method"]==m],key=lambda r:int(r["ran_percent"]))
        ax.plot([int(r["ran_percent"]) for r in rr],[float(r[metric]) for r in rr],color=colors[j],marker=markers[j],ls="--" if j<3 else "-",lw=2 if j==5 else 1.1,ms=4.5 if j==5 else 3.5,label=labels[j],zorder=5 if j==5 else 3)
    ax.set_xticks([50,60,70,75,80]); ax.set_xlabel(tag+" RAN VRAM reservation (%)")
    ax.set_ylabel(ylab); ax.grid(axis="y",alpha=.25); ax.axvline(75,color="gray",ls=":",lw=.9); ax.set_ylim(bottom=0)
h,l=axs[0].get_legend_handles_labels()
fig.legend(h,l,loc="upper center",ncol=3,frameon=False,bbox_to_anchor=(.5,1))
fig.subplots_adjust(top=.75,bottom=.19,left=.10,right=.98,wspace=.37)
for ext in ("pdf","png"): fig.savefig(ROOT/f"vram_sensitivity.{ext}",dpi=300,bbox_inches="tight",pad_inches=.04)
