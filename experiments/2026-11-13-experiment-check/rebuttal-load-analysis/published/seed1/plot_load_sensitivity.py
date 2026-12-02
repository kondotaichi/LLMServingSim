import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
rows=list(csv.DictReader((ROOT/"by_seed.csv").open()))
assert len(rows)==18
cases=["baseline","peak3_ai70_30","peak6_ai50_50"]
methods=["local_only","redirect_cold","kv_redirect_only","pp_only","redirect_cold_pp","kv_redirect_pp"]
labels=["Local only","Recompute","KV migration","Local + PP","Recompute + PP","Proposed"]
colors=["#777777","#D55E00","#0072B2"]*2
plt.rcParams.update({"font.family":"serif","font.size":9,"pdf.fonttype":42,"legend.fontsize":8})
fig,axs=plt.subplots(1,2,figsize=(7.05,2.8))
for ax,metric,ylab,tag in zip(axs,["mean_ttft_ms","mean_capacity_wait_ms"],["Mean TTFT (ms)","Mean VRAM waiting time (ms)"],["(a)","(b)"]):
    for j,m in enumerate(methods):
        vals=[float(next(r[metric] for r in rows if r["case"]==c and r["method"]==m)) for c in cases]
        ax.bar([i+(j-2.5)*.13 for i in range(3)],vals,width=.13,color=colors[j],edgecolor="black",linewidth=.4,hatch="//" if j<3 else "",label=labels[j])
    ax.set_xticks(range(3),["6x / 70:30","3x / 70:30","6x / 50:50"])
    ax.set_xlabel(tag+" Arrival load / regional demand")
    ax.set_ylabel(ylab);ax.grid(axis="y",alpha=.2);ax.set_axisbelow(True)
h,l=axs[0].get_legend_handles_labels()
fig.legend(h,l,loc="upper center",ncol=3,frameon=False,bbox_to_anchor=(.5,1))
fig.subplots_adjust(top=.75,bottom=.19,left=.10,right=.98,wspace=.37)
for ext in ("pdf","png"): fig.savefig(ROOT/f"load_sensitivity.{ext}",dpi=300,bbox_inches="tight",pad_inches=.04)
