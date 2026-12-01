from pathlib import Path
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
with (ROOT/"by_seed.csv").open() as f:
    rows=list(csv.DictReader(f))
assert len(rows)==54
plt.rcParams.update({"font.family":"serif","font.size":9,"pdf.fonttype":42,
                     "axes.labelsize":9,"xtick.labelsize":8,"ytick.labelsize":8,"legend.fontsize":8})
methods=["local_only","redirect_cold","kv_redirect_only","pp_only","redirect_cold_pp","kv_redirect_pp"]
labels=["Local only","Recompute","KV migration","Local + PP","Recompute + PP","Proposed"]
colors=["#666666","#D55E00","#0072B2"]*2
markers=["o","s","^","D","v","P"]
fig,axs=plt.subplots(1,2,figsize=(7.05,2.65),sharey=True)
for ax,axis,vals,b,lab in zip(axs,["wan_gbps","pp_gbps"],[[1,5,10.7,25,100],[10,25,50,128,200]],[10.7,128],["(a) Inter-region bandwidth (Gbps)","(b) Intra-region PP bandwidth (Gbps)"]):
    for j,m in enumerate(methods):
        rr=sorted([r for r in rows if r["method"]==m and (r["case"]=="baseline" or r["case"].startswith(axis+"_"))],key=lambda r:float(r[axis]))
        ax.plot([float(r[axis]) for r in rr],[float(r["mean_ttft_ms"]) for r in rr],color=colors[j],marker=markers[j],linestyle="--" if j<3 else "-",lw=2 if j==5 else 1.15,ms=4.5 if j==5 else 3.6,label=labels[j],zorder=5 if j==5 else 3)
    ax.set_xscale("log")
    ax.set_xticks(vals,[str(v) for v in vals])
    ax.minorticks_off()
    ax.set_xlabel(lab)
    ax.axvline(b,color="0.65",ls=":",lw=.9)
    ax.grid(axis="y",color=".88",lw=.6)
    ax.set_ylim(0,2700)
axs[0].set_ylabel("Mean TTFT (ms)")
handles,labels=axs[0].get_legend_handles_labels()
fig.legend(handles,labels,loc="upper center",ncol=3,frameon=False,columnspacing=1.5,handlelength=2.2,bbox_to_anchor=(.5,1))
fig.subplots_adjust(top=.76,bottom=.19,left=.09,right=.985,wspace=.12)
for ext in ["pdf","png"]:
    fig.savefig(ROOT/f"network_sensitivity.{ext}",dpi=300,bbox_inches="tight",pad_inches=.04)
