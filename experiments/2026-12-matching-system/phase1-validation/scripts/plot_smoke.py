"""Reproduce the exploratory eight-case calibrated TTFT comparison."""
import csv
from pathlib import Path
import matplotlib.pyplot as plt

folder = Path(__file__).resolve().parents[1] / "figures"
with (folder / "smoke02_calibrated.csv").open() as f:
    rows = list(csv.DictReader(f))
fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.4), layout="constrained")
for ax, pp, color in zip(axes, (1, 2), ("#2f5f9f", "#31866f")):
    data = [r for r in rows if int(r["pp"]) == pp]
    x = [float(r["sim_ms"]) for r in data]
    y = [float(r["calibrated_ms"]) for r in data]
    errors = [b-a for a,b in zip(x,y)]
    sst = sum((a-sum(x)/len(x))**2 for a in x)
    r2 = 1-sum(e*e for e in errors)/sst
    mae = sum(abs(e) for e in errors)/len(errors)
    ax.plot([0, 400], [0, 400], "--", color="#8a8178", lw=1.3, label="Ideal")
    ax.scatter(x, y, color=color, s=49, edgecolors="white", linewidths=.6, zorder=3)
    for r,a,b in zip(data,x,y):
        ax.annotate(r["case_id"].split("_",1)[1], (a,b), xytext=(5,-10),
                    textcoords="offset points", fontsize=9)
    ax.set(xlim=(0,400), ylim=(0,400), aspect="equal",
           xlabel="Simulated mean TTFT (ms)", ylabel="Predicted mean TTFT (ms)",
           title=f"PP={pp}")
    ax.text(.04,.95, f"$R^2$ = {r2:.4f}\nMAE = {mae:.2f} ms\nn = 4 cases",
            transform=ax.transAxes, va="top", fontsize=10)
    ax.grid(color="#d9d2c8", linewidth=.8)
    ax.set_axisbelow(True)
    for spine in ("top","right"):
        ax.spines[spine].set_visible(False)
fig.suptitle("GH200: independently calibrated TTFT model (exploratory smoke test)", fontsize=13)
fig.savefig(folder / "smoke02_calibrated_fit.png", dpi=180, bbox_inches="tight", facecolor="white")
