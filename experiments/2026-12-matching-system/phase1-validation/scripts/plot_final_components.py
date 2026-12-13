from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path("experiments/2026-12-matching-system/phase1-validation/results")

with (root / "12-phase1-summary/comparison.csv").open() as f:
    rows = list(csv.DictReader(f))

fig, axs = plt.subplots(1, 3, figsize=(15, 6))

for ax, name in zip(axs, [
    "Prefill", "Weak Queueing", "Strong Queueing"
]):
    data = [r for r in rows if r["component"] == name]
    lim = max(float(r[k]) for r in data
              for k in ["observed", "predicted"]) * 1.08

    ax.plot([0, lim], [0, lim], "k--", lw=1)

    for pp, color, marker in [
        ("1", "tab:blue", "o"),
        ("2", "tab:orange", "^")
    ]:
        rr = [r for r in data if r["pp"] == pp]

        if not rr:
            continue

        x = np.array([float(r["observed"]) for r in rr])
        y = np.array([float(r["predicted"]) for r in rr])

        mae = np.mean(abs(y-x))
        den = np.sum((x-x.mean())**2)
        r2 = 1-np.sum((y-x)**2)/den if den else np.nan

        ax.scatter(
            x, y,
            marker=marker,
            s=42,
            color=color,
            alpha=0.8,
            label=f"PP{pp}: n={len(x)}\n"
                  f"MAE={mae:.2f} ms, R²={r2:.3f}"
        )

    ax.set_title(name, fontsize=16)
    ax.set_xlabel("Simulator (ms)", fontsize=12)
    ax.set_ylabel("Predicted (ms)", fontsize=12)
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_aspect("equal")
    ax.grid(alpha=0.2)
    ax.legend(
        fontsize=18,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.12),
        ncol=1,
        borderaxespad=0,
    )

fig.tight_layout(rect=(0, 0, 1, 0.78))

out = root / "gh200axes01/figures"
for ext in ("pdf", "png"):
    fig.savefig(out / f"report_components.{ext}",
                dpi=300, bbox_inches="tight")
    print(f"Updated: {out}/report_components.{ext}")
