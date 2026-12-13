"""Plot clean-candidate prediction accuracy from an existing analysis CSV."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr


def plot(folder, rows, category):
    folder.mkdir(parents=True, exist_ok=True)
    observed = np.array([float(r["obs_ttft_ms"]) for r in rows])
    predicted = np.array([float(r["pred_ttft_ms"]) for r in rows])
    trials = defaultdict(list)
    for row in rows:
        trials[int(row["trial"])].append(row)
    correlations = []
    for trial, group in sorted(trials.items()):
        obs = [float(r["obs_ttft_ms"]) for r in group]
        pred = [float(r["pred_ttft_ms"]) for r in group]
        if len(group) >= 2 and len(set(obs)) > 1 and len(set(pred)) > 1:
            correlations.append((trial, float(spearmanr(obs, pred).statistic)))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), constrained_layout=True)
    axes[0].scatter(observed, predicted, s=25, alpha=.7, color="#31866f", label="Clean candidates")
    limit = max(1, observed.max(), predicted.max())
    axes[0].plot([0, limit], [0, limit], "k:", lw=1)
    axes[0].set(xlabel="Observed TTFT (ms)", ylabel="Predicted TTFT (ms)")
    axes[0].legend(frameon=False)
    axes[1].scatter([t for t, _ in correlations], [v for _, v in correlations], color="#31866f")
    axes[1].set(xlabel="Trial ID (clean candidates only)",
                ylabel="Spearman rank correlation", ylim=(-1.05, 1.05))
    for ax in axes:
        ax.set_facecolor("white")
        ax.set_axisbelow(True)
        ax.grid(color="#d9d2c8", linewidth=.8)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"{category} | clean candidates: n={len(rows)}")
    for extension in ("png", "pdf"):
        fig.savefig(folder / f"prediction_accuracy.{extension}", dpi=180,
                    bbox_inches="tight", facecolor="white")
    plt.close(fig)
    error = predicted - observed
    metrics = dict(n_candidates=len(rows), n_trials=len(trials),
                   n_defined_correlations=len(correlations),
                   mae_ms=float(np.mean(np.abs(error))),
                   rmse_ms=float(np.sqrt(np.mean(error ** 2))),
                   bias_ms=float(np.mean(error)),
                   correlation_population="Clean candidates within each trial; not the original eight-candidate set")
    (folder / "prediction_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"{folder}: {len(rows)} clean candidates")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis", type=Path)
    args = parser.parse_args()
    with (args.analysis / "candidates.csv").open(newline="") as stream:
        rows = [r for r in csv.DictReader(stream)
                if r["status"] == "complete" and r["clean"].lower() == "true"]
    if not rows:
        raise ValueError("No complete clean candidates")
    root = args.analysis / "figures"
    plot(root / "clean", rows, "All categories")
    for category in sorted({r["category"] for r in rows}):
        plot(root / f"clean_{category}", [r for r in rows if r["category"] == category], category)


if __name__ == "__main__":
    main()
