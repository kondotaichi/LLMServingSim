import sys
import csv
import json
from pathlib import Path
from collections import Counter

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

base = Path("experiments/2026-12-matching-system")
phase = base / "phase1-validation"
root = phase / "results"

sys.path.insert(0, str(base / "model"))
sys.path.insert(0, str(phase / "scripts"))

from campaign_paths import resolve_campaign
from smoke import read_case
from multi import read_multi
from components import clean
from ideal import trace_counts
from ttft_capacity import predict_capacity_prefill
from prefill_diagnostic import nominal

campaigns = [
    "smoke02",
    "gh200held01",
    "gh200multi01",
    "gh200skew01",
    "gh200comp01",
    "gh200prefill01",
    "gh200boundary01",
    "gh200ideal01",
    "gh200axes01",
]

coeff = json.loads(
    (resolve_campaign("gh200cal01") / "coefficients.json").read_text()
)

components = ["Prefill", "Weak Queueing", "Strong Queueing", "TTFT"]

records = []
seen = set()
repeated = []
skipped = []

# Prefer recent experiments with splitting traces.
for campaign in reversed(campaigns):
    path = resolve_campaign(campaign)
    manifest = path / "cases.json"

    if not manifest.exists():
        print("Missing:", campaign)
        continue

    cases = json.loads(manifest.read_text())
    print("Reading:", campaign, len(cases))

    for c in cases:
        folder = path / c["case_id"]

        try:
            P = c["pp"]
            B = c["batch_tokens"]
            L = c["input_tokens"]
            O = c["output_tokens"]
            K = c["effective_k"]

            if c.get("instance_count", 1) > 1:
                groups = read_multi(c, folder)
            else:
                groups = [read_case(c, folder)]

            raw = [r for g in groups for r in g]

            if not clean(raw, folder):
                raise ValueError("Nonclean")

            if B % L:
                raise ValueError("Outside model: B not divisible by L")

            log = (folder / "run.log").read_text()
            split = trace_counts(log, raw, L)

            status = (
                "unknown" if split is None
                else "split" if split > 0
                else "unsplit"
            )

            if status == "split":
                raise ValueError("Prefill split")

            cluster = json.loads(
                (folder / "cluster.json").read_text()
            )

            signature = (
                P, B, L, O, K,
                tuple(sorted(len(g) for g in groups)),
                cluster.get("link_bw"),
                cluster.get("link_latency"),
            )

            if signature in seen:
                repeated.append((campaign, c["case_id"]))
                continue

            local = {name: [] for name in components}

            for group in groups:
                C = len(group)
                H = B // L
                M = K // (L + O)

                if M == 0:
                    raise ValueError("No KV slot")

                if O == 1:
                    if K < C * ((L + O + 15) // 16) * 16:
                        raise ValueError("Insufficient KV for O=1")

                    predictions = [
                        (a, w, 0.0)
                        for a, w in nominal(
                            dict(c, concurrency=C),
                            coeff["alpha"]
                        )
                    ]
                else:
                    predictions = [
                        (v.prefill_ms, v.weak_ms, v.strong_ms)
                        for v in predict_capacity_prefill(
                            pp=P,
                            batch_tokens=B,
                            kv_tokens=K,
                            input_tokens=L,
                            output_tokens=O,
                            concurrency=C,
                            alpha=coeff["alpha"],
                            gamma=coeff["gamma"][str(P)],
                        )
                    ]

                observed_prefill = [
                    int(r["prefill_service_ns"]) / 1e6
                    for r in group
                ]
                observed_queue = [
                    int(r["queueing_before_ttft_ns"]) / 1e6
                    for r in group
                ]
                observed_ttft = [
                    int(r["TTFT"]) / 1e6
                    for r in group
                ]

                pairs = {
                    "Prefill": (
                        observed_prefill,
                        [v[0] for v in predictions]
                    ),
                    "TTFT": (
                        observed_ttft,
                        [sum(v) for v in predictions]
                    ),
                }

                if C > H and C <= M:
                    pairs["Weak Queueing"] = (
                        observed_queue,
                        [v[1] for v in predictions]
                    )

                if C > M and C <= H:
                    pairs["Strong Queueing"] = (
                        observed_queue,
                        [v[2] for v in predictions]
                    )

                for name, (obs, pred) in pairs.items():
                    local[name].extend(
                        zip(sorted(obs), sorted(pred))
                    )

            seen.add(signature)

            for name, pairs in local.items():
                if not pairs:
                    continue

                x, y = zip(*pairs)

                records.append(dict(
                    campaign=campaign,
                    case_id=c["case_id"],
                    component=name,
                    pp=P,
                    status=status,
                    n=len(pairs),
                    observed=float(np.mean(x)),
                    predicted=float(np.mean(y)),
                    pairs=pairs,
                ))

        except Exception as e:
            skipped.append(
                (campaign, c["case_id"], str(e))
            )

out = root / "12-phase1-summary"
out.mkdir(exist_ok=True)

def metrics(x, y):
    x = np.asarray(x)
    y = np.asarray(y)
    err = y - x
    den = np.sum((x - x.mean()) ** 2)

    return dict(
        n=len(x),
        mae_ms=float(np.mean(np.abs(err))),
        rmse_ms=float(np.sqrt(np.mean(err ** 2))),
        bias_ms=float(np.mean(err)),
        r2=float(1 - np.sum(err ** 2) / den) if den > 0 else None
    )

all_metrics = []

for mode in ["case_mean", "request_rank"]:
    fig, axes = plt.subplots(
        2, 2, figsize=(11, 10)
    )

    for ax, name in zip(axes.flat, components):
        rr = [r for r in records if r["component"] == name]

        def get_points(subset):
            if mode == "case_mean":
                return [
                    (r["observed"], r["predicted"])
                    for r in subset
                ]
            return [
                pair for r in subset
                for pair in r["pairs"]
            ]

        points = get_points(rr)
        limit = max([1] + [max(p) for p in points]) * 1.08

        ax.plot(
            [0, limit], [0, limit],
            "k--", linewidth=1
        )

        for pp, color, marker in [
            (1, "tab:blue", "o"),
            (2, "tab:orange", "^"),
        ]:
            for status in ["unknown", "unsplit"]:
                subset = [
                    r for r in rr
                    if r["pp"] == pp and r["status"] == status
                ]

                pts = get_points(subset)
                if not pts:
                    continue

                x, y = zip(*pts)
                m = metrics(x, y)

                r2 = m["r2"]
                r2_text = f"{r2:.3f}" if r2 is not None else "N/A"

                all_metrics.append(dict(
                    mode=mode,
                    component=name,
                    pp=pp,
                    status=status,
                    cases=len(subset),
                    **m
                ))

                ax.scatter(
                    x, y,
                    edgecolors=color,
                    facecolors=color if status == "unsplit" else "none",
                    marker=marker,
                    s=38,
                    alpha=0.75,
                    label=(
                        f"PP{pp} {status}: n={m['n']}\n"
                        f"MAE={m['mae_ms']:.2f}, R²={r2_text}"
                    )
                )

        ax.set_title(name, fontsize=15)
        ax.set_xlabel("Simulator (ms)")
        ax.set_ylabel("Predicted (ms)")
        ax.set_xlim(0, limit)
        ax.set_ylim(0, limit)
        ax.set_aspect("equal")
        ax.grid(alpha=0.2)

        if rr:
            ax.legend(loc="upper left", fontsize=8)

    fig.suptitle(
        "Phase 1: TTFT Model Validation\n"
        + ("Case means" if mode == "case_mean" else "Request-rank distributions"),
        fontsize=16
    )

    fig.tight_layout(rect=(0, 0.04, 1, 0.94))

    fig.text(
        0.5, 0.015,
        "Filled: verified unsplit / Open: splitting unknown",
        ha="center", fontsize=10
    )

    for ext in ["png", "pdf"]:
        target = out / f"report_{mode}.{ext}"
        fig.savefig(target, dpi=300, bbox_inches="tight")
        print("Saved:", target)

    plt.close(fig)

with (out / "metrics.csv").open("w") as f:
    if all_metrics:
        w = csv.DictWriter(f, fieldnames=list(all_metrics[0]))
        w.writeheader()
        w.writerows(all_metrics)

with (out / "comparison.csv").open("w") as f:
    flat = [
        {k: v for k, v in r.items() if k != "pairs"}
        for r in records
    ]
    if flat:
        w = csv.DictWriter(f, fieldnames=list(flat[0]))
        w.writeheader()
        w.writerows(flat)

(out / "exclusions.json").write_text(
    json.dumps(dict(skipped=skipped, repeated=repeated), indent=2)
)

print("\n=== Unique accepted cases ===")
print(len(seen))

print("\n=== Excluded reasons ===")
print(Counter(r[2] for r in skipped))

print("\n=== Repeated conditions ===")
print(len(repeated))

print("\n=== Metrics ===")
print(json.dumps(all_metrics, indent=2))