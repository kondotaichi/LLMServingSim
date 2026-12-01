#!/usr/bin/env python3
"""Single-column discussion figure from completed, seed-matched summaries."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
BASE = HERE.parent
STEP08 = BASE / "STEP_08_FP8_EVALUATION"
METHODS = ("local_only", "pp_only", "kv_redirect_only", "kv_redirect_pp")
NORMAL_VRAM = 23.89425
LOW_VRAM = 19.43


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def pick(rows, path, method, seed, vram, precision=None):
    selected = [
        r for r in rows
        if r["method"] == method
        and r.get("seed", r.get("group")) == f"seed{seed}"
        and (precision is None or r.get("precision") == precision)
    ]
    if len(selected) != 1:
        raise ValueError(f"Expected exactly one row for {method}, seed{seed}, {precision}: {path}")
    r = selected[0]
    if int(r["requests"]) != 600:
        raise ValueError(f"Expected 600 requests: {path}, {method}")
    if abs(float(r["gpu_limit_bytes"]) / 1024**3 - vram) > 1e-5:
        raise ValueError(f"Unexpected VRAM budget: {path}, {method}")
    if precision is not None and float(r["vram_gib"]) != vram:
        raise ValueError(f"Unexpected FP8 experiment VRAM: {path}, {method}")
    total = float(r["ttft_mean_ms"])
    wait = float(r["router_wait_mean_ms"])
    if not all(math.isfinite(x) for x in (total, wait)) or not 0 <= wait <= total:
        raise ValueError(f"Invalid TTFT accounting: {path}, {method}")
    if "ttft_after_router_mean_ms" in r and not math.isclose(
        total - wait, float(r["ttft_after_router_mean_ms"]), abs_tol=1e-6
    ):
        raise ValueError(f"TTFT breakdown mismatch: {path}, {method}")
    return {
        "method": method, "seed": seed, "vram_gib": vram,
        "precision": precision or "q0", "ttft_mean_ms": total,
        "router_wait_mean_ms": wait, "remaining_ttft_ms": total - wait,
        "source": str(path.resolve()),
    }


def check_precision_provenance(high, low):
    hp = json.loads((high.parent / "provenance.json").read_text())
    lp = json.loads((low.parent / "provenance.json").read_text())
    if hp["input_hashes"] != lp["input_hashes"]:
        raise ValueError("The FP8 memory-budget comparison uses different inputs")
    for k, v in lp["profile_hashes"].items():
        if hp["profile_hashes"].get(k) != v:
            raise ValueError(f"FP8 profile differs between budgets: {k}")
    # A documentation or plot-only commit may change HEAD. Report versions
    # rather than pretending that different commits are identical.
    if hp["code_submodules"] != lp["code_submodules"]:
        print("NOTE: FP8 runs have different recorded code/submodule provenance; "
              "verify simulator code equality before publication.")


def collect(cpu_prefix, cpu_swap, fp8_high, fp8_low, seed):
    check_precision_provenance(fp8_high, fp8_low)
    groups = []
    for path, vram, title, precision, methods in [
        (cpu_prefix, NORMAL_VRAM, "BF16: strict admission", None,
         [("local_gpu_seed", "Local"), ("local_cpu_seed", "CPU prefix")]),
        (cpu_swap, NORMAL_VRAM, "BF16: relaxed admission (1.5x)", None,
         [("local_relaxed_recompute", "Recompute"), ("local_relaxed_swap", "Active swap")]),
        (fp8_high, NORMAL_VRAM, "BF16: proposed reference", "q0",
         [("kv_redirect_pp", "KV move + PP")]),
        (fp8_high, NORMAL_VRAM, "FP8 KV: 23.89 GiB/GPU", "q1",
         [("local_only", "Local"), ("kv_redirect_only", "KV move"),
          ("kv_redirect_pp", "KV move + PP")]),
        (fp8_low, LOW_VRAM, "FP8 KV: 19.43 GiB/GPU", "q1",
         [("local_only", "Local"), ("kv_redirect_only", "KV move"),
          ("kv_redirect_pp", "KV move + PP")]),
    ]:
        rows = read_csv(path)
        group = []
        for method, label in methods:
            r = pick(rows, path, method, seed, vram, precision)
            r.update(group=title, label=label)
            group.append(r)
        groups.append((title, group))
    return groups


def plot(groups, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 7.4,
        "text.color": "#262421", "axes.labelcolor": "#262421",
        "xtick.color": "#262421", "ytick.color": "#262421",
        "pdf.fonttype": 42,
    })
    fig, ax = plt.subplots(figsize=(3.42, 3.65), facecolor="white")
    ax.set_facecolor("white")
    rows = [r for _, group in groups for r in group]
    maximum = max(r["ttft_mean_ms"] for r in rows)
    y = 0
    for title, group in groups:
        ax.text(0, y, title, fontsize=7.1, fontweight="bold", va="center")
        y += .73
        for r in group:
            w, rest = r["router_wait_mean_ms"], r["remaining_ttft_ms"]
            ax.barh(y, w, height=.55, color="#c74b3a", edgecolor="white",
                    linewidth=.45, label="Capacity wait" if y == .73 else None)
            ax.barh(y, rest, left=w, height=.55, color="#8a8178",
                    edgecolor="white", linewidth=.45,
                    label="Remaining TTFT" if y == .73 else None)
            ax.text(-.025 * maximum, y, r["label"], ha="right",
                    va="center", fontsize=7.0, clip_on=False)
            ax.text(w + rest + .018 * maximum, y, f"{w + rest:.0f}",
                    va="center", fontsize=7.0, fontweight="bold")
            y += .82
        y += .21
    ax.set_xlim(0, maximum * 1.20)
    ax.set_ylim(y - .25, -.50)
    ax.set_yticks([])
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    ax.set_xlabel("Mean TTFT (ms)", fontsize=7.6)
    ax.grid(axis="x", color="#d9d2c8", linewidth=.55)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#d9d2c8")
    ax.legend(loc="upper center", bbox_to_anchor=(.30, -.14),
              ncol=2, fontsize=6.5, frameon=False,
              handlelength=1.1, columnspacing=1.0)
    fig.subplots_adjust(left=.31, right=.97, top=.985, bottom=.18)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"discussion_ttft.{ext}", dpi=180,
                    bbox_inches="tight", facecolor="white", pad_inches=.03)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, choices=(1,), default=1,
                   help="STEP04B/C controls were evaluated only for seed1")
    p.add_argument("--cpu-prefix", type=Path, default=BASE /
                   "STEP_04C_CPU_PREFIX_OFFLOAD/results/summary_with_transfer.csv")
    p.add_argument("--cpu-swap", type=Path, default=BASE /
                   "STEP_04B_ACTIVE_KV_SWAP/results/summary_with_transfer.csv")
    selected = hashlib.sha256(",".join((*METHODS, "q1")).encode()).hexdigest()[:12]
    p.add_argument("--fp8-high", type=Path, default=STEP08 /
                   "analysis/vram_23.89425/seeds_1/by_seed.csv")
    p.add_argument("--fp8-low", type=Path, default=STEP08 /
                   f"analysis/vram_19.43/seeds_1/selected_{selected}/by_seed.csv")
    p.add_argument("--out", type=Path, default=HERE / "analysis/discussion_seed1")
    a = p.parse_args()
    groups = collect(a.cpu_prefix, a.cpu_swap, a.fp8_high, a.fp8_low, a.seed)
    a.out.mkdir(parents=True, exist_ok=True)
    rows = [r for _, group in groups for r in group]
    with (a.out / "discussion_ttft.csv").open("w", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    plot(groups, a.out)
    for title, group in groups:
        print(title)
        for r in group:
            print(f"  {r['label']}: {r['ttft_mean_ms']:.2f} ms "
                  f"(capacity wait {r['router_wait_mean_ms']:.2f} ms)")
    print(f"COMPLETE: {a.out}")


if __name__ == "__main__":
    main()
