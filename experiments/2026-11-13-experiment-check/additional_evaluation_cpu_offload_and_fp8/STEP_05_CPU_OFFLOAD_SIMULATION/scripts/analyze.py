#!/usr/bin/env python3
"""Compare completed STEP05 runs without pooling seeds or hiding failed mechanisms."""
import argparse
import ast
import csv
import json
import math
import re
import statistics as st
from pathlib import Path

from run import HERE, MAIN, METHODS, spec
from summarize import quantile, write

COUNTERS = ("preemptions", "swap_outs", "swap_ins", "swap_out_bytes", "swap_in_bytes",
            "recompute_preemptions", "recomputed_tokens", "peak_npu_used_bytes_max",
            "peak_cpu_used_bytes_max", "gpu_hit_tokens", "cpu_hit_tokens",
            "prefill_requested_tokens", "cpu_tier_seeded_tokens", "prefix_load_bytes",
            "prefix_store_bytes", "h2d_bytes", "d2h_bytes", "h2d_transfers",
            "d2h_blocking_transfers", "d2h_async_transfers", "npu_evicted_tokens")
PAIRS = [
    ("local_only", "pp_only"), ("redirect_cold", "redirect_cold_pp"),
    ("kv_redirect_only", "kv_redirect_pp"), ("redirect_cold", "kv_redirect_only"),
    ("redirect_cold_pp", "kv_redirect_pp"), ("local_only", "local_only_swap"),
    ("kv_redirect_pp", "kv_redirect_pp_swap"), ("local_only", "local_cpu_seed"),
    ("local_relaxed_recompute_125", "local_relaxed_swap_125"),
    ("local_relaxed_recompute", "local_relaxed_swap"),
    ("local_only", "local_relaxed_swap_125"), ("local_only", "local_relaxed_swap"),
    ("pp_only", "pp_cpu_seed"), ("pp_relaxed_recompute", "pp_relaxed_swap"),
    ("pp_only", "pp_relaxed_swap"),
] + [(m, "kv_redirect_pp") for m in ("local_only", "local_cpu_seed", "local_only_swap",
    "local_relaxed_swap_125", "local_relaxed_swap", "pp_cpu_seed", "pp_relaxed_swap")]

def metrics(xs, name, slo):
    if not xs or any(not math.isfinite(x) or x < 0 for x in xs):
        raise ValueError(f"Invalid {name} samples")
    return {f"{name}_mean_ms": st.mean(xs), f"{name}_p95_ms": quantile(xs, .95),
            f"{name}_p99_ms": quantile(xs, .99),
            f"{name}_slo_pct": 100*sum(x <= slo for x in xs)/len(xs)}

def read_run(dest, method):
    if (dest/"exit_code.txt").read_text().strip() != "0":
        raise RuntimeError(f"Failed: {dest}")
    with (dest/"requests.csv").open(newline="") as f:
        reqs = list(csv.DictReader(f))
    fingerprint = {r["request id"]: (int(r["input"]), int(r["output"]), r["request_send_time_ns"])
                   for r in reqs}
    if len(reqs) != 600 or len(fingerprint) != 600:
        raise RuntimeError(f"Expected 600 unique requests: {dest}")
    ttfts = [float(r["e2e_ttft_ns"])/1e6 for r in reqs]
    tbts = [float(t)/1e6 for r in reqs for t in ast.literal_eval(r["ITL"])]
    summary = json.loads((dest/"kv_offload.json").read_text())
    totals = summary["totals"]
    cfg = json.loads((dest/"cluster.json").read_text())
    gpu_limit = min(round(i["npu_mem"]["mem_size"]*1024**3)
                    for n in cfg["nodes"] for i in n["instances"])
    cpu_limit = min(round(n["cpu_mem"]["mem_size"]*1024**3) for n in cfg["nodes"])
    if totals["peak_npu_used_bytes_max"] > gpu_limit or totals["peak_cpu_used_bytes_max"] > cpu_limit:
        raise RuntimeError(f"Capacity exceeded: {dest}")
    pp, policy, factor, cpu_seed, swap = spec(method)
    expected = {"kv_transfer_accounting": "physical", "cpu_prefix_tier": cpu_seed,
                "cpu_kv_swap": swap, "nearest_kv_admission_multiplier": factor,
                "local_kv_seed_device": "cpu" if cpu_seed else "gpu",
                "cpu_link_bw_gbytes_per_s": 350.5, "cpu_link_latency_ns": 2650}
    if any(summary.get(k) != v for k,v in expected.items()):
        raise RuntimeError(f"Unexpected accounting/transfer configuration: {dest}")
    if sum(i["num_npus"] for n in cfg["nodes"] for i in n["instances"]) != 8:
        raise RuntimeError(f"Unexpected GPU count: {dest}")
    if not swap and (totals["swap_outs"] or totals["swap_ins"]):
        raise RuntimeError(f"Unexpected swap: {dest}")
    if not cpu_seed and (totals["prefix_load_bytes"] or totals["prefix_store_bytes"]):
        raise RuntimeError(f"Unexpected CPU prefix transfer: {dest}")
    if cpu_seed and totals["prefix_store_bytes"]:
        raise RuntimeError(f"Unexpected CPU writeback: {dest}")
    hits = totals["gpu_hit_tokens"] + totals["cpu_hit_tokens"]
    prompt_tokens = sum(int(r["input"]) for r in reqs)
    # Do not divide by prefill_requested_tokens: old non-CPU-seed counters
    # exclude some misses/replay paths. Report raw count as a diagnostic.
    wait = [float(r["router_capacity_wait_ns"] or 0)/1e6 for r in reqs]
    log = (dest/"run.log").read_text()
    throughput = re.search(r"Average generation throughput \(tok/s\):\s*([\d.]+)", log)
    if throughput is None:
        raise RuntimeError(f"Missing throughput: {dest}")
    row = {"seed": dest.parent.name, "method": method, "requests": len(reqs),
           "pp": pp, "admission_multiplier": factor,
           "seed_device": "cpu" if cpu_seed else "gpu", "swap_enabled": int(swap),
           **metrics(ttfts, "ttft", 2000), **metrics(tbts, "tbt", 200),
           "router_wait_mean_ms": st.mean(wait),
           "ttft_after_router_mean_ms": st.mean(t-w for t,w in zip(ttfts,wait)),
           "generation_tok_s": float(throughput.group(1)),
           "gpu_limit_bytes": gpu_limit, "cpu_limit_bytes": cpu_limit,
           "prompt_tokens": prompt_tokens, "total_hit_tokens": hits,
           "hit_tokens_per_prompt_pct": 100*hits/prompt_tokens,
           **{k: totals[k] for k in COUNTERS},
           "mechanism": ("cpu_read" if cpu_seed and min(totals["prefix_load_bytes"], totals["cpu_tier_seeded_tokens"], totals["cpu_hit_tokens"]) > 0 else
                         "cpu_read_not_observed" if cpu_seed else
                         "swap_observed" if swap and min(totals["swap_outs"], totals["swap_ins"], totals["swap_out_bytes"], totals["swap_in_bytes"]) > 0 else
                         "swap_partial" if swap and totals["swap_outs"] > 0 else
                         "swap_not_observed" if swap else "control")}
    if hits > prompt_tokens:
        # Replay may affect legacy hit counters: retain raw counts, do not
        # call this a hit probability.
        row["hit_tokens_per_prompt_pct"] = ""
    provenance = (dest/"commit.txt").read_text().strip(), (dest/"submodules.txt").read_text()
    hashes = json.loads((dest/"sha256.json").read_text())
    profiles = {k:v for k,v in hashes.items() if k.startswith("profiler/perf/") or k.startswith("configs/model/")}
    inputs = {k:v for k,v in hashes.items() if "/re-evaluation/inputs/" in k}
    if not profiles or not inputs:
        raise RuntimeError(f"Missing input/profile hashes: {dest}")
    return row, fingerprint, sorted(ttfts), provenance, profiles, inputs

def plot(out, methods, rows, cdfs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from bisect import bisect_right

    grouped = [[r for r in rows if r["method"] == m] for m in methods]
    labels = [m.replace("_", "\n") for m in methods]
    x = list(range(len(methods)))
    fig, ax = plt.subplots(figsize=(max(10, len(methods)*.95), 5))
    waits = [st.mean(r["router_wait_mean_ms"] for r in g) for g in grouped]
    other = [st.mean(r["ttft_after_router_mean_ms"] for r in g) for g in grouped]
    means = [st.mean(r["ttft_mean_ms"] for r in g) for g in grouped]
    errors = [st.stdev(r["ttft_mean_ms"] for r in g) if len(g)>1 else 0 for g in grouped]
    ax.bar(x, waits, label="Router capacity wait")
    ax.bar(x, other, bottom=waits, label="Remaining TTFT")
    ax.errorbar(x, means, yerr=errors, fmt="none", ecolor="black", capsize=3, label="Seed SD")
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_ylabel("Mean TTFT (ms)")
    ax.legend()
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out/f"mean_ttft.{ext}", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6))
    # Equal-weight mean of per-seed empirical CDFs on the union of observations.
    for m in methods:
        samples = cdfs[m]
        grid = sorted({0.0, *(x for sample in samples for x in sample)})
        vals = [st.mean(bisect_right(sample, t)/len(sample) for sample in samples) for t in grid]
        ax.step(grid, vals, where="post", label=m)
    ax.axvline(2000, color="gray", linestyle="--", label="2 s reference")
    ax.set_xlabel("TTFT (ms)")
    ax.set_ylabel("Mean empirical CDF")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out/f"ttft_cdf.{ext}", dpi=180)
    plt.close(fig)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", nargs="+", type=int, choices=(1,2,3), default=[1,2,3])
    p.add_argument("--methods", nargs="+", choices=METHODS, default=MAIN)
    p.add_argument("--no-plots", action="store_true")
    a = p.parse_args()
    if len(set(a.seeds)) != len(a.seeds) or len(set(a.methods)) != len(a.methods):
        p.error("Duplicate seeds or methods")
    out = HERE/"analysis"/("seeds_" + "_".join(map(str, a.seeds)))
    if tuple(a.methods) != MAIN:
        import hashlib
        out /= "selected_" + hashlib.sha256(",".join(a.methods).encode()).hexdigest()[:12]
    rows, cdfs, by_seed = [], {m: [] for m in a.methods}, {}
    provenance = profiles = None
    input_hashes = {}
    for seed in a.seeds:
        fingerprint = None
        by_seed[seed] = {}
        for method in a.methods:
            dest = HERE/"results"/f"seed{seed}"/method
            row, fp, cdf, prov, ph, ih = read_run(dest, method)
            for k,v in ih.items():
                if input_hashes.setdefault(k,v) != v:
                    raise RuntimeError(f"Different input hash: {k} in {dest}")
            if fingerprint is None:
                fingerprint = fp
            if fp != fingerprint:
                raise RuntimeError(f"Different request IDs, lengths or original send times: {dest}")
            if provenance is None:
                provenance, profiles = prov, ph
            if prov != provenance or ph != profiles:
                raise RuntimeError(f"Different code/submodule/profile provenance: {dest}")
            rows.append(row)
            cdfs[method].append(cdf)
            by_seed[seed][method] = row
    out.mkdir(parents=True, exist_ok=True)
    write(out/"by_seed.csv", rows)
    aggregated = []
    for method in a.methods:
        group = [r for r in rows if r["method"] == method]
        row = {"method": method, "seeds": len(group),
               "mechanisms": ";".join(f"{r['seed']}:{r['mechanism']}" for r in group)}
        for k in group[0]:
            if k in ("seed","method","pp","seed_device","mechanism"):
                continue
            values = [r[k] for r in group]
            if all(isinstance(v, (int,float)) for v in values):
                row[k+"_mean"] = st.mean(values)
                row[k+"_sd"] = st.stdev(values) if len(values)>1 else ""
            else:
                row[k+"_mean"] = row[k+"_sd"] = ""
        aggregated.append(row)
    write(out/"by_method.csv", aggregated)
    comparisons = []
    for baseline, candidate in PAIRS:
        if baseline not in a.methods or candidate not in a.methods:
            continue
        for metric in ("ttft_mean_ms", "ttft_p95_ms", "ttft_p99_ms", "tbt_mean_ms",
                       "router_wait_mean_ms", "generation_tok_s", "ttft_slo_pct"):
            diffs = []
            for seed in a.seeds:
                b, c = by_seed[seed][baseline][metric], by_seed[seed][candidate][metric]
                diffs.append(c-b)
                comparisons.append(dict(baseline=baseline,candidate=candidate,seed=seed,
                    metric=metric,baseline_value=b,candidate_value=c,delta=c-b,
                    delta_percent=100*(c-b)/b if b else ""))
            comparisons.append(dict(baseline=baseline,candidate=candidate,seed="mean",
                metric=metric,baseline_value=st.mean(by_seed[s][baseline][metric] for s in a.seeds),
                candidate_value=st.mean(by_seed[s][candidate][metric] for s in a.seeds),
                delta=st.mean(diffs),delta_percent=""))
    if comparisons:
        write(out/"paired_comparisons.csv", comparisons)
    (out/"provenance.json").write_text(json.dumps({"commit":provenance[0],
        "submodules":provenance[1], "profile_hashes":profiles, "input_hashes":input_hashes,
        "methods":list(a.methods),"seeds":a.seeds}, indent=2)+"\n")
    if not a.no_plots:
        plot(out, a.methods, rows, cdfs)
    print(f"COMPLETE {len(rows)} runs: {out}")
    for r in rows:
        if r["mechanism"].endswith("not_observed") or r["mechanism"] == "swap_partial":
            print(f"NOTE {r['seed']} {r['method']}: {r['mechanism']}")

if __name__ == "__main__":
    main()
