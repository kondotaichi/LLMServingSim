#!/usr/bin/env python3
"""STEP 06: isolate arrival rate and regularity; preserve request content and capacity."""
import argparse
import hashlib
import json
import statistics as st
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
BASE = HERE.parent
INPUTS = BASE.parent / "re-evaluation" / "inputs"
sys.path.insert(0, str(BASE / "STEP_05_CPU_OFFLOAD_SIMULATION" / "scripts"))
from run import spec
from common import ROOT, rel, run
from analyze import read_run, plot
from summarize import write

METHODS = ("local_only", "local_cpu_seed", "local_relaxed_recompute",
           "local_relaxed_swap", "kv_redirect_pp")
# Nominal offered-load multiplier relative to the existing Peak 6x trace.
PROFILES = {
    "original_6x": ("scaled", 6),
    "scaled_3x": ("scaled", 3),
    "uniform_3x": ("uniform", 3),
    "uniform_4x": ("uniform", 4),
    "uniform_5x": ("uniform", 5),
    "uniform_6x": ("uniform", 6),
}
PILOT = ("scaled_3x", "uniform_3x", "uniform_6x")
PP_FIELDS = {"assigned_instance_id", "second_nearest_gpu_id",
             "physical_assigned_instance_id", "physical_second_nearest_gpu_id",
             "pp_group_id", "pp_stage_id"}
TIME_FIELDS = {"request_send_time_ns", "arrival_time_ns"}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_immutable(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise RuntimeError(f"Existing input differs; preserve it before regenerating: {path}")
        return
    with path.open("xb") as f:
        f.write(data)


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def validate_pair(rows1, rows2):
    if len(rows1) != 600 or len(rows2) != 600:
        raise ValueError("Expected exactly 600 requests per PP variant")
    for a, b in zip(rows1, rows2):
        if {k:v for k,v in a.items() if k not in PP_FIELDS} != {k:v for k,v in b.items() if k not in PP_FIELDS}:
            raise ValueError("PP1/PP2 workload content or timing differs")
        if int(b["assigned_instance_id"]) != int(a["assigned_instance_id"]) // 2:
            raise ValueError("Incorrect PP home mapping")
        if int(b["second_nearest_gpu_id"]) != int(a["second_nearest_gpu_id"]) // 2:
            raise ValueError("Incorrect PP secondary mapping")
    times = [int(r["request_send_time_ns"]) for r in rows1]
    if times != sorted(times) or times[0] < 0 or times[-1] <= 0:
        raise ValueError("Invalid original send-time sequence")
    return times


def transform(rows, times):
    changed = []
    for row, t in zip(rows, times):
        before = int(row["request_send_time_ns"])
        delay = int(row["arrival_time_ns"]) - before
        if delay < 0:
            raise ValueError("Negative original access delay")
        new = dict(row, request_send_time_ns=t, arrival_time_ns=t + delay)
        assert all(new[k] == v for k,v in row.items() if k not in TIME_FIELDS)
        changed.append(new)
    return changed


def timing_stats(times):
    gaps = [b-a for a,b in zip([0]+times[:-1], times)]
    bins = Counter(t//250_000_000 for t in times)
    return dict(requests=len(times), end_send_s=times[-1]/1e9,
                mean_offered_rps=len(times)*1e9/times[-1],
                interarrival_cv=st.pstdev(gaps)/st.mean(gaps),
                max_requests_in_250ms_bin=max(bins.values()))


def paths(profile, seed):
    return HERE/"inputs"/profile/f"seed{seed}"


def prepare(profile, seed):
    src = INPUTS/"workloads"/f"seed{seed}"
    pp1, pp2 = [read_rows(src/f"{pp}.jsonl") for pp in ("pp1", "pp2")]
    original = validate_pair(pp1, pp2)
    mode, rate = PROFILES[profile]
    # Preserve the observation horizon at 6x, or expand it by 6/rate.
    # Do not stretch the access link propagation/serialization delay.
    end = round(original[-1]*6/rate)
    if mode == "uniform":
        times = [round(end*(i+1)/len(original)) for i in range(len(original))]
    else:
        times = [round(t*6/rate) for t in original]
    if times[-1] != end or times != sorted(times):
        raise ValueError("Invalid transformed times")
    dst = paths(profile, seed)
    for pp, rows in (("pp1", pp1), ("pp2", pp2)):
        new = transform(rows, times)
        payload = "".join(json.dumps(r, separators=(",", ":"))+"\n" for r in new).encode()
        save_immutable(dst/f"{pp}.jsonl", payload)
    validate_pair(read_rows(dst/"pp1.jsonl"), read_rows(dst/"pp2.jsonl"))
    meta = dict(profile=profile, seed=seed, arrival_mode=mode, nominal_rate_multiplier=rate,
                source_hashes={pp:sha(src/f"{pp}.jsonl") for pp in ("pp1","pp2")},
                generated_hashes={pp:sha(dst/f"{pp}.jsonl") for pp in ("pp1","pp2")},
                original=timing_stats(original), transformed=timing_stats(times))
    save_immutable(dst/"workload.json", (json.dumps(meta,indent=2)+"\n").encode())
    return meta


def execute(profile, seed, method, dest):
    pp, policy, factor, cpu_seed, swap = spec(method)
    cfg = INPUTS/"configs"/f"{pp}.json"
    users = INPUTS/"placements/hongo_users_8gpu.csv"
    gpus = INPUTS/"placements/hongo_gh200_gpus.csv"
    dataset = paths(profile, seed)/f"{pp}.jsonl"
    original = INPUTS/"workloads"/f"seed{seed}"/f"{pp}.jsonl"
    manifest = paths(profile, seed)/"workload.json"
    extra = [
        "--max-num-seqs", "1024", "--request-routing-policy", policy,
        "--gpu-backbone-bandwidth-gbps", "10.7", "--apn-fixed-propagation-ns", "300500",
        "--kv-staging-bandwidth-gbytes-per-s", "297.8", "--kv-staging-latency-ns", "2650",
        "--geographic-users-csv", str(users), "--geographic-gpus-csv", str(gpus),
        "--geographic-user-output", str(dest/"users.csv"),
        "--geographic-gpu-output", str(dest/"gpus.csv"),
        "--geographic-metadata-output", str(dest/"metadata.json"),
        "--kv-stall-diagnostic-output", str(dest/"stall.json"),
        "--run-id", f"step06-{profile}-seed{seed}-{method}",
    ]
    if factor != 1:
        extra += ["--nearest-kv-admission-multiplier", str(factor)]
    if cpu_seed:
        extra += ["--local-kv-seed-device", "cpu"]
    print(f"START {profile} seed{seed} {method}", flush=True)
    run(dest, json.loads(cfg.read_text()), dataset, 600, extra, swap,
        (cfg, users, gpus, original, manifest), cpu_prefix_tier=cpu_seed)
    print(f"COMPLETE {profile} seed{seed} {method}", flush=True)


def analyze(profiles, seeds, methods, no_plots):
    rows = []
    provenance = None
    # One code/submodule/profile version across every selected run.
    all_hashes = {}
    for profile in profiles:
        per_profile = []
        cdfs = {m:[] for m in methods}
        for seed in seeds:
            meta = prepare(profile, seed)  # byte-identical check; never overwrites
            expected = [int(r["request_send_time_ns"]) for r in read_rows(paths(profile,seed)/"pp1.jsonl")]
            fp0 = None
            for method in methods:
                dest = HERE/"results"/profile/f"seed{seed}"/method
                row, fp, cdf, prov, ph, ih = read_run(dest, method)
                if fp0 is None:
                    fp0 = fp
                if fp != fp0:
                    raise RuntimeError(f"Different requests across methods: {dest}")
                if sorted(int(float(v[2])) for v in fp.values()) != sorted(expected):
                    raise RuntimeError(f"Actual send times differ from prepared workload: {dest}")
                if provenance is None:
                    provenance = prov, ph
                if provenance != (prov, ph):
                    raise RuntimeError(f"Different code/submodule/profile version: {dest}")
                hashes = json.loads((dest/"sha256.json").read_text())
                pp = spec(method)[0]
                for path in (paths(profile,seed)/f"{pp}.jsonl", paths(profile,seed)/"workload.json",
                             INPUTS/"configs"/f"{pp}.json",
                             INPUTS/"workloads"/f"seed{seed}"/f"{pp}.jsonl",
                             INPUTS/"placements/hongo_users_8gpu.csv", INPUTS/"placements/hongo_gh200_gpus.csv"):
                    actual = sha(path)
                    if hashes.get(rel(path)) != actual:
                        raise RuntimeError(f"Input hash mismatch: {path} in {dest}")
                    if all_hashes.setdefault(rel(path),actual) != actual:
                        raise RuntimeError(f"Input changed during analysis: {path}")
                row = dict(profile=profile, **meta["transformed"], **{k:v for k,v in row.items() if k!="requests"})
                per_profile.append(row)
                rows.append(row)
                cdfs[method].append(cdf)
        tag = selection_tag(profiles,seeds,methods)
        out = HERE/"analysis"/tag/profile
        out.mkdir(parents=True, exist_ok=True)
        write(out/"by_seed.csv", per_profile)
        if not no_plots:
            plot(out, methods, per_profile, cdfs)
    out = HERE/"analysis"/selection_tag(profiles,seeds,methods)
    write(out/"by_seed.csv", rows)
    agg, comparisons = [], []
    for profile in profiles:
        for method in methods:
            g = [r for r in rows if r["profile"]==profile and r["method"]==method]
            result = dict(profile=profile, method=method, seeds=len(g),
                          mechanism=";".join(f"{r['seed']}:{r['mechanism']}" for r in g))
            for k in g[0]:
                if k in ("profile","method","seed","pp","seed_device","mechanism"):
                    continue
                values = [r[k] for r in g]
                if all(isinstance(v,(int,float)) for v in values):
                    result[k+"_mean"] = st.mean(values)
                    result[k+"_sd"] = st.stdev(values) if len(values)>1 else ""
                else:
                    result[k+"_mean"] = result[k+"_sd"] = ""
            agg.append(result)
        for b,c in (("local_only","local_cpu_seed"),
                    ("local_relaxed_recompute","local_relaxed_swap"),
                    ("local_only","local_relaxed_swap"),
                    ("local_only","kv_redirect_pp"),
                    ("local_cpu_seed","kv_redirect_pp"),
                    ("local_relaxed_swap","kv_redirect_pp")):
            if b not in methods or c not in methods:
                continue
            for seed in seeds:
                br,cr = [next(r for r in rows if r["profile"]==profile and r["method"]==m and r["seed"]==f"seed{seed}") for m in (b,c)]
                comparisons.append(dict(profile=profile,seed=seed,baseline=b,candidate=c,
                    ttft_baseline_ms=br["ttft_mean_ms"],ttft_candidate_ms=cr["ttft_mean_ms"],
                    ttft_delta_ms=cr["ttft_mean_ms"]-br["ttft_mean_ms"],
                    ttft_change_pct=100*(cr["ttft_mean_ms"]/br["ttft_mean_ms"]-1),
                    tbt_p99_delta_ms=cr["tbt_p99_ms"]-br["tbt_p99_ms"],
                    throughput_delta=cr["generation_tok_s"]-br["generation_tok_s"],
                    candidate_swap_outs=cr["swap_outs"],candidate_swap_ins=cr["swap_ins"],
                    candidate_recomputed_tokens=cr["recomputed_tokens"]))
    write(out/"by_method.csv", agg)
    if comparisons:
        write(out/"paired_comparisons.csv", comparisons)
    (out/"provenance.json").write_text(json.dumps(dict(commit=provenance[0][0],
        submodules=provenance[0][1],profile_hashes=provenance[1],input_hashes=all_hashes,
        profiles=profiles,seeds=seeds,methods=methods),indent=2)+"\n")
    if not no_plots:
        plot_comparison(out, profiles, methods, agg)
    print(f"COMPLETE {len(rows)} runs: {out}")


def plot_comparison(out, profiles, methods, agg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1,len(profiles),figsize=(4.8*len(profiles),4.8),sharey=True,squeeze=False)
    labels = {"local_only":"Local", "local_cpu_seed":"CPU\nprefix",
              "local_relaxed_recompute":"Relaxed\nrecompute", "local_relaxed_swap":"Relaxed\nswap",
              "kv_redirect_pp":"KV move\n+ PP"}
    for ax,profile in zip(axes[0],profiles):
        g = [next(r for r in agg if r["profile"]==profile and r["method"]==m) for m in methods]
        x = list(range(len(g)))
        waits = [r["router_wait_mean_ms_mean"] for r in g]
        rest = [r["ttft_after_router_mean_ms_mean"] for r in g]
        ax.bar(x,waits,color="#1f77b4",label="Router capacity wait")
        ax.bar(x,rest,bottom=waits,color="#ff7f0e",label="Remaining TTFT")
        ax.errorbar(x,[r["ttft_mean_ms_mean"] for r in g],
                    yerr=[r["ttft_mean_ms_sd"] or 0 for r in g],fmt="none",ecolor="black",capsize=3)
        ax.set_xticks(x,[labels[m] for m in methods],fontsize=8)
        ax.set_title(f"{profile} ({g[0]['mean_offered_rps_mean']:.1f} req/s)")
    axes[0][0].set_ylabel("Mean TTFT (ms)")
    axes[0][0].legend(fontsize=8)
    fig.tight_layout()
    for ext in ("png","pdf"):
        fig.savefig(out/f"workload_ttft.{ext}",dpi=180)
    plt.close(fig)


def selection_tag(profiles, seeds, methods):
    return "seeds_"+"_".join(map(str,seeds))+"__"+"_".join(profiles)+"__"+hashlib.sha256(",".join(methods).encode()).hexdigest()[:12]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("prepare","run","analyze"))
    parser.add_argument("--profiles",nargs="+",choices=PROFILES,default=list(PILOT))
    parser.add_argument("--seeds",nargs="+",type=int,choices=(1,2,3),default=[1])
    parser.add_argument("--methods",nargs="+",choices=METHODS,default=list(METHODS))
    parser.add_argument("--max-parallel",type=int,choices=(1,2,3,4),default=4)
    parser.add_argument("--dry-run",action="store_true")
    parser.add_argument("--no-plots",action="store_true")
    a = parser.parse_args()
    if any(len(set(v))!=len(v) for v in (a.profiles,a.seeds,a.methods)):
        parser.error("Duplicate profile, seed or method")
    if a.action=="analyze":
        if a.dry_run:
            parser.error("--dry-run is for run/prepare")
        analyze(a.profiles,a.seeds,a.methods,a.no_plots)
        return
    # Interleave load conditions so the first workers expose multiple regimes.
    jobs = [(p,s,m,HERE/"results"/p/f"seed{s}"/m)
            for s in a.seeds for m in a.methods for p in a.profiles]
    if a.action=="run":
        for p,s,m,d in jobs:
            print(f"{p} seed{s} {m}: {spec(m)} -> {d}",flush=True)
        if a.dry_run:
            print(f"DRY RUN {len(jobs)} jobs")
            return
        for _,_,_,d in jobs:
            if d.exists():
                raise FileExistsError(f"Preserve existing result; select unrun conditions: {d}")
    for p in a.profiles:
        for s in a.seeds:
            if a.dry_run:
                print(f"Would prepare {p} seed{s}")
            else:
                meta = prepare(p,s)
                print(p,s,json.dumps(meta["transformed"]),flush=True)
    if a.action=="prepare":
        return
    failures = []
    with ThreadPoolExecutor(max_workers=a.max_parallel) as pool:
        fs = {pool.submit(execute,*job):job[:3] for job in jobs}
        for f in as_completed(fs):
            try:
                f.result()
            except Exception as exc:
                failures.append(fs[f])
                print(f"FAILED {fs[f]}: {exc}",flush=True)
    if failures:
        raise SystemExit(f"Incomplete: {failures}")
    print(f"COMPLETE {len(jobs)} runs")


if __name__=="__main__":
    main()
