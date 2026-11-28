#!/usr/bin/env python3
"""Generate workloads, cluster configs and the case list for the Q8 validation.

Two validation tracks:

* PP2  -- RTX4090 x2, one logical instance, TP=1, PP=2 over the APN.
          One sim run per (input_tokens, concurrency, network case). Each run
          contains one batch of `concurrency` requests arriving together.
          The real benchmark ran 10 sequential batches per condition and the
          next batch started only after the previous batch finished, so every
          batch started on an empty engine. The simulator is deterministic,
          so a single batch on an empty instance reproduces each of those
          batches exactly (see report.md, "Batch structure").
* KV   -- RTX4090, PP=1, destination A. Each measured condition becomes one
          MIGRATE_KV request (failover_mode=migrate_kv, reuse_prefix_toks =
          measured kv_hit_tokens) and one RECOMPUTE request (no reuse), with
          output_toks=1 (max_tokens=1 in the measurement). Requests are spaced
          10 s apart so they never overlap; token ids are unique per request
          so no accidental prefix-cache hit occurs.

All paths are relative to the repository root.
"""
import csv
import json
import os
import sys

EXP = "experiments/2026-10-11-q8-sim-validation"
# Override with Q8_KV_DIR=<path to a phase9 result dir with all-requests.jsonl>.
MEASURED_KV_DIR = os.environ.get(
    "Q8_KV_DIR", f"{EXP}/data/measured/kv")

PP_INPUTS = [1024, 2048, 4096]
PP_CONCURRENCY = [1, 2, 4, 8]
PP_OUTPUT_TOKENS = 128          # (E2E - TTFT) / TPOT = 127 decode intervals in every measured row
GBIT = 1.0 / 8.0                # Gbit/s -> GB/s

APN_RTT_NS = 588_000            # ICMP RTT average (2026-10-11)
APN_ONE_WAY_NS = APN_RTT_NS // 2

# --- PP2 network cases (ASTRA-Sim link_bw in GB/s, link_latency in ns, one-way per hop) ---
# PP=2 engine settings of the 2026-10-11 benchmark (given by the operator):
# max_num_seqs=8, max_num_batched_tokens=8192, enforce_eager=True,
# chunked prefill on, prefix caching off.
PP_MAX_NUM_SEQS = 8
PP_MAX_NUM_BATCHED_TOKENS = 8192
# KV runs (Phase 9 vLLM serve): --max-num-seqs 4 --max-num-batched-tokens 2048 --enforce-eager
KV_MAX_NUM_SEQS = 4
KV_MAX_NUM_BATCHED_TOKENS = 2048

PP_CASES = {
    # a priori: iperf3 TCP P=1 (pause on) median 24.2 Gbit/s, one-way = RTT/2
    "pp2_apriori": dict(pp=2, link_bw=24.2 * GBIT, link_latency=APN_ONE_WAY_NS),
    # sensitivity
    "pp2_lat0": dict(pp=2, link_bw=24.2 * GBIT, link_latency=0),
    "pp2_lat_rtt": dict(pp=2, link_bw=24.2 * GBIT, link_latency=APN_RTT_NS),
    "pp2_bw17": dict(pp=2, link_bw=17.4 * GBIT, link_latency=APN_ONE_WAY_NS),
    # reference: same model on a single GPU (no PP traffic)
    "pp1_single_gpu": dict(pp=1, link_bw=24.2 * GBIT, link_latency=APN_ONE_WAY_NS),
    # token-budget sensitivity: the profile's own sweep bound (2048) instead of 8192
    "pp2_apriori_mbt2048": dict(pp=2, link_bw=24.2 * GBIT, link_latency=APN_ONE_WAY_NS,
                                max_num_batched_tokens=2048),
    # arrival-model sensitivity: request i of a batch arrives i ms after request 0
    # (clients do not reach the engine at exactly the same instant)
    "pp2_apriori_stagger1ms": dict(pp=2, link_bw=24.2 * GBIT, link_latency=APN_ONE_WAY_NS,
                                   arrival_step_ns=1_000_000),
    # robustness of the stagger assumption
    "pp2_apriori_stagger0p1ms": dict(pp=2, link_bw=24.2 * GBIT, link_latency=APN_ONE_WAY_NS,
                                     arrival_step_ns=100_000),
    "pp2_apriori_stagger10ms": dict(pp=2, link_bw=24.2 * GBIT, link_latency=APN_ONE_WAY_NS,
                                    arrival_step_ns=10_000_000),
}

# --- KV migration cases ---
# bw_gbps: APN serialization bandwidth; prop_ns: fixed propagation added once;
# staging: (GB/s, latency_ns) or None; source_staging: charge source GPU->CPU leg.
KV_CASES = {
    # Exactly the parameter set used in the storyline 04 simulations.
    "kv_paper": dict(bw_gbps=10.7, prop_ns=300_500, staging=(297.8, 2650), source_staging=True),
    # A priori, from independent measurements (no Phase 9 data used):
    #   iperf3 TCP P=1 nakaolab->demo median 24.2 Gbit/s, one-way = RTT/2,
    #   dest CPU->GPU = nvbandwidth H2D on demo 24.03 GB/s, source already in CPU pool.
    "kv_apriori": dict(bw_gbps=24.2, prop_ns=APN_ONE_WAY_NS, staging=(24.03, 0), source_staging=False),
    # Sensitivity on the APN bandwidth (other terms as kv_apriori)
    "kv_bw9p75": dict(bw_gbps=9.75, prop_ns=APN_ONE_WAY_NS, staging=(24.03, 0), source_staging=False),
    "kv_bw17p4": dict(bw_gbps=17.4, prop_ns=APN_ONE_WAY_NS, staging=(24.03, 0), source_staging=False),
    "kv_bw35": dict(bw_gbps=35.0, prop_ns=APN_ONE_WAY_NS, staging=(24.03, 0), source_staging=False),
    # kv_calibrated is appended by fit_kv_calibration() from the training split.
}

KV_TRAIN_TOKENS = {1000, 2000}   # calibration split; 3000/4000 are held out


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=4)
        f.write("\n")


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def rtx4090_instance(pp):
    return {
        # Profile and model config are for meta-llama/Llama-3.1-8B; the
        # measured model is Llama-3.1-8B-Instruct. The architecture fields are
        # identical and the profile was taken with load_format=dummy, so the
        # latency tables apply unchanged (see report.md, "Model difference").
        "model_name": "meta-llama/Llama-3.1-8B",
        "hardware": "RTX4090",
        "npu_mem": {"mem_size": 24, "mem_bw": 1008, "mem_latency": 0},
        "num_npus": pp,
        "tp_size": 1,
        "pp_size": pp,
        "pd_type": None,
    }


def cluster(pp, link_bw, link_latency):
    return {
        "num_nodes": 1,
        "link_bw": link_bw,
        "link_latency": link_latency,
        "nodes": [{
            "num_instances": 1,
            "cpu_mem": {"mem_size": 128, "mem_bw": 33.8, "mem_latency": 102.9},
            "instances": [rtx4090_instance(pp)],
        }],
    }


def add_pp_calibrated_case():
    """Add pp2_calibrated once scripts/calibrate_pp.py has written its fit."""
    path = f"{EXP}/results/pp2_calibration.json"
    if not os.path.exists(path):
        return
    with open(path) as f:
        cal = json.load(f)
    PP_CASES["pp2_calibrated"] = dict(pp=2, link_bw=24.2 * GBIT, link_latency=cal["link_latency_ns"])
    PP_CASES["pp2_calibrated_stagger1ms"] = dict(pp=2, link_bw=24.2 * GBIT, link_latency=cal["link_latency_ns"],
                                              arrival_step_ns=1_000_000)


def prepare_pp(cases):
    add_pp_calibrated_case()
    for name, c in PP_CASES.items():
        write_json(f"{EXP}/configs/{name}.json", cluster(c["pp"], c["link_bw"], c["link_latency"]))
    for n in PP_INPUTS:
        for conc in PP_CONCURRENCY:
            for name in PP_CASES:
                step = PP_CASES[name].get("arrival_step_ns", 0)
                rows = []
                for i in range(conc):
                    base = (i + 1) * 1_000_000
                    rows.append({
                        "input_toks": n,
                        "output_toks": PP_OUTPUT_TOKENS,
                        "arrival_time_ns": i * step,
                        "input_tok_ids": list(range(base, base + n)),
                    })
                suffix = f"_stagger{step}" if step else ""
                wl = f"{EXP}/workloads/pp_in{n}_c{conc}{suffix}.jsonl"
                write_jsonl(wl, rows)
                cases.append({
                    "track": "pp", "case": name, "input_tokens": n, "concurrency": conc,
                    "run_name": f"{name}_in{n}_c{conc}",
                    "config": f"{EXP}/configs/{name}.json",
                    "dataset": wl, "num_reqs": conc,
                    "max_num_seqs": PP_MAX_NUM_SEQS,
                    "max_num_batched_tokens": PP_CASES[name].get(
                        "max_num_batched_tokens", PP_MAX_NUM_BATCHED_TOKENS),
                    "extra": "--no-enable-prefix-caching",
                })


def load_kv_requests():
    rows = []
    with open(f"{MEASURED_KV_DIR}/all-requests.jsonl") as f:
        for line in f:
            r = json.loads(line)
            if r.get("status") != "LOG_VERIFIED":
                continue
            rows.append(r)
    return rows


def kv_conditions(rows):
    """One entry per (tokens, reuse_pct) with the measured kv_hit_tokens."""
    hits = {}
    for r in rows:
        if r["mode"] != "MIGRATE_KV":
            continue
        key = (r["tokens"], r["reuse_pct"])
        hits.setdefault(key, set()).add(int(r["kv_hit_tokens"]))
    out = []
    for key in sorted(hits):
        if len(hits[key]) != 1:
            raise ValueError(f"kv_hit_tokens differ across repeats for {key}: {hits[key]}")
        out.append((key[0], key[1], hits[key].pop()))
    return out


def fit_kv_calibration(rows):
    """Least-squares fit of NIXL post->done = a + bytes / bw on the training split."""
    xs, ys = [], []
    for r in rows:
        if r["mode"] != "MIGRATE_KV" or r["tokens"] not in KV_TRAIN_TOKENS:
            continue
        if r.get("nixl_post_to_done_ms") is None:
            continue
        xs.append(int(r["kv_hit_tokens"]) * 131072)
        ys.append(float(r["nixl_post_to_done_ms"]) * 1e6)
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / sxx                      # ns per byte
    intercept = my - slope * mx            # ns
    bw_gbps = 8.0 / slope                  # bytes/ns * 8 = Gbit/s
    return {"n_train": n, "intercept_ns": intercept, "slope_ns_per_byte": slope, "bw_gbps": bw_gbps}


def prepare_kv(cases):
    rows = load_kv_requests()
    conds = kv_conditions(rows)
    calib = fit_kv_calibration(rows)
    write_json(f"{EXP}/results/kv_calibration.json", {
        "train_tokens": sorted(KV_TRAIN_TOKENS), **calib,
        "note": "fit of NIXL post_begin->done on MIGRATE_KV requests of the training split only",
    })
    KV_CASES["kv_calibrated"] = dict(
        bw_gbps=round(calib["bw_gbps"], 3),
        prop_ns=round(calib["intercept_ns"]),
        staging=(24.03, 0), source_staging=False,
    )
    write_json(f"{EXP}/configs/kv_pp1_rtx4090.json", cluster(1, 24.2 * GBIT, APN_ONE_WAY_NS))

    for name, c in KV_CASES.items():
        wl_rows = []
        t = 0
        uid = 0
        for tokens, reuse_pct, hit in conds:
            for mode in ("MIGRATE_KV", "RECOMPUTE"):
                uid += 1
                base = uid * 1_000_000
                row = {
                    "input_toks": tokens,
                    "output_toks": 1,
                    "arrival_time_ns": t,
                    "input_tok_ids": list(range(base, base + tokens)),
                    "q8_tokens": tokens, "q8_reuse_pct": reuse_pct, "q8_mode": mode,
                    "q8_kv_hit_tokens": hit if mode == "MIGRATE_KV" else 0,
                }
                if mode == "MIGRATE_KV":
                    row.update({
                        "failover_mode": "migrate_kv",
                        "target_instance_id": 0,
                        "failed_instance_id": 1,
                        "reuse_prefix_toks": hit,
                        "kv_migration_bandwidth_gbps": c["bw_gbps"],
                    })
                wl_rows.append(row)
                t += 10_000_000_000
        wl = f"{EXP}/workloads/kv_{name}.jsonl"
        write_jsonl(wl, wl_rows)
        extra = [f"--apn-fixed-propagation-ns {c['prop_ns']}", "--enable-prefix-caching"]
        if c["staging"] is not None:
            extra += [f"--kv-staging-bandwidth-gbytes-per-s {c['staging'][0]}",
                      f"--kv-staging-latency-ns {c['staging'][1]}"]
        extra.append("--kv-source-staging" if c["source_staging"] else "--no-kv-source-staging")
        cases.append({
            "track": "kv", "case": name, "input_tokens": "", "concurrency": "",
            "run_name": name,
            "config": f"{EXP}/configs/kv_pp1_rtx4090.json",
            "dataset": wl, "num_reqs": len(wl_rows),
            "max_num_seqs": KV_MAX_NUM_SEQS,
            "max_num_batched_tokens": KV_MAX_NUM_BATCHED_TOKENS,
            "extra": " ".join(extra),
        })
    write_json(f"{EXP}/results/kv_cases.json", KV_CASES)


def main():
    if not os.path.isdir("serving"):
        sys.exit("run from the repository root")
    cases = []
    prepare_pp(cases)
    prepare_kv(cases)
    with open(f"{EXP}/results/cases.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(cases[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(cases)
    print(f"{len(cases)} cases -> {EXP}/results/cases.csv")


if __name__ == "__main__":
    main()
