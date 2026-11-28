#!/usr/bin/env python3
"""Fit an effective PP stage-to-stage latency from the concurrency=1 rows only.

At concurrency 1 the simulator charges the inter-stage link latency once per
decode step (dTPOT/dlink_latency = 1, verified with pp2_lat0 / pp2_apriori /
pp2_lat_rtt). The measured TPOT exceeds the a priori simulation by a roughly
constant amount that the network model does not represent (Ray driver <->
worker round trip, NCCL socket software overhead, sampled-token return). This
script folds that gap into the link latency:

  link_latency_cal = APN one-way latency + mean_{c=1}(TPOT_meas - TPOT_sim_apriori)

Training rows: concurrency == 1 only. Every concurrency > 1 row is held out.
"""
import json
import sys

import pandas as pd

EXP = "experiments/2026-10-11-q8-sim-validation"
APN_ONE_WAY_NS = 294_000


def main(measured=f"{EXP}/data/measured/pp2/pp2-benchmark.csv"):
    m = pd.read_csv(measured)
    if "tpot_ms" in m.columns:   # per-request benchmark CSV
        m = m[m["status"] == "OK"].groupby(["input_tokens", "concurrency"], as_index=False) \
            .agg(tpot_mean_ms=("tpot_ms", "mean"))
    m = m[(m["concurrency"] == 1) & m["tpot_mean_ms"].notna()]
    gaps = []
    for _, r in m.iterrows():
        n = int(r["input_tokens"])
        s = pd.read_csv(f"{EXP}/results/sim/pp/pp2_apriori_in{n}_c1.csv")
        gaps.append(float(r["tpot_mean_ms"]) - float(s["TPOT"].mean()) / 1e6)
    if not gaps:
        sys.exit("no concurrency=1 measured rows with TPOT")
    gap_ms = sum(gaps) / len(gaps)
    out = {
        "train_rows": [f"in{int(n)}_c1" for n in m["input_tokens"]],
        "tpot_gap_ms_per_row": gaps,
        "tpot_gap_ms_mean": gap_ms,
        "link_latency_ns": round(APN_ONE_WAY_NS + gap_ms * 1e6),
    }
    with open(f"{EXP}/results/pp2_calibration.json", "w") as f:
        json.dump(out, f, indent=4)
        f.write("\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main(*sys.argv[1:])
