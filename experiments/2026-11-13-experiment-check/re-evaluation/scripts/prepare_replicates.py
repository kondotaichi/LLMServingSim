#!/usr/bin/env python3
"""Create independent peak-6x arrival and site-placement replicates."""

import argparse
import json
import math
import random
from pathlib import Path

import pandas as pd


EXP_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = EXP_ROOT.parents[2]
SOURCE = (
    REPO_ROOT / "experiments/2026-08-25-storyline/03_geographical_offload_merit"
    / "workloads_ai_70_30/hongo_peak_6x_repeat600_seed1_ai70_30.jsonl"
)
GPU_POSITIONS = (
    REPO_ROOT / "experiments/2026-08-21-local-hongo-workload-gh200-test"
    / "placements/hongo_gh200_gpus.csv"
)
OUTPUT = EXP_ROOT / "inputs/workloads"


def build(seed):
    rows = [json.loads(line) for line in SOURCE.read_text().splitlines()]
    if len(rows) != 600:
        raise ValueError(f"Expected 600 requests, found {len(rows)}")
    if seed == 1:
        raise ValueError("Seed 1 is the existing baseline")

    rng = random.Random(seed)
    intervals = [rng.expovariate(1.0) for _ in rows]
    final_send = int(rows[-1]["request_send_time_ns"])
    scale = final_send / sum(intervals)
    send_time = 0.0
    for row, interval in zip(rows, intervals):
        send_time += interval * scale
        row["request_send_time_ns"] = round(send_time)
        row["arrival_time_ns"] = (
            row["request_send_time_ns"] + int(row["uplink_latency_ns"])
        )

    session_sizes = {}
    for row in rows:
        session_id = int(row["session_id"])
        session_sizes[session_id] = session_sizes.get(session_id, 0) + 1
    sessions = sorted(session_sizes)
    rng.shuffle(sessions)
    tokyo_sessions = set()
    tokyo_count = 0
    for session_id in sessions:
        size = session_sizes[session_id]
        if tokyo_count + size <= 420:
            tokyo_sessions.add(session_id)
            tokyo_count += size
        if tokyo_count == 420:
            break
    if tokyo_count != 420:
        raise ValueError("Could not assign exactly 420 Tokyo requests")

    positions = pd.read_csv(GPU_POSITIONS).set_index("gpu_id")
    counters = {"tokyo": 0, "kagoshima": 0}
    pp2_rows = []
    for row in rows:
        site = "tokyo" if int(row["session_id"]) in tokyo_sessions else "kagoshima"
        offset = 0 if site == "tokyo" else 4
        gpu_id = offset + counters[site] % 4
        counters[site] += 1
        second_id = offset + (gpu_id - offset + 1) % 4
        gpu = positions.loc[gpu_id]
        second = positions.loc[second_id]
        row.update({
            "gpu_id": gpu_id,
            "nearest_gpu_id": gpu_id,
            "assigned_instance_id": gpu_id,
            "gpu_x_m": float(gpu["gpu_x_m"]),
            "gpu_y_m": float(gpu["gpu_y_m"]),
            "second_nearest_gpu_id": second_id,
            "second_nearest_distance_m": math.hypot(
                float(row["user_x_m"]) - float(second["gpu_x_m"]),
                float(row["user_y_m"]) - float(second["gpu_y_m"]),
            ),
            "ai_request_site": site,
            "distance_m": math.hypot(
                float(row["user_x_m"]) - float(gpu["gpu_x_m"]),
                float(row["user_y_m"]) - float(gpu["gpu_y_m"]),
            ),
        })
        pp2 = dict(row)
        pp2.update({
            "physical_assigned_instance_id": gpu_id,
            "physical_second_nearest_gpu_id": second_id,
            "pp_group_id": gpu_id // 2,
            "pp_stage_id": gpu_id % 2,
            "assigned_instance_id": gpu_id // 2,
            "second_nearest_gpu_id": second_id // 2,
        })
        pp2_rows.append(pp2)

    target = OUTPUT / f"seed{seed}"
    target.mkdir(parents=True, exist_ok=True)
    for name, data in (("pp1.jsonl", rows), ("pp2.jsonl", pp2_rows)):
        path = target / name
        path.write_text("".join(json.dumps(row, separators=(",", ":")) + "\n" for row in data))
        print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("seeds", nargs="+", type=int)
    args = parser.parse_args()
    for seed in args.seeds:
        build(seed)
