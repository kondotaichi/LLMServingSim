"""Prepare, run and evaluate independent single-instance smoke cases."""

from campaign_paths import resolve_campaign, campaign_id
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import signal
import subprocess
import sys
import uuid

EXP = Path(__file__).resolve().parents[2]
ROOT = EXP.parents[1]
sys.path.insert(0, str(EXP / "model"))
from ttft_v1 import predict_burst

MODEL = "meta-llama/Llama-3.1-8B-Instruct"
BLOCK = 16
GIB = 1024 ** 3


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cases():
    for pp in (1, 2):
        for label, c, slots in (
            ("none", 1, 8), ("weak", 5, 8),
            ("strong", 3, 2), ("both", 5, 2),
        ):
            yield dict(case_id=f"pp{pp}_{label}", pp=pp, concurrency=c,
                       batch_tokens=4096, input_tokens=1024, output_tokens=64,
                       kv_tokens=slots * 1088, category=label)


def config_for(case, memory_factory):
    pp, k = case["pp"], case["kv_tokens"]
    probe = memory_factory(pp, 95.577)
    per_token = probe.get_kv(1)
    vram = (probe.weight + k * per_token) / GIB
    actual = memory_factory(pp, vram)
    effective = actual.mem_for_kv // (BLOCK * per_token) * BLOCK
    if effective != k or actual.get_kv(1) != per_token:
        raise ValueError(f"Requested K={k}, effective K={effective}")
    return {
        "num_nodes": 1, "link_bw": 16, "link_latency": 20000,
        "nodes": [{"num_instances": 1,
                   "cpu_mem": {"mem_size": 128, "mem_bw": 297.8, "mem_latency": 2650},
                   "instances": [{"model_name": MODEL, "hardware": "GH200",
                                  "num_npus": pp, "tp_size": 1, "pp_size": pp,
                                  "pd_type": None,
                                  "npu_mem": {"mem_size": vram, "mem_bw": 3850, "mem_latency": 0}}]}],
    }, dict(effective_k=effective, weight_bytes_per_rank=actual.weight,
            kv_bytes_per_token_per_rank=per_token, vram_bytes_per_rank=actual.npu_mem)


def memory_factory(pp, vram):
    # Inspect the simulator's initial allocator geometry, never target timings.
    sys.path.insert(0, str(ROOT))
    from serving.core.memory_model import MemoryModel
    return MemoryModel(MODEL, 0, 0, pp, 1, vram, 128, BLOCK, 16,
                       False, False, None, None, pp_size=pp)


def prepare(campaign, case_list=None, config_factory=config_for):
    case_list = list(cases() if case_list is None else case_list)
    profile = ROOT / "profiler/perf/GH200" / MODEL / "bf16"
    model_path = ROOT / "configs/model" / (MODEL + ".json")
    config = json.loads(model_path.read_text())
    if config["max_position_embeddings"] < max(c["batch_tokens"] for c in case_list):
        raise ValueError("Model context cap would reduce effective B")
    required = [model_path, profile / "meta.yaml"] + [
        profile / "tp1" / f"{name}.csv" for name in ("dense", "attention", "per_sequence", "skew", "skew_fit")]
    hashes = {str(p.relative_to(ROOT)): digest(p) for p in required}
    campaign.mkdir(parents=True, exist_ok=False)
    provenance = campaign / "provenance"
    provenance.mkdir()
    for name, args in (
        ("commit", ["rev-parse", "HEAD"]), ("status", ["status", "--short"]),
        ("diff", ["diff", "HEAD"]), ("submodules", ["submodule", "status", "--recursive"]),
    ):
        (provenance / f"{name}.txt").write_text(subprocess.check_output(
            ["git", *args], cwd=ROOT, text=True))
    write_json(provenance / "inputs.json", hashes)
    manifest = []
    for case in case_list:
        path = campaign / case["case_id"]
        path.mkdir()
        cluster, metadata = config_factory(case, memory_factory)
        write_json(path / "cluster.json", cluster)
        with (path / "workload.jsonl").open("w") as f:
            for i in range(case["concurrency"]):
                row=dict(input_toks=case["input_tokens"], output_toks=case["output_tokens"], arrival_time_ns=0)
                if "assigned_instances" in case:
                    row["assigned_instance_id"]=case["assigned_instances"][i]
                f.write(json.dumps(row) + "\n")
        case.update(metadata, cluster_sha256=digest(path / "cluster.json"),
                    workload_sha256=digest(path / "workload.jsonl"))
        manifest.append(case)
    write_json(campaign / "cases.json", manifest)


def run(campaign, only, timeout, workers=1, case_env=None):
    if type(workers) is not int or workers < 1:
        raise ValueError('workers must be a positive integer')
    provenance = campaign / "provenance"
    if subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True) != (provenance / "commit.txt").read_text():
        raise ValueError("Code commit changed since preparation")
    if subprocess.check_output(["git", "diff", "HEAD"], cwd=ROOT, text=True) != (provenance / "diff.txt").read_text():
        raise ValueError("Tracked working-tree changes differ from preparation")
    if subprocess.check_output(["git", "submodule", "status", "--recursive"], cwd=ROOT, text=True) != (provenance / "submodules.txt").read_text():
        raise ValueError("Submodules changed since preparation")
    for name, expected in json.loads((provenance / "inputs.json").read_text()).items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"Profile/model changed: {name}")
    cases = json.loads((campaign / "cases.json").read_text())
    if only and only not in {c["case_id"] for c in cases}:
        raise ValueError(f"Unknown case {only}")
    selected = [c for c in cases if not only or c["case_id"] == only]
    if len({c["case_id"] for c in selected}) != len(selected):
        raise ValueError("Duplicate case IDs")

    def run_case(c):
        path = campaign / c["case_id"]
        for item in ("cluster", "workload"):
            suffix = "json" if item == "cluster" else "jsonl"
            if digest(path / f"{item}.{suffix}") != c[f"{item}_sha256"]:
                raise ValueError(f"Input changed: {path}/{item}")
        if (path / "attempt.json").exists():
            print(f"Skipping previously attempted {c['case_id']}; use a new campaign to retry")
            return
        # serving changes cwd to astra-sim and prefixes input paths with ../.
        relative_path = path.relative_to(ROOT)
        cmd = [sys.executable, "-m", "serving",
               "--cluster-config", str(relative_path / "cluster.json"),
               "--dataset", str(relative_path / "workload.jsonl"),
               "--num-reqs", str(c["concurrency"]),
               "--max-num-seqs", "128", "--max-num-batched-tokens", str(c["batch_tokens"]),
               "--block-size", str(BLOCK), "--dtype", "bfloat16", "--kv-cache-dtype", "auto",
               "--request-routing-policy", c.get("routing_policy", "RR"), "--enable-chunked-prefill",
               "--no-enable-prefix-caching", "--no-cpu-prefix-tier", "--no-cpu-kv-swap",
               "--network-backend", "analytical", "--run-id", f"matching-{uuid.uuid4().hex}",
               "--output", str(relative_path / "requests.csv"), "--log-level", "INFO"]
        result = {"command": cmd, "status": "started"}
        write_json(path / "attempt.json", result)
        with (path / "run.log").open("w") as log:
            try:
                with subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                      start_new_session=True,
                                      env={**os.environ, "TEMPORARILY_DISABLE_PROTOBUF_VERSION_CHECK": "true",
                                           **(case_env(c) if case_env else {})}) as p:
                    try:
                        code = p.wait(timeout=timeout)
                        result.update(status="complete" if code == 0 else "failed",
                                      returncode=code)
                    except subprocess.TimeoutExpired:
                        os.killpg(p.pid, signal.SIGKILL)
                        p.wait()
                        result.update(status="timeout")
            except OSError as e:
                result.update(status="failed", error=str(e))
        write_json(path / "attempt.json", result)
        print(c["case_id"], result["status"], flush=True)

    if workers == 1:
        for c in selected:
            run_case(c)
    else:
        # Each subprocess has a unique run ID and private case output directory.
        print(f"Running {len(selected)} cases with up to {workers} workers", flush=True)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(run_case, selected))


def read_case(c, path):
    if json.loads((path / "attempt.json").read_text())["status"] != "complete":
        raise ValueError("Simulation did not complete")
    with (path / "requests.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != c["concurrency"] or len({r["request id"] for r in rows}) != len(rows):
        raise ValueError("Wrong request count or duplicate ID")
    for r in rows:
        if (int(r["instance id"]) != 0 or int(r["arrival"]) != 0 or
                int(r["input"]) != c["input_tokens"] or int(r["output"]) != c["output_tokens"] or
                int(r["scheduler_token_budget_at_first_schedule"]) != c["batch_tokens"]):
            raise ValueError("Observed request configuration does not match input")
        if int(r["TTFT"]) < 0 or int(r["TTFT"]) != int(r["simulator_ttft_ns"]):
            raise ValueError("Invalid TTFT")
    return rows


def compare(c, rows, legacy_evictions=0, coefficients=None):
    kwargs = {} if coefficients is None else dict(alpha=coefficients['alpha'], gamma=coefficients['gamma'][str(c['pp'])])
    p = predict_burst(pp=c["pp"], batch_tokens=c["batch_tokens"], kv_tokens=c["effective_k"],
                      input_tokens=c["input_tokens"], output_tokens=c["output_tokens"], concurrency=c["concurrency"], **kwargs)
    actual = [int(r["TTFT"]) / 1e6 for r in rows]
    preempts = sum(int(r["preempt_count"]) for r in rows)
    swaps = sum(int(r["swap_out_count"]) for r in rows)
    # Ranking is distributional only; do not claim nominal rank matches actual ID.
    errors = [a.ttft_ms - b for a, b in zip(sorted(p, key=lambda v: v.ttft_ms), sorted(actual))]
    pred = statistics.mean(v.ttft_ms for v in p)
    observed = statistics.mean(actual)
    return dict(case_id=c["case_id"], pp=c["pp"], category=c["category"], n=len(rows),
                status="clean" if preempts == swaps == legacy_evictions == 0 else "preemption_or_swap",
                preempts=preempts, swaps=swaps, legacy_evictions=legacy_evictions, effective_k=c["effective_k"],
                predicted_mean_ms=pred, sim_mean_ms=observed, bias_ms=pred-observed,
                sorted_rank_mae_ms=statistics.mean(map(abs, errors)),
                sim_queue_mean_ms=statistics.mean(int(r["queueing_before_ttft_ns"]) / 1e6 for r in rows),
                sim_prefill_mean_ms=statistics.mean(int(r["prefill_service_ns"]) / 1e6 for r in rows))


def analyze(campaign):
    out, failures = [], []
    for c in json.loads((campaign / "cases.json").read_text()):
        try:
            path = campaign / c["case_id"]
            # schedule_base legacy spill does not increment preempt_count.
            legacy_evictions = (path / "run.log").read_text().count("Eviction of the request")
            out.append(compare(c, read_case(c, path), legacy_evictions))
        except (OSError, ValueError, KeyError, TypeError) as e:
            failures.append(dict(case_id=c["case_id"], reason=str(e)))
    target = campaign / "analysis"
    target.mkdir(exist_ok=True)
    write_json(target / "failures.json", failures)
    write_json(target / "comparison.json", out)
    if out:
        with (target / "comparison.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(out[0]))
            writer.writeheader()
            writer.writerows(out)
    metrics = {}
    for pp in (1, 2):
        clean = [r for r in out if r["pp"] == pp and r["status"] == "clean"]
        if clean:
            errors = [r["bias_ms"] for r in clean]
            mean = statistics.mean(r["sim_mean_ms"] for r in clean)
            sst = sum((r["sim_mean_ms"] - mean)**2 for r in clean)
            sse = sum(e**2 for e in errors)
            metrics[str(pp)] = dict(n=len(clean), mae_ms=statistics.mean(map(abs, errors)),
                                    rmse_ms=math.sqrt(sse/len(errors)), bias_ms=statistics.mean(errors),
                                    r2=1-sse/sst if sst else None)
    write_json(target / "metrics.json", metrics)
    print(json.dumps(dict(completed=len(out), failures=failures, clean_metrics=metrics), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "analyze"))
    parser.add_argument("campaign", help="New or existing run label")
    parser.add_argument("--only")
    parser.add_argument("--timeout", type=int, default=600)
    args = parser.parse_args()
    if not args.campaign or not all(ch.isalnum() or ch in "-_" for ch in args.campaign):
        parser.error("Campaign must be a simple label")
    path = resolve_campaign(args.campaign)
    if args.action == "prepare":
        prepare(path)
    elif args.action == "run":
        run(path, args.only, args.timeout)
    else:
        analyze(path)


if __name__ == "__main__":
    main()
