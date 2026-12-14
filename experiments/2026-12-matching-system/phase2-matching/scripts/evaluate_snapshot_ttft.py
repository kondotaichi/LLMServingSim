"""Read-only match09a reanalysis; write a new, never overwritten output directory."""
import argparse
import ast
from collections import Counter
from dataclasses import asdict
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import statistics as st
import subprocess
import time

from snapshot_ttft import (Coefficients, METHODS, Unsupported, fingerprint,
                           normalize_snapshot, predict, read_decision_prefix)


ROOT = Path(__file__).resolve().parents[4]
PHASE = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frozen_coefficients():
    path = PHASE.parent / "phase1-validation/scripts/multi.py"
    values = [ast.literal_eval(n.value) for n in ast.parse(path.read_text()).body
              if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "FROZEN" for t in n.targets)]
    if len(values) != 1:
        raise ValueError("Expected one frozen calibration")
    v = values[0]
    return Coefficients(v["alpha"], v["gamma"]["1"], v["gamma"]["2"])


def settings(folder, case, raw):
    attempt = json.loads((folder/"attempt.json").read_text())
    if attempt["status"] != "complete" or attempt["returncode"] != 0:
        raise ValueError("Incomplete source case")
    command = attempt["command"]

    def flag(name, default=None):
        return command[command.index(name)+1] if name in command else default

    if (flag("--dtype") != "bfloat16" or flag("--kv-cache-dtype") != "auto"
            or flag("--request-routing-policy") != "NEAREST"):
        raise Unsupported("unsupported_run_mode")
    for name in ("--enable-chunked-prefill", "--no-enable-prefix-caching", "--no-cpu-prefix-tier", "--no-cpu-kv-swap"):
        if name not in command:
            raise Unsupported("unsupported_run_mode")
    config = json.loads((folder/"cluster.json").read_text())
    instances = [i for node in config["nodes"] for i in node["instances"]]
    if len(instances) != 1:
        raise Unsupported("unsupported_instance_count")
    inst = instances[0]
    if (inst["hardware"] != "GH200" or inst["model_name"] != "meta-llama/Llama-3.1-8B-Instruct"
            or inst.get("pd_type") or inst.get("dp_group")):
        raise Unsupported("unsupported_hardware_or_mode")
    for key, path in (("cluster_sha256", folder/"cluster.json"), ("workload_sha256", folder/"workload.jsonl")):
        if digest(path) != case[key]:
            raise ValueError("Source input hash mismatch")
    m = raw["instances"][0]
    background = m["waiting"]+[r for b in m["inflight"] for r in b["requests"]]
    for r in background:
        i = r["id"]
        if (i not in (0, 1) or [r["input_tokens"], r["output_tokens"]] != case["request_lengths"][i]
                or r["arrival_ns"] != case["arrivals"][i]):
            raise ValueError("Background metadata mismatch")
    if (int(flag("--max-num-seqs")) != m["max_num_seqs"] or
            int(flag("--max-num-batched-tokens")) != m["batch_tokens"] or
            inst["pp_size"] != m["pp"] or inst["tp_size"] != m["tp"] or
            m["kv_budget_bytes"] != case["effective_k"]*case["kv_bytes_per_token_per_rank"]):
        raise ValueError("Configuration/snapshot mismatch")
    return dict(block_size=int(flag("--block-size")),
                long_prefill_threshold=int(flag("--long-prefill-token-threshold", "0")),
                prioritize_prefill="--prioritize-prefill" in command)


def outcomes(folder, case, decision):
    with (folder/"requests.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 3 or {int(r["request id"]) for r in rows} != {0, 1, 2}:
        raise ValueError("Unexpected outcome population")
    r = next(r for r in rows if int(r["request id"]) == case["target_id"])
    arrival = int(r["arrival"])
    ttft = int(r["TTFT"])
    if arrival != case["arrivals"][case["target_id"]] or ttft != int(r["simulator_ttft_ns"]):
        raise ValueError("Outcome mismatch")
    latency = (arrival+ttft-decision)/1e6
    queue = (int(r["queueing_before_ttft_ns"])-(decision-arrival))/1e6
    service = int(r["prefill_service_ns"])/1e6
    if latency < 0 or queue < 0 or abs(latency-queue-service) > 1e-7:
        raise ValueError("Outcome timing decomposition mismatch")
    return dict(observed_decision_ms=latency, observed_arrival_ms=ttft/1e6,
                observed_queue_ms=queue, observed_service_ms=service,
                observed_first_schedule_ms=(int(r["first_schedule_time_ns"])-decision)/1e6,
                preempt_count=sum(int(r["preempt_count"]) for r in rows),
                swap_out_count=sum(int(r["swap_out_count"]) for r in rows))


def batch_diagnostic(log, decision, first_token, prediction):
    """Outcome-only structural check, never supplied to the predictor."""
    current = None
    finished_batch = None
    batches = {}
    for line in log.splitlines():
        event = re.search(r"\[Controller\].*iteration (\d+) finished, (\d+) cycles", line)
        if event:
            iteration, current = map(int, event.groups())
            finished_batch = iteration-1
            if iteration-1 in batches:
                batches[iteration-1]["end_ns"] = current
        batch = re.search(r"\[TraceGenerator\].*Batch #(\d+):.*total_len=(\d+) req_ids=(\[[^]]*\])", line)
        if batch and current is not None and decision <= current < first_token:
            bid, tokens, ids = batch.groups()
            batches[int(bid)] = dict(start_ns=current, tokens=int(tokens), ids=json.loads(ids), prefill={})
        prefill = re.search(r"MATCHING_PREFILL req=(\d+) tokens=(\d+)", line)
        if prefill and finished_batch in batches:
            i, tokens = map(int, prefill.groups())
            batches[finished_batch]["prefill"][i] = tokens
    observed = [b for b in batches.values() if b.get("end_ns", first_token+1) <= first_token]
    predicted = [b for b in prediction.get("trace", []) if b["kind"] == "batch"]
    aligned = len(observed) == len(predicted) and all(
        o["ids"] == [i for i, q in p["scheduled"]] and
        o["tokens"] == sum(q for i, q in p["scheduled"]) and
        [(i, o["prefill"].get(i, 1)) for i in o["ids"]] == [tuple(pair) for pair in p["scheduled"]]
        for o, p in zip(observed, predicted))
    by_type = {}
    if aligned:
        for o, p in zip(observed, predicted):
            label = "mixed" if p["prefill_tokens"] and p["num_decode"] else (
                "prefill_only" if p["prefill_tokens"] else "decode_only")
            group = by_type.setdefault(label, dict(n=0, observed_ms=0.0, predicted_ms=0.0, bias_ms=0.0))
            observed_ms = (o["end_ns"]-o["start_ns"])/1e6
            group["n"] += 1
            group["observed_ms"] += observed_ms
            group["predicted_ms"] += p["duration_ms"]
            group["bias_ms"] += p["duration_ms"]-observed_ms
    return dict(observed_batches=len(observed), predicted_batches=len(predicted),
                batch_sequence_aligned=aligned,
                aligned_by_batch_type=by_type,
                aligned_duration_bias_ms=sum(p["duration_ms"]-(o["end_ns"]-o["start_ns"])/1e6
                    for o, p in zip(observed, predicted)) if aligned else None)


def metrics(rows):
    good = [r for r in rows if r["status"] == "supported"]
    result = dict(total=len(rows), supported=len(good), coverage=len(good)/len(rows) if rows else None,
                  reasons=dict(Counter(r["reason"] for r in rows if r["status"] != "supported")))
    if not good:
        return result
    errors = [r["error_ms"] for r in good]
    mean_y = st.mean(r["observed_decision_ms"] for r in good)
    sst = sum((r["observed_decision_ms"]-mean_y)**2 for r in good)
    ape = [abs(r["error_ms"])/r["observed_decision_ms"]*100 for r in good if r["observed_decision_ms"] > 0]
    result.update(mae_ms=st.mean(map(abs, errors)), rmse_ms=math.sqrt(st.mean(e*e for e in errors)),
                  bias_ms=st.mean(errors), mape_pct=st.mean(ape) if ape else None,
                  mape_n=len(ape), r2=1-sum(e*e for e in errors)/sst if sst else None,
                  max_abs_error_ms=max(map(abs, errors)),
                  queue_mae_ms=st.mean(abs(r["queue_error_ms"]) for r in good),
                  service_mae_ms=st.mean(abs(r["service_error_ms"]) for r in good))
    return result


def analyze(source, output):
    if output.exists():
        raise FileExistsError("Output already exists; choose a new directory")
    if source.resolve() in output.resolve().parents:
        raise ValueError("Output must be outside the source campaign")
    coeff = frozen_coefficients()
    cases = json.loads((source/"cases.json").read_text())
    if len(cases) != 16 or len({c["case_id"] for c in cases}) != 16:
        raise ValueError("Expected the 16-case match09a campaign")
    rows, snapshots, traces, timings, diagnostics = [], {}, {}, [], {}
    for case in cases:
        folder = source/case["case_id"]
        with (folder/"run.log").open() as stream:
            raw, event = read_decision_prefix(stream)
        target = case["target_id"]
        output_tokens = raw["output_tokens"]-(raw["input_tokens"] if raw["schema"] == "matching09a_v1" else 0)
        if (raw["target_id"] != target or raw["nominal_arrival_ns"] != case["arrivals"][target]
                or [raw["input_tokens"], output_tokens] != case["request_lengths"][target]):
            raise ValueError("Target metadata mismatch")
        try:
            snapshot = normalize_snapshot(raw, event, **settings(folder, case, raw))
            snapshots[case["case_id"]] = asdict(snapshot)
            predictions = []
            for method in METHODS:
                start = time.perf_counter_ns()
                predictions.append(predict(snapshot, coeff, method))
                timings.append(dict(case_id=case["case_id"], method=method,
                                    predict_us=(time.perf_counter_ns()-start)/1000))
        except Unsupported as exc:
            predictions = [dict(method=m, status="unsupported", reason=str(exc)) for m in METHODS]
        # Outcome files are read only after all predictions for this snapshot.
        obs = outcomes(folder, case, raw["decision_ns"])
        log = (folder/"run.log").read_text()
        for prediction in predictions:
            method = prediction["method"]
            traces[f'{case["case_id"]}/{method}'] = prediction.pop("trace", [])
            row = dict(case_id=case["case_id"], kv_tokens=case["kv_tokens"], category=case["category"],
                       nominal_arrival_ms=raw["nominal_arrival_ns"]/1e6,
                       decision_ms=raw["decision_ns"]/1e6,
                       routing_lag_ms=(raw["decision_ns"]-raw["nominal_arrival_ns"])/1e6,
                       **obs, **prediction)
            if prediction["status"] == "supported":
                row.update(error_ms=prediction["decision_latency_ms"]-obs["observed_decision_ms"],
                           queue_error_ms=prediction["queue_ms"]-obs["observed_queue_ms"],
                           service_error_ms=prediction["service_ms"]-obs["observed_service_ms"])
                diagnostic = batch_diagnostic(log, raw["decision_ns"],
                    raw["decision_ns"]+round(obs["observed_decision_ms"]*1e6),
                    dict(prediction, trace=traces[f'{case["case_id"]}/{method}']))
                diagnostics[f'{case["case_id"]}/{method}'] = diagnostic
                row.update({k: v for k, v in diagnostic.items() if k != "aligned_by_batch_type"})
            rows.append(row)
    common = set.intersection(*({r["case_id"] for r in rows if r["method"] == m and r["status"] == "supported"} for m in METHODS))
    report = dict(note="Development reanalysis; known output lengths; no refit, simulator run, or matching evaluation. All predictions target decision-to-first-token.",
                  coefficients=asdict(coeff), coefficient_hash=fingerprint(asdict(coeff)),
                  methods={m: metrics([r for r in rows if r["method"] == m]) for m in METHODS},
                  common_supported={m: metrics([r for r in rows if r["method"] == m and r["case_id"] in common]) for m in METHODS},
                  boundary_adapted=sum(s["boundary_applied"] for s in snapshots.values()),
                  native_running=sum(s["inflight"] is not None for s in snapshots.values()),
                  by_group={})
    report["full_async_aligned_batch_errors"] = {}
    for key, diagnostic in diagnostics.items():
        if not key.endswith("/full_asynchronous"):
            continue
        for kind, values in diagnostic["aligned_by_batch_type"].items():
            group = report["full_async_aligned_batch_errors"].setdefault(kind, dict(n=0, observed_ms=0.0, predicted_ms=0.0, bias_ms=0.0))
            for field, value in values.items():
                group[field] += value
    for key in ("kv_tokens", "category", "nominal_arrival_ms"):
        report["by_group"][key] = {str(value): {m: metrics([r for r in rows if r[key] == value and r["method"] == m])
            for m in METHODS} for value in sorted({r[key] for r in rows})}
    sources = [source/"cases.json", source/"provenance/inputs.json"]
    sources += [source/c["case_id"]/name for c in cases
                for name in ("run.log", "requests.csv", "workload.jsonl", "cluster.json", "attempt.json")]
    code = [Path(__file__), Path(__file__).with_name("snapshot_ttft.py"),
            Path(__file__).with_name("test_snapshot_ttft.py"),
            PHASE.parent/"phase1-validation/scripts/multi.py"]
    provenance = dict(source_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                      source_sha256={str(p.relative_to(ROOT)): digest(p) for p in sources},
                      code_sha256={str(p.relative_to(ROOT)): digest(p) for p in code},
                      profile_manifest=json.loads((source/"provenance/inputs.json").read_text()),
                      command="python3 experiments/2026-12-matching-system/phase2-matching/scripts/evaluate_snapshot_ttft.py --output " + str(output),
                      limitations="Original match09a dirty execution provenance remains unverified; code hashes identify this implementation before commit.")
    output.mkdir(parents=True, exist_ok=False)
    for name, data in (("metrics", report), ("snapshots", snapshots), ("event_traces", traces),
                       ("provenance", provenance), ("prediction_runtime", timings), ("batch_diagnostics", diagnostics)):
        (output/f"{name}.json").write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")
    with (output/"predictions.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r)),
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=PHASE/"results/gh200match09a")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(analyze(args.source.resolve(), args.output), indent=2))
