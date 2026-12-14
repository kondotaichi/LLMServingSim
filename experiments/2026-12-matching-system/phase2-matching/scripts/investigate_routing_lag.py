"""Read-only match09a audit and isolated replay of the current loop prefix.

Uses only the standard library. Does not run or modify ASTRA-Sim, import the
simulator entry point, or write into an existing campaign.
"""
import ast
import csv
import hashlib
import json
from pathlib import Path
import re
import statistics
import subprocess
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[4]
CAMPAIGN = ROOT / "experiments/2026-12-matching-system/phase2-matching/results/gh200match09a"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replay_prefix():
    source = ROOT / "serving/__main__.py"
    tree = ast.parse(source.read_text())
    loops = [node for node in ast.walk(tree) if isinstance(node, ast.While)
             and node.body and "controller.read_wait(p)" in ast.unparse(node.body[0])]
    if len(loops) != 1:
        raise ValueError("Expected one simulation loop")
    body = loops[0].body
    route_index = next(i for i, node in enumerate(body)
                       if "router.route_arrived_requests(current)" in ast.unparse(node))
    done_index = next(i for i, node in enumerate(body)
                      if "schedulers[instance_id].add_done" in ast.unparse(node))
    assert route_index < done_index
    code = compile(ast.Module(body=body[:route_index + 1], type_ignores=[]),
                   str(source), "exec")
    finish = 40576389
    arrivals = [0, 1, 10000000, finish - 1, finish, finish + 1]
    routed = {}

    def route(now):
        for arrival in arrivals:
            if arrival <= now and arrival not in routed:
                routed[arrival] = now

    controller = SimpleNamespace(read_wait=lambda p: [None, None],
                                 parse_output=lambda line: event)
    router = SimpleNamespace(route_arrived_requests=route,
                             maybe_proactive_kv_prewarm=lambda now: None)
    state = dict(controller=controller, router=router, p=None,
                 dataset="synthetic", current=0)
    for tick in (1, finish, 61902430):
        event = dict(sys=0, id=1, cycle=tick)
        exec(code, state)
    assert routed[10000000] == finish
    assert routed[finish - 1] == routed[finish] == finish
    assert routed[finish + 1] == 61902430
    return dict(kind="source-extracted loop prefix; mocked IPC and routing sink",
                route_before_add_done=True,
                cases=[dict(arrival_ns=a, legacy_decision_ns=routed[a],
                            lag_ns=routed[a]-a,
                            proposed_arrival_event_ns=a) for a in arrivals])


def audit():
    rows = []
    hashes = {}
    manifest = CAMPAIGN / "cases.json"
    hashes[str(manifest.relative_to(ROOT))] = digest(manifest)
    for case in json.loads(manifest.read_text()):
        folder = CAMPAIGN / case["case_id"]
        for name in ("run.log", "requests.csv", "workload.jsonl", "cluster.json", "attempt.json"):
            path = folder / name
            hashes[str(path.relative_to(ROOT))] = digest(path)
        assert json.loads((folder / "attempt.json").read_text())["status"] == "complete"
        lines = (folder / "run.log").read_text().splitlines()
        snapshots = [(i, json.JSONDecoder().raw_decode(line.split("MATCHING_09A ", 1)[1])[0])
                     for i, line in enumerate(lines) if "MATCHING_09A " in line]
        assert len(snapshots) == 1
        index, snap = snapshots[0]
        events = [(i, int(m[1])) for i, line in enumerate(lines[:index])
                  if (m := re.search(r"iteration \d+ finished, (\d+) cycles", line))]
        assert events and events[-1][1] == snap["decision_ns"]
        target = case["target_id"]
        assert snap["target_id"] == target
        assert snap["nominal_arrival_ns"] == case["arrivals"][target]
        with (folder / "requests.csv").open(newline="") as stream:
            records = list(csv.DictReader(stream))
        request = next(r for r in records if int(r["request id"]) == target)
        arrival, decision = snap["nominal_arrival_ns"], snap["decision_ns"]
        assert int(request["arrival"]) == arrival
        first = arrival + int(request["TTFT"])
        assert first >= decision >= arrival
        rows.append(dict(case_id=case["case_id"], arrival_ns=arrival,
                         decision_ns=decision, routing_lag_ms=(decision-arrival)/1e6,
                         preceding_event_ns=events[-2][1] if len(events)>1 else None,
                         snapshot_line=index+1, completion_line=events[-1][0]+1,
                         arrival_ttft_ms=(first-arrival)/1e6,
                         decision_ttft_ms=(first-decision)/1e6))
    assert len(rows) == 16
    for name in ("serving/__main__.py", "serving/core/controller.py",
                 "serving/core/router.py", "serving/core/matching_snapshot.py",
                 "serving/core/scheduler.py",
                 "experiments/2026-12-matching-system/phase1-validation/scripts/multi.py"):
        hashes[name] = digest(ROOT / name)
    lag = [r["routing_lag_ms"] for r in rows]
    archived = json.loads((CAMPAIGN / "analysis/metrics.json").read_text())
    assert abs(statistics.mean(lag)-archived["routing_lag_ms"]["mean"]) < 1e-10
    return dict(source_head=subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                scope="archived-log reanalysis and mocked loop replay; no new full simulator run",
                cases=rows, summary=dict(n=len(rows), mean_lag_ms=statistics.mean(lag),
                    median_lag_ms=statistics.median(lag), max_lag_ms=max(lag),
                    mean_arrival_ttft_ms=statistics.mean(r["arrival_ttft_ms"] for r in rows),
                    mean_decision_ttft_ms=statistics.mean(r["decision_ttft_ms"] for r in rows)),
                replay=replay_prefix(), sha256=hashes)


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
