"""Independent GH200 component calibration; never fit total TTFT."""

from campaign_paths import resolve_campaign, campaign_id
import argparse
import json
import math
from pathlib import Path
import statistics

from smoke import EXP, prepare, run, read_case, compare, write_json, digest


def calibration_cases():
    for pp in (1, 2):
        for length in (512, 2048, 4096):
            yield dict(case_id=f"pp{pp}_alpha_l{length}", pp=pp,
                       concurrency=1, batch_tokens=4096, input_tokens=length,
                       output_tokens=16, kv_tokens=8192, category="alpha")
        for output in (128, 256, 512):
            for label, slots in (("low", 2), ("high", 8)):
                yield dict(case_id=f"pp{pp}_gamma_o{output}_{label}", pp=pp,
                           concurrency=4, batch_tokens=4096, input_tokens=1024,
                           output_tokens=output, kv_tokens=slots*(1024+output),
                           category=f"gamma_{label}")


def slope(points):
    if not points or any(x <= 0 or y <= 0 or not math.isfinite(y) for x, y in points):
        raise ValueError("Calibration needs positive finite component observations")
    return sum(x*y for x, y in points) / sum(x*x for x, _ in points)


def checked_compare(c, campaign, coefficients=None):
    path = campaign / c["case_id"]
    rows = read_case(c, path)
    evictions = (path / "run.log").read_text().count("Eviction of the request")
    return compare(c, rows, evictions, coefficients)


def fit(campaign, allow_clean_subset=False):
    cases = json.loads((campaign / "cases.json").read_text())
    expected = list(calibration_cases())
    if len(cases) != len(expected) or any(
        any(c.get(k) != v for k, v in e.items()) or c.get("effective_k") != e["kv_tokens"]
        for c, e in zip(cases, expected)
    ):
        raise ValueError("Unexpected calibration manifest")
    rows = {}
    for c in cases:
        r = checked_compare(c, campaign)
        rows[c["case_id"]] = r

    nonclean = [dict(case_id=r["case_id"], preempts=r["preempts"],
                     swaps=r["swaps"], legacy_evictions=r["legacy_evictions"])
                for r in rows.values() if r["status"] != "clean"]
    excluded_outputs = sorted({
        c["output_tokens"] for c in cases
        if c["category"].startswith("gamma_") and rows[c["case_id"]]["status"] != "clean"
    })
    report = dict(nonclean=nonclean, excluded_gamma_outputs=excluded_outputs,
                  gamma_outputs_used=[o for o in (128, 256, 512) if o not in excluded_outputs],
                  case_observations=list(rows.values()))
    write_json(campaign/"calibration_diagnostics.json", report)
    print(json.dumps({k:v for k,v in report.items() if k != "case_observations"}, indent=2))
    if any(rows[c["case_id"]]["status"] != "clean" for c in cases if c["category"] == "alpha"):
        raise ValueError("Non-clean alpha case; calibration aborted")
    if nonclean and not allow_clean_subset:
        raise ValueError("Non-clean calibration cases; see calibration_diagnostics.json")
    if len(report["gamma_outputs_used"]) < 2:
        raise ValueError("Fewer than two common clean gamma output lengths; new calibration needed")

    prefill = []
    gamma_points = {"1": [], "2": []}
    for c in cases:
        r = rows[c["case_id"]]
        if c["category"] == "alpha":
            prefill.append(dict(pp=c["pp"], tokens=c["input_tokens"],
                                observed_ms=r["sim_prefill_mean_ms"]))
        elif c["category"] == "gamma_low" and c["output_tokens"] not in excluded_outputs:
            high = rows[c["case_id"].replace("_low", "_high")]
            # M=2, C=4 gives mean nominal wave index 0.5.
            x = (c["output_tokens"] - 1) * 0.5
            y = r["sim_queue_mean_ms"] - high["sim_queue_mean_ms"]
            gamma_points[str(c["pp"])].append(dict(output=c["output_tokens"],
                                                       x=x, observed_ms=y))
    coefficients = dict(
        alpha=slope([(r["tokens"], r["observed_ms"]) for r in prefill]),
        gamma={p:slope([(r["x"], r["observed_ms"]) for r in points])
               for p, points in gamma_points.items()},
        alpha_by_pp={str(p):slope([(r["tokens"], r["observed_ms"]) for r in prefill if r["pp"] == p])
                     for p in (1, 2)},
        source_campaign=campaign_id(campaign),
        calibration_scope="common_clean_subset" if excluded_outputs else "all_cases",
        excluded_gamma_outputs=excluded_outputs,
        nonclean_cases=nonclean,
        profile_hashes=json.loads((campaign/"provenance/inputs.json").read_text()),
        prefill_points=prefill, gamma_points=gamma_points,
    )
    write_json(campaign/"coefficients.json", coefficients)
    print(json.dumps(coefficients, indent=2))


def evaluate(campaign, target):
    coefficients = json.loads((campaign/"coefficients.json").read_text())
    if campaign == target:
        raise ValueError("Calibration and evaluation campaigns must differ")
    if coefficients["profile_hashes"] != json.loads((target/"provenance/inputs.json").read_text()):
        raise ValueError("Profile/model hashes differ across campaigns")
    cases = json.loads((target/"cases.json").read_text())
    def signature(c):
        return tuple(c[k] for k in ("pp", "batch_tokens", "input_tokens", "output_tokens", "concurrency", "kv_tokens"))
    training = {signature(c) for c in calibration_cases()}
    if any(signature(c) in training for c in cases):
        raise ValueError("Evaluation overlaps calibration conditions")
    out = []
    for c in cases:
        frozen = checked_compare(c, target)
        calibrated = checked_compare(c, target, coefficients)
        out.append(dict(case_id=c["case_id"], pp=c["pp"], status=frozen["status"],
                        sim_ms=frozen["sim_mean_ms"], original_ms=frozen["predicted_mean_ms"],
                        calibrated_ms=calibrated["predicted_mean_ms"]))
    metrics = {}
    for p in (1, 2):
        selected = [r for r in out if r["pp"] == p and r["status"] == "clean"]
        if not selected:
            continue
        mean = statistics.mean(r["sim_ms"] for r in selected)
        sst = sum((r["sim_ms"]-mean)**2 for r in selected)
        metrics[str(p)] = {}
        for key in ("original_ms", "calibrated_ms"):
            errors = [r[key]-r["sim_ms"] for r in selected]
            sse = sum(e*e for e in errors)
            metrics[str(p)][key] = dict(n=len(errors), mae_ms=statistics.mean(map(abs, errors)),
                                         rmse_ms=math.sqrt(sse/len(errors)), bias_ms=statistics.mean(errors),
                                         r2=1-sse/sst if sst else None)
    report = dict(target=campaign_id(target), calibration=campaign_id(campaign), rows=out, metrics=metrics)
    write_json(campaign/f"evaluation_{campaign_id(target)}.json", report)
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "fit", "evaluate"))
    parser.add_argument("campaign")
    parser.add_argument("--target")
    parser.add_argument("--allow-clean-subset", action="store_true",
                        help="Permit gamma fit on at least two common clean output lengths")
    parser.add_argument("--only")
    parser.add_argument("--timeout", type=int, default=600)
    a = parser.parse_args()
    def path(name):
        if not name or not all(ch.isalnum() or ch in "-_" for ch in name):
            parser.error("Campaign names must be simple labels")
        return resolve_campaign(name)
    c = path(a.campaign)
    if a.action == "prepare":
        prepare(c, calibration_cases())
    elif a.action == "run":
        run(c, a.only, a.timeout)
    elif a.action == "fit":
        fit(c, a.allow_clean_subset)
    else:
        evaluate(c, path(a.target))


if __name__ == "__main__":
    main()
