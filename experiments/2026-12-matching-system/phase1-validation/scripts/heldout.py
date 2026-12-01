"""Validate fixed GH200 coefficients on previously unobserved cases."""
from campaign_paths import resolve_campaign, campaign_id
import argparse
import csv
import json
import math
import statistics
from smoke import EXP, prepare, run, read_case, compare, write_json, digest
from calibrate import calibration_cases
from smoke import cases as smoke_cases


def heldout_cases():
    # Each low-K case is paired with a high-K control at the same C.
    for pp in (1, 2):
        for b, l, o, m in ((2048,512,128,2), (8192,2048,64,3), (8192,1024,256,3)):
            h = b // l
            high = h + 3
            for category, c, slots in (("none",m+1,high), ("strong",m+1,m),
                                       ("weak",h+1,high), ("both",h+1,m)):
                yield dict(case_id=f"pp{pp}_b{b}_l{l}_o{o}_{category}", pp=pp,
                           concurrency=c, batch_tokens=b, input_tokens=l,
                           output_tokens=o, kv_tokens=slots*(l+o), category=category)


def signature(c):
    return tuple(c[k] for k in ("pp","batch_tokens","input_tokens","output_tokens","concurrency","kv_tokens"))


def summarize(rows):
    if not rows:
        return dict(n=0)
    errors = [r["calibrated_ms"]-r["sim_ms"] for r in rows]
    avg = statistics.mean(r["sim_ms"] for r in rows)
    sst = sum((r["sim_ms"]-avg)**2 for r in rows)
    sse = sum(e*e for e in errors)
    return dict(n=len(rows), mae_ms=statistics.mean(map(abs, errors)),
                rmse_ms=math.sqrt(sse/len(rows)), bias_ms=statistics.mean(errors),
                r2=1-sse/sst if sst else None)


def prepare_heldout(path, source):
    coeff = json.loads((source/"coefficients.json").read_text())
    expected = {"alpha": 0.02032981640625, "gamma": {"1": 5.651123858713064, "2": 5.676767775784311}}
    if any(coeff[k] != v for k,v in expected.items()):
        raise ValueError("Coefficients differ from frozen gh200cal01 result")
    prior = {signature(c) for c in list(calibration_cases())+list(smoke_cases())}
    cases = list(heldout_cases())
    if any(signature(c) in prior for c in cases):
        raise ValueError("Previously observed condition")
    prepare(path, cases)
    if coeff["profile_hashes"] != json.loads((path/"provenance/inputs.json").read_text()):
        raise ValueError("Profile/model mismatch")
    write_json(path/"frozen_coefficients.json", coeff)
    write_json(path/"frozen_coefficients_manifest.json",
               dict(sha256=digest(path/"frozen_coefficients.json"), source=campaign_id(source)))


def coefficients(path):
    manifest = json.loads((path/"frozen_coefficients_manifest.json").read_text())
    file = path/"frozen_coefficients.json"
    if digest(file) != manifest["sha256"]:
        raise ValueError("Frozen coefficient file changed")
    return json.loads(file.read_text())


def analyze(path):
    coeff = coefficients(path)
    rows, failures = [], []
    cases = json.loads((path/"cases.json").read_text())
    if [signature(c) for c in cases] != [signature(c) for c in heldout_cases()]:
        raise ValueError("Heldout case manifest changed")
    for c in cases:
        try:
            folder = path/c["case_id"]
            raw = read_case(c, folder)
            evictions = (folder/"run.log").read_text().count("Eviction of the request")
            result = compare(c, raw, evictions, coeff)
            rows.append(dict(**c, status=result["status"], preempts=result["preempts"],
                             swaps=result["swaps"], legacy_evictions=evictions,
                             sim_ms=result["sim_mean_ms"], calibrated_ms=result["predicted_mean_ms"],
                             bias_ms=result["bias_ms"], sim_queue_mean_ms=result["sim_queue_mean_ms"],
                             sim_prefill_mean_ms=result["sim_prefill_mean_ms"]))
        except (OSError, ValueError, KeyError, TypeError) as e:
            failures.append(dict(case_id=c["case_id"], reason=str(e)))
    metrics = {}
    for p in (1,2):
        all_pp = [r for r in rows if r["pp"]==p]
        clean = [r for r in all_pp if r["status"]=="clean"]
        metrics[str(p)] = dict(clean=summarize(clean), all_completed=summarize(all_pp),
                               by_category={cat:summarize([r for r in clean if r["category"]==cat])
                                            for cat in ("none","weak","strong","both")})
    target = path/"analysis"
    target.mkdir(exist_ok=True)
    if rows:
        with (target/"comparison.csv").open("w", newline="") as f:
            writer=csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    report=dict(planned=len(cases), completed=len(rows),
                nonclean=[r["case_id"] for r in rows if r["status"]!="clean"],
                failures=failures, metrics=metrics)
    write_json(target/"metrics.json",report)
    print(json.dumps(report,indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("prepare","run","analyze"))
    p.add_argument("campaign")
    p.add_argument("--source",default="gh200cal01")
    p.add_argument("--only")
    p.add_argument("--timeout",type=int,default=600)
    a=p.parse_args()
    def path(s):
        if not s or not all(ch.isalnum() or ch in "-_" for ch in s):
            p.error("Campaign must be a simple label")
        return resolve_campaign(s)
    target=path(a.campaign)
    if a.action=="prepare":
        prepare_heldout(target,path(a.source))
    elif a.action=="run":
        coefficients(target)
        run(target,a.only,a.timeout)
    else:
        analyze(target)


if __name__=="__main__":
    main()
