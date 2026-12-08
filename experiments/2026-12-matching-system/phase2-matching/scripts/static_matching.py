"""Phase 2A-1: static eight-candidate, single-target matching evaluation."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import random
import re
import statistics as st
import sys

PHASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PHASE.parent / "phase1-validation" / "scripts"))
from smoke import prepare, run, read_case, write_json, digest
from campaign_paths import resolve_campaign, campaign_id
from heldout import coefficients
from multi import FROZEN
from components import clean
from ideal import trace_counts
from ttft_capacity import predict_capacity_prefill

LOADS = [0, 1, 2, 4, 8, 12, 16, 32]
SLOTS = [2, 4, 8, 16]


def cases(trials, seed):
    rng = random.Random(seed)
    for t in range(trials):
        l, o = [(512, 64), (1024, 64), (512, 128), (1024, 128)][t % 4]
        mode = ("uniform_k", "mixed_k", "positive", "negative", "mixed_k")[t % 5]
        # Include busy-only trials; an idle candidate in every trial would trivialize selection.
        loads = rng.sample(LOADS, 8) if t % 3 == 0 else rng.choices(LOADS[2:] if t % 3 == 1 else LOADS[1:], k=8)
        if mode == "uniform_k":
            slots = [rng.choice(SLOTS)] * 8
        elif mode in ("positive", "negative"):
            slots = [SLOTS[LOADS.index(n)//2] for n in loads]
            if mode == "negative":
                slots = [SLOTS[-1-SLOTS.index(m)] for m in slots]
        else:
            slots = rng.choices(SLOTS, k=8)
        tie_order = rng.sample(range(8), 8)
        for i, (n, m) in enumerate(zip(loads, slots)):
            yield dict(case_id=f"t{t:04d}_g{i}", trial=t, candidate=i, seed=seed,
                       category=mode, tie_priority=tie_order.index(i),
                       pp=1, batch_tokens=4096, input_tokens=l, output_tokens=o,
                       kv_tokens=m*(l+o), concurrency=n+1, background=n,
                       target_id=n, assigned_instances=[0]*(n+1),
                       routing_policy="NEAREST")


def predict(c, coeff):
    p = predict_capacity_prefill(pp=1, batch_tokens=c["batch_tokens"],
        kv_tokens=c["effective_k"], input_tokens=c["input_tokens"],
        output_tokens=c["output_tokens"], concurrency=c["concurrency"],
        alpha=coeff["alpha"], gamma=coeff["gamma"]["1"])[c["target_id"]]
    return dict(pred_prefill_ms=p.prefill_ms, pred_weak_ms=p.weak_ms,
                pred_strong_ms=p.strong_ms, pred_ttft_ms=p.ttft_ms)


def prepare_campaign(path, source, trials, seed):
    coeff = json.loads((source/"coefficients.json").read_text())
    if any(coeff[k] != v for k, v in FROZEN.items()):
        raise ValueError("Unexpected calibration coefficients")
    prepare(path, cases(trials, seed))
    if coeff["profile_hashes"] != json.loads((path/"provenance/inputs.json").read_text()):
        raise ValueError("Profile mismatch")
    write_json(path/"frozen_coefficients.json", coeff)
    write_json(path/"frozen_coefficients_manifest.json",
               dict(sha256=digest(path/"frozen_coefficients.json"), source=campaign_id(source)))
    write_json(path/"design.json", dict(trials=trials, seed=seed))
    manifest = json.loads((path/"cases.json").read_text())
    write_json(path/"predictions.json", {c["case_id"]: predict(c, coeff) for c in manifest})


def validate_design(path):
    coeff = coefficients(path)
    design = json.loads((path/"design.json").read_text())
    manifest = json.loads((path/"cases.json").read_text())
    expected = list(cases(**design))
    if len(manifest) != len(expected) or any(
        any(c.get(k) != v for k, v in e.items()) or c["effective_k"] != c["kv_tokens"]
        for c, e in zip(manifest, expected)):
        raise ValueError("Case manifest mismatch")
    predictions = json.loads((path/"predictions.json").read_text())
    if predictions != {c["case_id"]: predict(c, coeff) for c in manifest}:
        raise ValueError("Predictions changed after preparation")
    return manifest, predictions


def measure(c, folder, prediction):
    raw = read_case(c, folder)
    ids = {int(r["request id"]): r for r in raw}
    if set(ids) != set(range(c["concurrency"])):
        raise ValueError("Unexpected request IDs")
    r = ids[c["target_id"]]
    pf, q, tt = (int(r[k])/1e6 for k in ("prefill_service_ns", "queueing_before_ttft_ns", "TTFT"))
    if abs(pf+q-tt) > 1e-5:
        raise ValueError("Target TTFT decomposition not closed")
    times = [int(x["first_schedule_time_ns"]) for x in raw]
    if min(times) < 0:
        raise ValueError("Invalid first schedule time")
    target_time = int(r["first_schedule_time_ns"])
    log = (folder/"run.log").read_text()
    split = trace_counts(log, raw, c["input_tokens"])
    # Last nominal rank permits ties within the same scheduled batch.
    rank_ok = target_time == max(times)
    first = list(dict.fromkeys(int(x) for x in re.findall(r"MATCHING_PREFILL req=(\d+) tokens=\d+", log)))
    trace_last = (first[-1] == c["target_id"]) if set(first) == set(ids) else None
    return dict(**prediction, obs_prefill_ms=pf, obs_queue_ms=q, obs_ttft_ms=tt,
                clean=clean(raw, folder), split_requests=split, rank_ok=rank_ok,
                trace_target_last=trace_last, target_first_schedule_ns=target_time,
                first_schedule_ties=times.count(target_time))


def quantile(values, p):
    v = sorted(values)
    a = (len(v)-1)*p
    lo, hi = math.floor(a), math.ceil(a)
    return v[lo]+(a-lo)*(v[hi]-v[lo])


def ranks(values):
    return [1+sum(y < x for y in values)+(values.count(x)-1)/2 for x in values]


def spearman(a, b):
    x, y = ranks(a), ranks(b)
    ax, ay = st.mean(x), st.mean(y)
    den = math.sqrt(sum((v-ax)**2 for v in x)*sum((v-ay)**2 for v in y))
    return sum((v-ax)*(w-ay) for v, w in zip(x,y))/den if den else None


def select(rows):
    if len(rows) != 8 or {r["candidate"] for r in rows} != set(range(8)):
        raise ValueError("Selection requires all eight candidates")
    baseline = min(rows, key=lambda r: (-r["effective_k"], r["tie_priority"]))
    proposed = min(rows, key=lambda r: (r["pred_ttft_ms"], r["tie_priority"]))
    oracle = min(rows, key=lambda r: (r["obs_ttft_ms"], r["tie_priority"]))
    best = oracle["obs_ttft_ms"]
    out = dict(trial=oracle["trial"], category=oracle["category"],
               oracle=oracle["candidate"], oracle_ms=best,
               oracle_ties=sum(r["obs_ttft_ms"]==best for r in rows),
               baseline_ties=sum(r["effective_k"]==baseline["effective_k"] for r in rows),
               proposed_ties=sum(r["pred_ttft_ms"]==proposed["pred_ttft_ms"] for r in rows),
               disagree=baseline["candidate"]!=proposed["candidate"],
               clean=all(r["clean"] for r in rows),
               unsplit=all(r["split_requests"]==0 for r in rows),
               rank_ok=all(r["rank_ok"] for r in rows),
               spearman=spearman([r["pred_ttft_ms"] for r in rows],
                                 [r["obs_ttft_ms"] for r in rows]))
    errors = [r["pred_ttft_ms"]-r["obs_ttft_ms"] for r in rows]
    out.update(mae_ms=st.mean(map(abs, errors)), mse_ms2=st.mean(e*e for e in errors),
               bias_ms=st.mean(errors))
    for name, row in (("baseline",baseline), ("proposed",proposed)):
        tt = row["obs_ttft_ms"]
        out.update({name:row["candidate"], name+"_ms":tt, name+"_regret_ms":tt-best,
                    name+"_match":tt==best, name+"_within_1ms":tt-best<=1})
    return out


def distribution(values):
    return dict(mean=st.mean(values), median=quantile(values,.5), p90=quantile(values,.9),
                p95=quantile(values,.95), p99=quantile(values,.99))


def summarize(rows):
    if not rows:
        return dict(n=0)
    result = dict(n=len(rows), disagreement_rate=st.mean(r["disagree"] for r in rows),
                  capacity_tie_rate=st.mean(r["baseline_ties"]>1 for r in rows),
                  candidate_mae_ms=st.mean(r["mae_ms"] for r in rows),
                  candidate_rmse_ms=math.sqrt(st.mean(r["mse_ms2"] for r in rows)),
                  candidate_bias_ms=st.mean(r["bias_ms"] for r in rows))
    corr = [r["spearman"] for r in rows if r["spearman"] is not None]
    result.update(spearman_mean=st.mean(corr) if corr else None, spearman_defined=len(corr))
    for method in ("baseline","proposed"):
        vals = [r[method+"_ms"] for r in rows]
        result[method] = dict(accuracy=st.mean(r[method+"_match"] for r in rows),
            within_1ms=st.mean(r[method+"_within_1ms"] for r in rows),
            ttft_ms=distribution(vals), regret_ms=distribution([r[method+"_regret_ms"] for r in rows]),
            over_2s=st.mean(v>2000 for v in vals))
    result["oracle"] = distribution([r["oracle_ms"] for r in rows])
    baseline = result["baseline"]["ttft_ms"]["mean"]
    result["mean_reduction"] = 1-result["proposed"]["ttft_ms"]["mean"]/baseline if baseline else None
    diffs = [r["baseline_ms"]-r["proposed_ms"] for r in rows]
    rng = random.Random(0)
    boot = [st.mean(rng.choices(diffs,k=len(diffs))) for _ in range(2000)]
    result["paired_delta_ms"] = dict(mean=st.mean(diffs), trial_bootstrap_95_ci=[quantile(boot,.025),quantile(boot,.975)])
    return result


def save_csv(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as f:
        if fields:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


def plot_results(path, rows):
    if not rows:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
    colors = {"baseline":"#2f5f9f", "proposed":"#31866f", "oracle":"#8a8178"}
    for ax in axes:
        ax.set_facecolor("#ffffff")
        ax.set_axisbelow(True)
        ax.grid(color="#d9d2c8", linewidth=.8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    labels = ["Max-free-KV", "Predicted TTFT"]
    for i, method in enumerate(("baseline","proposed")):
        axes[0].bar(i, 100*st.mean(r[method+"_match"] for r in rows),
                    color=colors[method], width=.6)
    axes[0].set(xticks=[0,1], xticklabels=labels, ylabel="Top-1 accuracy (%)", ylim=(0,100))
    for method, label in zip(("baseline","proposed","oracle"), labels+["Oracle"]):
        for ax, key in ((axes[1],method+"_ms"),(axes[2],method+"_regret_ms")):
            if key not in rows[0]:
                continue
            vals = sorted(r[key] for r in rows)
            ax.step([vals[0]]+vals, [0]+[(i+1)/len(vals) for i in range(len(vals))],
                    where="post", color=colors[method], linewidth=2.3, label=label)
    for ax, label in zip(axes[1:], ("Target TTFT (ms)", "Regret (ms)")):
        ax.set(xlabel=label, ylabel="CDF", ylim=(0,1.01))
        ax.legend(frameon=False)
    fig.suptitle(f"Static eight-candidate selection | clean complete trials n={len(rows)}")
    folder = path/"figures"
    folder.mkdir(exist_ok=True)
    for ext in ("png","pdf"):
        fig.savefig(folder/f"report_matching.{ext}", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def analyze(path):
    manifest, predictions = validate_design(path)
    rows, selections = [], []
    for c in manifest:
        row = {k:v for k,v in c.items() if k!="assigned_instances"}
        row.update(predictions[c["case_id"]])
        try:
            row.update(measure(c,path/c["case_id"],predictions[c["case_id"]]),status="complete")
        except (OSError, ValueError, KeyError, TypeError, IndexError) as e:
            row.update(status="missing_or_failed", reason=str(e))
        rows.append(row)
    for t in sorted({r["trial"] for r in rows}):
        group = [r for r in rows if r["trial"]==t]
        if all(r["status"]=="complete" for r in group):
            selections.append(select(group))
    out = path/"analysis"
    out.mkdir(exist_ok=True)
    save_csv(out/"candidates.csv",rows)
    save_csv(out/"selections.csv",selections)
    clean_rows = [r for r in selections if r["clean"]]
    report = dict(planned_candidates=len(rows), completed_candidates=sum(r["status"]=="complete" for r in rows),
                  planned_trials=len(rows)//8, completed_trials=len(selections),
                  incomplete_trials=sorted(set(r["trial"] for r in rows)-set(r["trial"] for r in selections)),
                  all_complete=summarize(selections), clean=summarize(clean_rows),
                  clean_unsplit_rank=summarize([r for r in clean_rows if r["unsplit"] and r["rank_ok"]]),
                  disagree=summarize([r for r in clean_rows if r["disagree"]]),
                  by_category={m:summarize([r for r in clean_rows if r["category"]==m])
                               for m in sorted(set(r["category"] for r in rows))})
    write_json(out/"metrics.json",report)
    print(json.dumps(report,indent=2))
    plot_results(path, clean_rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare","run","analyze"))
    p.add_argument("campaign")
    p.add_argument("--source",default="gh200cal01")
    p.add_argument("--trials",type=int,default=10)
    p.add_argument("--seed",type=int,default=20261208)
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--timeout",type=int,default=600)
    p.add_argument("--only")
    a = p.parse_args()
    if a.trials < 1:
        p.error("--trials must be positive")
    path = resolve_campaign(a.campaign,root=PHASE/"results")
    if a.action=="prepare":
        prepare_campaign(path,resolve_campaign(a.source),a.trials,a.seed)
    elif a.action=="run":
        validate_design(path)
        os.environ["MATCHING_TRACE_PREFILL"]="1"
        run(path,a.only,a.timeout,a.workers)
    else:
        analyze(path)


if __name__=="__main__":
    main()
