"""match06b: pre-TTFT eviction risk screening, using existing match05 runs.

Known lengths, PP1, burst arrival, legacy scheduler. No engine reruns.
Unsupported dynamic predictions are risk flags, not proven eviction events.
"""
import argparse
import json
import re
import statistics as st
from pathlib import Path
from dynamic_kv_matching import predict_dynamic

EVENT = re.compile(r"MATCHING_PREFILL req=(\d+) tokens=(\d+)|Eviction of the request #(\d+)")


def event_labels(log, target, input_tokens):
    """Use event order, not wall-clock log timestamps.
    MATCHING_PREFILL is logged on chunk completion, just before set_ttft.
    Invalid/missing target trace makes the pre/post label unknown.
    """
    chunks, evictions = [], []
    for event in EVENT.finditer(log):
        req, tokens, victim = event.groups()
        if victim is not None:
            evictions.append((event.start(), int(victim)))
        elif int(req) == target:
            chunks.append((event.start(), int(tokens)))
    valid = bool(chunks) and sum(n for _, n in chunks) == input_tokens and all(n > 0 for _, n in chunks)
    boundary = chunks[-1][0] if valid else None
    before = sum(p < boundary for p, _ in evictions) if valid else None
    after = len(evictions) - before if valid else None
    return dict(eviction_count=len(evictions), eviction_before_ttft=bool(before) if valid else None,
                eviction_after_ttft=bool(after) if valid else None,
                eviction_count_before_ttft=before, eviction_count_after_ttft=after,
                target_trace_valid=valid)


def confusion(rows, label):
    valid = [r for r in rows if r[label] is not None]
    tp, fp, fn, tn = (sum(r["risk"] == pred and r[label] == actual for r in valid)
                      for pred, actual in ((True, True), (True, False), (False, True), (False, False)))
    div = lambda a, b: a/b if b else None
    return dict(n=len(valid), unknown=len(rows)-len(valid), tp=tp, fp=fp, fn=fn, tn=tn,
                precision=div(tp,tp+fp), recall=div(tp,tp+fn), specificity=div(tn,tn+fp),
                accuracy=div(tp+tn,len(valid)))


def route(rows):
    selections = []
    methods = {
        "free_kv": lambda r: (-r["effective_k"],),
        "least_requests": lambda r: (r["background"],),
        "least_pending_tokens": lambda r: (r["pending_input_tokens"],),
        "old_wave": lambda r: (r["old_pred_ttft_ms"],),
        "dynamic_fallback": lambda r: (r["pred_ttft_ms"],),
        "risk_screened": lambda r: (r["risk"], r["pred_ttft_ms"]),
    }
    for t in sorted({r["trial"] for r in rows}):
        g = [r for r in rows if r["trial"] == t]
        if len(g) != 8 or {r["candidate"] for r in g} != set(range(8)):
            continue
        oracle = min(g,key=lambda r:(r["obs_ttft_ms"],r["tie_priority"]))
        safe = sum(not r["risk"] for r in g)
        for name,key in methods.items():
            r = min(g,key=lambda r:(*key(r),r["tie_priority"]))
            regret = r["obs_ttft_ms"]-oracle["obs_ttft_ms"]
            selections.append(dict(trial=t, category=r["category"], method=name,
                candidate=r["candidate"], oracle=oracle["candidate"], ttft_ms=r["obs_ttft_ms"],
                regret_ms=regret, match=regret==0, risk=r["risk"], safe_candidates=safe,
                all_risky=safe==0, fallback_used=name=="risk_screened" and safe==0,
                eviction_before_ttft=r["eviction_before_ttft"], eviction_count=r["eviction_count"],
                nonclean=r["nonclean"]))
    summary = {}
    for name in methods:
        g = [r for r in selections if r["method"]==name]
        if not g: continue
        known = [r for r in g if r["eviction_before_ttft"] is not None]
        summary[name] = dict(n=len(g), accuracy=st.mean(r["match"] for r in g),
            mean_ttft_ms=st.mean(r["ttft_ms"] for r in g), mean_regret_ms=st.mean(r["regret_ms"] for r in g),
            mean_safe_candidates=st.mean(r["safe_candidates"] for r in g),
            all_risky_trials=sum(r["all_risky"] for r in g), fallback_trials=sum(r["fallback_used"] for r in g),
            pre_ttft_eviction_rate=st.mean(r["eviction_before_ttft"] for r in known) if known else None,
            pre_ttft_label_n=len(known), any_eviction_rate=st.mean(r["eviction_count"]>0 for r in g),
            nonclean_rate=st.mean(r["nonclean"] for r in g))
    return selections, summary


def figures(out, rows, matrix):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
    m=matrix["before_ttft"]
    cells=[[m["tn"],m["fp"]],[m["fn"],m["tp"]]]
    ax[0].imshow(cells,cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax[0].text(j,i,str(cells[i][j]),ha="center",va="center",
                       color="white" if cells[i][j]>max(map(max,cells))/2 else "black")
    ax[0].set(xticks=[0,1],yticks=[0,1],xticklabels=["Safe","Risk"],yticklabels=["No eviction","Eviction"],
              xlabel="Predicted",ylabel="Observed",title=f"Before TTFT (n={m['n']})")
    safe=[r for r in rows if not r["risk"]]
    for label, group, color in [
        ("No observed pre-TTFT eviction",[r for r in safe if r["eviction_before_ttft"] is False],"#16806b"),
        ("Observed pre-TTFT eviction",[r for r in safe if r["eviction_before_ttft"] is True],"#c43d3d"),
        ("Unknown",[r for r in safe if r["eviction_before_ttft"] is None],"#777777")]:
        if group: ax[1].scatter([r["obs_ttft_ms"] for r in group],[r["pred_ttft_ms"] for r in group],
                                s=14,alpha=.7,label=label,color=color)
    lim=max([1]+[max(r["obs_ttft_ms"],r["pred_ttft_ms"]) for r in safe])
    ax[1].plot([0,lim],[0,lim],"k--")
    ax[1].set(xlabel="Observed TTFT (ms)",ylabel="Predicted TTFT (ms)",title="Predicted safe (no fallback)")
    if safe: ax[1].legend(fontsize=7)
    for ext in ("png","pdf"): fig.savefig(out/f"eviction_screening.{ext}",dpi=180)
    plt.close(fig)


def analyze(source,out):
    import heterogeneous_matching as hm
    import static_matching as sm
    manifest, old = hm.validate(source)
    coeff=sm.coefficients(source)
    rows, missing=[],[]
    for c in manifest:
        cid=c["case_id"]
        pred=predict_dynamic(c,coeff)
        row=dict(c,**hm.features(c))
        row.update(risk=pred is None,old_pred_ttft_ms=old[cid]["pred_ttft_ms"],
                   pred_ttft_ms=(pred or old[cid])["pred_ttft_ms"])
        try:
            row.update(hm.measure(c,source/cid,{}))
            row.update(event_labels((source/cid/"run.log").read_text(),c["target_id"],
                                    c["request_lengths"][c["target_id"]][0]))
        except (OSError,ValueError,KeyError,TypeError,IndexError) as e:
            missing.append(dict(case_id=cid,reason=str(e))); continue
        row.update(nonclean=not row["clean"],any_eviction=row["eviction_count"]>0)
        rows.append(row)
    safe=[r for r in rows if not r["risk"]]
    matrices={name:confusion(rows,label) for name,label in
              [("before_ttft","eviction_before_ttft"),("whole_run_eviction","any_eviction"),("whole_run_nonclean","nonclean")]}
    selections, routing=route(rows)
    report=dict(source=str(source),source_manifest_sha256=sm.digest(source/"cases.json"),
        note="Hold-in diagnostic; known output lengths, PP1, burst, risk=dynamic model cannot progress before target TTFT. Logs use completion order (not simulated timestamps). Non-clean is not synonymous with eviction. All-risk trials use old-wave fallback, not an eviction-aware model.",
        planned=len(manifest),complete=len(rows),missing=missing,
        predicted_safe=len(safe),predicted_safe_fraction=len(safe)/len(rows) if rows else None,
        matrices=matrices,
        errors=dict(predicted_safe=hm.errors(safe),observed_clean=hm.errors([r for r in safe if r["clean"]]),
            predicted_safe_with_pre_ttft_eviction=hm.errors([r for r in safe if r["eviction_before_ttft"] is True]),
            predicted_safe_without_pre_ttft_eviction=hm.errors([r for r in safe if r["eviction_before_ttft"] is False])),
        risk_by_category={cat:confusion([r for r in rows if r["category"]==cat],"eviction_before_ttft") for cat in hm.CATEGORIES},
        routing=routing)
    out.mkdir(parents=True,exist_ok=True)
    sm.save_csv(out/"candidates.csv",rows)
    sm.save_csv(out/"selections.csv",selections)
    sm.write_json(out/"metrics.json",report)
    if rows: figures(out,rows,matrices)
    print(json.dumps(report,indent=2))


def self_test():
    log="Eviction of the request #1\nMATCHING_PREFILL req=4 tokens=512\nEviction of the request #2\nMATCHING_PREFILL req=4 tokens=512\nEviction of the request #3"
    r=event_labels(log,4,1024)
    assert r["eviction_count_before_ttft"]==2 and r["eviction_count_after_ttft"]==1
    assert event_labels(log,4,2048)["eviction_before_ttft"] is None
    assert event_labels("MATCHING_PREFILL req=4 tokens=1024",4,1024)["eviction_before_ttft"] is False
    rows=[dict(risk=True,actual=True),dict(risk=True,actual=False),
          dict(risk=False,actual=True),dict(risk=False,actual=False),dict(risk=False,actual=None)]
    assert confusion(rows,"actual")==dict(n=4,unknown=1,tp=1,fp=1,fn=1,tn=1,precision=.5,recall=.5,specificity=.5,accuracy=.5)
    print("Self-test passed")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("self-test","analyze"))
    p.add_argument("campaign",nargs="?",default="gh200match05")
    p.add_argument("--output",default="gh200match06b")
    p.add_argument("--source-dir",type=Path,help="Explicit source directory for renamed campaigns")
    a=p.parse_args()
    if a.action=="self-test": self_test(); return
    import static_matching as sm
    root=sm.PHASE/"results"
    source=a.source_dir if a.source_dir else sm.resolve_campaign(a.campaign,root=root)
    out=sm.resolve_campaign(a.output,root=root)
    if source.resolve()==out.resolve() or (out/"cases.json").exists():
        p.error("Output must be separate from simulation campaign")
    analyze(source,out)


if __name__=="__main__":
    main()
