"""match06: paired replay of match05 with incremental KV allocation.

Known output lengths, PP1, simultaneous arrivals, no prefix cache.
No engine rerun or changes to the source campaign. This is a diagnostic
hold-in replay, not independent validation or a deployable output predictor.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import time


def predict_dynamic(c, coeff):
    """Decode-first FIFO, block-rounded KV, individual completion/release.

    Prefill costs alpha * prompt tokens, decode steps gamma; mixed batches
    use their sum as an approximation. No eviction/reload timing model.
    Return None on inability to make progress, requiring explicit fallback.
    """
    if c["pp"] != 1:
        raise ValueError("match06 supports PP1 only")
    seq = c["request_lengths"]
    b, k, target = (c[x] for x in ("batch_tokens", "effective_k", "target_id"))
    alpha, gamma = coeff["alpha"], coeff["gamma"]["1"]
    pos = [0] * len(seq)
    queue = list(range(len(seq)))
    pf = weak = strong = 0.0
    steps = 0
    first_schedule = None
    trace = []
    block = lambda n: ((n + 15) // 16) * 16
    while target in queue:
        used = sum(block(pos[i]) for i in queue)
        ordered = [i for i in queue if pos[i] >= seq[i][0]]
        ordered += [i for i in queue if pos[i] < seq[i][0]]
        budget = b
        free = k - used
        chosen = []
        for i in ordered[:128]:
            l, o = seq[i]
            prefill = pos[i] < l
            amount = min(l - pos[i], budget) if prefill else min(1, budget)
            if not amount:
                break
            delta = block(pos[i] + amount) - block(pos[i])
            if delta > free:
                break  # engine truncates the scheduled prefix
            chosen.append((i, amount, prefill))
            budget -= amount
            free -= delta
        if not chosen:
            return None
        p_tokens = sum(n for i, n, p in chosen if p)
        decoding = any(not p for i, n, p in chosen)
        dt = alpha * p_tokens + gamma * decoding
        selected = {i for i, _, _ in chosen}
        elapsed = pf + weak + strong
        if target in selected:
            if first_schedule is None:
                first_schedule = elapsed
            pf += dt
        elif p_tokens:
            weak += dt
        else:
            strong += dt
        completed = []
        for i, n, p in chosen:
            pos[i] += n
            if pos[i] >= seq[i][0] + seq[i][1] - 1:
                completed.append(i)
        steps += 1
        if target in selected or completed or p_tokens:
            trace.append(dict(step=steps, time_ms=elapsed + dt,
                used_before=used, used_after=sum(block(pos[i]) for i in queue if i not in completed),
                prefill_tokens=p_tokens, completed=completed, scheduled=[i for i, _, _ in chosen]))
        if pos[target] >= seq[target][0]:
            return dict(pred_prefill_ms=pf, pred_weak_ms=weak, pred_strong_ms=strong,
                        pred_ttft_ms=pf+weak+strong, pred_first_schedule_ms=first_schedule,
                        steps=steps, trace=trace)
        # Match engine's pool + waiting order: scheduled unfinished first.
        queue = [i for i, _, _ in chosen if i not in completed] + [
            i for i in queue if i not in selected]
    raise AssertionError("target unexpectedly removed")


def self_test():
    coeff = dict(alpha=0.02032981640625, gamma={"1":5.6511})
    case = dict(pp=1, batch_tokens=8192, effective_k=3856, target_id=4,
                request_lengths=[[1024,512],[1024,256],[1024,256],[1024,512],[1024,128]])
    p = predict_dynamic(case, coeff)
    assert p is not None
    assert p["trace"][0]["scheduled"] == [0,1,2]
    assert p["trace"][1]["completed"] == [1,2]
    assert p["trace"][2]["scheduled"] == [0,3,4]
    assert abs(p["pred_first_schedule_ms"] - (3072*coeff["alpha"]+255*5.6511)) < 1e-6
    assert abs(p["pred_ttft_ms"] - (5120*coeff["alpha"]+256*5.6511)) < 1e-6
    assert predict_dynamic(dict(case, effective_k=3072), coeff) is None
    print("Self-test passed:", p["pred_ttft_ms"], "ms")


def analyze(source, out):
    import heterogeneous_matching as hm
    import static_matching as sm
    import extended_matching as ext
    manifest, old = hm.validate(source)
    coeff = sm.coefficients(source)
    out.mkdir(parents=True, exist_ok=True)
    rows, traces = [], {}
    for c in manifest:
        cid = c["case_id"]
        start = time.perf_counter_ns()
        new = predict_dynamic(c, coeff)
        runtime = (time.perf_counter_ns()-start)/1000
        row = dict(c, **hm.features(c))
        row.update(old[cid])
        for key, value in old[cid].items():
            row["old_"+key] = value
        row.update(predict_us=runtime, dynamic_supported=new is not None)
        if new is not None:
            traces[cid] = new.pop("trace")
            row.update(new)
        # Unsupported configurations keep old predictor for routing coverage.
        # Report coverage and supported-only results separately.
        try:
            row.update(hm.measure(c, source/cid, {}), status="complete")
        except (OSError, ValueError, KeyError, TypeError, IndexError) as e:
            row.update(status="missing_or_failed", reason=str(e))
        rows.append(row)
    complete = [r for r in rows if r["status"]=="complete"]
    def errors(rs):
        prev = [dict(r, pred_ttft_ms=r["old_pred_ttft_ms"]) for r in rs]
        return dict(old=hm.errors(prev), dynamic_with_fallback=hm.errors(rs),
            supported=sum(r["dynamic_supported"] for r in rs),
            n=len(rs),
            queue_mae_ms=dict(old=sum(abs(r["old_pred_weak_ms"]+r["old_pred_strong_ms"]-r["obs_queue_ms"]) for r in rs)/len(rs),
                dynamic=sum(abs(r["pred_weak_ms"]+r["pred_strong_ms"]-r["obs_queue_ms"]) for r in rs)/len(rs)) if rs else None)
    def split(rs):
        return dict(all=errors(rs), clean=errors([r for r in rs if r["clean"]]),
            supported=errors([r for r in rs if r["dynamic_supported"]]),
            clean_supported=errors([r for r in rs if r["clean"] and r["dynamic_supported"]]),
            by_category={cat:errors([r for r in rs if r["category"]==cat]) for cat in hm.CATEGORIES})
    prior = ext.METHODS
    methods = hm.methods()
    methods["old_proposed"] = ("Old wave model", "#8a8178", lambda r:(r["old_pred_ttft_ms"],))
    methods["proposed"] = ("Dynamic KV model (fallback)", "#16806b", lambda r:(r["pred_ttft_ms"],))
    ext.METHODS = methods
    try:
        selections = []
        for t in sorted({r["trial"] for r in rows}):
            group = [r for r in complete if r["trial"]==t]
            if len(group)==8:
                selections.extend(ext.select(group))
        report = dict(source=str(source), source_manifest_sha256=sm.digest(source/"cases.json"),
            note="Known-length diagnostic replay; no refit; unsupported predictions fall back to old model. Pure decode waiting is labeled strong; mixed prefill waiting labeled weak, not a causal decomposition.",
            prediction_errors=split(complete), coverage=dict(total=len(rows),
                supported=sum(r["dynamic_supported"] for r in rows)),
            all_complete=ext.summarize(selections),
            by_category={cat:ext.summarize([r for r in selections if r["category"]==cat]) for cat in hm.CATEGORIES},
            missing=[r["case_id"] for r in rows if r["status"]!="complete"],
            diagnostic_case=next((r for r in complete if r["case_id"]=="t0014_g1"),None))
        # Lists in manifest are serialized by existing CSV writer.
        sm.save_csv(out/"candidates.csv", rows)
        sm.save_csv(out/"selections.csv", selections)
        sm.write_json(out/"metrics.json",report)
        sm.write_json(out/"event_traces.json",traces)
        for cat in ("all_complete", *hm.CATEGORIES):
            selected = selections if cat=="all_complete" else [r for r in selections if r["category"]==cat]
            ext.figures(out/"figures"/cat, selected, rows, cat)
        if complete:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, axes = plt.subplots(1,2,figsize=(11,4.5), constrained_layout=True)
            lim=max(1,max(max(r["obs_ttft_ms"],r["old_pred_ttft_ms"],r["pred_ttft_ms"]) for r in complete))
            for ax,key,title in zip(axes,("old_pred_ttft_ms","pred_ttft_ms"),("Old wave","Dynamic KV (fallback)")):
                for flag in (True,False):
                    rr=[r for r in complete if r["dynamic_supported"]==flag]
                    ax.scatter([r["obs_ttft_ms"] for r in rr],[r[key] for r in rr],s=14,alpha=.6,label="Supported" if flag else "Fallback")
                ax.plot([0,lim],[0,lim],"k--")
                ax.set(xlim=(0,lim),ylim=(0,lim),xlabel="Observed TTFT (ms)",ylabel="Predicted TTFT (ms)",title=title)
                ax.legend()
            for suffix in ("png","pdf"):
                fig.savefig(out/f"old_vs_dynamic.{suffix}",dpi=180)
            plt.close(fig)
        print(json.dumps(report,indent=2))
    finally:
        ext.METHODS=prior


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("self-test","analyze"))
    p.add_argument("campaign",nargs="?",default="gh200match05")
    p.add_argument("--output",default="gh200match06")
    a=p.parse_args()
    if a.action=="self-test":
        self_test()
        return
    import static_matching as sm
    root=sm.PHASE/"results"
    source=sm.resolve_campaign(a.campaign,root=root)
    out=sm.resolve_campaign(a.output,root=root)
    if source.resolve()==out.resolve() or (out/"cases.json").exists():
        p.error("Output must be a separate analysis directory, not a simulation campaign")
    analyze(source,out)


if __name__=="__main__":
    main()
