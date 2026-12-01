"""Plot decode-mixing evidence from existing Phase 1 CSVs; no simulation."""
import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))

def plot(path, output):
    rows = read(path/"analysis"/"prefill_diagnostic.csv")
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    colors = {1:"#2672b6", 64:"#d97706"}
    for pp in (1, 2):
        ax, bx = axes[0,pp-1], axes[1,pp-1]
        groups = {}
        for o in (1,64):
            rr = sorted((r for r in rows if int(r["pp"])==pp and int(r["bw"])==16
                         and int(r["o"])==o and r["clean"].lower()=="true"),
                        key=lambda r:int(r["n"]))
            if not rr:
                raise ValueError(f"No clean cases: PP{pp}, O={o}")
            groups[o] = rr
            x = [int(r["n"]) for r in rr]
            ax.plot(x, [float(r["observed_prefill_ms"]) for r in rr], "o-",
                    color=colors[o], label=f"Observed O={o}")
            raw = sorted(read(path/f"p{pp}_bw16_o{o}_c36"/"requests.csv"),
                         key=lambda r:int(r["first_token_ready_time_ns"]))
            if len(raw)!=36:
                raise ValueError("Expected 36 requests")
            bx.plot(range(1,37), [int(r["prefill_service_ns"])/1e6 for r in raw],
                    "o-", ms=3.5, lw=1.25, color=colors[o], label=f"Observed O={o}")
        rr=groups[1]
        ax.plot([int(r["n"]) for r in rr], [float(r["pred_prefill_ms"]) for r in rr],
                "k--", label="v1 prediction")
        pred = next(float(r["pred_prefill_ms"]) for r in rr if int(r["n"])==36)
        bx.axhline(pred, color="black", ls="--", label="v1 prediction")
        ax.set(title=f"(a) PP{pp}: case mean" if pp==1 else "(b) PP2: case mean",
               xlabel="Concurrent requests C", ylabel="Prefill service (ms)",
               xticks=[2,4,8,12,36], ylim=(30,112))
        bx.set(title=f"({'c' if pp==1 else 'd'}) PP{pp}: individual requests, C=36",
               xlabel="Rank by first-token completion (not request ID)",
               ylabel="Prefill service (ms)", xlim=(1,36), ylim=(65,190),
               xticks=[1,4,8,12,16,20,24,28,32,36])
        for a in (ax,bx):
            a.grid(alpha=.2)
            a.legend(loc="upper left", fontsize=9)
    fig.suptitle("Decode mixing increases prefill prediction error under load", fontsize=16)
    fig.savefig(output, dpi=200, facecolor="white")
    plt.close(fig)

def main():
    from campaign_paths import resolve_campaign
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("campaign", default="gh200prefill01", nargs="?")
    a=p.parse_args()
    path=resolve_campaign(a.campaign)
    output=path/"report_decode_mixing.png"
    plot(path, output)
    readme=path/"README.md"
    if readme.exists():
        doc=readme.read_text(encoding="utf-8")
        heading="## Decode混在によるPrefill誤差"
        if heading not in doc:
            readme.write_text(doc+"\n"+heading+"\n\n![Decode混在の診断](report_decode_mixing.png)\n\n"
                "上段は帯域16 GB/s固定のケース平均、下段はC=36のfirst-token完了順位別のサービス時間。"
                "O=1では予測と観測が近く、O=64では一部の要求が大きく遅延する。"
                "順位は同一IDの対応ではない。複数バッチ参加の直接回数は未計測。\n",encoding="utf-8")
    print(output)

if __name__=="__main__":
    main()
