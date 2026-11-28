#!/usr/bin/env python3
"""Compare simulator output against the measured Q8 data and draw figures.

Error definitions (used everywhere in this experiment):
  signed error  E_i  = 100 * (sim_i - meas_i) / meas_i          [%]
  MAE                = mean_i |sim_i - meas_i|                   [ms]
  MAPE               = mean_i |E_i|                              [%]
  MSPE (bias)        = mean_i E_i                                [%]
Means are taken over the conditions that have a measured value.

Run from the repository root:
  python3 experiments/2026-10-11-q8-sim-validation/scripts/analyze.py [--pp-measured PATH]
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

EXP = "experiments/2026-10-11-q8-sim-validation"
# Override with Q8_KV_DIR=<path to a phase9 result dir with all-requests.jsonl>.
KV_DIR = os.environ.get("Q8_KV_DIR", f"{EXP}/data/measured/kv")
# Earlier run of the same KV procedure, kept as a measurement-reproducibility reference.
KV_DIR_OCT8 = f"{EXP}/data/measured/phase9-ba-tcp-settle1-v2-breakdown-20261008-213835"
PP_MEASURED_DEFAULT = f"{EXP}/data/measured/pp2/pp2-benchmark.csv"
RES = f"{EXP}/results"
FIG = f"{EXP}/figures"
BATCHES_PER_CONDITION = 10        # 450 requests = 10 x (1+2+4+8) x 3 input lengths
SLO_MS = 2000.0
KV_BYTES_PER_TOKEN = 131072       # Llama-3.1-8B BF16, PP=1: 2 * 8 * 128 * 32 * 2 B
KV_TRAIN_TOKENS = {1000, 2000}

PP_CASES = ["pp2_apriori", "pp2_lat0", "pp2_lat_rtt", "pp2_bw17", "pp2_apriori_mbt2048",
            "pp2_apriori_stagger1ms", "pp2_apriori_stagger0p1ms", "pp2_apriori_stagger10ms",
            "pp1_single_gpu", "pp2_calibrated", "pp2_calibrated_stagger1ms"]
PP_PRIMARY = "pp2_apriori"
KV_CASES = ["kv_paper", "kv_apriori", "kv_bw9p75", "kv_bw17p4", "kv_bw35", "kv_calibrated"]

# --- figure style (AGENTS.md "Experiment figure style") ---
INK = "#262421"
GRID = "#d9d2c8"
C_BASE = "#2f5f9f"
C_PROP = "#31866f"
C_DIFF = "#c74b3a"
C_ORANGE = "#e79b37"
C_PURPLE = "#865bd6"
C_GRAY = "#8a8178"
FS = 3.0


def style():
    plt.rcParams.update({
        "figure.facecolor": "#ffffff", "axes.facecolor": "#ffffff",
        "axes.edgecolor": INK, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK, "ytick.color": INK,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "font.size": 10 * FS, "axes.labelsize": 12 * FS, "axes.titlesize": 12 * FS,
        "xtick.labelsize": 10.5 * FS, "ytick.labelsize": 10.5 * FS,
        "legend.fontsize": 9.5 * FS, "legend.frameon": False,
    })


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(f"{FIG}/{name}", dpi=180, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)


def err_pct(sim, meas):
    return 100.0 * (sim - meas) / meas


def summarize_errors(df, pairs, group=None):
    """pairs: list of (metric_label, sim_col, meas_col)."""
    rows = []
    groups = [(None, df)] if group is None else list(df.groupby(group))
    for gkey, g in groups:
        for label, s, m in pairs:
            ok = g[[s, m]].dropna()
            if ok.empty:
                continue
            e = err_pct(ok[s], ok[m])
            rows.append({
                **({} if group is None else {group: gkey}),
                "metric": label, "n": len(ok),
                "MAE_ms": float(np.mean(np.abs(ok[s] - ok[m]))),
                "MAPE_pct": float(np.mean(np.abs(e))),
                "MSPE_pct": float(np.mean(e)),
                "max_abs_err_pct": float(np.max(np.abs(e))),
            })
    return pd.DataFrame(rows)


# ======================================================================
# PP2
# ======================================================================

def load_pp_requests(path):
    """Per-request benchmark CSV (one row per request), OK rows only."""
    r = pd.read_csv(path)
    need = {"input_tokens", "concurrency", "repeat", "request_index", "ttft_ms", "tpot_ms", "e2e_ms", "status"}
    missing = need - set(r.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    return r[r["status"] == "OK"].copy()


def load_pp_measured(path):
    """Aggregate per condition with the same statistics used for the simulator."""
    r = load_pp_requests(path)
    g = r.groupby(["input_tokens", "concurrency"])
    m = g.agg(n_requests=("ttft_ms", "size"), n_batches=("repeat", "nunique"),
              ttft_mean_ms=("ttft_ms", "mean"), ttft_median_ms=("ttft_ms", "median"),
              ttft_p95_ms=("ttft_ms", lambda x: np.percentile(x, 95)),
              tpot_mean_ms=("tpot_ms", "mean"), e2e_mean_ms=("e2e_ms", "mean"),
              ttft_slo2s_pct=("ttft_ms", lambda x: 100.0 * np.mean(x <= SLO_MS))).reset_index()
    return m


def pp_rank_table(path):
    """TTFT by rank inside a batch (rank 1 = first request to get its first token).

    Measured: mean over the 10 batches of the k-th smallest TTFT. Simulated:
    the k-th smallest TTFT of the single deterministic batch.
    """
    r = load_pp_requests(path)
    r["rank"] = r.groupby(["input_tokens", "concurrency", "repeat"])["ttft_ms"].rank(method="first").astype(int)
    meas = r.groupby(["input_tokens", "concurrency", "rank"]).agg(
        meas_ttft_ms=("ttft_ms", "mean"), meas_ttft_sd_ms=("ttft_ms", "std")).reset_index()
    rows = []
    for _, x in meas.iterrows():
        n, c, k = int(x["input_tokens"]), int(x["concurrency"]), int(x["rank"])
        row = x.to_dict()
        for case in ["pp2_apriori", "pp2_calibrated", "pp2_apriori_stagger1ms", "pp2_calibrated_stagger1ms",
                     "pp1_single_gpu"]:
            d = pd.read_csv(f"{RES}/sim/pp/{case}_in{n}_c{c}.csv")
            row[f"{case}_ttft_ms"] = np.sort(d["TTFT"].to_numpy() / 1e6)[k - 1]
        rows.append(row)
    out = pd.DataFrame(rows)
    out[["input_tokens", "concurrency", "rank"]] = out[["input_tokens", "concurrency", "rank"]].astype(int)
    out["err_apriori_pct"] = err_pct(out["pp2_apriori_ttft_ms"], out["meas_ttft_ms"])
    out.to_csv(f"{RES}/pp2_ttft_by_rank.csv", index=False, float_format="%.3f")
    return out


def fig_pp_rank(rank):
    concs = [4, 8]
    inputs = sorted(rank["input_tokens"].unique())
    fig, axes = plt.subplots(len(concs), len(inputs), figsize=(30, 18), sharex="row")
    for i, c in enumerate(concs):
        for j, n in enumerate(inputs):
            ax = axes[i, j]
            d = rank[(rank["input_tokens"] == n) & (rank["concurrency"] == c)].sort_values("rank")
            ax.errorbar(d["rank"], d["meas_ttft_ms"], yerr=d["meas_ttft_sd_ms"], color=INK, lw=2.5,
                        marker="o", ms=13, capsize=6, label="measured (mean +/- sd, 10 batches)", zorder=4)
            ax.plot(d["rank"], d["pp2_apriori_ttft_ms"], color=C_BASE, lw=2.5, marker="s", ms=12,
                    label="sim PP=2 a priori, simultaneous arrival", zorder=3)
            ax.plot(d["rank"], d["pp2_apriori_stagger1ms_ttft_ms"], color=C_PROP, lw=2.5, ls="--", marker="D",
                    ms=12, label="sim PP=2 a priori, 1 ms arrival stagger", zorder=3)
            ax.set_axisbelow(True)
            ax.set_ylim(0, None)
            ax.set_xticks(d["rank"])
            ax.set_title(f"input {n}, c={c}")
            if i == len(concs) - 1:
                ax.set_xlabel("TTFT rank inside batch")
            if j == 0:
                ax.set_ylabel("TTFT (ms)")
    fig.suptitle("PP=2: TTFT of the k-th request to start decoding in each batch", fontsize=12 * FS, y=1.01)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    save(fig, "pp2_ttft_by_rank.png")


def pp_sim_metrics(case, n, c):
    d = pd.read_csv(f"{RES}/sim/pp/{case}_in{n}_c{c}.csv")
    if len(d) != c:
        raise ValueError(f"{case} in{n} c{c}: expected {c} rows, got {len(d)}")
    # Every batch starts on an empty engine and the simulator is
    # deterministic, so the 10 measured batches map to 10 copies.
    ttft = np.tile(d["TTFT"].to_numpy() / 1e6, BATCHES_PER_CONDITION)
    tpot = np.tile(d["TPOT"].to_numpy() / 1e6, BATCHES_PER_CONDITION)
    e2e = np.tile(d["latency"].to_numpy() / 1e6, BATCHES_PER_CONDITION)
    return {
        "sim_ttft_mean_ms": ttft.mean(), "sim_ttft_median_ms": np.median(ttft),
        "sim_ttft_p95_ms": np.percentile(ttft, 95), "sim_tpot_mean_ms": tpot.mean(),
        "sim_e2e_mean_ms": e2e.mean(), "sim_ttft_slo2s_pct": 100.0 * np.mean(ttft <= SLO_MS),
    }


PP_PAIRS = [
    ("TTFT mean", "sim_ttft_mean_ms", "ttft_mean_ms"),
    ("TTFT median", "sim_ttft_median_ms", "ttft_median_ms"),
    ("TTFT P95", "sim_ttft_p95_ms", "ttft_p95_ms"),
    ("TPOT mean", "sim_tpot_mean_ms", "tpot_mean_ms"),
    ("E2E mean", "sim_e2e_mean_ms", "e2e_mean_ms"),
]


def analyze_pp(measured_path):
    meas = load_pp_measured(measured_path)
    rows = []
    for case in PP_CASES:
        for _, r in meas.iterrows():
            n, c = int(r["input_tokens"]), int(r["concurrency"])
            rows.append({"case": case, **r.to_dict(), **pp_sim_metrics(case, n, c)})
    df = pd.DataFrame(rows)
    df[["input_tokens", "concurrency"]] = df[["input_tokens", "concurrency"]].astype(int)
    for label, s, m in PP_PAIRS:
        key = label.lower().replace(" ", "_")
        df[f"err_{key}_pct"] = err_pct(df[s], df[m])
    df["slo_diff_pt"] = df["sim_ttft_slo2s_pct"] - df["ttft_slo2s_pct"]
    # pp2_calibrated is fitted on concurrency == 1 rows; the rest is held out.
    df["split"] = np.where(df["concurrency"] == 1, "train", "test")
    df.to_csv(f"{RES}/pp2_comparison.csv", index=False, float_format="%.3f")
    summ = summarize_errors(df, PP_PAIRS, group="case")
    test = summarize_errors(df[df["split"] == "test"], PP_PAIRS, group="case")
    test["metric"] = test["metric"] + " [c>1 test]"
    summ = pd.concat([summ, test], ignore_index=True)
    summ.to_csv(f"{RES}/pp2_error_summary.csv", index=False, float_format="%.3f")
    return df, summ


def fig_pp_scatter(df, filled, hollow, name, subtitle):
    d = df[df["case"] == filled]
    fig, axes = plt.subplots(1, 3, figsize=(30, 10.5))
    markers = {1024: "o", 2048: "s", 4096: "^"}
    colors = {1024: C_BASE, 2048: C_PROP, 4096: C_ORANGE}
    for ax, (label, s, m) in zip(axes, [PP_PAIRS[0], PP_PAIRS[3], PP_PAIRS[4]]):
        ok = d[[s, m, "input_tokens"]].dropna()
        lo = 0.0
        hi = max(ok[s].max(), ok[m].max()) * 1.12
        ax.plot([lo, hi], [lo, hi], color=C_GRAY, lw=2.3, ls=":", zorder=1)
        for n, g in ok.groupby("input_tokens"):
            ax.scatter(g[m], g[s], s=330, marker=markers[n], color=colors[n],
                       edgecolor="#ffffff", linewidth=2, zorder=3, label=f"input {n}")
        cal = df[df["case"] == hollow][[s, m, "input_tokens"]].dropna()
        for n, g in cal.groupby("input_tokens"):
            ax.scatter(g[m], g[s], s=330, marker=markers[n], facecolor="none",
                       edgecolor=colors[n], linewidth=2.5, zorder=3)
        hi = max(hi, cal[s].max() * 1.05) if not cal.empty else hi
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        ax.set_axisbelow(True)
        ax.set_xlabel(f"measured {label} (ms)")
        ax.set_ylabel(f"simulated {label} (ms)")
        ax.set_title(label)
    axes[0].legend(loc="lower right")
    fig.suptitle(f"PP=2 over APN: measured vs simulated (12 conditions)\n{subtitle}",
                 fontsize=12 * FS, y=1.02)
    fig.tight_layout()
    save(fig, name)


def fig_pp_heatmap(df, case=PP_PRIMARY):
    d = df[df["case"] == case]
    cmap = LinearSegmentedColormap.from_list("div", [C_BASE, "#ece8e2", C_DIFF])
    metrics = [("TTFT mean", "err_ttft_mean_pct"), ("TPOT mean", "err_tpot_mean_pct"),
               ("E2E mean", "err_e2e_mean_pct")]
    inputs = sorted(d["input_tokens"].unique())
    concs = sorted(d["concurrency"].unique())
    vmax = max(5.0, np.nanmax(np.abs(d[[c for _, c in metrics]].to_numpy())))
    fig, axes = plt.subplots(1, 3, figsize=(36, 10), gridspec_kw={"wspace": 0.12})
    for k, (ax, (label, col)) in enumerate(zip(axes, metrics)):
        grid = np.full((len(inputs), len(concs)), np.nan)
        for _, r in d.iterrows():
            grid[inputs.index(r["input_tokens"]), concs.index(r["concurrency"])] = r[col]
        im = ax.imshow(grid, cmap=cmap, vmin=-vmax, vmax=vmax, aspect="auto")
        ax.grid(False)
        for i in range(len(inputs)):
            for j in range(len(concs)):
                v = grid[i, j]
                ax.text(j, i, "n/a" if np.isnan(v) else f"{v:+.1f}%", ha="center", va="center",
                        fontsize=8.5 * FS, color=INK, fontweight="bold" if not np.isnan(v) else "normal")
        ax.set_xticks(range(len(concs)), [str(c) for c in concs])
        ax.set_yticks(range(len(inputs)), [str(n) for n in inputs] if k == 0 else [])
        ax.set_xlabel("concurrency")
        if k == 0:
            ax.set_ylabel("input tokens")
        ax.set_title(f"{label} error")
        for s in ax.spines.values():
            s.set_visible(False)
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    cb.set_label("100 x (sim - meas) / meas  (%)")
    cb.outline.set_visible(False)
    fig.suptitle(f"PP=2 signed prediction error by condition, {case} (n/a = no measured value)",
                 fontsize=12 * FS, y=1.04)
    save(fig, f"{case}_error_heatmap.png")


# ======================================================================
# KV migration
# ======================================================================

def load_kv_measured():
    rows = [json.loads(l) for l in open(f"{KV_DIR}/all-requests.jsonl")]
    m = pd.DataFrame([r for r in rows if r.get("status") == "LOG_VERIFIED"])
    m["kv_bytes"] = m["kv_hit_tokens"].astype(int) * KV_BYTES_PER_TOKEN
    m["nixl_plus_retrieve_ms"] = m["nixl_post_to_done_ms"] + m["lmcache_retrieve_cost_ms"]
    return m


def kv_sim(case):
    d = pd.read_csv(f"{RES}/sim/kv/{case}.csv").sort_values("request id")
    wl = [json.loads(l) for l in open(f"{EXP}/workloads/kv_{case}.jsonl")]
    if len(d) != len(wl):
        raise ValueError(f"{case}: {len(d)} sim rows vs {len(wl)} workload rows")
    d = d.reset_index(drop=True)
    d["tokens"] = [w["q8_tokens"] for w in wl]
    d["reuse_pct"] = [w["q8_reuse_pct"] for w in wl]
    d["mode"] = [w["q8_mode"] for w in wl]
    mig = d["mode"] == "MIGRATE_KV"
    # e2e_ttft_ns starts at the original request time and includes the
    # migration; RECOMPUTE requests have no geo send time, so TTFT is used.
    d["sim_ttft_ms"] = np.where(mig, d["e2e_ttft_ns"], d["TTFT"]) / 1e6
    d["sim_apn_leg_ms"] = (d["kv_migration_distance_latency_ns"].fillna(0)
                           + d["kv_migration_serialization_latency_ns"].fillna(0)) / 1e6
    d["sim_kv_total_ms"] = d["kv_migration_latency_ns"].fillna(0) / 1e6
    d["sim_staging_ms"] = d["sim_kv_total_ms"] - d["sim_apn_leg_ms"]
    return d


def analyze_kv():
    meas = load_kv_measured()
    cases = json.load(open(f"{RES}/kv_cases.json"))
    g = meas.groupby(["tokens", "reuse_pct", "mode"])
    agg = g.agg(meas_ttft_ms=("client_ttft_ms", "mean"), meas_ttft_sd_ms=("client_ttft_ms", "std"),
                meas_ttft_median_ms=("client_ttft_ms", "median"),
                kv_hit_tokens=("kv_hit_tokens", "first"), kv_bytes=("kv_bytes", "first"),
                meas_nixl_ms=("nixl_post_to_done_ms", "mean"),
                meas_retrieve_ms=("lmcache_retrieve_cost_ms", "mean"),
                meas_nixl_plus_retrieve_ms=("nixl_plus_retrieve_ms", "mean"),
                n=("client_ttft_ms", "size")).reset_index()
    rows = []
    for case in KV_CASES:
        s = kv_sim(case)
        src_staging = cases[case]["source_staging"]
        for _, r in agg.iterrows():
            x = s[(s["tokens"] == r["tokens"]) & (s["reuse_pct"] == r["reuse_pct"]) & (s["mode"] == r["mode"])].iloc[0]
            # Destination-side staging only (the measured retrieve happens at A).
            dest_staging = x["sim_staging_ms"] / (2 if src_staging else 1)
            rows.append({
                "case": case, **r.to_dict(),
                "split": "train" if r["tokens"] in KV_TRAIN_TOKENS else "test",
                "sim_ttft_ms": x["sim_ttft_ms"], "sim_apn_leg_ms": x["sim_apn_leg_ms"],
                "sim_dest_staging_ms": dest_staging,
                "sim_apn_plus_dest_ms": x["sim_apn_leg_ms"] + dest_staging,
                "sim_kv_total_ms": x["sim_kv_total_ms"],
                "sim_kv_tokens": x["kv_migration_tokens"],
            })
    df = pd.DataFrame(rows)
    mig = df["mode"] == "MIGRATE_KV"
    df.loc[mig, "err_nixl_vs_apn_pct"] = err_pct(df.loc[mig, "sim_apn_leg_ms"], df.loc[mig, "meas_nixl_ms"])
    df.loc[mig, "err_nixl_retr_vs_apn_dest_pct"] = err_pct(
        df.loc[mig, "sim_apn_plus_dest_ms"], df.loc[mig, "meas_nixl_plus_retrieve_ms"])
    df["err_ttft_pct"] = err_pct(df["sim_ttft_ms"], df["meas_ttft_ms"])

    # TTFT reduction from migration (RECOMPUTE - MIGRATE), per condition.
    piv = df.pivot_table(index=["case", "tokens", "reuse_pct", "split"], columns="mode",
                         values=["meas_ttft_ms", "sim_ttft_ms"]).reset_index()
    piv.columns = ["_".join([c for c in col if c]) for col in piv.columns]
    piv["meas_saving_ms"] = piv["meas_ttft_ms_RECOMPUTE"] - piv["meas_ttft_ms_MIGRATE_KV"]
    piv["sim_saving_ms"] = piv["sim_ttft_ms_RECOMPUTE"] - piv["sim_ttft_ms_MIGRATE_KV"]
    piv["saving_abs_err_ms"] = piv["sim_saving_ms"] - piv["meas_saving_ms"]
    piv["sign_agrees"] = np.sign(piv["sim_saving_ms"]) == np.sign(piv["meas_saving_ms"])
    piv.to_csv(f"{RES}/kv_saving_comparison.csv", index=False, float_format="%.3f")

    df.to_csv(f"{RES}/kv_comparison.csv", index=False, float_format="%.3f")
    m = df[mig]
    pairs_int = [("NIXL post->done vs APN leg", "sim_apn_leg_ms", "meas_nixl_ms"),
                 ("NIXL+retrieve vs APN+dest staging", "sim_apn_plus_dest_ms", "meas_nixl_plus_retrieve_ms"),
                 ("TTFT (MIGRATE_KV)", "sim_ttft_ms", "meas_ttft_ms")]
    s1 = summarize_errors(m, pairs_int, group="case")
    s2 = summarize_errors(df[~mig], [("TTFT (RECOMPUTE, PP=1 single GPU)", "sim_ttft_ms", "meas_ttft_ms")], group="case")
    s3 = summarize_errors(m[m["split"] == "test"], pairs_int, group="case")
    s3["metric"] = s3["metric"] + " [test split]"
    summ = pd.concat([s1, s2, s3], ignore_index=True)
    summ.to_csv(f"{RES}/kv_error_summary.csv", index=False, float_format="%.3f")
    sav = piv.groupby("case").agg(saving_MAE_ms=("saving_abs_err_ms", lambda v: np.mean(np.abs(v))),
                                  saving_bias_ms=("saving_abs_err_ms", "mean"),
                                  sign_agreement=("sign_agrees", "mean")).reset_index()
    sav.to_csv(f"{RES}/kv_saving_summary.csv", index=False, float_format="%.3f")
    return df, summ, piv, sav, meas


def kv_reproducibility():
    """Measured 2026-10-11 run vs the 2026-10-08 run of the same procedure."""
    def agg(d):
        rows = [json.loads(l) for l in open(f"{d}/all-requests.jsonl")]
        m = pd.DataFrame([r for r in rows if r.get("status") == "LOG_VERIFIED"])
        return m.groupby(["tokens", "reuse_pct", "mode"]).agg(
            ttft_ms=("client_ttft_ms", "mean"), nixl_ms=("nixl_post_to_done_ms", "mean"),
            hit=("kv_hit_tokens", "first")).reset_index()
    if not os.path.exists(f"{KV_DIR_OCT8}/all-requests.jsonl"):
        return pd.DataFrame()
    a, b = agg(KV_DIR), agg(KV_DIR_OCT8)
    out = a.merge(b, on=["tokens", "reuse_pct", "mode"], suffixes=("_oct11", "_oct8"))
    out["ttft_diff_pct"] = err_pct(out["ttft_ms_oct8"], out["ttft_ms_oct11"])
    out["nixl_diff_pct"] = err_pct(out["nixl_ms_oct8"], out["nixl_ms_oct11"])
    out["hit_equal"] = out["hit_oct11"] == out["hit_oct8"]
    out.to_csv(f"{RES}/kv_measurement_reproducibility.csv", index=False, float_format="%.3f")
    return out


def fig_kv_size_vs_time(df, meas):
    m = meas[meas["mode"] == "MIGRATE_KV"]
    fig, ax = plt.subplots(figsize=(22, 13))
    mib = m["kv_bytes"] / 2**20
    ax.scatter(mib, m["nixl_post_to_done_ms"], s=260, marker="o", color=INK, alpha=0.75,
               edgecolor="#ffffff", linewidth=2, zorder=4, label="measured NIXL post->done")
    ax.scatter(mib, m["nixl_plus_retrieve_ms"], s=260, marker="D", color=C_GRAY, alpha=0.75,
               edgecolor="#ffffff", linewidth=2, zorder=4, label="measured NIXL + LMCache retrieve")
    lines = [("kv_paper", C_DIFF, "-.", "sim paper params (10.7 Gb/s, 2x staging)"),
             ("kv_apriori", C_BASE, "-", "sim a priori (24.2 Gb/s, RTT/2, dest staging)"),
             ("kv_calibrated", C_PROP, "--", "sim calibrated on 1k/2k inputs")]
    for case, col, ls, lab in lines:
        s = df[(df["case"] == case) & (df["mode"] == "MIGRATE_KV")].sort_values("kv_bytes")
        ax.plot(s["kv_bytes"] / 2**20, s["sim_apn_plus_dest_ms"], color=col, ls=ls, lw=2.5,
                marker="o", ms=11, label=lab, zorder=3)
    ax.set_axisbelow(True)
    ax.set_xlim(0, None)
    ax.set_ylim(0, None)
    ax.set_xlabel("KV size actually transferred (MiB, kv_hit_tokens x 128 KiB)")
    ax.set_ylabel("KV transfer time (ms)")
    ax.set_title("KV migration time vs size, B->A over APN (UCX/TCP)")
    ax.legend(loc="upper left")
    save(fig, "kv_size_vs_transfer_time.png")


def fig_kv_ttft_scatter(df):
    fig, axes = plt.subplots(1, 2, figsize=(26, 12))
    for ax, case, title in [(axes[0], "kv_apriori", "a priori"), (axes[1], "kv_calibrated", "calibrated (1k/2k)")]:
        d = df[df["case"] == case]
        hi = max(d["sim_ttft_ms"].max(), d["meas_ttft_ms"].max()) * 1.1
        ax.plot([0, hi], [0, hi], color=C_GRAY, lw=2.3, ls=":", zorder=1)
        # RECOMPUTE does not depend on the KV parameters, so it has no train/test split.
        g = d[d["mode"] == "RECOMPUTE"]
        ax.scatter(g["meas_ttft_ms"], g["sim_ttft_ms"], s=330, marker="s", color=C_BASE,
                   edgecolor="#ffffff", linewidth=2, zorder=3, label="RECOMPUTE")
        for split, alpha in [("train", 0.45), ("test", 1.0)]:
            g = d[(d["mode"] == "MIGRATE_KV") & (d["split"] == split)]
            ax.scatter(g["meas_ttft_ms"], g["sim_ttft_ms"], s=330, marker="o", color=C_PROP, alpha=alpha,
                       edgecolor="#ffffff", linewidth=2, zorder=3,
                       label=f"MIGRATE_KV ({'1k/2k inputs' if split == 'train' else '3k/4k inputs'})")
        ax.set_xlim(0, hi)
        ax.set_ylim(0, hi)
        ax.set_aspect("equal")
        ax.set_axisbelow(True)
        ax.set_xlabel("measured client TTFT (ms)")
        ax.set_ylabel("simulated TTFT (ms)")
        ax.set_title(f"KV reuse TTFT, {title}")
    axes[0].legend(loc="upper left")
    fig.tight_layout()
    save(fig, "kv_ttft_scatter.png")


def md_table(df, cols, fmt=None):
    fmt = fmt or {}
    head = "| " + " | ".join(cols) + " |\n|" + "|".join(["---"] * len(cols)) + "|\n"
    body = ""
    for _, r in df.iterrows():
        vals = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                vals.append("n/a" if np.isnan(v) else (fmt.get(c, "{:.2f}").format(v)))
            else:
                vals.append(str(v))
        body += "| " + " | ".join(vals) + " |\n"
    return head + body


def write_tables_md(pp, pp_s, kv, kv_s, piv, sav, repro, rank):
    p = pp[pp["case"] == PP_PRIMARY].copy()
    out = ["# Q8 validation tables (generated by scripts/analyze.py)\n"]
    cols = ["split", "input_tokens", "concurrency", "ttft_mean_ms", "sim_ttft_mean_ms", "err_ttft_mean_pct",
            "ttft_median_ms", "sim_ttft_median_ms", "err_ttft_median_pct",
            "ttft_p95_ms", "sim_ttft_p95_ms", "err_ttft_p95_pct", "tpot_mean_ms", "sim_tpot_mean_ms",
            "err_tpot_mean_pct", "e2e_mean_ms", "sim_e2e_mean_ms", "err_e2e_mean_pct",
            "ttft_slo2s_pct", "sim_ttft_slo2s_pct"]
    for case, title in [
            ("pp2_apriori_stagger1ms", "before calibration, 1 ms arrival stagger (primary)"),
            ("pp2_calibrated_stagger1ms", "after calibration (c=1 train, c>1 test), 1 ms arrival stagger"),
            ("pp2_apriori", "before calibration, simultaneous arrival")]:
        out.append(f"\n## PP=2 per condition: {case} -- {title}\n")
        out.append(md_table(pp[pp["case"] == case], cols))
    out.append("\n## PP error summary per network case\n")
    out.append(md_table(pp_s, ["case", "metric", "n", "MAE_ms", "MAPE_pct", "MSPE_pct", "max_abs_err_pct"]))
    k = kv[kv["case"].isin(["kv_apriori", "kv_calibrated", "kv_paper"])].copy()
    out.append("\n## KV migration per condition (MIGRATE_KV)\n")
    out.append(md_table(k[k["mode"] == "MIGRATE_KV"],
                        ["case", "split", "tokens", "reuse_pct", "kv_hit_tokens", "meas_nixl_ms", "sim_apn_leg_ms",
                         "err_nixl_vs_apn_pct", "meas_nixl_plus_retrieve_ms", "sim_apn_plus_dest_ms",
                         "err_nixl_retr_vs_apn_dest_pct", "meas_ttft_ms", "sim_ttft_ms", "err_ttft_pct"],
                        {"kv_hit_tokens": "{:.0f}"}))
    out.append("\n## RECOMPUTE (PP=1 single GPU prefill)\n")
    out.append(md_table(k[(k["mode"] == "RECOMPUTE") & (k["case"] == "kv_apriori")],
                        ["tokens", "reuse_pct", "meas_ttft_ms", "meas_ttft_sd_ms", "sim_ttft_ms", "err_ttft_pct"]))
    out.append("\n## KV error summary\n")
    out.append(md_table(kv_s, ["case", "metric", "n", "MAE_ms", "MAPE_pct", "MSPE_pct", "max_abs_err_pct"]))
    out.append("\n## TTFT saving from migration (RECOMPUTE - MIGRATE_KV)\n")
    out.append(md_table(sav, ["case", "saving_MAE_ms", "saving_bias_ms", "sign_agreement"]))
    out.append("\n## PP=2 TTFT by rank inside a batch (c=4, 8)\n")
    out.append(md_table(rank[rank["concurrency"] >= 4],
                        ["input_tokens", "concurrency", "rank", "meas_ttft_ms", "meas_ttft_sd_ms",
                         "pp2_apriori_ttft_ms", "err_apriori_pct", "pp2_calibrated_ttft_ms", "pp1_single_gpu_ttft_ms"],
                        {"rank": "{:.0f}"}))
    if not repro.empty:
        out.append("\n## KV measurement reproducibility: 2026-10-08 run relative to 2026-10-11 run\n")
        out.append(md_table(repro, ["tokens", "reuse_pct", "mode", "ttft_ms_oct11", "ttft_ms_oct8", "ttft_diff_pct",
                                    "nixl_ms_oct11", "nixl_ms_oct8", "nixl_diff_pct", "hit_equal"]))
    with open(f"{RES}/tables.md", "w") as f:
        f.write("\n".join(out))


def integrity_checks(pp_measured_path):
    """Write results/integrity.md with consistency checks on the measured data."""
    import glob
    import re
    out = ["# Measured-data integrity checks (generated by scripts/analyze.py)\n"]

    # ---------------- KV ----------------
    rows = [json.loads(l) for l in open(f"{KV_DIR}/all-requests.jsonl")]
    a = pd.DataFrame(rows)
    out.append(f"## KV run `{KV_DIR}`: request status counts\n")
    out.append(md_table(a.groupby(["mode", "status"]).size().reset_index(name="count"), ["mode", "status", "count"]))
    v = a[a["status"] == "LOG_VERIFIED"]
    bad_rec = int((v[v["mode"] == "RECOMPUTE"]["kv_hit_tokens"] != 0).sum())
    bad_mig = int((v[v["mode"] == "MIGRATE_KV"]["kv_hit_tokens"] <= 0).sum())
    hit_var = v[v["mode"] == "MIGRATE_KV"].groupby(["tokens", "reuse_pct"])["kv_hit_tokens"].nunique().max()
    out.append(f"\n- RECOMPUTE with kv_hit_tokens != 0: {bad_rec}\n- MIGRATE_KV with kv_hit_tokens <= 0: {bad_mig}\n"
               f"- max distinct kv_hit_tokens per condition across repeats: {hit_var}\n")
    # timeline.jsonl must agree with all-requests.jsonl for every verified request.
    tl = {}
    for path in glob.glob(f"{KV_DIR}/*/timeline.jsonl"):
        for line in open(path):
            t = json.loads(line)
            if t.get("client_ttft_ms") is not None:
                tl[t["request_id"]] = t
    found = mism = 0
    for _, r in v.iterrows():
        t = tl.get(r["request_id"])
        if t is None:
            continue
        found += 1
        if abs(float(t["client_ttft_ms"]) - float(r["client_ttft_ms"])) > 1e-3 or \
                int(t["kv_hit_tokens"]) != int(r["kv_hit_tokens"]):
            mism += 1
    out.append(f"- timeline.jsonl entries matched to verified requests: {found}/{len(v)}; "
               f"TTFT or hit-token mismatches: {mism}\n")
    ratios = []
    pat = re.compile(r"Retrieved (\d+) out of \d+ required tokens.*?size: ([0-9.]+) gb")
    logs = sorted(glob.glob(f"{KV_DIR}/*/a.log"))
    src = KV_DIR
    if not logs:
        logs, src = sorted(glob.glob(f"{KV_DIR_OCT8}/*/a.log")), KV_DIR_OCT8
    for log in logs:
        for line in open(log, errors="replace"):
            m = pat.search(line)
            if m:
                ratios.append(float(m.group(2)) * 2**30 / int(m.group(1)))
    if ratios:
        out.append(f"- LMCache retrieve lines in `{src}`: {len(ratios)}; bytes/token min {min(ratios):.0f}, "
                   f"max {max(ratios):.0f} (theory {KV_BYTES_PER_TOKEN}; size printed with 4 decimals)\n")

    # ---------------- PP ----------------
    r = pd.read_csv(pp_measured_path)
    out.append(f"\n## PP=2 per-request CSV `{pp_measured_path}`\n")
    out.append(f"- rows: {len(r)}; status: {r['status'].value_counts().to_dict()}; "
               f"completion_tokens: {r['completion_tokens'].value_counts().to_dict()}\n")
    g = r.groupby(["input_tokens", "concurrency"]).agg(
        n=("ttft_ms", "size"), batches=("repeat", "nunique"), indices=("request_index", "nunique")).reset_index()
    g["expected_n"] = g["concurrency"] * BATCHES_PER_CONDITION
    out.append(md_table(g, ["input_tokens", "concurrency", "n", "expected_n", "batches", "indices"], {}))
    steps = (r["e2e_ms"] - r["ttft_ms"]) / r["tpot_ms"]
    out.append(f"\n- per-request (E2E - TTFT) / TPOT: min {steps.min():.3f}, max {steps.max():.3f} "
               f"(expected 127 for 128 output tokens)\n")
    old = f"{EXP}/data/measured/superseded/pp2_benchmark_handoff.csv"
    if os.path.exists(old):
        h = pd.read_csv(old).dropna(subset=["ttft_mean_ms"])
        agg = load_pp_measured(pp_measured_path)
        j = h.merge(agg, on=["input_tokens", "concurrency"], suffixes=("_handoff", ""))
        dmax = max((j[f"{c}_handoff"] - j[c]).abs().max()
                   for c in ["ttft_mean_ms", "ttft_p95_ms", "tpot_mean_ms", "e2e_mean_ms"])
        out.append(f"- superseded hand-transcribed table vs aggregates of this CSV: {len(j)} rows, "
                   f"max abs difference {dmax:.3f} ms (column 2 of the handoff = TTFT P95 confirmed)\n")
    with open(f"{RES}/integrity.md", "w") as f:
        f.write("\n".join(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pp-measured", default=PP_MEASURED_DEFAULT,
                    help="per-request PP=2 benchmark CSV (input_tokens, concurrency, repeat, "
                         "request_index, ttft_ms, tpot_ms, e2e_ms, completion_tokens, status)")
    args = ap.parse_args()
    style()
    pp, pp_s = analyze_pp(args.pp_measured)
    fig_pp_scatter(pp, "pp2_apriori", "pp2_apriori_stagger1ms", "pp2_scatter_simultaneous_vs_stagger.png",
                   "filled = simultaneous arrival, hollow = 1 ms arrival stagger (both a priori)")
    fig_pp_scatter(pp, "pp2_apriori_stagger1ms", "pp2_calibrated_stagger1ms", "pp2_scatter_measured_vs_sim.png",
                   "filled = a priori (1 ms stagger), hollow = per-step latency calibrated on c=1")
    for case in ["pp2_apriori", "pp2_apriori_stagger1ms", "pp2_calibrated_stagger1ms"]:
        fig_pp_heatmap(pp, case)
    kv, kv_s, piv, sav, meas = analyze_kv()
    repro = kv_reproducibility()
    rank = pp_rank_table(args.pp_measured)
    fig_pp_rank(rank)
    fig_kv_size_vs_time(kv, meas)
    fig_kv_ttft_scatter(kv)
    write_tables_md(pp, pp_s, kv, kv_s, piv, sav, repro, rank)
    integrity_checks(args.pp_measured)
    pd.set_option("display.width", 250)
    print(pp_s.to_string(index=False))
    print(kv_s.to_string(index=False))
    print(sav.to_string(index=False))


if __name__ == "__main__":
    main()
