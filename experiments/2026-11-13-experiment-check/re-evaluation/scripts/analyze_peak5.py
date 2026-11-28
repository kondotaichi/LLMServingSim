#!/usr/bin/env python3
import argparse
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


def select_japanese_font():
    candidates = (
        "Hiragino Sans",
        "Noto Sans CJK JP",
        "IPAexGothic",
        "IPAGothic",
        "Yu Gothic",
    )
    for family in candidates:
        try:
            font_manager.findfont(family, fallback_to_default=False)
        except ValueError:
            continue
        return family
    raise RuntimeError(
        "No Japanese font is available. Install Noto Sans CJK JP or run "
        "this plotting script on macOS with Hiragino Sans installed."
    )


plt.rcParams["font.family"] = select_japanese_font()
plt.rcParams["pdf.fonttype"] = 42


SCRIPT_DIR = Path(__file__).resolve().parent
EXP_ROOT = SCRIPT_DIR.parent
STORYLINE_ROOT = EXP_ROOT.parent
RESULTS_SUBDIR = os.environ.get("RESULTS_SUBDIR", "results")
ANALYSIS_ROOT = EXP_ROOT / os.environ.get("ANALYSIS_SUBDIR", "analysis")
FIGURE_ROOT = EXP_ROOT / os.environ.get("FIGURES_SUBDIR", "figures")
RUN_TAG = os.environ.get("RUN_TAG", "ai70_30")
FIGURE_PREFIX = os.environ.get("FIGURE_PREFIX", "")

RUNS = (
    ("local_only", "Local only", STORYLINE_ROOT / "03_geographical_offload_merit" / RESULTS_SUBDIR / "peak_5x_local_only_ai70_30/requests.csv"),
    ("redirect_cold", "Naive cold redirect", STORYLINE_ROOT / "03_geographical_offload_merit" / RESULTS_SUBDIR / "peak_5x_redirect_cold_ai70_30/requests.csv"),
    ("kv_redirect", "KV redirect", EXP_ROOT / RESULTS_SUBDIR / "peak_5x_kv_redirect_only_ai70_30/requests.csv"),
    ("pp2", "PP=2", EXP_ROOT / RESULTS_SUBDIR / "peak_5x_pp_only_ai70_30/requests.csv"),
    ("redirect_cold_pp", "Cold redirect + PP=2", EXP_ROOT / RESULTS_SUBDIR / "peak_5x_redirect_cold_pp_ai70_30/requests.csv"),
    ("proposed", "KV redirect + PP=2", EXP_ROOT / RESULTS_SUBDIR / "peak_5x_kv_redirect_pp_ai70_30/requests.csv"),
)
GROUPS = (
    (
        "01_geographical_redirect_effect",
        "Why geographical redirect is needed",
        ("local_only", "redirect_cold"),
    ),
    (
        "02_kv_cache_migration_effect",
        "Why redirect should include KV cache migration",
        ("redirect_cold", "kv_redirect"),
    ),
    (
        "03_intra_site_pp_effect",
        "Effect of PP=2 on KV cache capacity",
        ("local_only", "pp2"),
    ),
    (
        "04_kv_migration_pp_ablation",
        "Proposed-method ablation",
        (
            "local_only", "redirect_cold", "kv_redirect",
            "pp2", "redirect_cold_pp", "proposed",
        ),
    ),
)
ADDITIONAL_GROUPS = (
    (
        "05_core_method_ablation",
        "Proposed-method ablation",
        ("local_only", "redirect_cold", "kv_redirect", "proposed"),
    ),
    (
        "06_pp_effect_with_kv_recomputation",
        "Effect of PP=2 with cold redirect",
        ("local_only", "pp2", "redirect_cold", "redirect_cold_pp"),
    ),
)
OVERVIEW_GROUP = (
    "07_overall_comparison",
    (
        "local_only", "redirect_cold", "kv_redirect", "pp2", "proposed",
    ),
)
PLOT_LABEL_OVERRIDES = {
    "06_pp_effect_with_kv_recomputation": {
        "redirect_cold": "KV再計算リダイレクト",
        "pp2": "ローカル処理のみ＋2段PP",
        "redirect_cold_pp": "KV再計算リダイレクト\n＋2段PP",
    },
}
METHOD_LABELS_JA = {
    "local_only": "ローカル処理のみ",
    "redirect_cold": "KV再計算リダイレクト",
    "kv_redirect": "KV Cache移送リダイレクト",
    "pp2": "ローカル処理＋2段PP",
    "redirect_cold_pp": "KV再計算リダイレクト\n＋2段PP",
    "proposed": "KV Cache移送リダイレクト\n＋2段PP（提案手法）",
}
COMPONENT_LABELS_JA = {
    "Router capacity wait": "VRAM空き待ち",
    "Scheduler queue": "バッチ処理待ち",
    "GPU inference": "GPU計算",
    "PP transfer": "PP層間転送",
    "KV cache migration": "KVキャッシュ移送",
    "RTT / other comm": "RTT",
}


def save_figure(fig, filename_stem, tight=True):
    common = {
        "facecolor": BACKGROUND,
    }
    if tight:
        common["bbox_inches"] = "tight"
    filename_stem = f"{FIGURE_PREFIX}{filename_stem}"
    fig.savefig(FIGURE_ROOT / f"{filename_stem}.png", dpi=180, **common)
    fig.savefig(FIGURE_ROOT / f"{filename_stem}.pdf", **common)
METHOD_COLORS = {
    "local_only": "#2f5f9f",
    "redirect_cold": "#8a8178",
    "redirect_cold_pp": "#ad5a87",
    "kv_redirect": "#e79b37",
    "pp2": "#8a5ca8",
    "proposed": "#31866f",
}
LINE_STYLES = {
    "local_only": "--",
    "redirect_cold": ":",
    "redirect_cold_pp": (0, (7, 2, 1.5, 2)),
    "kv_redirect": "-.",
    "pp2": (0, (5, 2)),
    "proposed": "-",
}
COMPONENTS = (
    ("Router capacity wait", "router_capacity_wait_ns", "#c74b3a"),
    ("Scheduler queue", "scheduler_queue_exclusive_ns", "#e79b37"),
    ("GPU inference", "gpu_inference_ns", "#31866f"),
    ("PP transfer", "pp_transfer_ns", "#8a5ca8"),
    ("KV cache migration", "kv_migration_latency_ns", "#4f83c2"),
    ("RTT / other comm", "communication_excluding_kv_ns", "#75a8d7"),
    ("Residual", "residual_ttft_ns", "#8a8178"),
)
COMPONENT_EXCLUSIONS = {
    "01_geographical_redirect_effect": {
        "PP transfer",
        "KV cache migration",
    },
}
BACKGROUND = "#ffffff"
GRID = "#d9d2c8"
TEXT = "#262421"
SCHEDULER_EDGE = "#8a5a08"


def runs_for_peak(peak):
    run_specs = (
        (
            "local_only", "Local only",
            STORYLINE_ROOT / "03_geographical_offload_merit" / RESULTS_SUBDIR
            / f"peak_{peak}x_local_only_{RUN_TAG}/requests.csv",
        ),
        (
            "redirect_cold", "Naive cold redirect",
            STORYLINE_ROOT / "03_geographical_offload_merit" / RESULTS_SUBDIR
            / f"peak_{peak}x_redirect_cold_{RUN_TAG}/requests.csv",
        ),
        (
            "kv_redirect", "KV redirect",
            EXP_ROOT / RESULTS_SUBDIR / f"peak_{peak}x_kv_redirect_only_{RUN_TAG}/requests.csv",
        ),
        (
            "pp2", "PP=2",
            EXP_ROOT / RESULTS_SUBDIR / f"peak_{peak}x_pp_only_{RUN_TAG}/requests.csv",
        ),
        (
            "proposed", "KV redirect + PP=2",
            EXP_ROOT / RESULTS_SUBDIR / f"peak_{peak}x_kv_redirect_pp_{RUN_TAG}/requests.csv",
        ),
    )
    cold_pp_path = (
        EXP_ROOT / RESULTS_SUBDIR / f"peak_{peak}x_redirect_cold_pp_{RUN_TAG}/requests.csv"
    )
    if cold_pp_path.exists():
        run_specs += ((
            "redirect_cold_pp", "Cold redirect + PP=2", cold_pp_path,
        ),)
    return run_specs


def load_runs(run_specs=None):
    runs = {}
    for method, label, path in RUNS if run_specs is None else run_specs:
        requests = pd.read_csv(path)
        required_columns = ("gpu_inference_ns", "pp_transfer_ns")
        missing_columns = [
            column for column in required_columns
            if column not in requests.columns
        ]
        if missing_columns:
            missing = ", ".join(missing_columns)
            raise ValueError(
                f"{path} is missing {missing}. Re-run the simulation with "
                "separate GPU-compute and PP-transfer instrumentation before "
                "regenerating the TTFT breakdown figures."
            )
        numeric = [
            "router_capacity_wait_ns", "queueing_before_ttft_ns",
            "prefill_service_ns", "communication_latency_ns", "e2e_ttft_ns",
            "gpu_inference_ns", "pp_transfer_ns",
            "rerouted", "kv_migration_latency_ns",
        ]
        for column in numeric:
            requests[column] = pd.to_numeric(
                requests[column], errors="coerce"
            ).fillna(0.0)
        requests["scheduler_queue_exclusive_ns"] = (
            requests["queueing_before_ttft_ns"]
            - requests["router_capacity_wait_ns"]
        ).clip(lower=0.0)
        requests["communication_excluding_kv_ns"] = (
            requests["communication_latency_ns"]
            - requests["kv_migration_latency_ns"]
        ).clip(lower=0.0)
        accounted = sum(requests[column] for _, column, _ in COMPONENTS[:-1])
        requests["residual_ttft_ns"] = (
            requests["e2e_ttft_ns"] - accounted
        ).clip(lower=0.0)
        runs[method] = (label, requests)
    return runs


def write_summary(runs, peak=5):
    rows = []
    for method, (label, requests) in runs.items():
        ttft = requests["e2e_ttft_ns"] / 1e6
        rerouted = requests["rerouted"] > 0
        rows.append({
            "method": method,
            "label": label,
            "requests": len(requests),
            "mean_ttft_ms": ttft.mean(),
            "p50_ttft_ms": ttft.quantile(0.50),
            "p95_ttft_ms": ttft.quantile(0.95),
            "p99_ttft_ms": ttft.quantile(0.99),
            "ttft_slo_2s_percent": 100.0 * (ttft <= 2000.0).mean(),
            "rerouted_requests": int(rerouted.sum()),
            "rerouted_percent": 100.0 * rerouted.mean(),
            "mean_queueing_ms": requests["queueing_before_ttft_ns"].mean() / 1e6,
            "p95_queueing_ms": requests["queueing_before_ttft_ns"].quantile(0.95) / 1e6,
            "mean_prefill_ms": requests["prefill_service_ns"].mean() / 1e6,
            "mean_gpu_inference_ms": requests["gpu_inference_ns"].mean() / 1e6,
            "mean_pp_transfer_ms": requests["pp_transfer_ns"].mean() / 1e6,
            "mean_kv_migration_ms_redirected": (
                requests.loc[rerouted, "kv_migration_latency_ns"].mean() / 1e6
                if rerouted.any() else 0.0
            ),
            "mean_kv_migration_ms_all_requests": (
                requests["kv_migration_latency_ns"].mean() / 1e6
            ),
            "mean_rtt_other_communication_ms": (
                requests["communication_excluding_kv_ns"].mean() / 1e6
            ),
        })
    summary = pd.DataFrame(rows)
    summary.to_csv(ANALYSIS_ROOT / f"peak_{peak}x_summary.csv", index=False)


def plot_breakdown(runs, methods, output_stem, subtitle, peak=5,
                   ttft_seed_ranges=None):
    font_size = 40
    show_iqr = (
        ttft_seed_ranges is None
        and FIGURE_ROOT.name == "figures_ran75_fixed_timing_split"
        and output_stem not in {
            "02_kv_cache_migration_effect",
            "05_core_method_ablation",
            "06_pp_effect_with_kv_recomputation",
        }
    )
    matched_canvas = output_stem in {
        "02_kv_cache_migration_effect",
        "06_pp_effect_with_kv_recomputation",
    }
    excluded_components = COMPONENT_EXCLUSIONS.get(output_stem, set())
    plotted_components = tuple(
        component for component in COMPONENTS[:-1]
        if component[0] not in excluded_components
    )
    values = [
        [
            runs[method][1][column].mean() / 1e6
            for _, column, _ in plotted_components
        ]
        for method in methods
    ]
    totals = np.array([
        runs[method][1]["e2e_ttft_ns"].mean() / 1e6
        for method in methods
    ])
    if ttft_seed_ranges is not None:
        gpu_index = next(
            index for index, (label, _, _) in enumerate(plotted_components)
            if label == "GPU inference"
        )
        for method, row, total in zip(methods, values, totals):
            low, high = ttft_seed_ranges[method]
            if not low - 1e-6 <= total <= high + 1e-6:
                raise ValueError(f"Seed TTFT range does not contain {method} breakdown")
            row[gpu_index] = total - sum(
                value for index, value in enumerate(row) if index != gpu_index
            )
            if row[gpu_index] < -1e-6:
                raise ValueError("Non-inference TTFT components exceed measured TTFT")
    quartiles = np.array([
        runs[method][1]["e2e_ttft_ns"].quantile([0.25, 0.75]).to_numpy() / 1e6
        for method in methods
    ]) if show_iqr else None
    maximum = float(np.max(quartiles[:, 1])) if show_iqr else float(np.max(totals))
    if ttft_seed_ranges is not None:
        maximum = max(maximum, max(ttft_seed_ranges[method][1] for method in methods))
    row_scale = 1.25 if output_stem == "05_core_method_ablation" else 1.0
    positions = np.arange(len(methods)) * (1.05 if show_iqr else 0.72) * row_scale
    left = np.zeros(len(methods))
    bar_height = (0.58 if show_iqr else 0.60) * row_scale
    if output_stem == "02_kv_cache_migration_effect":
        bar_height *= 0.9
    elif output_stem == "06_pp_effect_with_kv_recomputation":
        bar_height *= 1.1
    height_scale = (1.05 if show_iqr else 0.9 if output_stem == "05_core_method_ablation" else 0.8) * row_scale
    figure_size = (
        30 if matched_canvas else 26,
        11.5 if matched_canvas else height_scale * max(
            11.0, 2.2 * len(methods) + 4.0
        ),
    )
    fig, axis = plt.subplots(figsize=figure_size, facecolor=BACKGROUND)
    for index, (label, _, color) in enumerate(plotted_components):
        widths = [row[index] for row in values]
        is_scheduler_queue = label == "Scheduler queue"
        axis.barh(
            positions, widths, left=left, height=bar_height, color=color,
            edgecolor=SCHEDULER_EDGE if is_scheduler_queue else BACKGROUND,
            linewidth=0.8 if is_scheduler_queue else 2,
            label=("推論フェーズ" if ttft_seed_ranges is not None
                   and label == "GPU inference" else COMPONENT_LABELS_JA[label]),
        )
        left += widths
    if ttft_seed_ranges is not None:
        if not np.allclose(left, totals, rtol=0, atol=1e-6):
            raise ValueError("TTFT breakdown does not match the measured TTFT")
    if show_iqr:
        whisker_positions = (
            positions if output_stem == "01_geographical_redirect_effect"
            else positions + 0.43 * row_scale
        )
        cap_half_height = 0.12 * row_scale
        for position, (q1, q3) in zip(whisker_positions, quartiles):
            axis.hlines(position, q1, q3, color=TEXT, linewidth=3.2, zorder=5)
            axis.vlines((q1, q3), position - cap_half_height,
                        position + cap_half_height, color=TEXT,
                        linewidth=3.2, zorder=5)
    if ttft_seed_ranges is not None:
        cap_half_height = 0.15 * row_scale
        for position, method in zip(positions, methods):
            low, high = ttft_seed_ranges[method]
            axis.hlines(position, low, high, color="white", linewidth=8, zorder=5)
            axis.hlines(position, low, high, color="black", linewidth=3.8, zorder=6)
            axis.vlines((low, high), position - cap_half_height,
                        position + cap_half_height, color="white",
                        linewidth=8, zorder=5)
            axis.vlines((low, high), position - cap_half_height,
                        position + cap_half_height, color="black",
                        linewidth=3.8, zorder=6)
    for index, (position, total) in enumerate(zip(positions, totals)):
        label_start = (ttft_seed_ranges[methods[index]][1]
                       if ttft_seed_ranges is not None else total)
        if show_iqr and output_stem == "01_geographical_redirect_effect":
            label_start = max(label_start, quartiles[index, 1])
        axis.text(
            label_start + maximum * (0.03 if show_iqr else 0.05), position,
            f"{total:.1f}ms",
            ha="left", va="center", fontsize=font_size,
            fontweight="bold", color=TEXT,
        )
    label_overrides = {
        **METHOD_LABELS_JA,
        **PLOT_LABEL_OVERRIDES.get(output_stem, {}),
    }
    axis.set_yticks(
        positions,
        [label_overrides.get(name, runs[name][0]) for name in methods],
        fontsize=font_size,
    )
    axis.invert_yaxis()
    axis.set_xlim(0, maximum * (1.16 if show_iqr else 1.20))
    axis.set_xlabel(
        "E2E TTFT (ms)" if show_iqr else "平均E2E TTFT (ms)",
        fontsize=font_size,
    )
    axis.tick_params(axis="x", labelsize=font_size)
    axis.grid(axis="x", color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    axis.spines[["top", "right", "left"]].set_visible(False)
    handles, labels = axis.get_legend_handles_labels()
    show_iqr_legend = show_iqr and not (
        peak == 1 and output_stem == "01_geographical_redirect_effect"
    )
    if show_iqr_legend:
        handles.append(Line2D([0], [0], color=TEXT, linewidth=3.2,
                              marker="|", markersize=18))
        labels.append("四分位範囲（Q1–Q3）")
    axis.legend(
        handles, labels,
        loc="upper center", bbox_to_anchor=(0.5, -0.22), frameon=False,
        ncol=3 if show_iqr_legend else 2 if len(plotted_components) == 4 else 3,
        fontsize=font_size,
    )
    fig.tight_layout()
    file_prefix = "" if peak == 5 else f"peak_{peak}x_"
    save_figure(
        fig,
        f"{file_prefix}{output_stem}_ttft_breakdown",
        tight=not matched_canvas,
    )
    plt.close(fig)


def plot_cdf(runs, methods, output_stem, subtitle, peak=5):
    font_size = 40
    height_scale = 1.0 if output_stem == "05_core_method_ablation" else 0.9
    fig, axis = plt.subplots(
        figsize=(22, 13 * height_scale), facecolor=BACKGROUND
    )
    label_overrides = {
        **METHOD_LABELS_JA,
        **PLOT_LABEL_OVERRIDES.get(output_stem, {}),
    }
    for method in methods:
        label = label_overrides.get(method, runs[method][0])
        requests = runs[method][1]
        ttft = np.sort(requests["e2e_ttft_ns"].to_numpy() / 1e6)
        cdf = np.arange(1, len(ttft) + 1) / len(ttft)
        axis.plot(
            ttft, cdf, color=METHOD_COLORS[method],
            linestyle=LINE_STYLES[method], linewidth=4.0, label=label,
        )
    axis.axvline(2000, color="#c74b3a", linewidth=4.0, alpha=0.65)
    axis.text(
        2025, 0.05, "TTFT SLO", color="#c74b3a",
        fontsize=font_size,
    )
    axis.set_xlabel("E2E TTFT (ms)", fontsize=font_size)
    axis.set_ylabel("累積確率", fontsize=font_size)
    axis.set_ylim(0, 1.01)
    axis.grid(color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.16), frameon=False,
        ncol=2, fontsize=font_size,
    )
    axis.tick_params(labelsize=font_size)
    fig.tight_layout()
    file_prefix = "" if peak == 5 else f"peak_{peak}x_"
    save_figure(fig, f"{file_prefix}{output_stem}_ttft_cdf")
    plt.close(fig)


def plot_overview_cdf(runs, methods, output_stem, peak=5):
    font_size = 40
    fig, axes = plt.subplots(
        1, 2, figsize=(34, 18 * 0.9), facecolor=BACKGROUND,
        gridspec_kw={"wspace": 0.08},
    )
    for method in methods:
        requests = runs[method][1]
        for axis, column in zip(
            axes, ("e2e_ttft_ns", "queueing_before_ttft_ns")
        ):
            values = np.sort(requests[column].to_numpy() / 1e6)
            cdf = np.arange(1, len(values) + 1) / len(values)
            axis.plot(
                values, cdf, color=METHOD_COLORS[method],
                linestyle=LINE_STYLES[method], linewidth=4.0,
                label=METHOD_LABELS_JA[method],
            )
    axes[0].axvline(2000, color="#c74b3a", linewidth=4.0, alpha=0.65)
    axes[0].text(
        2025, 0.05, "TTFT SLO", color="#c74b3a",
        fontsize=font_size,
    )
    axes[0].set_xlabel("E2E TTFT (ms)", fontsize=font_size)
    axes[1].set_xlabel(
        "TTFTまでの待ち時間 (ms)", fontsize=font_size
    )
    for axis in axes:
        axis.set_ylabel("累積確率", fontsize=font_size)
        axis.set_ylim(0, 1.01)
        axis.grid(color=GRID, linewidth=0.8)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(labelsize=font_size)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", frameon=False, ncol=2,
        fontsize=font_size, bbox_to_anchor=(0.5, 0.01),
    )
    fig.subplots_adjust(
        left=0.06, right=0.99, top=0.99, bottom=0.31, wspace=0.08
    )
    file_prefix = "" if peak == 5 else f"peak_{peak}x_"
    save_figure(fig, f"{file_prefix}{output_stem}_ttft_cdf")
    plt.close(fig)


def main(peaks=None, only_group=None, breakdown_only=False):
    ANALYSIS_ROOT.mkdir(parents=True, exist_ok=True)
    FIGURE_ROOT.mkdir(parents=True, exist_ok=True)
    if peaks is None:
        peak_runs = ((5, RUNS),)
    else:
        peak_runs = ((peak, runs_for_peak(peak)) for peak in peaks)
    for peak, run_specs in peak_runs:
        if only_group is not None:
            output_stem, subtitle, methods = next(
                group for group in GROUPS + ADDITIONAL_GROUPS
                if group[0] == only_group
            )
            runs = load_runs(tuple(spec for spec in run_specs if spec[0] in methods))
            if not all(method in runs for method in methods):
                raise ValueError(f"Missing results for {only_group} at peak {peak}x")
            plot_breakdown(runs, methods, output_stem, subtitle, peak)
            if not breakdown_only:
                plot_cdf(runs, methods, output_stem, subtitle, peak)
            continue
        runs = load_runs(run_specs)
        write_summary(runs, peak)
        for output_stem, subtitle, methods in GROUPS:
            available_methods = tuple(
                method for method in methods
                if method != "redirect_cold_pp" or method in runs
            )
            plot_breakdown(
                runs, available_methods, output_stem, subtitle, peak
            )
            plot_cdf(runs, available_methods, output_stem, subtitle, peak)
        for output_stem, subtitle, methods in ADDITIONAL_GROUPS:
            if all(method in runs for method in methods):
                plot_breakdown(runs, methods, output_stem, subtitle, peak)
                plot_cdf(runs, methods, output_stem, subtitle, peak)
        overview_stem, overview_methods = OVERVIEW_GROUP
        if all(method in runs for method in overview_methods):
            plot_breakdown(
                runs, overview_methods, overview_stem,
                "Overall proposed-method comparison", peak,
            )
            plot_overview_cdf(runs, overview_methods, overview_stem, peak)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("peaks", nargs="*", type=int)
    parser.add_argument(
        "--only-group", choices=[group[0] for group in GROUPS + ADDITIONAL_GROUPS],
        help="regenerate one comparison without requiring other methods",
    )
    parser.add_argument(
        "--breakdown-only", action="store_true",
        help="regenerate only the breakdown for --only-group",
    )
    options = parser.parse_args()
    main(options.peaks or (5,), options.only_group, options.breakdown_only)
