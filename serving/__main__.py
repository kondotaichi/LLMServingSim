"""Simulation entry point: ``python -m serving --cluster-config <...> [...]``.

Parses CLI args, generates ASTRA-Sim input files via ``serving.core.config_builder``,
spawns the ASTRA-Sim subprocess, and runs the iteration loop:
``router.route -> scheduler.schedule -> trace_generator -> graph -> ASTRA-Sim
-> scheduler.add_done`` until every request completes.
"""

import os
import subprocess
import argparse
import json
import shutil
import signal
from time import time
from collections import defaultdict

from serving.core.scheduler import *
from serving.core.request import *
from serving.core.utils import *
from serving.core.controller import *
from serving.core.memory_model import *
from serving.core.graph_generator import *
from serving.core.trace_generator import *
from serving.core.pim_model import *
from serving.core.config_builder import *
from serving.core.router import *
from serving.core.power_model import *
from serving.core.logger import *
from serving.core.run_paths import build_run_paths, resolve_run_id
import sys as flush

from pyinstrument import Profiler


def _pad_batch_to_max(batch, max_len):
    """Pad a batch up to ``max_len`` for DP-sync.

    Mirrors vLLM's CUDA-graph DP padding: every DP rank's forward runs at
    ``max(num_tokens_across_dp)``. We bump the high-level counters so
    dense layers, lm_head, and the MoE compute path all reflect the
    padded shape — but we deliberately leave ``decode_k_list`` /
    prefill lists untouched so attention continues to see only the real
    decodes. FlashAttention's varlen kernel gives padded ``seq_len=0``
    entries zero compute in real vLLM, and extending ``decode_k_list``
    with ``kv=1`` dummies would instead collapse ``kv_decode_mean``
    toward 1 and push the attention lookup far outside the profiled
    sweep.

    MoE AG/RS comm size is anchored separately to ``max_total_len`` (no
    ``× group_size``) in the iteration loop — that calibrates the
    bandwidth model against the same ``link_bw`` AllReduce already uses.

    Request-completion accounting (`scheduler.add_done`) reads
    ``batch.requests`` and ``batch.end``, not these mutated token-list
    fields, so it is unaffected.
    """
    pad = max_len - batch.total_len
    if pad <= 0:
        return
    batch.total_len = max_len
    batch.kv_len += pad                  # each dummy contributes kv=1
    batch.num_decode += pad              # counted for lm_head / dense shape


def _runtime_limit(value):
    return float('inf') if value == 0 else value


def _cluster_config_path(path):
    if os.path.isabs(path):
        return path
    return os.path.join("..", path)


def _load_cluster_config_for_overrides(path):
    with open(_cluster_config_path(path), "r") as f:
        return json.load(f)


def _resolve_output_file(path, run_id):
    if path is None:
        return None
    return path.replace("{run_id}", run_id)


def _cleanup_inputs_root(run_paths, logger):
    """Remove generated ASTRA-Sim inputs after a completed simulation."""
    runs_root = os.path.abspath(os.path.join("inputs", "runs"))
    inputs_root = os.path.abspath(run_paths.inputs_root)
    if inputs_root in (os.path.abspath("inputs"), runs_root):
        raise RuntimeError(f"Refusing to remove broad inputs root: {inputs_root}")
    if not inputs_root.startswith(runs_root + os.sep):
        logger.warning(
            "Skipping ASTRA-Sim inputs cleanup because inputs_root is outside %s: %s",
            runs_root, inputs_root,
        )
        return
    shutil.rmtree(inputs_root, ignore_errors=True)
    logger.info("Removed ASTRA-Sim inputs root: %s", inputs_root)


def _prepare_ns3_config(astra_sim, run_paths):
    template = os.path.join(astra_sim, "extern/network_backend/ns-3/scratch/config/config.txt")
    output_dir = os.path.join(run_paths.inputs_root, "ns3", "output")
    config_path = os.path.join(run_paths.inputs_root, "ns3", "config.txt")
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.dirname(config_path), exist_ok=True)

    replacements = {
        "FLOW_FILE": os.path.join(output_dir, "flow.txt"),
        "TRACE_FILE": os.path.join(output_dir, "trace.txt"),
        "TRACE_OUTPUT_FILE": os.path.join(output_dir, "mix.tr"),
        "FCT_OUTPUT_FILE": os.path.join(output_dir, "fct.txt"),
        "PFC_OUTPUT_FILE": os.path.join(output_dir, "pfc.txt"),
        "QLEN_MON_FILE": os.path.join(output_dir, "qlen.txt"),
    }

    for path in (replacements["FLOW_FILE"], replacements["TRACE_FILE"]):
        open(path, "w").close()

    with open(template, "r", encoding="utf-8") as f:
        lines = f.readlines()

    with open(config_path, "w", encoding="utf-8") as f:
        for line in lines:
            parts = line.split(maxsplit=1)
            if parts and parts[0] in replacements:
                f.write(f"{parts[0]} {replacements[parts[0]]}\n")
            else:
                f.write(line)
    return config_path


def _iter_raw_instances(cluster_config):
    for node in cluster_config.get("nodes", []):
        for instance in node.get("instances", []):
            yield instance


def _resolve_instance_dtype(instance, cli_dtype, dtype_to_bits):
    dtype = instance.get("dtype", cli_dtype)
    if dtype is None:
        config = get_config(instance["model_name"])
        torch_dtype = config.get("torch_dtype")
        if isinstance(torch_dtype, str) and torch_dtype in dtype_to_bits:
            dtype = torch_dtype
        else:
            dtype = "bfloat16"
    if dtype not in dtype_to_bits:
        raise ValueError(f"Unsupported dtype '{dtype}' for instance {instance.get('instance_id')}")
    return dtype


def _cpu_seed_only_prefix_counts(sched):
    """Read-only CPU banks do not update the radix insertion statistics.

    Use admitted GPU/CPU hit credits (the CPU credit is charged to H2D)
    and all completed prompt tokens, including requests with zero hits.
    """
    requested = sum(req.original_input for req in sched.done)
    gpu_hits = sched.kv_offload_stats["gpu_hit_tokens"]
    cpu_hits = sched.kv_offload_stats["cpu_hit_tokens"]
    if min(gpu_hits, cpu_hits) < 0 or gpu_hits + cpu_hits > requested:
        raise RuntimeError(
            f"Instance[{sched.instance_id}] invalid CPU seed hit counts: "
            f"requested={requested}, GPU={gpu_hits}, CPU={cpu_hits}"
        )
    return requested, gpu_hits, cpu_hits


def _write_kv_offload_summary(path, args, raw_cluster_config, schedulers):
    """Per-instance CPU<->GPU KV counters plus analytical transfer-time estimates.

    The estimates (latency + bytes / bandwidth per transfer) ignore queueing,
    which ASTRA-Sim does model; they bound how much of each batch's time the
    link alone could account for.
    """
    cpu_mem = raw_cluster_config["nodes"][0]["cpu_mem"]
    bw = float(cpu_mem["mem_bw"])  # GB/s == bytes/ns
    lat = float(cpu_mem.get("mem_latency", 0))
    instances = []
    for sched in schedulers:
        row = {"instance_id": sched.instance_id, "node_id": sched.node_id}
        row.update(sched.kv_offload_stats)
        row.update(sched.memory.stats)
        if getattr(sched.memory, "cpu_seed_only", False):
            requested, gpu_hits, cpu_hits = _cpu_seed_only_prefix_counts(sched)
            row["prefill_requested_tokens"] = requested
            row["gpu_hit_tokens"] = gpu_hits
            row["cpu_hit_tokens"] = cpu_hits
        row["h2d_bytes"] = row["prefix_load_bytes"] + row["swap_in_bytes"]
        row["d2h_bytes"] = row["prefix_store_bytes"] + row["swap_out_bytes"]
        row["h2d_est_ns"] = row["h2d_transfers"] * lat + row["h2d_bytes"] / bw
        row["d2h_est_ns"] = ((row["d2h_blocking_transfers"] + row["d2h_async_transfers"]) * lat
                             + row["d2h_bytes"] / bw)
        instances.append(row)
    totals = {}
    for key, value in instances[0].items():
        if key in ("instance_id", "node_id"):
            continue
        totals[key] = sum(inst[key] for inst in instances)
    totals["peak_npu_used_bytes_max"] = max(inst["peak_npu_used_bytes"] for inst in instances)
    totals["peak_cpu_used_bytes_max"] = max(inst["peak_cpu_used_bytes"] for inst in instances)
    requested = totals["prefill_requested_tokens"]
    totals["cpu_hit_rate_pct"] = 100.0 * totals["cpu_hit_tokens"] / requested if requested else 0.0
    totals["gpu_hit_rate_pct"] = 100.0 * totals["gpu_hit_tokens"] / requested if requested else 0.0
    summary = {
        "kv_transfer_accounting": args.kv_transfer_accounting,
        "cpu_prefix_tier": args.cpu_prefix_tier,
        "cpu_kv_swap": args.cpu_kv_swap,
        "nearest_kv_admission_multiplier": args.nearest_kv_admission_multiplier,
        "local_kv_seed_device": args.local_kv_seed_device,
        "cpu_link_bw_gbytes_per_s": bw,
        "cpu_link_latency_ns": lat,
        "totals": totals,
        "instances": instances,
    }
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(summary, f, indent=2)


def _capture_kv_stall_state(schedulers, router, current, completed_requests,
                            waiting_request, astra_process):
    """Read scheduler and memory state without mutating an active simulation."""
    instances = []
    for sched in schedulers:
        memory = sched.memory
        tree = getattr(memory, "npu_prefix_cache", None)
        waiting = list(sched.request)
        inflight = [req for batch in sched.inflight for req in batch.requests]
        requests = {req.id: req for req in waiting + inflight}
        details = []
        for req in sorted(requests.values(), key=lambda item: item.id):
            remaining = max(0, req.original_input - req.num_computed_tokens)
            next_tokens = min(remaining, sched.max_num_batched_tokens) if req.is_prefill() else 1
            need = (memory.prefix_reservation_bytes(req, next_tokens)
                    if tree is not None else memory.get_block_kv([req], 1,
                                                                 {req.id: next_tokens}))
            details.append({
                "id": req.id,
                "computed_tokens": req.num_computed_tokens,
                "next_scheduled_tokens": next_tokens,
                "next_kv_need_bytes_per_rank": need,
                "private_kv_bytes_per_rank": memory._private_kv_bytes.get(req.id, 0),
                "inflight_kv_bytes_per_rank": memory._pending_kv_bytes.get(req.id, 0),
                "evict": req.evict,
                "swap_state": req.swap_state,
                "prefix_locked": req._prefix_locked,
                "preempt_count": req.preempt_count,
                "inflight": any(req is running for running in inflight),
                "arrival_time_ns": req.arrival,
                "kv_ready_time_ns": req.kv_ready_time_ns,
            })
        instances.append({
            "instance_id": sched.instance_id,
            "gpu_capacity_bytes_per_rank": memory.npu_mem,
            "gpu_used_bytes_per_rank": memory.npu_used,
            "gpu_free_bytes_per_rank": memory.npu_mem - memory.npu_used,
            "weight_bytes_per_rank": memory.weight,
            "kv_ownership_bytes_per_rank": memory.kv_ownership_bytes(),
            "locked_tree_bytes_per_rank": (memory.get_kv(tree.protected_size()) if tree else 0),
            "evictable_tree_bytes_per_rank": memory.evictable_size(Device.NPU),
            "waiting_requests": len(waiting),
            "running_requests": len(inflight),
            "inflight_batches": [{"batch_id": batch.batch_id,
                                  "request_ids": [req.id for req in batch.requests]}
                                 for batch in sched.inflight],
            "preemptions": sched.kv_offload_stats["preemptions"],
            "swap_outs": sched.kv_offload_stats["swap_outs"],
            "swap_fallbacks": sched.kv_offload_stats["swap_fallbacks"],
            "requests": details,
        })
    all_pending = getattr(router, "_pending_requests", [])
    pending = all_pending[getattr(router, "_pending_idx", 0):]
    future = [row.get("arrival_time_ns") for row in pending
              if row.get("arrival_time_ns", 0) > current]
    return {
        "simulation_time_ns": current,
        "completed_requests": completed_requests,
        "waiting_request_flags": waiting_request,
        "astra_pid": astra_process.pid,
        "astra_running": astra_process.poll() is None,
        "router_pending_requests": len(pending),
        "future_arrival_count": len(future),
        "next_future_arrival_ns": min(future) if future else None,
        "deferred_sessions": len(getattr(router, "_deferred_sessions", {})),
        "completion_wait_batches": sum(len(sched.inflight) for sched in schedulers),
        "instances": instances,
    }


def _build_instance_runtime_configs(instances, args, dtype_to_bits):
    runtime_configs = []
    for instance_id, instance in enumerate(instances):
        dtype = _resolve_instance_dtype(instance, args.dtype, dtype_to_bits)
        kv_cache_dtype = instance.get("kv_cache_dtype", args.kv_cache_dtype)
        if kv_cache_dtype not in ("auto", "fp8"):
            raise ValueError(f"Unsupported kv_cache_dtype '{kv_cache_dtype}' for instance {instance_id}")

        enable_attn_offloading = instance.get("enable_attn_offloading", args.enable_attn_offloading)
        enable_sub_batch_interleaving = instance.get(
            "enable_sub_batch_interleaving", args.enable_sub_batch_interleaving)
        if enable_sub_batch_interleaving and not enable_attn_offloading:
            raise RuntimeError(
                f"Instance {instance_id} enables sub-batch interleaving without attention offloading")

        runtime_configs.append({
            "max_num_seqs": _runtime_limit(instance.get("max_num_seqs", args.max_num_seqs)),
            "max_num_batched_tokens": _runtime_limit(
                instance.get("max_num_batched_tokens", args.max_num_batched_tokens)),
            "long_prefill_token_threshold": instance.get(
                "long_prefill_token_threshold", args.long_prefill_token_threshold),
            "block_size": instance.get("block_size", args.block_size),
            "dtype": dtype,
            "fp": dtype_to_bits[dtype],
            "kv_cache_dtype": kv_cache_dtype,
            "enable_chunked_prefill": instance.get(
                "enable_chunked_prefill", args.enable_chunked_prefill),
            "enable_prefix_caching": instance.get(
                "enable_prefix_caching", args.enable_prefix_caching),
            "prioritize_prefill": instance.get("prioritize_prefill", args.prioritize_prefill),
            "enable_local_offloading": instance.get(
                "enable_local_offloading", args.enable_local_offloading),
            "enable_attn_offloading": enable_attn_offloading,
            "enable_sub_batch_interleaving": enable_sub_batch_interleaving,
            "enable_block_copy": instance.get("enable_block_copy", args.enable_block_copy),
        })
    return runtime_configs


def main():
    # ----------------------------------------------------------------------------------------------
    # LLMServingSim runs in astra-sim directory for easy path configuration
    # your relative path should start from astra-sim directory
    cwd = os.getcwd()
    astra_sim = os.path.join(cwd, "astra-sim")
    os.chdir(astra_sim)

    # -------------------------------------- Argument parsing --------------------------------------
    parser = argparse.ArgumentParser(prog='python -m serving',
                                     description='LLMServingSim') 
    
    parser.add_argument('--cluster-config', type=str, default='configs/cluster/single_node_single_instance.json',
                        help='path to cluster config JSON defining node topology, instance layout, hardware, and memory hierarchy')
    parser.add_argument('--pp-size', type=int, default=None,
                        help='override pipeline-parallel degree for every logical instance. '
                        'When omitted, use pp_size from the cluster config (defaulting to 1); '
                        '--pp-size 2 assigns two GPUs to each instance while preserving its TP degree')
    parser.add_argument('--max-num-seqs', type=int, default=128,
                        help='maximum number of sequences in a batch (0 = unlimited)')
    parser.add_argument('--max-num-batched-tokens', type=int, default=2048,
                        help='maximum number of tokens processed per iteration across all requests (the total token budget). '
                        'With chunked prefill, long inputs are split across iterations; '
                        'without chunked prefill, this effectively caps max input length')
    parser.add_argument('--long-prefill-token-threshold', type=int, default=0,
                        help='per-request token cap per step for chunked prefill (0 = disabled). '
                        'Limits how many tokens a single prefill request consumes per iteration, '
                        'preventing long prompts from monopolizing the token budget. '
                        'When 0, a single prefill can consume the entire budget')
    parser.add_argument('--dtype', type=str, choices=['float16', 'bfloat16', 'float32', 'fp8', 'int8'], default=None,
                        help='model weight data type (vLLM-style). When omitted, defaults to the model config\'s '
                        '``torch_dtype`` (falling back to bfloat16). Overrides only take effect if the profiler '
                        'produced matching data under perf/<hw>/<model>/<variant>/tp<N>/')
    # >>> SPEC: redirect-on-capacity routing (queue-vs-redirect experiment) -----
    # Base (pre-spec) had only LOAD/RR/RAND/PROMPT/QUEUE/HYBRID/CUSTOM/NEAREST
    # in `choices` and no --gpu-backbone-* flags. NEAREST_REJECT (UE resend /
    # "ue_retry"), NEAREST_KV (nearest-GPU local KV reuse), NEAREST_MIGRATE
    # (GPU-to-GPU handoff / "gpu_forward"), and NEAREST_MIGRATE_KV (same
    # handoff plus reusable prefix KV transfer) were added to reproduce
    # redirect modes from the spec. See
    # Diary/code/2026-07-03-nearest-reject-capacity-routing.md and
    # Diary/implementation/20260705_experiment_1.md.
    parser.add_argument('--request-routing-policy', type=str,
                        choices=['LOAD', 'RR', 'RAND', 'PROMPT', 'QUEUE', 'HYBRID', 'CUSTOM', 'NEAREST',
                                 'NEAREST_KV', 'NEAREST_REJECT', 'NEAREST_MIGRATE', 'NEAREST_MIGRATE_KV',
                                 'NEAREST_SECOND_TTFT_RESERVE', 'NEAREST_CAPACITY_ONESHOT_KV_RESERVE',
                                 'NEAREST_CAPACITY_ONESHOT_FORMULA_KV_RESERVE',
                                 'NEAREST_CAPACITY_DYNAMIC_FORMULA_KV_RESERVE',
                                 'NEAREST_CAPACITY_MULTI_FORMULA_KV_RESERVE',
                                 'NEAREST_CAPACITY_MULTI_WAITING_FORMULA_KV_RESERVE',
                                 'NEAREST_CAPACITY_MULTI_PRESSURE_FORMULA_KV_RESERVE',
                                 'NEAREST_CAPACITY_MULTI_RANDOM_FORMULA_KV_RESERVE',
                                 'NEAREST_CAPACITY_MULTI_PRESSURE_KV_RESERVE',
                                 'NEAREST_CAPACITY_MULTI_PRESSURE_COLD_RESERVE'],
                        default='LOAD',
                        help='request routing policy across instances: LOAD (vLLM-style weighted least-loaded, default), '
                        'RR (round-robin), RAND (random), PROMPT (prompt length to token-budget fit), '
                        'QUEUE (least queue pressure), HYBRID (prompt fit plus queue pressure), '
                        'CUSTOM (user-defined), NEAREST (use the assigned_instance_id already computed by '
                        'the geographic workload generator; no runtime reselection), NEAREST_KV (like '
                        'NEAREST, but when the row has reuse_prefix_toks, seed that reusable prefix KV cache '
                        'on the nearest GPU without transfer latency), NEAREST_REJECT (like NEAREST, but if '
                        'the nearest GPU has no free running slot, charge a capacity-check '
                        'round trip to it and redirect unconditionally to the second-nearest GPU; requires '
                        'second-nearest-GPU fields from the geographic workload generator), NEAREST_MIGRATE '
                        '(like NEAREST, but if the nearest GPU has no free running slot, forward the request '
                        'over the GPU-to-GPU backbone link (--gpu-backbone-bandwidth-gbps / '
                        '--gpu-backbone-distance-m) to the second-nearest GPU instead of queueing; the UE<->GPU '
                        'uplink already happened so no UE round trip is charged, only the backbone hop), '
                        'NEAREST_MIGRATE_KV (same as NEAREST_MIGRATE, but when the row has reuse_prefix_toks, '
                        'also transfer and seed that reusable prefix KV cache on the target GPU), '
                        'NEAREST_SECOND_TTFT_RESERVE (compare heuristic TTFT for local wait, cold migration, '
                        'and KV handoff between the home and second-nearest GPU, with an atomic in-transit '
                        'reservation on the second-nearest target), NEAREST_CAPACITY_ONESHOT_KV_RESERVE '
                        '(keep admissible requests local; otherwise make one local-wait versus KV-handoff '
                        'decision with a margin and predicted local-wait limit), '
                        'NEAREST_CAPACITY_ONESHOT_FORMULA_KV_RESERVE (same one-shot constraints, using the '
                        'exported offline TTFT component formula instead of the token-time heuristic), '
                        'NEAREST_CAPACITY_DYNAMIC_FORMULA_KV_RESERVE (re-evaluate home and second-nearest '
                        'capacity while undecided), NEAREST_CAPACITY_MULTI_FORMULA_KV_RESERVE (same dynamic '
                        're-evaluation across every non-home GPU, ranked by the offline formula; requires '
                        'fixed APN propagation), NEAREST_CAPACITY_MULTI_WAITING_FORMULA_KV_RESERVE / '
                        'NEAREST_CAPACITY_MULTI_PRESSURE_FORMULA_KV_RESERVE / '
                        'NEAREST_CAPACITY_MULTI_RANDOM_FORMULA_KV_RESERVE (same formula-based local-versus-redirect '
                        'gate, but rank admissible redirect targets by waiting requests, capacity pressure, or a '
                        'seeded random choice), NEAREST_CAPACITY_MULTI_PRESSURE_KV_RESERVE (no-model ablation: '
                        'keep an admissible request local; otherwise immediately redirect to the admissible target '
                        'with minimum capacity pressure), NEAREST_CAPACITY_MULTI_PRESSURE_COLD_RESERVE '
                        '(matched control that uses the same target selection but recomputes redirected prefixes)')
    parser.add_argument('--gpu-backbone-bandwidth-gbps', type=float, default=None,
                        help='GPU-to-GPU backbone link bandwidth in Gbps, used by NEAREST_MIGRATE and '
                        'NEAREST_MIGRATE_KV for the inter-GPU request forward (distinct from the UE<->GPU '
                        'access link bandwidth baked into the geographic workload)')
    parser.add_argument('--gpu-backbone-distance-m', type=float, default=None,
                        help='GPU-to-GPU backbone physical distance in meters, used by NEAREST_MIGRATE and '
                        'NEAREST_MIGRATE_KV (distinct from the UE<->GPU distances in the geographic workload)')
    parser.add_argument('--intra-site-kv-propagation-ns', type=float, default=None)
    parser.add_argument('--inter-site-kv-propagation-ns', type=float, default=None)
    parser.add_argument('--apn-fixed-propagation-ns', type=float, default=None,
                        help='Fixed, distance-independent one-way APN propagation delay in ns. When set, '
                        'overrides the distance-proportional propagation term everywhere it would otherwise '
                        'be used by NEAREST_REJECT / NEAREST_MIGRATE / NEAREST_MIGRATE_KV (capacity-check '
                        'round trip, backbone forward, and KV migration APN leg), modeling a fixed-RTT access '
                        'network (e.g. APN) instead of physical-distance-proportional latency. '
                        '--gpu-backbone-distance-m becomes optional when this is set.')
    parser.add_argument('--kv-staging-bandwidth-gbytes-per-s', type=float, default=None,
                        help='CPU staging bandwidth in GB/s for cross-instance KV migration (NEAREST_MIGRATE_KV). '
                        'When set together with --kv-staging-latency-ns, KV migration time becomes '
                        'source-GPU->CPU staging + APN transfer + CPU->target-GPU staging (all sequential) '
                        'instead of a single-hop distance+serialization cost.')
    parser.add_argument('--kv-staging-latency-ns', type=float, default=None,
                        help='CPU staging fixed latency in ns for cross-instance KV migration (NEAREST_MIGRATE_KV). '
                        'Charged once per staging hop (source and target); see --kv-staging-bandwidth-gbytes-per-s.')
    parser.add_argument('--second-ttft-reserve-token-time-ns', type=float, default=100000.0,
                        help='Estimated nanoseconds per token used by NEAREST_SECOND_TTFT_RESERVE for queue, '
                        'capacity-release, and prefill prediction')
    parser.add_argument('--second-ttft-reserve-iteration-time-ns', type=float, default=1000000.0,
                        help='Estimated fixed nanoseconds per max-token-budget iteration used by '
                        'NEAREST_SECOND_TTFT_RESERVE')
    parser.add_argument('--oneshot-redirect-margin-ns', type=float, default=200000000.0,
                        help='Minimum predicted TTFT advantage required for immediate redirect under '
                        'NEAREST_CAPACITY_ONESHOT_KV_RESERVE (default: 200 ms)')
    parser.add_argument('--oneshot-max-local-wait-ns', type=float, default=1000000000.0,
                        help='Maximum acceptable predicted local capacity wait at the one-shot decision; '
                        'this is not a runtime timeout and never causes wait-then-redirect (default: 1 s)')
    parser.add_argument('--enable-oneshot-target-reservation',
                        action=argparse.BooleanOptionalAction, default=True,
                        help='Atomically reserve target KV/slot capacity when a one-shot policy redirects. '
                        'Use --no-enable-oneshot-target-reservation to isolate prediction-only routing '
                        '(default: enabled)')
    parser.add_argument('--ttft-formula-artifact-dir', type=str, default=None,
                        help='directory containing exported TTFT formula CSV/JSON artifacts; defaults to '
                        'the 2026-07-16 component-regression artifacts in this repository')
    parser.add_argument('--enable-scheduler-hide-kv-migration',
                        action=argparse.BooleanOptionalAction, default=False,
                        help='Overlap KV migration transfer with the target scheduler queue wait instead '
                        'of serializing them: the request becomes visible to the target scheduler '
                        'immediately at redirect-decision time, and only prefill compute (not queue '
                        'admission) waits on KV physically arriving (default: disabled, preserves the '
                        'pre-existing serial behavior)')
    parser.add_argument('--enable-formula-local-wait-point-estimate',
                        action=argparse.BooleanOptionalAction, default=False,
                        help='Use the plain TTFT point estimate (not the inflated route_upper_ms safety '
                        'margin) for the local-wait/local-vs-redirect comparison in dynamic-formula '
                        'multi-candidate routing, symmetric with how redirect candidates are already '
                        'scored. Without this flag the margin structurally always exceeds '
                        '--oneshot-max-local-wait-ns, so redirect decisions are always instantaneous '
                        '(default: disabled, preserves the pre-existing always-instant behavior)')
    parser.add_argument('--enable-speculative-kv-migration',
                        action=argparse.BooleanOptionalAction, default=False,
                        help='Pin the current best-scored candidate and speculatively start its KV '
                        'transfer while a dynamic-formula redirect decision is still pending (not yet '
                        'certain), crediting elapsed pinned time against the real migration if the '
                        'decision later commits to the same target. Requires '
                        '--enable-scheduler-hide-kv-migration (default: disabled)')
    # SPEC: 2026-07-28_proactive_kv_prewarm -- Method C. Independent of the
    # two flags above: a request-agnostic background process (capacity-
    # pressure-triggered), not a per-request routing decision, so it does
    # not require --enable-scheduler-hide-kv-migration. See
    # experiments/2026-07-28_pp_schedule_conceal_and_speculative/reports/
    # proactive_kv_prewarm_design.md.
    parser.add_argument('--enable-proactive-kv-prewarm',
                        action=argparse.BooleanOptionalAction, default=False,
                        help='Periodically scan each prefill instance\'s capacity pressure; when it '
                        'crosses a threshold, speculatively pre-migrate the KV cache of that instance\'s '
                        'most frequent recent users to a less-loaded candidate, ahead of those users\' '
                        'next request arriving (default: disabled, no-op)')
    parser.add_argument('--proactive-kv-prewarm-pressure-threshold', type=float, default=0.8,
                        help='capacity_pressure fraction that triggers a proactive pre-warm scan for an '
                        'instance (default: 0.8)')
    parser.add_argument('--proactive-kv-prewarm-top-k', type=int, default=3,
                        help='Number of most-frequent recent users to pre-warm per triggered instance '
                        '(default: 3)')
    parser.add_argument('--proactive-kv-prewarm-lookback-ns', type=float, default=30_000_000_000.0,
                        help='Recency window (ns) for the per-user frequency ranking and for how stale '
                        'a remembered prompt can be before it is skipped (default: 30s)')
    parser.add_argument('--proactive-kv-prewarm-cooldown-ns', type=float, default=2_000_000_000.0,
                        help='Minimum time (ns) between two proactive-prewarm triggers on the same '
                        'instance (default: 2s)')
    parser.add_argument('--proactive-kv-prewarm-eval-interval-ns', type=float, default=200_000_000.0,
                        help='Minimum time (ns) between two global proactive-prewarm scans, since the '
                        'main loop fires far more often than this needs to re-evaluate (default: 200ms)')
    parser.add_argument('--proactive-kv-prewarm-output', type=str, default=None,
                        help='Optional CSV path to dump one row per proactive-prewarm trigger event '
                        '(diagnostics; default: not written)')
    # <<< SPEC: redirect-on-capacity routing (CLI flags) -----------------------
    parser.add_argument('--expert-routing-policy', type=str,
                        choices=['BALANCED', 'RR', 'RAND', 'CUSTOM'],
                        default='BALANCED',
                        help='expert token routing policy for MoE models: '
                        'BALANCED (default; analytical pigeonhole approximation of '
                        'a trained load-balanced learned gate), '
                        'RR (round-robin), RAND (uniform random per token), '
                        'CUSTOM (user-defined)')
    parser.add_argument('--enable-block-copy', action=argparse.BooleanOptionalAction,
                        default=True,
                        help='Replay one transformer block\'s trace across every '
                        'layer instead of re-computing the routing per layer — '
                        'cuts trace-generation time roughly num_hidden_layers× '
                        'on MoE models. Safe with BALANCED (deterministic); '
                        'RR/RAND get a small per-layer variance averaged out. '
                        'Disable only for CUSTOM policies that need faithful '
                        'per-layer variance.')
    parser.add_argument('--enable-prefix-caching', action=argparse.BooleanOptionalAction, default=True,
                        help='enable prefix caching via RadixAttention to reuse KV cache across requests '
                        'with shared prefixes (default: enabled). Use --no-enable-prefix-caching to disable')
    parser.add_argument('--enable-chunked-prefill', action=argparse.BooleanOptionalAction, default=True,
                        help='enable chunked prefill to split long prefill requests across multiple iterations, '
                        'matching vLLM v1 behavior (default: enabled). Use --no-enable-chunked-prefill to disable')
    parser.add_argument('--enable-prefix-sharing', action='store_true', default=False,
                        help='enable second-tier prefix cache pooling across instances within a node')
    parser.add_argument('--prefix-storage', type=str, choices=['None', 'CPU', 'CXL'], default='None',
                        help='storage medium for the second-tier prefix cache pool: None (NPU only), CPU, or CXL')
    parser.add_argument('--enable-local-offloading', action='store_true', default=False,
                        help='enable weight offloading to local (NPU) memory. '
                        'Recommended to disable unless weight memory access is not counted in profiling')
    parser.add_argument('--enable-attn-offloading', action='store_true', default=False,
                        help='enable attention computation offloading to PIM (Processing-In-Memory) devices')
    parser.add_argument('--enable-sub-batch-interleaving', action='store_true', default=False,
                        help='enable sub-batch interleaving to overlap XPU and PIM computation. '
                        'Requires --enable-attn-offloading')
    parser.add_argument('--prioritize-prefill', action='store_true', default=False,
                        help='prioritize prefill requests over decode requests in scheduling')
    parser.add_argument('--block-size', type=int, default=16,
                        help='KV cache block size in tokens (number of tokens per block)')
    parser.add_argument('--dataset', type=str, default=None,
                        help='path to .jsonl dataset file with request traces. '
                        'If None, requests must be added manually in serving/__main__.py')
    parser.add_argument('--output', type=str, default=None,
                        help='path for per-request CSV output with latency metrics (TTFT, TPOT, ITL). '
                        'If None, results are printed to stdout only. Supports {run_id} placeholder')
    parser.add_argument('--run-id', type=str, default=None,
                        help='unique id for this simulation run. Intermediate ASTRA-Sim inputs are written under '
                        'astra-sim/inputs/runs/<run-id>. If omitted, a process-unique id is generated')
    parser.add_argument('--inputs-root', type=str, default=None,
                        help='override the root directory for generated ASTRA-Sim inputs. Defaults to '
                        'astra-sim/inputs/runs/<run-id>')
    parser.add_argument('--cleanup-inputs', action=argparse.BooleanOptionalAction, default=True,
                        help='remove generated ASTRA-Sim inputs under astra-sim/inputs/runs/<run-id> '
                        'after a successful simulation (default: enabled). Use --no-cleanup-inputs '
                        'to preserve generated trace files, Chakra workloads, and input configs for debugging')
    parser.add_argument('--graph-converter', choices=['subprocess', 'in-process'], default='in-process',
                        help='Chakra graph conversion path. in-process avoids starting Python for every batch '
                        '(default); subprocess preserves the legacy implementation')
    parser.add_argument('--trace-io', choices=['legacy', 'buffered'], default='buffered',
                        help='trace construction path. buffered constructs the trace in memory and writes it once '
                        '(default); legacy preserves the write/read/rewrite implementation')
    parser.add_argument('--skip-prefill', action='store_true', default=False,
                        help='skip the prefill phase, running decode only')
    parser.add_argument('--num-reqs', type=int, default=0,
                        help='number of entries (requests or sessions) to load from the dataset. '
                        'For agentic datasets, each entry is a session with multiple sub-requests. '
                        '0 = load all entries')
    parser.add_argument('--log-interval', type=float, default=1.0,
                        help='interval in seconds between throughput/memory usage log messages')
    parser.add_argument('--log-level', type=str, choices=['WARNING', 'INFO', 'DEBUG'], default='WARNING',
                        help='logging verbosity: WARNING (minimal), INFO (per-iteration details), DEBUG (per-layer memory)')
    parser.add_argument('--kv-cache-dtype', type=str, choices=['auto', 'fp8'], default='auto',
                        help='KV cache data type: auto (use default profile.csv) or fp8 (use profile_fp8.csv, halves KV cache memory)')
    parser.add_argument('--kv-transfer-accounting', type=str, choices=['legacy', 'physical'], default='legacy',
                        help='legacy (default) keeps the original KV transfer charges; physical charges only '
                        'bytes that really cross the CPU link: GPU prefix-cache drops are free, preempted '
                        'requests keep their KV resident unless --cpu-kv-swap, CPU prefix-tier hits are '
                        'loaded once, and GPU->CPU traffic uses its own queue (full-duplex link)')
    parser.add_argument('--cpu-prefix-tier', action=argparse.BooleanOptionalAction, default=False,
                        help='per-instance write-through CPU prefix-cache tier sized by cpu_mem.mem_size. '
                        'GPU->CPU copies overlap compute; CPU->GPU loads block the batch. '
                        'Requires --kv-transfer-accounting physical')
    parser.add_argument('--cpu-kv-swap', action=argparse.BooleanOptionalAction, default=False,
                        help='swap a preempted running request\'s KV to CPU memory and reload it on resume. '
                        'Falls back to keeping the KV on the GPU when CPU memory is full. '
                        'Requires --kv-transfer-accounting physical')
    parser.add_argument('--nearest-kv-admission-multiplier', type=float, default=1.0,
                        help='NEAREST_KV only: logical future KV admission budget multiplier (1 to 2); physical GPU pages unchanged')
    parser.add_argument('--local-kv-seed-device', choices=['gpu', 'cpu'], default='gpu',
                        help='NEAREST_KV only: place oracle warm prefix on GPU (default) or in a read-only CPU bank; charge actual H2D')
    parser.add_argument('--kv-offload-summary-output', type=str, default=None,
                        help='optional JSON path for per-instance CPU<->GPU KV transfer, eviction, '
                        'preemption and memory-peak counters')
    parser.add_argument('--kv-stall-diagnostic-output', type=str, default=None,
                        help='write a read-only KV capacity snapshot on SIGUSR1')
    parser.add_argument('--network-backend', type=str, choices=['analytical', 'ns3'], default='analytical',
                        help='network simulation backend: analytical (fast, default) or ns3 (detailed, WIP)')

    # --- Geographic distributed-inference simulation (Phase 1) ---
    parser.add_argument('--geographic-user-output', type=str, default=None,
                        help='path for the per-user aggregate CSV (mean/p50/p95/p99 E2E TTFT, bottleneck counts, '
                        'etc). Omit to skip geographic aggregation entirely (no effect on non-geographic runs)')
    parser.add_argument('--geographic-gpu-output', type=str, default=None,
                        help='path for the per-GPU aggregate CSV (request counts, latency percentiles, peak '
                        'queue depth). Omit to skip')
    parser.add_argument('--gpu-utilization-timeseries-output', type=str, default=None,
                        help='path for fixed-window per-GPU batch-busy utilization CSV. Omit to skip')
    parser.add_argument('--gpu-utilization-window-ns', type=int, default=1000000000,
                        help='window width in ns for --gpu-utilization-timeseries-output (default: 1 second)')
    parser.add_argument('--routing-candidate-output', type=str, default=None,
                        help='path for one-row-per-candidate formula-routing diagnostics CSV. Omit to skip')
    parser.add_argument('--counterfactual-request-id', type=int, default=None,
                        help='diagnostic intervention: force this request to --counterfactual-target-instance-id')
    parser.add_argument('--counterfactual-target-instance-id', type=int, default=None,
                        help='diagnostic intervention target; must be admissible for the selected request')
    parser.add_argument('--counterfactual-force-local-request-id', type=int, default=None,
                        help='diagnostic intervention: force this request to wait at its home GPU instead of '
                        'ever being redirected, regardless of predicted local wait or admissibility. Cannot be '
                        'combined with --counterfactual-request-id')
    parser.add_argument('--geographic-metadata-output', type=str, default=None,
                        help='path for the geographic run metadata JSON (area/GPU/user config, definitions, git '
                        'commit hash). Omit to skip')
    parser.add_argument('--geographic-users-csv', type=str, default=None,
                        help='static per-user placement CSV produced by `python -m workloads.generators '
                        'geographic` (--users-output). Read-only input used to seed the full user roster '
                        '(including senders of zero requests) for --geographic-user-output. If omitted, the '
                        'user CSV only covers users that actually sent a routed request')
    parser.add_argument('--geographic-gpus-csv', type=str, default=None,
                        help='static per-GPU placement CSV produced by `python -m workloads.generators '
                        'geographic` (--gpus-output). Read-only input for --geographic-gpu-output coordinates')

    args = parser.parse_args()
    physical_kv_accounting = args.kv_transfer_accounting == 'physical'
    if not 1.0 <= args.nearest_kv_admission_multiplier <= 2.0:
        parser.error('--nearest-kv-admission-multiplier must be in [1, 2]')
    if args.nearest_kv_admission_multiplier != 1.0 or args.local_kv_seed_device == 'cpu':
        if args.request_routing_policy.upper() != 'NEAREST_KV' or not physical_kv_accounting or not args.enable_prefix_caching:
            parser.error('Experimental admission/seed requires NEAREST_KV, physical accounting and prefix caching')
    if args.local_kv_seed_device == 'cpu' and (not args.cpu_prefix_tier or args.cpu_kv_swap or args.nearest_kv_admission_multiplier != 1.0):
        parser.error('CPU seed requires --cpu-prefix-tier, no Active Swap and strict admission')
    if args.nearest_kv_admission_multiplier != 1.0 and args.cpu_prefix_tier:
        parser.error('Overbooked admission and CPU prefix tier are separate experiments')
    if (args.cpu_prefix_tier or args.cpu_kv_swap) and not physical_kv_accounting:
        parser.error('--cpu-prefix-tier/--cpu-kv-swap require --kv-transfer-accounting physical')
    if args.cpu_prefix_tier:
        if args.enable_prefix_sharing or args.prefix_storage == 'CXL':
            parser.error('--cpu-prefix-tier is a per-instance tier; it cannot be combined with '
                         '--enable-prefix-sharing or --prefix-storage CXL')
        if not args.enable_prefix_caching:
            parser.error('--cpu-prefix-tier requires --enable-prefix-caching')
        args.prefix_storage = 'CPU'
    elif physical_kv_accounting and args.prefix_storage != 'None':
        parser.error('--kv-transfer-accounting physical supports CPU prefix storage only via --cpu-prefix-tier')
    configure_graph_converter(args.graph_converter)
    configure_trace_io(args.trace_io)
    
    args.run_id = resolve_run_id(args.run_id)
    run_paths = build_run_paths(astra_sim, args.run_id, args.inputs_root)
    args.inputs_root = run_paths.inputs_root
    args.output = _resolve_output_file(args.output, args.run_id)

    configure_logger(level=args.log_level)
    logger = get_logger("Main")
    print_banner()
    print_input_config(args=args)
    print_markup("[sim.heading]▶ Starting simulation...[/]\n")
    flush.stdout.flush()
    
    _dtype_to_bits = {'float16': 16, 'bfloat16': 16, 'float32': 32, 'fp8': 8, 'int8': 8}
    request_routing_policy=args.request_routing_policy
    expert_routing_policy=args.expert_routing_policy
    enable_prefix_sharing=args.enable_prefix_sharing
    prefix_storage=args.prefix_storage
    dataset=args.dataset
    output_file=args.output
    is_init = not args.skip_prefill
    num_req=args.num_reqs
    log_interval=args.log_interval
    network_backend = args.network_backend
    raw_cluster_config = _load_cluster_config_for_overrides(args.cluster_config)
    raw_instances = list(_iter_raw_instances(raw_cluster_config))
    build_enable_local_offloading = args.enable_local_offloading or any(
        inst.get("enable_local_offloading", False) for inst in raw_instances)
    build_enable_attn_offloading = args.enable_attn_offloading or any(
        inst.get("enable_attn_offloading", False) for inst in raw_instances)
    # ---------------------------------- Extract cluster config -----------------------------------
    cluster = build_cluster_config(
        astra_sim, args.cluster_config, build_enable_local_offloading, build_enable_attn_offloading,
        inputs_root=run_paths.inputs_root, pp_size_override=args.pp_size,
        duplex_cpu_link=physical_kv_accounting)
    num_nodes = cluster["num_nodes"]
    configure_kv_transfer_devices(num_nodes if physical_kv_accounting else None)
    num_instances = cluster["num_instances"]
    instances = cluster["instances"]
    inst2node_mapping = cluster["inst2node_mapping"]
    inst2npu_mapping = cluster["inst2npu_mapping"]
    npu2inst_mapping = cluster["npu2inst_mapping"]
    prefill_instance = cluster["prefill_instance"]
    decode_instance = cluster["decode_instance"]
    start_npu_ids = cluster["start_npu_ids"]
    end_npu_ids = cluster["end_npu_ids"]
    placement = cluster["placement"]
    block_mode_on = cluster["block_mode_on"]
    total_npu = cluster["total_npu"]
    cpu_mem_size = cluster["cpu_mem_size"]
    power_modeling = cluster["power_modeling"]
    power_configs = cluster["power_configs"]
    pim_models = cluster["pim_models"]
    instance_runtime_configs = _build_instance_runtime_configs(instances, args, _dtype_to_bits)
    any_prefix_caching = any(cfg["enable_prefix_caching"] for cfg in instance_runtime_configs)
    # ----------------------------------------- Set config -----------------------------------------
    # Automatic network, memory configuration
    # If you want to set more specific information such as latency, look at config.py and each json file
    if network_backend == 'analytical':
        network=run_paths.network_config
        binary=os.path.join(astra_sim, "build/astra_analytical/build/AnalyticalAstra/bin/AnalyticalAstra")
        if not os.path.exists(binary):
            binary=os.path.join(
                astra_sim,
                "build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Unaware")
    elif network_backend == 'ns3':
        network=_prepare_ns3_config(astra_sim, run_paths)
        binary=os.path.join(astra_sim, "extern/network_backend/ns-3/build/scratch/ns3.42-AstraSimNetwork-default")
    else:
        raise NotImplementedError("Only analytical and ns3 network backend are supported")
    memory=run_paths.memory_config
    system=run_paths.system_config
    # ------------------------------------- Prepare simulation -------------------------------------
    # Need to extract each instance's memory accessability 
    node2inst_mapping = defaultdict(list)
    for inst_id, node_id in inst2node_mapping.items():
        node2inst_mapping[node_id].append(inst_id)
    node2inst_mapping = dict(node2inst_mapping)

    prefix_pool_inst_mapping = {}
    for i in range(num_instances):
        prefix_pool_inst_mapping[i] = None

    pool_device = None

    if prefix_storage == "CPU":
        pool_device = Device.CPU
    elif prefix_storage == "CXL":
        pool_device = Device.CXL

    if any_prefix_caching and enable_prefix_sharing and prefix_storage != 'None':
        num_prefix_pool = num_nodes
        # make prefix pool objects based on num_prefix_pool
        prefix_pools = []

        def _pool_kv_bytes_per_token(inst_ids):
            """KV bytes per token for a shared pool."""
            kv_shapes = {
                (
                    instances[i]["model_name"],
                    instance_runtime_configs[i]["fp"],
                    instance_runtime_configs[i]["kv_cache_dtype"],
                )
                for i in inst_ids
            }
            if len(kv_shapes) > 1:
                raise RuntimeError(
                    "Shared prefix pool requires instances to share model, "
                    f"dtype, and kv_cache_dtype; got {kv_shapes}"
                )
            model = instances[inst_ids[0]]['model_name']
            cfg = instance_runtime_configs[inst_ids[0]]
            return full_cluster_kv_bytes_per_token(model, cfg["fp"], cfg["kv_cache_dtype"])

        if prefix_storage == 'CPU':
            for i in range(num_prefix_pool):
                if cpu_mem_size[i] > 0:
                    new_prefix_pool = RadixCache(
                                                node_id=0,
                                                device=prefix_storage,
                                                page_size=256,
                                                capacity = cpu_mem_size[i] * GB_TO_BYTE,
                                                kv_size=_pool_kv_bytes_per_token(node2inst_mapping[i]),
                                                enable_kv_cache_events=True)
                    prefix_pools.append(new_prefix_pool)
                else:
                    raise RuntimeError(f"Memory size for prefix storage type {prefix_storage} is invalid")
            # This means one node shares one prefix pool
            prefix_pool_inst_mapping = inst2node_mapping

        elif prefix_storage == 'CXL':
            if cluster["cxl_mem_size"] > 0:
                new_prefix_pool = RadixCache(
                                            node_id=None,
                                            device=prefix_storage,
                                            page_size=1,
                                            capacity = cluster["cxl_mem_size"] * GB_TO_BYTE,
                                            kv_size=_pool_kv_bytes_per_token(list(range(num_instances))),
                                            enable_kv_cache_events=True)
                prefix_pools.append(new_prefix_pool)
                # This means every instance shares the same universal prefix pool (maybe fixed later)
                prefix_pool_inst_mapping = [0 for _ in range(num_instances)]
            else:
                raise RuntimeError(f"Memory size for prefix storage type {prefix_storage} is invalid")
        else:
            raise NotImplementedError(f"Prefix storage type {prefix_storage} is not supported or memory size is invalid")

    schedulers = []
    for instance_id, instance in enumerate(instances):
        prefix_pool_index = prefix_pool_inst_mapping[instance_id]
        prefix_pool = None
        if prefix_pool_index != None:
            prefix_pool = prefix_pools[prefix_pool_index]
        cxl_mem = 0
        if cluster["cxl_mem_size"] > 0:
            cxl_mem = cluster["cxl_mem_size"]        
        
        # Make scheduler for each instance

        inst_cfg = instance_runtime_configs[instance_id]

        schedulers.append(Scheduler(
            instance["model_name"], instance["node_id"], instance_id,
            inst_cfg["max_num_seqs"], inst_cfg["max_num_batched_tokens"],
            instance["num_npus"], instance["tp_size"], instance["pp_size"],
            instance["npu_mem"]["mem_size"], cpu_mem_size[instance["node_id"]],
            inst2npu_mapping[instance_id], instance["pd_type"],
            inst_cfg["fp"], inst_cfg["block_size"], num_req,
            inst_cfg["prioritize_prefill"], inst_cfg["enable_prefix_caching"],
            enable_prefix_sharing, prefix_pool, pool_device, inst_cfg["enable_chunked_prefill"],
            inst_cfg["long_prefill_token_threshold"],
            cxl_mem,
            ep_size=instance.get("ep_total", 1),
            kv_cache_dtype=inst_cfg["kv_cache_dtype"],
            site=instance.get("site"),
            physical_kv_accounting=physical_kv_accounting,
            cpu_prefix_tier=args.cpu_prefix_tier,
            cpu_kv_swap=args.cpu_kv_swap,
        ))

    # Controller for astra-sim process communication
    controller = Controller(total_npu)
    # Global Request Router
    # SPEC: base call was `Router(num_instances, schedulers, num_req, request_routing_policy)`;
    # the two gpu_backbone_* kwargs feed NEAREST_MIGRATE and NEAREST_MIGRATE_KV (see router.py).
    router = Router(num_instances, schedulers, num_req, request_routing_policy,
                    gpu_backbone_bandwidth_gbps=args.gpu_backbone_bandwidth_gbps,
                    gpu_backbone_distance_m=args.gpu_backbone_distance_m,
                    apn_fixed_propagation_ns=args.apn_fixed_propagation_ns,
                    kv_staging_bandwidth_gbytes_per_s=args.kv_staging_bandwidth_gbytes_per_s,
                    kv_staging_latency_ns=args.kv_staging_latency_ns,
                    adaptive_token_time_ns=args.second_ttft_reserve_token_time_ns,
                    adaptive_iteration_time_ns=args.second_ttft_reserve_iteration_time_ns,
                    oneshot_redirect_margin_ns=args.oneshot_redirect_margin_ns,
                    oneshot_max_local_wait_ns=args.oneshot_max_local_wait_ns,
                    enable_oneshot_target_reservation=args.enable_oneshot_target_reservation,
                    ttft_formula_artifact_dir=args.ttft_formula_artifact_dir,
                    counterfactual_request_id=args.counterfactual_request_id,
                    counterfactual_target_instance_id=args.counterfactual_target_instance_id,
                    counterfactual_force_local_request_id=args.counterfactual_force_local_request_id,
                    enable_scheduler_hide_kv_migration=args.enable_scheduler_hide_kv_migration,
                    enable_formula_local_wait_point_estimate=args.enable_formula_local_wait_point_estimate,
                    enable_speculative_kv_migration=args.enable_speculative_kv_migration,
                    enable_proactive_kv_prewarm=args.enable_proactive_kv_prewarm,
                    proactive_kv_prewarm_pressure_threshold=args.proactive_kv_prewarm_pressure_threshold,
                    proactive_kv_prewarm_top_k=args.proactive_kv_prewarm_top_k,
                    proactive_kv_prewarm_lookback_ns=args.proactive_kv_prewarm_lookback_ns,
                    proactive_kv_prewarm_cooldown_ns=args.proactive_kv_prewarm_cooldown_ns,
                    proactive_kv_prewarm_eval_interval_ns=args.proactive_kv_prewarm_eval_interval_ns,
                    nearest_kv_admission_multiplier=args.nearest_kv_admission_multiplier,
                    local_kv_seed_device=args.local_kv_seed_device,
                    intra_site_kv_propagation_ns=args.intra_site_kv_propagation_ns,
                    inter_site_kv_propagation_ns=args.inter_site_kv_propagation_ns,
                    instance_sites={i: inst.get("site", node.get("site"))
                                    for i, (node, inst) in enumerate(
                                        (node, inst) for node in raw_cluster_config["nodes"]
                                        for inst in node["instances"])})
    # Power Modeling if enabled
    if power_modeling:
        power_model = PowerModel(power_configs)
    else:
        power_model = None
    # Load requests into router (routed in real-time during simulation)
    if dataset != None:
        router.load_requests(dataset, enable_prefix_caching=any_prefix_caching, is_init=is_init)
    else:
        # Manually adding request (legacy: route all upfront)
        for i in range(16):
            for sched in schedulers:
                sched.add_request([i, sched.model, 64, 128, 0, i % num_instances])

    # Simulator start
    current = 0 # current tick of the system
    sys = 0 # current system id (NPU id)
    id = 0 # id of the request
    is_prefill_done = False # flag to check if prefill is done
    done_instance = [] # list of done instances
    done_inst_npus = [[] for _ in range(num_instances)]
    start_time = time()
    last_end_time = [0 for _ in range(num_instances)]
    last_calc_time = [0 for _ in range(num_instances)]
    waiting_request = [False for _ in range(num_instances)]

    # Calculating Simulator's Throughput
    throughput = []
    prompt_th = 0    # Avg Prompt Throguhput per Sec
    gen_th = 0       # Avg Generation Throughput per Sec
    last_log = 0    # last logged time
    FREQ = 1000_000_000 # 1 GHz (1e9 Hz)
    INTERVAL = log_interval*FREQ
    RATIO = FREQ//INTERVAL
    total_prompt = 0
    total_gen = 0
    total_latency = 0
    req_cnt = 0

    # Set Event Handler that loop with INTERVAL time until first request arrive (for all instances)
    first_arival_time = router.get_first_arrival_time()
    if INTERVAL > first_arival_time:
        event_time = first_arival_time
    else:
        event_time = INTERVAL
    generate_event(int(event_time), inputs_root=run_paths.inputs_root)
    # Make Chakra Grapth
    generate_graph(None, None, total_npu, event=True, inputs_root=run_paths.inputs_root,
                   cleanup_trace=args.cleanup_inputs)
    # set first workload file
    workload = get_workload(None, None, event=True, inputs_root=run_paths.inputs_root)
    # run subprocess
    astra_args = [binary, "--workload-configuration="+workload, "--system-configuration="+system, "--network-configuration="+network, "--memory-configuration="+memory]
    if start_npu_ids != "":
        astra_args.append("--start-npu-ids="+start_npu_ids)
    if end_npu_ids != "":
        astra_args.append("--end-npu-ids="+end_npu_ids)
    if network_backend == 'ns3':
        astra_args.append("--logical-topology-configuration="+astra_sim+"/inputs/logical_topology/logical_8nodes_1D.json")
    # Inherit stderr so ASTRA-Sim diagnostics follow the simulator's stderr
    # redirection. Keeping an unread stderr=PIPE can deadlock long runs once
    # the OS pipe buffer fills while the controller is blocked on stdout.
    p = subprocess.Popen(
        astra_args,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=None,
        universal_newlines=True,
        cwd=run_paths.inputs_root,
    )

    if args.kv_stall_diagnostic_output:
        diagnostic_path = _cluster_config_path(args.kv_stall_diagnostic_output)

        def capture_stall_on_signal(signum, frame):
            snapshot = _capture_kv_stall_state(
                schedulers, router, current, req_cnt, waiting_request, p)
            os.makedirs(os.path.dirname(diagnostic_path) or ".", exist_ok=True)
            with open(diagnostic_path, "w") as stream:
                json.dump(snapshot, stream, indent=2)

        signal.signal(signal.SIGUSR1, capture_stall_on_signal)

    # DP group synchronization: defer trace generation until all members have scheduled
    # dp_groups maps dp_group_name -> list of instance_ids
    dp_groups = {}
    for inst in instances:
        dg = inst.get("dp_group")
        if dg is not None:
            dp_groups.setdefault(dg, []).append(inst["instance_id"])
    # Reverse lookup: instance_id -> dp_group_name
    inst_dp_group = {}
    for dg, members in dp_groups.items():
        for inst_id in members:
            inst_dp_group[inst_id] = dg
    # Pending batches per DP group (waiting for all members to schedule)
    dp_pending = {dg: {} for dg in dp_groups}  # dp_group -> {instance_id: (new_req, sys)}
    # Pre-generated workloads ready to submit on next "Waiting"
    dp_ready_workloads = {}  # instance_id -> workload_path

    # ----------------------------------- Start simulation loop ------------------------------------
    # Starting simulation, one while loop processes one iteration
    while True:
        
        out = controller.read_wait(p)
        out_dict = controller.parse_output(out[-2])
        
        if out_dict != None:
            sys = out_dict['sys']
            id = out_dict['id']
            current = out_dict['cycle']

        # Route newly arrived requests to instances based on current load
        if dataset is not None:
            router.route_arrived_requests(current)
            router.maybe_proactive_kv_prewarm(current)

        instance_id = npu2inst_mapping[sys]  # get instance id from NPU id
        node_id = inst2node_mapping[instance_id] # get node id from instance id

        # add stanby energy consumption for power modeling
        if power_modeling and sys == inst2npu_mapping[instance_id] and waiting_request[instance_id]:
            power_model.add_npu_standby_energy_consumption(instances[instance_id]["hardware"], node_id, current,
                        last_end_time[instance_id], last_calc_time[instance_id], num_npus=instances[instance_id]["num_npus"])
            last_calc_time[instance_id] = current

        # mark latest end time of the first NPU in the instance
        # An instance can span multiple NPUs. Only update end-time when sys is the first NPU of the instance.
        # waiting_request[instance_id] = True means the instance has no batch to run (idle).
        if sys == inst2npu_mapping[instance_id] and not waiting_request[instance_id]:
            last_end_time[instance_id] = current
            waiting_request[instance_id] = True

        # check request is done
        prompt_t, gen_t, finished_reqs = schedulers[instance_id].add_done(id, sys, current)
        # add tokens in throughput
        prompt_th += prompt_t
        total_prompt += prompt_t
        gen_th += gen_t
        total_gen += gen_t
        # count only finished requests
        req_cnt += len(finished_reqs) if instances[instance_id]["pd_type"] != "prefill" else 0

        # Notify router of completed requests for dependency chain release
        if instances[instance_id]["pd_type"] != "prefill":
            for req in finished_reqs:
                router.notify_request_completed(req.id, current)

        # Add prefill ended requests to decode instance
        if instances[instance_id]["pd_type"] == "prefill" and len(finished_reqs) > 0:
            router.transfer_prefill_request(finished_reqs)

        # schedule requests
        new_req = schedulers[instance_id].schedule(current, sys, id)
        responded = False  # track whether we already sent a response to ASTRA-Sim

        # Check if a pre-generated workload is ready for this instance (from DP sync)
        if new_req is None and instance_id in dp_ready_workloads:
            controller.write_flush(p, dp_ready_workloads.pop(instance_id))
            responded = True
        # DP group: truly idle instance (no inflight batch) — create dummy batch so ALLTOALL syncs
        elif new_req is None and instance_id in inst_dp_group and sys == inst2npu_mapping[instance_id] and len(schedulers[instance_id].inflight) == 0:
            dg = inst_dp_group[instance_id]
            if dp_pending[dg]:
                # Emit a 1-token dummy; the uniform pad-to-max pass below
                # brings it (and any undersized real peers) up to the
                # group's max_total_len, matching vLLM's CUDA-graph DP padding.
                logger.debug(f"Instance {instance_id} is idle but DP group {dg} has pending batches. Creating dummy batch for synchronization.")
                dummy = Batch(schedulers[instance_id].get_batch_id(), instances[instance_id]["model_name"],
                              1, 1, [1], [], 0, 1, [], [], [1], current, 0)
                dummy.fired.append(sys)
                dp_pending[dg][instance_id] = (dummy, inst2node_mapping[instance_id])

                if len(dp_pending[dg]) == len(dp_groups[dg]):
                    # All DP members accounted for — pad every batch to the
                    # group's max (vLLM CUDA-graph DP padding) and generate.
                    config = get_config(instances[instance_id]["model_name"])
                    max_total_len = max(b.total_len for b, _ in dp_pending[dg].values())
                    for b, _ in dp_pending[dg].values():
                        _pad_batch_to_max(b, max_total_len)
                    # MoE AG/RS comm size is anchored to ``max_total_len``
                    # (not ``max × group_size``). The trace generator divides
                    # this by ep_total internally for the per-rank AG chunk
                    # and uses the same value for the RS pre-scatter buffer.
                    # Empirically this matches real NCCL AG/RS bandwidth on
                    # PCIe 5.0 at the same ``link_bw`` that already calibrates
                    # AllReduce — i.e. ASTRA-Sim's Ring half-duplex model
                    # ends up correct for AR but 2× over real AG/RS, and the
                    # "× group_size" we used previously stacked the two errors.
                    sum_total_len = max_total_len

                    # Shared workload folder for all DP members
                    first_inst_id = dp_groups[dg][0]
                    first_batch = dp_pending[dg][first_inst_id][0]
                    dp_workload_name = f'{instances[first_inst_id]["hardware"]}/{instances[first_inst_id]["model_name"]}/dp_{dg}_batch{first_batch.batch_id}'

                    for inst_id in dp_groups[dg]:
                        batch, nid = dp_pending[dg][inst_id]
                        inst = instances[inst_id]
                        inst_cfg = instance_runtime_configs[inst_id]
                        generate_trace(batch, inst["hardware"], inst["tp_size"], inst["pp_size"],
                                       inst["local_ep"], inst["ep_total"], inst["pd_type"],
                                       nid, inst_id,
                                       inst_cfg["max_num_batched_tokens"], inst_cfg["max_num_seqs"],
                                       placement[inst_id], block_mode_on[inst_id],
                                       expert_routing_policy, inst_cfg["enable_prefix_caching"],
                                       inst_cfg["enable_attn_offloading"],
                                       power_model, pim_models[nid],
                                       inst_cfg["enable_sub_batch_interleaving"], inst_cfg["fp"],
                                       dtype=inst_cfg["dtype"], kv_cache_dtype=inst_cfg["kv_cache_dtype"],
                                       tp_dim=inst.get("tp_dim"), ep_dim=inst.get("ep_dim"),
                                       dp_sum_total_len=sum_total_len,
                                       enable_block_copy=inst_cfg["enable_block_copy"],
                                       inputs_root=run_paths.inputs_root)
                        generate_graph(batch, inst["hardware"], inst["num_npus"], nid,
                                       inst_id, inst2npu_mapping[inst_id],
                                       inst_cfg["enable_local_offloading"],
                                       workload_name=dp_workload_name,
                                       inputs_root=run_paths.inputs_root,
                                       cleanup_trace=args.cleanup_inputs)
                        if inst_id != instance_id:
                            dp_ready_workloads[inst_id] = get_workload(batch, inst["hardware"], inst_id,
                                                                    workload_name=dp_workload_name,
                                                                    inputs_root=run_paths.inputs_root)

                    dp_pending[dg].clear()
                    workload = get_workload(dummy, instances[instance_id]["hardware"], instance_id,
                                            workload_name=dp_workload_name,
                                            inputs_root=run_paths.inputs_root)
                    controller.write_flush(p, workload)
                    responded = True
                else:
                    controller.write_flush(p, "pass")
                    responded = True
        # runnable batch exists
        elif new_req is not None:
            if sys == inst2npu_mapping[instance_id]:  # first NPU of the instance
                waiting_request[instance_id] = False
                instance = instances[instance_id]
                dg = inst_dp_group.get(instance_id)

                if dg is not None:
                    # DP group: defer trace generation until all members scheduled
                    dp_pending[dg][instance_id] = (new_req, node_id)

                    if len(dp_pending[dg]) == len(dp_groups[dg]):
                        # All DP members have scheduled — pad every batch to
                        # the group's max (vLLM CUDA-graph DP padding) so
                        # smaller batches gain dummy decodes that all layers
                        # still compute over.
                        config = get_config(instance["model_name"])
                        max_total_len = max(b.total_len for b, _ in dp_pending[dg].values())
                        for b, _ in dp_pending[dg].values():
                            _pad_batch_to_max(b, max_total_len)
                        # See twin block above: anchor MoE comm to max_total_len
                        # (no group-size multiplier).
                        sum_total_len = max_total_len

                        # Shared workload folder for all DP members
                        first_inst_id = dp_groups[dg][0]
                        first_batch = dp_pending[dg][first_inst_id][0]
                        dp_workload_name = f'{instances[first_inst_id]["hardware"]}/{instances[first_inst_id]["model_name"]}/dp_{dg}_batch{first_batch.batch_id}'

                        for inst_id in dp_groups[dg]:
                            batch, nid = dp_pending[dg][inst_id]
                            inst = instances[inst_id]
                            inst_cfg = instance_runtime_configs[inst_id]
                            generate_trace(batch, inst["hardware"], inst["tp_size"], inst["pp_size"],
                                           inst["local_ep"], inst["ep_total"], inst["pd_type"],
                                           nid, inst_id,
                                           inst_cfg["max_num_batched_tokens"], inst_cfg["max_num_seqs"],
                                           placement[inst_id], block_mode_on[inst_id],
                                           expert_routing_policy, inst_cfg["enable_prefix_caching"],
                                           inst_cfg["enable_attn_offloading"],
                                           power_model, pim_models[nid],
                                           inst_cfg["enable_sub_batch_interleaving"], inst_cfg["fp"],
                                           dtype=inst_cfg["dtype"], kv_cache_dtype=inst_cfg["kv_cache_dtype"],
                                           tp_dim=inst.get("tp_dim"), ep_dim=inst.get("ep_dim"),
                                           dp_sum_total_len=sum_total_len,
                                           enable_block_copy=inst_cfg["enable_block_copy"],
                                           inputs_root=run_paths.inputs_root)
                            generate_graph(batch, inst["hardware"], inst["num_npus"], nid,
                                           inst_id, inst2npu_mapping[inst_id],
                                           inst_cfg["enable_local_offloading"],
                                           workload_name=dp_workload_name,
                                           inputs_root=run_paths.inputs_root,
                                           cleanup_trace=args.cleanup_inputs)
                            if inst_id != instance_id:
                                dp_ready_workloads[inst_id] = get_workload(batch, inst["hardware"], inst_id,
                                                                        workload_name=dp_workload_name,
                                                                        inputs_root=run_paths.inputs_root)

                        dp_pending[dg].clear()
                        workload = get_workload(new_req, instance["hardware"], instance_id,
                                                workload_name=dp_workload_name,
                                                inputs_root=run_paths.inputs_root)
                        controller.write_flush(p, workload)
                    else:
                        # Waiting for other DP members — send pass
                        controller.write_flush(p, "pass")
                        responded = True
                else:
                    # Independent instance: generate trace immediately
                    inst_cfg = instance_runtime_configs[instance_id]
                    generate_trace(new_req, instance["hardware"], instance["tp_size"], instance["pp_size"],
                                   instance["local_ep"], instance["ep_total"],
                                   instance["pd_type"],
                                   node_id, instance_id,
                                   inst_cfg["max_num_batched_tokens"], inst_cfg["max_num_seqs"],
                                   placement[instance_id], block_mode_on[instance_id],
                                   expert_routing_policy, inst_cfg["enable_prefix_caching"],
                                   inst_cfg["enable_attn_offloading"], power_model, pim_models[node_id],
                                   inst_cfg["enable_sub_batch_interleaving"], inst_cfg["fp"],
                                   dtype=inst_cfg["dtype"], kv_cache_dtype=inst_cfg["kv_cache_dtype"],
                                   tp_dim=instance["tp_dim"], ep_dim=instance["ep_dim"],
                                   enable_block_copy=inst_cfg["enable_block_copy"],
                                   inputs_root=run_paths.inputs_root)
                    generate_graph(new_req, instance["hardware"], instance["num_npus"], node_id,
                                   instance_id, inst2npu_mapping[instance_id],
                                   inst_cfg["enable_local_offloading"],
                                   inputs_root=run_paths.inputs_root,
                                   cleanup_trace=args.cleanup_inputs)
                    workload = get_workload(new_req, instance["hardware"], instance_id,
                                            inputs_root=run_paths.inputs_root)
                    controller.write_flush(p, workload)
            elif new_req is not None:
                # Non-first NPU: pick up existing batch workload
                workload = get_workload(new_req, instances[instance_id]["hardware"], instance_id,
                                        inputs_root=run_paths.inputs_root)
                controller.write_flush(p, workload)

        # check time to store throughput (only print on start NPU to avoid transient states)
        if current > last_log + INTERVAL and sys == inst2npu_mapping[instance_id]:
            # store the prompt
            throughput.append((prompt_th*RATIO, gen_th*RATIO))
            last_log += INTERVAL
            log_time_str = f"[{last_log / FREQ:.1f}s]"
            log_time_len = len(log_time_str)
            log_indent = ' ' * log_time_len + '  '
            tree_indent = '├─'
            # Heartbeat timestamp stays in the terminal's default
            # colour — bright enough to scan, not so dim that it
            # disappears. (The per-log-record [HH:MM:SS.mmm] stays
            # dim via sim.time because it appears every other line.)
            print_markup(
                f"{log_time_str} "
                f"[blue]Avg prompt throughput: {prompt_th * RATIO:.1f} tokens/s,[/] "
                f"[blue]Avg generation throughput: {gen_th * RATIO:.1f} tokens/s[/]"
            )
            prompt_th = 0
            gen_th = 0

            ######### Per Instance Metrics #########

            for inst_id in range(num_instances):
                running_reqs = sum(len(batch.requests) for batch in schedulers[inst_id].inflight)
                waiting_reqs = len([req for req in schedulers[inst_id].request if req.arrival <= current])

                mem = schedulers[inst_id].memory
                npu_used_mb = mem.npu_used / MB_TO_BYTE
                npu_util = (mem.npu_used / mem.npu_mem * 100.0) if mem.npu_mem else 0.0

                line = (
                    f"{log_indent+tree_indent}Running Instance\\[{inst_id}]: "
                    f"{running_reqs} reqs, Waiting: {waiting_reqs} reqs, "
                    f"Total # {schedulers[inst_id].num_npus} NPUs, "
                    f"Each NPU Memory Usage {npu_used_mb:.2f} MB "
                    f"({npu_util:.3f} % Used)"
                )
                if schedulers[inst_id].enable_prefix_caching:
                    line += schedulers[inst_id].memory.npu_prefix_cache.format_prefix_info()
                print_markup(line)

            ######### Per Node Metrics #########
            if node2inst_mapping:
                num_nodes = len(node2inst_mapping)
                for i, (node_id, inst_ids) in enumerate(node2inst_mapping.items()):
                    node_cpu_usage = 0
                    inst_usage = []
                    if any_prefix_caching and enable_prefix_sharing and prefix_storage == "CPU":
                        node_cpu_usage = prefix_pools[node_id].total_size() * prefix_pools[node_id].kv_size
                    else:
                        for inst_id in inst_ids:
                            inst_cpu_usage = schedulers[inst_id].memory.cpu_used
                            node_cpu_usage += inst_cpu_usage
                            inst_usage.append(inst_cpu_usage)

                    cpu_util = (node_cpu_usage / (cpu_mem_size[node_id]*GB_TO_BYTE)) * 100
                    if prefix_storage != "CXL" and not power_modeling and i == num_nodes - 1:
                        tree_indent = '└─'
                    line = (
                        f"{log_indent+tree_indent}Node\\[{node_id}]: "
                        f"Total CPU Memory Usage {node_cpu_usage/MB_TO_BYTE:.2f} MB, "
                        f"{cpu_util:.3f} % Used "
                    )
                    if any_prefix_caching and enable_prefix_sharing and prefix_storage == "CPU":
                        line += prefix_pools[node_id].format_prefix_info()

                    if (any_prefix_caching and enable_prefix_sharing and prefix_storage == "CPU") or (len(inst_ids) == 1):
                        print_markup(line)
                    else:
                        parts = []
                        for j, inst_cpu_usage in enumerate(inst_usage):
                            inst_cpu_util = (inst_cpu_usage / node_cpu_usage)*100 if node_cpu_usage else 0
                            parts.append(f"Instance\\[{inst_ids[j]}]: {inst_cpu_util:.2f} %")
                        print_markup(line + "(" + ", ".join(parts) + ")")

            ######### Per CXL Metrics #########
            if any_prefix_caching and prefix_storage == "CXL":
                if enable_prefix_sharing:
                    num_prefix_pool = len(prefix_pools)
                    for cxl_id, cxl_pool in enumerate(prefix_pools):
                        cxl_usage = cxl_pool.total_size() * cxl_pool.kv_size
                        cxl_util = cxl_usage / cxl_pool.capacity
                        if not power_modeling and cxl_id == num_prefix_pool - 1:
                            tree_indent = '└─'
                        print_markup(
                            f"{log_indent+tree_indent}CXL\\[{cxl_id}]: "
                            f"Total CXL Device Memory Usage "
                            f"{cxl_usage/MB_TO_BYTE:.2f}MB, {cxl_util:.3f} % Used"
                        )
                else:
                    enabled_inst_ids = [
                        inst_id for inst_id, sched in enumerate(schedulers)
                        if sched.enable_prefix_caching
                    ]
                    for pos, inst_id in enumerate(enabled_inst_ids):
                        second_tier = getattr(
                            schedulers[inst_id].memory, "second_tier_prefix_cache", None)
                        if second_tier is None:
                            continue
                        cxl_usage = second_tier.total_size() * second_tier.kv_size
                        cxl_util = cxl_usage / second_tier.capacity
                        if not power_modeling and pos == len(enabled_inst_ids) - 1:
                            tree_indent = '└─'
                        print_markup(
                            f"{log_indent+tree_indent}CXL\\[0]/Instance\\[{inst_id}]: "
                            f"Total CXL Device Memory Usage {cxl_usage / MB_TO_BYTE:.2f} MB, "
                            f"{cxl_util:.3f} % Used"
                        )

            ######### Power Modeling #########
            if power_modeling:
                tree_indent = '└─'
                print_markup(
                    f"{log_indent+tree_indent}"
                    f"Avg power consumption: {power_model.get_current_power(current)} W"
                )
        # check if all requests are done for current instance#
        # NOTE: 'instance_id' could occur in duplicate, because 'npu2inst_mapping[sys]' is not one-to-one mapping
        if (instance_id not in decode_instance or is_prefill_done) and instance_id not in done_instance and schedulers[instance_id].is_request_empty() and not router.has_pending_requests() and not router.has_deferred_sessions():
            # For DP groups: only mark done when ALL members of the group are empty
            dg = inst_dp_group.get(instance_id)
            if dg is not None:
                all_dp_empty = all(
                    schedulers[inst_id].is_request_empty() and len(schedulers[inst_id].inflight) == 0
                    for inst_id in dp_groups[dg]
                )
                if not all_dp_empty:
                    # Other DP members still have work — keep this instance alive for dummy waves
                    if not responded:
                        controller.write_flush(p, "pass")
                    flush.stdout.flush()
                    continue

            if sys not in done_inst_npus[instance_id]:
                done_inst_npus[instance_id].append(sys)
            if len(done_inst_npus[instance_id]) == (1 if instances[instance_id]["num_npus"] == 1 else 2):
                done_instance.append(instance_id)

            # check if all prefill instances are done
            if len(done_instance) == len(prefill_instance):
                is_prefill_done = True

            # check if all instances are done
            if len(done_instance) == num_instances:
                for inst_idx in range(num_instances):
                    schedulers[inst_idx].memory.free_prefix_cache()
                    schedulers[inst_idx].memory.free_weight()
                
                # check memory leak before exit
                schedulers[inst_idx].memory.is_free()

                print_rule()
                print_markup("[sim.heading]▶ Exiting simulation...[/]\n")
                controller.write_flush(p, "exit")
                break
            controller.write_flush(p, "done") # make done instances to sleep
        elif new_req == None and not responded:
            # If all instances are idle but deferred sessions have pending
            # requests with future arrival times (tool calls still running),
            # advance current time so the next iteration can pick them up.
            if router.has_deferred_sessions() or router.has_pending_requests():
                next_arrival = router.get_next_pending_arrival()
                if next_arrival is not None and next_arrival > current:
                    current = next_arrival
            controller.write_flush(p, "pass")
        
        # flush
        flush.stdout.flush()

    # calculate simulation time
    end_time = time()
    total_time = end_time - start_time
    hours, remainder = divmod(total_time, 3600)
    minutes, seconds = divmod(remainder, 60)

    # check all scheduled requests in astra-sim are well done
    controller.check_end(p)

    # calcuate prefix caching metrics
    total_requested_tokens = 0
    total_npu_hit_tokens = 0
    total_cpu_hit_tokens = 0
    if any_prefix_caching:
        for i in range(num_instances):
            if not schedulers[i].enable_prefix_caching:
                continue
            if getattr(schedulers[i].memory, "cpu_seed_only", False):
                requested, gpu_hits, cpu_hits = _cpu_seed_only_prefix_counts(schedulers[i])
                total_requested_tokens += requested
                total_npu_hit_tokens += gpu_hits
                total_cpu_hit_tokens += cpu_hits
                continue
            (temp_npu_a, temp_npu_b), (temp_cpu_a, temp_cpu_b) = schedulers[i].memory.return_prefix_info()
            if (not enable_prefix_sharing) and (prefix_storage != "None") and (temp_npu_a != temp_cpu_a):
                raise RuntimeError(f"Instance[{i}] prefix caching requested tokens mismatch between NPU ({temp_npu_a}) and CPU ({temp_cpu_a})")
            total_requested_tokens += temp_npu_a
            total_npu_hit_tokens += temp_npu_b
            if not enable_prefix_sharing:
                total_cpu_hit_tokens += temp_cpu_b
        
        if enable_prefix_sharing:
            for pool in prefix_pools:
                _, temp_cpu_b = pool.return_prefix_info()
                total_cpu_hit_tokens += temp_cpu_b
    
    # This is total system's throughput
    total_latency = current/FREQ
    print_rule()
    print_markup("[sim.heading]▶ Simulation results...[/]\n")
    print_markup(f"Total simulation time: {int(hours)}h {int(minutes)}m {seconds:.3f}s")
    print_rule("[sim.tagline]Throughput Results[/]")
    print_markup(f"Total requests:                                                     {req_cnt}")
    print_markup(f"Total clocks (ns):                                                  {current}")
    print_markup(f"Total latency (s):                                                  {total_latency:.3f}")
    print_markup(f"Total input tokens:                                                 {total_prompt}")
    print_markup(f"Total generated tokens:                                             {total_gen}")
    print_markup(f"Request throughput (req/s):                                         {req_cnt/total_latency:.2f}")
    print_markup(f"Average prompt throughput (tok/s):                                  {total_prompt/total_latency:.2f}")
    print_markup(f"Average generation throughput (tok/s):                              {total_gen/total_latency:.2f}")
    print_markup(f"Total token throughput (tok/s):                                     {(total_prompt + total_gen)/total_latency:.2f}")
    print_markup(f"Throughput per {1/RATIO} sec (\\[prompt_throughput], \\[gen_throughput]): {throughput}")
    print_rule()
    if any_prefix_caching:
        print_rule("[sim.tagline]Prefix Caching Results[/]")
        print_markup(f"Total requested prompt tokens:                                      {total_requested_tokens}")
        print_markup(f"NPU prefix hit prompt tokens:                                       {total_npu_hit_tokens}")
        if total_requested_tokens > 0:
            print_markup(f"NPU prefix hit ratio (%):                                           {(total_npu_hit_tokens/total_requested_tokens)*100:.2f}")
            if prefix_storage != "None":
                print_markup(f"{prefix_storage} prefix hit prompt tokens:                                       {total_cpu_hit_tokens}")
                print_markup(f"{prefix_storage} prefix hit ratio (%):                                           {(total_cpu_hit_tokens/total_requested_tokens)*100:.2f}")
            print_markup(f"Total prefix hit ratio (%):                                         {((total_npu_hit_tokens+total_cpu_hit_tokens)/total_requested_tokens)*100:.2f}")
        else:
            print_markup("NPU prefix hit ratio (%):                                           N/A (no requests tracked)")
        print_rule()
    if power_modeling:
        print_rule("[sim.tagline]Power Modeling Results[/]")
        total_energy = power_model.get_final_energy(current)
        print_markup(f"Total energy consumption (kJ):                                      {total_energy/1000:.2f}")
        # Each node results
        power_model.print_power_summary()
        print_markup(f"Power per {1/RATIO} sec (W): {power_model.power_time_series}")
        print_rule()
    # Each instacne results
    for i in range(num_instances):
        print_rule(f"[sim.tagline]Instance \\[{i}][/]")
        schedulers[i].print_result()
        print_rule()
    
    # Important informations about metrics
    # The TTFT (Time to First Token) in our simulator differs from vllm. 
    # While vllm measures TTFT as the time when the client receives the first token,
    # Our simulator measures it as the time when the computation of the first token is completed.
    # Therefore, vllm gets much more higher TTFT.
    # (Ref: https://docs.vllm.ai/en/latest/design/metrics.html?utm_source=chatgpt.com#interval-calculations-vs-preemptions)

    if output_file != None:
        print(f"Saving each request's information to output file: {output_file}")
        for i in range(num_instances):
            schedulers[i].save_output(output_file, is_append=False if i == 0 else True)

    if args.kv_offload_summary_output:
        _write_kv_offload_summary(
            _cluster_config_path(args.kv_offload_summary_output), args, raw_cluster_config, schedulers)
        print(f"Saving KV offload summary to: {args.kv_offload_summary_output}")

    if args.routing_candidate_output:
        candidate_output = _cluster_config_path(args.routing_candidate_output)
        router.save_candidate_diagnostics(candidate_output)
        print(f"Saving routing candidate diagnostics to: {args.routing_candidate_output}")

    if args.proactive_kv_prewarm_output:
        prewarm_output = _cluster_config_path(args.proactive_kv_prewarm_output)
        router.save_proactive_migration_log(prewarm_output)
        print(f"Saving proactive KV pre-warm trigger log to: {args.proactive_kv_prewarm_output}")

    # --- Geographic Phase 1: per-user / per-GPU aggregation + metadata ---
    if (args.geographic_user_output or args.geographic_gpu_output
            or args.gpu_utilization_timeseries_output or args.geographic_metadata_output):
        from serving.core import geo_report
        users_static = geo_report.load_static_users(
            _cluster_config_path(args.geographic_users_csv) if args.geographic_users_csv else None)
        gpus_static = geo_report.load_static_gpus(
            _cluster_config_path(args.geographic_gpus_csv) if args.geographic_gpus_csv else None)

        if args.geographic_user_output:
            user_rows = geo_report.aggregate_users(schedulers, users_static)
            geo_report.write_user_csv(_cluster_config_path(args.geographic_user_output), user_rows)
            print(f"Saving per-user geographic aggregates to: {args.geographic_user_output}")

        if args.geographic_gpu_output:
            gpu_rows = geo_report.aggregate_gpus(schedulers, gpus_static)
            geo_report.write_gpu_csv(_cluster_config_path(args.geographic_gpu_output), gpu_rows)
            print(f"Saving per-GPU geographic aggregates to: {args.geographic_gpu_output}")

        if args.gpu_utilization_timeseries_output:
            utilization_rows = geo_report.aggregate_gpu_utilization_timeseries(
                schedulers, gpus_static, args.gpu_utilization_window_ns
            )
            geo_report.write_gpu_utilization_timeseries_csv(
                _cluster_config_path(args.gpu_utilization_timeseries_output),
                utilization_rows,
            )
            print(
                "Saving per-GPU utilization time series to: "
                f"{args.gpu_utilization_timeseries_output}"
            )

        if args.geographic_metadata_output:
            geo_report.write_metadata(
                _cluster_config_path(args.geographic_metadata_output), args, cluster,
                len(users_static) if users_static else None,
                len(gpus_static) if gpus_static else None,
            )
            print(f"Saving geographic run metadata to: {args.geographic_metadata_output}")

    if args.cleanup_inputs:
        _cleanup_inputs_root(run_paths, logger)
    

if __name__ == "__main__": 
    # For simulation time breakdown
    # profiler = Profiler()
    # profiler.start()
    main()
    # profiler.stop()
    # print(profiler.output_text(unicode=True, color=True))
