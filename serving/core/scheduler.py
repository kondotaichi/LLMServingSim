import bisect
import pandas as pd
from time import time
import csv
import os

from .request import *
from .utils import *
from .controller import *
from .memory_model import *
from .graph_generator import *
from .trace_generator import *
from .logger import print_markup, print_rule
from .pim_model import *
import numpy as np

# class that shedules request of astra-sim
class Scheduler:
    def __init__(self, model, node_id, instance_id, max_num_seqs, max_num_batched_tokens,
                 num_npus, tp_size, pp_size, npu_mem, cpu_mem,
                 start_npu, pd_type, fp, block_size, req_num,
                 prioritize_prefill, enable_prefix_caching, enable_prefix_sharing, prefix_pool, prefix_storage, enable_chunked_prefill=False,
                 long_prefill_token_threshold=0, cxl_mem=0, ep_size=1,
                 kv_cache_dtype='auto', site=None,
                 physical_kv_accounting=False, cpu_prefix_tier=False, cpu_kv_swap=False):
        self.model = model
        self.config = get_config(model)
        self.node_id = node_id
        self.instance_id = instance_id
        self.site = site
        self.max_num_seqs = max_num_seqs
        self.max_num_batched_tokens = min(max_num_batched_tokens, self.config['max_position_embeddings'])
        self.long_prefill_token_threshold = long_prefill_token_threshold
        self.num_npus = num_npus
        self.tp_size = tp_size
        self.pp_size = pp_size
        self.req_num = req_num
        self.start_npu = start_npu
        self.pd_type = pd_type
        self.enable_prefix_caching = enable_prefix_caching
        self.enable_prefix_sharing = enable_prefix_sharing
        self.enable_chunked_prefill = enable_chunked_prefill
        self.prefix_storage = prefix_storage
        self.prioritize_prefill = prioritize_prefill
        # physical_kv_accounting charges only bytes that really cross
        # NVLink-C2C: dropping a GPU prefix-cache entry is free, a preempted
        # request either keeps its KV resident (deferred) or is swapped to
        # Grace memory (cpu_kv_swap), and CPU prefix-tier hits are loaded once.
        self.physical_kv_accounting = physical_kv_accounting
        self.cpu_prefix_tier = cpu_prefix_tier
        self.cpu_kv_swap = cpu_kv_swap
        self.kv_offload_stats = {
            "preemptions": 0,
            "swap_outs": 0,
            "swap_ins": 0,
            "swap_fallbacks": 0,
            "recompute_preemptions": 0,
            "recomputed_tokens": 0,
            "swap_out_bytes": 0,
            "swap_in_bytes": 0,
            "prefix_load_bytes": 0,
            "prefix_store_bytes": 0,
            "h2d_transfers": 0,
            "d2h_blocking_transfers": 0,
            "d2h_async_transfers": 0,
            "cpu_hit_tokens": 0,
            "gpu_hit_tokens": 0,
            "prefill_requested_tokens": 0,
        }
        # lists are sorted in arrival time manner
        self.request = []
        self.inflight = []
        self.done = []
        self.batch_ids = -1
        # One interval per completed real batch. Keeping intervals instead of
        # summing request service time avoids double-counting batched requests
        # and allows overlapping pipeline batches to be merged at reporting.
        self.batch_busy_intervals_ns = []

        # memory model
        self.memory = MemoryModel(model, instance_id, node_id, num_npus, tp_size, npu_mem, cpu_mem, block_size, fp, enable_prefix_caching, enable_prefix_sharing, prefix_pool, prefix_storage, cxl_mem, ep_size=ep_size, pp_size=pp_size, kv_cache_dtype=kv_cache_dtype, physical_kv_accounting=physical_kv_accounting, cpu_prefix_tier=cpu_prefix_tier)

        # logger
        self.logger = get_logger(self.__class__, node_id=node_id, instance_id=instance_id)
    
 
    def _rollback_prefix_credit(self, req):
        """Undo a prefix-hit credit for a request that did not enter a batch.

        Without this, num_computed_tokens keeps the hit while the cache nodes
        are unlocked, so a later batch would skip both the recompute and the
        CPU->GPU load for tokens that may already be evicted. A full-input hit
        is admitted as a one-token decode in the current step; otherwise its
        speculative credit must be rolled back as well.
        """
        if req.recompute_prefix_credit_pending:
            req.num_computed_tokens = 0
            req.recompute_prefix_credit_pending = False
            req.npu_last_node = None
        if self.physical_kv_accounting and req.prefix_credit_pending and req.is_init:
            req.num_computed_tokens = 0
            req.prefix_credit_pending = False
            req.pending_cpu_load_tokens = 0
            req.gpu_prefix_hit_tokens = 0

    def schedule(self, current, sys, batch_id=-1):
        if self.enable_prefix_caching:
            return self.schedule_with_prefix(current, sys, batch_id)
        else:
            return self.schedule_base(current, sys, batch_id)

    def _get_reload_size(self, batch_req, batch_len):
        load_size = 0
        for req in batch_req[:batch_len]:
            if req.evict:
                load_size += self.memory.get_evict_kv(req)
        return load_size

    def _prefix_fit_length(self, requests, scheduled_tokens):
        """Find the largest fitting batch prefix with one KV demand pass."""
        usable = self.memory.avail_size(Device.NPU) + self.memory.evictable_size(Device.NPU)
        if self.memory._active_transfer_key is not None:
            usable += self.memory._pending_d2h_gpu_bytes[
                self.memory._active_transfer_key]
        needed = 0
        count = 0
        for req in requests:
            needed += self.memory.prefix_reservation_bytes(req, scheduled_tokens[req.id])
            if needed > usable:
                break
            count += 1
        return count

    def _capture_first_schedule_state(self, req, current, batch_req, scheduled_tokens):
        if req.first_schedule_time_ns != -1:
            return
        eligible = [candidate for candidate in self.request if candidate.arrival <= current]
        tokens_ahead = 0
        for candidate in eligible:
            if candidate.id == req.id:
                break
            if candidate.is_prefill():
                tokens_ahead += max(0, candidate.original_input - candidate.num_computed_tokens)
        req.scheduler_waiting_reqs_at_first_schedule = len(eligible)
        req.scheduler_running_reqs_at_first_schedule = sum(
            len(batch.requests) for batch in self.inflight
        )
        req.scheduler_running_decode_reqs_at_first_schedule = sum(
            1 for batch in self.inflight for candidate in batch.requests
            if not candidate.is_prefill()
        )
        scheduled_prefill = sum(
            scheduled_tokens.get(candidate.id, 0)
            for candidate in batch_req if candidate.is_prefill()
        )
        scheduled_decode = sum(
            scheduled_tokens.get(candidate.id, 0)
            for candidate in batch_req if not candidate.is_prefill()
        )
        req.scheduler_token_budget_at_first_schedule = self.max_num_batched_tokens
        req.scheduler_scheduled_prefill_tokens = scheduled_prefill
        req.scheduler_scheduled_decode_tokens = scheduled_decode
        req.scheduler_batch_num_seqs = len(batch_req)
        req.scheduler_prefill_tokens_ahead = tokens_ahead


    def _matching06c_policy(self, batch_req, current):
        """Opt-in, PP1 three-request paired experiment; no effect by default."""
        policy = os.environ.get("MATCHING_06C_POLICY")
        if not policy:
            return batch_req, 0
        if (policy not in ("wait", "reactive", "proactive") or self.pp_size != 1
                or self.enable_prefix_caching or not self.enable_chunked_prefill):
            raise ValueError("Unsupported match06c scheduler configuration")
        target = next((r for r in batch_req if r.id == 2), None)
        if target is None:
            return batch_req, 0
        # At a PP1 scheduling boundary, all active requests are in the pool.
        active = [r for r in batch_req if r.id != 2]
        if not getattr(self, "_matching06c_seen", False):
            self._matching06c_seen = True
            self.logger.info("MATCHING_06C_STATE time=%d active=%s", current,
                             ",".join("%d:%d:%d" % (r.id, r.num_computed_tokens, r.output)
                                      for r in active))
            if {r.id for r in active} != {0, 1} or any(r.is_prefill() or r.evict for r in active):
                raise ValueError("match06c needs two resident decoding backgrounds at target arrival")
        if policy == "reactive":
            return batch_req, 0
        victim_id = getattr(self, "_matching06c_victim", None)
        if victim_id is not None:
            # Hold victim until target completion, then normal legacy reload.
            return [r for r in batch_req if r.id != victim_id], 0
        if not target.is_prefill():
            return batch_req, 0
        # Conservative final-length reservation in bytes (block=16).
        def reserved(req):
            return self.memory.get_kv(((req.output + 15) // 16) * 16)
        capacity = self.memory.mem_for_kv
        if sum(reserved(r) for r in batch_req) <= capacity:
            return batch_req, 0
        if policy == "wait":
            return active, 0
        victim = next((r for r in active if r.id == 1 and not r.evict), None)
        if victim is None or sum(reserved(r) for r in batch_req if r is not victim) > capacity:
            # Cannot safely make the target resident using this fixed victim.
            return active, 0
        size = self.memory.get_evict_kv(victim)
        if not self.memory.is_avail(size * self.num_npus, Device.CPU):
            raise ValueError("match06c CPU capacity insufficient")
        victim.evict = True
        self.memory.free(size, Device.NPU)
        self.memory.allocate(size * self.num_npus, Device.CPU)
        self._matching06c_victim = victim.id
        self.logger.info("MATCHING_06C_PROACTIVE time=%d victim=%d bytes=%d", current, victim.id, size)
        self.logger.info("Eviction of the request #%d", victim.id)
        return [r for r in batch_req if r is not victim], size

    # batch the request scheduling method
    def schedule_base(self, current, sys, batch_id=-1):
        # first NPU to process new batch
        if sys == self.start_npu:
            # nothing to batch return None
            if len(self.request) != 0 and self.request[0].arrival > current:
                return None
            # constraint of inflight batches considering parallelism
            if len(self.inflight) >= self.pp_size:
                # wait it to be done
                return None

            # scheduling start
            batch_req = [req for req in self.request if req.arrival <= current]

            # Scheduler-hide KV migration overlap: a request whose KV bytes
            # haven't physically arrived yet (kv_ready_time_ns in the
            # future) is excluded from this scheduling attempt but stays
            # untouched in self.request for the next one -- filtering here,
            # before STEP 1-4 build/consume/delete-from-self.request below,
            # avoids the request being marked "scheduled" and removed from
            # self.request without ever getting a scheduled_tokens entry.
            # A no-op for every request whose kv_ready_time_ns defaults to
            # its own arrival (i.e. unless the flag is enabled) and for
            # decode requests (never gated).
            batch_req = [
                req for req in batch_req
                if req.swap_state != 'swapping_out'
                and not (req.is_prefill() and current < req.kv_ready_time_ns)
            ]

            batch_req, matching06c_evict_size = self._matching06c_policy(batch_req, current)

            # max_num_seqs limits total running requests (vLLM behavior)
            running_reqs = sum(len(b.requests) for b in self.inflight)
            available_slots = max(0, int(self.max_num_seqs) - running_reqs)
            batch_len = min(len(batch_req), available_slots)

            # nothing to batch
            if batch_len == 0:
                return None

            # can make batch and proceed
            batch_req = batch_req[:batch_len]

            kv_size = 0
            evict_size = matching06c_evict_size

            # Get decode requests for preemption decisions
            gen_req = [req for req in batch_req if not req.is_prefill()]
            
            if self.prioritize_prefill and not self.enable_chunked_prefill:
                prefill_req = [req for req in batch_req if req.is_prefill()]

                if len(prefill_req) != 0:
                    batch_req = prefill_req
                    batch_len = min(len(batch_req), available_slots)
                    batch_req = batch_req[:batch_len]
            
            # Chunked prefill: process decode requests first, then prefill requests
            if self.enable_chunked_prefill:
                prefills = [req for req in batch_req if req.is_prefill()]
                decodes = [req for req in batch_req if not req.is_prefill()]
                batch_req = decodes + prefills
                batch_len = len(batch_req)
            
            # ============ STEP 1: Token budget allocation (FIRST) ============
            # Build scheduled_tokens dict: req.id -> tokens to process this step
            scheduled_tokens = {}
            
            if self.enable_chunked_prefill:
                # vLLM-style chunked prefill: schedule running (decode + ongoing prefill)
                # first, then waiting (new prefill) requests. Token budget is the main
                # constraint; long_prefill_token_threshold caps per-request tokens per step.
                token_budget = self.max_num_batched_tokens
                new_batch_req = []
                threshold = self.long_prefill_token_threshold
                # Decode requests first (each decode request = 1 token)
                for req in batch_req:
                    if not req.is_prefill():
                        if token_budget <= 0:
                            break
                        new_batch_req.append(req)
                        scheduled_tokens[req.id] = 1
                        token_budget -= 1
                # Then prefill requests (chunked)
                for req in batch_req:
                    if req.is_prefill():
                        if token_budget <= 0:
                            break
                        remaining = req.original_input - req.num_computed_tokens
                        # Per-request cap: long_prefill_token_threshold
                        if 0 < threshold < remaining:
                            remaining = threshold
                        chunk = min(remaining, token_budget)
                        if chunk <= 0:
                            break
                        req.chunk_len = chunk
                        new_batch_req.append(req)
                        scheduled_tokens[req.id] = chunk
                        token_budget -= chunk
                batch_req = new_batch_req
                batch_len = len(batch_req)

            else:
                # Non-chunked: compute scheduled tokens for each request
                total_len = 0
                for req in batch_req:
                    if req.is_prefill():
                        scheduled_tokens[req.id] = req.input
                        total_len += req.input
                    else:
                        scheduled_tokens[req.id] = 1
                        total_len += 1

                while total_len > self.max_num_batched_tokens:
                    # print(f"[NON_CHUNKED] total_len({total_len} = sum([req 0 ~ {batch_len - 1}])) exceed 'max_num_batched_tokens'")
                    last_req = batch_req[-1]
                    total_len -= scheduled_tokens[last_req.id]
                    del scheduled_tokens[last_req.id]
                    batch_req = batch_req[:-1]
                    batch_len -= 1
                
                # DEBUG: Check if total_len reached max
                # if total_len >= self.max_num_batched_tokens * 0.9:
                #     print(f"[NON-CHUNKED] Near max tokens! total_len: {total_len}/{self.max_num_batched_tokens}")
                #     print(f"              Batch: {batch_len} reqs, scheduled_tokens: {scheduled_tokens}")
            
                # Early return due to max_num_batched_tokens limitation (It occurs only when No chunked-prefill)
                if batch_len == 0:
                    print("     [WARNNING] Cannot load the request to batch due to max_num_batched_tokens limitation")
                    return None
            # ============ STEP 2: KV size calculation (with scheduled_tokens) ============
            temp_len = batch_len
            for i in range(batch_len, -1, -1):
                kv_size = self.memory.get_block_kv(batch_req, i, scheduled_tokens)
                load_size = self._get_reload_size(batch_req, i)
                if self.memory.is_avail(kv_size + load_size, Device.NPU):
                    temp_len = i
                    break
            
            # ============ STEP 3: Eviction if needed ============
            while temp_len == 0:
                # print("Evict Request to CPU due to memory limitation")
                # preempt request one by one until there is enough space
                if len(gen_req) == 0:
                    return None
                
                # check already evicted request
                if gen_req[-1].evict:
                    gen_req = gen_req[:-1]
                    continue

                # else
                req_to_evict = gen_req[-1]
                evicted_kv_size = self.memory.get_evict_kv(req_to_evict)
                evict_size += evicted_kv_size
                req_to_evict.evict = True
                self.logger.info("Eviction of the request #%d", req_to_evict.id)
                gen_req = gen_req[:-1]
                # spill to cpu (host) memory. get_evict_kv returns per-rank
                # bytes; cpu_used is tracked in full-cluster bytes (matches
                # MemoryModel.apply_kv_cache_events convention), so scale by
                # num_npus when crossing the NPU->CPU boundary.
                self.memory.free(evicted_kv_size, Device.NPU)
                self.memory.allocate(evicted_kv_size * self.num_npus, Device.CPU)

                if len(gen_req) < batch_len:
                    batch_len = len(gen_req)

                # check if can batch
                for i in range(batch_len, -1, -1):
                    kv_size = self.memory.get_block_kv(batch_req, i, scheduled_tokens)
                    load_size = self._get_reload_size(batch_req, i)
                    if self.memory.is_avail(kv_size + load_size, Device.NPU):
                        temp_len = i
                        break

            batch_len = temp_len
            batch_req = batch_req[:batch_len]

            # Recompute kv_size for final batch
            kv_size = self.memory.get_block_kv(batch_req, batch_len, scheduled_tokens)
            load_size = self._get_reload_size(batch_req, batch_len)

            # delete from request queue
            for req in batch_req:
                self._capture_first_schedule_state(req, current, batch_req, scheduled_tokens)
            for req in batch_req:
                for i, req_ in enumerate(self.request):
                    if req_.id == req.id:
                        del self.request[i]
                        break

                if req.evict:
                    req.evict = False
                    self.logger.info("Loading the request #%d", req.id)

            # ============ STEP 4: Allocate memory ============
            if kv_size > 0:
                self.memory.allocate(kv_size, Device.NPU)

            # Reload evicted KV to NPU and remove the spilled copy from CPU.
            # load_size is per-rank, cpu_used is full-cluster.
            if load_size > 0:
                self.memory.allocate(load_size, Device.NPU)
                self.memory.free(load_size * self.num_npus, Device.CPU)
            
            # ============ STEP 5: Build batch with lists ============
            total_len = 0
            kv_len = 0
            num_prefill = 0
            num_decode = 0
            q_list = []
            k_list = []
            prefill_q_list = []
            prefill_k_list = []
            decode_k_list = []
            for req in batch_req:
                req.account_admission(current)
                if req.first_schedule_time_ns == -1:
                    req.first_schedule_time_ns = current
                if req.is_prefill():
                    # Use scheduled_tokens for chunk size
                    chunk_size = scheduled_tokens.get(req.id, req.original_input - req.num_computed_tokens)

                    total_len += chunk_size
                    if req.is_init:  # Only set queuing delay on first chunk
                        req.set_que_delay(current)
                    q_list.append(chunk_size)
                    prefill_q_list.append(chunk_size)
                    # prefill_k_list: already computed tokens (k_cache from previous chunks)
                    prefill_k_list.append(req.num_computed_tokens)
                    # k_list: total kv cache after this step (computed + new)
                    # k_list.append(req.num_computed_tokens + chunk_size)
                    num_prefill += 1

                else:
                    # Decode
                    total_len += 1
                    q_list.append(1)
                    num_decode += 1
                    kv_len += req.num_computed_tokens
                    decode_k_list.append(req.num_computed_tokens)
                    # k_list.append(req.num_computed_tokens)

            # make batch, output doesn't matter here!! always one iteration
            # batch is also 1
            batch = Batch(self.get_batch_id(), self.model, total_len, kv_len, q_list, k_list, num_prefill, num_decode, prefill_q_list, prefill_k_list, decode_k_list, current, kv_size, evict_size, load_size)
            # add already fired system
            batch.fired.append(sys)
            batch.requests.extend(batch_req)
            self.inflight.append(batch)
            self.logger.info(
                "Scheduling new batch #%d to NPU[%d]",
                batch.batch_id,
                sys,
            )
            # print(f"[BATCH DEBUG] Batch: {len(new_batch_req)} reqs, scheduled_tokens: {scheduled_tokens}")
            # batch.log()
            # add scheduled_tokens to batch for debugging
            batch.scheduled_tokens = scheduled_tokens
            return batch
        
        # Schedule already batched request
        else:
            if len(self.inflight) == 0:
                return None
            else:
                batch = None
                # find batch
                for b in self.inflight:
                    if b.batch_id == batch_id:
                        batch = b
                if batch == None:
                    return None
                # check if this has been runned in the system
                if sys in batch.fired:
                    return None
                else:
                    batch.fired.append(sys)
                    self.logger.info(
                        "Scheduling existing batch #%d to NPU[%d]",
                        batch.batch_id,
                        sys,
                    )
                    return batch
    
    def schedule_with_prefix(self, current, sys, batch_id=-1):
        if sys == self.start_npu:
            # nothing to batch return None
            if len(self.request) != 0 and self.request[0].arrival > current:
                return None
            # constraint of inflight batches considering parallelism
            if len(self.inflight) >= self.pp_size:
                # wait it to be done
                return None

            # scheduling start
            batch_req = [req for req in self.request if req.arrival <= current]

            # Scheduler-hide KV migration overlap: see schedule_base's
            # identical filter for the full rationale. No-op unless
            # --enable-scheduler-hide-kv-migration is set.
            batch_req = [
                req for req in batch_req
                if req.swap_state != 'swapping_out'
                and not (req.is_prefill() and current < req.kv_ready_time_ns)
            ]

            # max_num_seqs limits total running requests (vLLM behavior)
            running_reqs = sum(len(b.requests) for b in self.inflight)
            available_slots = max(0, int(self.max_num_seqs) - running_reqs)
            batch_len = min(len(batch_req), available_slots)

            # nothing to batch
            if batch_len == 0:
                return None

            # can make batch and proceed
            batch_req = batch_req[:batch_len]

            # Prioritize prefill (without chunked prefill) or reorder for chunked prefill
            if self.prioritize_prefill and not self.enable_chunked_prefill:
                prefill_req = [req for req in batch_req if req.is_prefill()]
                if len(prefill_req) != 0:
                    batch_req = prefill_req
                    batch_len = min(len(batch_req), available_slots)
                    batch_req = batch_req[:batch_len]
            
            # Chunked prefill: process decode requests first, then prefill requests
            if self.enable_chunked_prefill:
                prefills = [req for req in batch_req if req.is_prefill()]
                decodes = [req for req in batch_req if not req.is_prefill()]
                batch_req = decodes + prefills
                batch_len = len(batch_req)

            # Get decode requests for preemption decisions
            gen_req = [req for req in batch_req if not req.is_prefill()]
            # gen_req = [req for req in batch_req if not (req.num_computed_tokens >= req.original_input)]
            
            # ============ STEP 0: Prefix Matching ============
            # Only match prefix for NEW prefill requests (first chunk)
            # Ongoing chunked prefills already have their prefix cache info
            # for req in batch_req:
            #     if req.is_prefill():
            #         self.memory.prefix_match(req)
            
            # ============ STEP 1: Token budget allocation ============
            scheduled_tokens = {}
            
            if self.enable_chunked_prefill:
                # Chunked prefill: assign token budget to requests
                token_budget = self.max_num_batched_tokens
                new_batch_req = []
                
                # Decode requests first (each decode request = 1 token)
                for req in batch_req:
                    if not req.is_prefill():
                        if token_budget <= 0:
                            break
                        new_batch_req.append(req)
                        scheduled_tokens[req.id] = 1
                        token_budget -= 1
                
                # Then prefill requests (chunked)
                threshold = self.long_prefill_token_threshold
                for req in batch_req:
                    if req.is_prefill():
                        if token_budget <= 0:
                            break
                        # Calculate remaining tokens without considering prefix cache
                        # because it is already considered in "self.memory.prefix_match(req)" -> req.num_computed_tokens
                        if req.num_computed_tokens == 0:
                            if req.recompute_target_tokens:
                                self.memory.match_recompute_prefix(req)
                            else:
                                self.memory.prefix_match(req)
                        target = req.recompute_target_tokens or req.original_input
                        remaining = target - req.num_computed_tokens
                        if remaining <= 0:
                            if req.recompute_target_tokens and req.ttft == -1:
                                req.prefix_cache_hit = req.original_input
                            req.recompute_target_tokens = 0
                            new_batch_req.append(req)
                            scheduled_tokens[req.id] = 1
                            token_budget -= 1
                            continue
                        # Per-request cap: long_prefill_token_threshold
                        if 0 < threshold < remaining:
                            remaining = threshold
                        chunk = min(remaining, token_budget)
                        if chunk <= 0:
                            break

                        req.chunk_len = chunk
                        new_batch_req.append(req)
                        scheduled_tokens[req.id] = chunk
                        token_budget -= chunk

                if self.physical_kv_accounting:
                    kept = {req.id for req in new_batch_req}
                    for req in batch_req:
                        if req.id not in kept:
                            self._rollback_prefix_credit(req)
                batch_req = new_batch_req
                batch_len = len(batch_req)
                gen_req = [req for req in batch_req if not req.is_prefill()]
            else:
                # Non-chunked: compute scheduled tokens for each request
                total_len = 0
                for req in batch_req:
                    if req.is_prefill():
                        if req.num_computed_tokens == 0:
                            if req.recompute_target_tokens:
                                self.memory.match_recompute_prefix(req)
                            else:
                                self.memory.prefix_match(req)
                        # Consider prefix cache hit for non-chunked prefill
                        prefix_hit = req.prefix_cache_hit
                        target = req.recompute_target_tokens or req.original_input
                        tokens_to_compute = max(target - req.num_computed_tokens, 1)
                        if target <= req.num_computed_tokens:
                            if req.recompute_target_tokens and req.ttft == -1:
                                req.prefix_cache_hit = req.original_input
                            req.recompute_target_tokens = 0
                        scheduled_tokens[req.id] = tokens_to_compute
                        req.chunk_len = tokens_to_compute  # Set chunk_len for add_done()
                        total_len += tokens_to_compute
                    else:
                        scheduled_tokens[req.id] = 1
                        total_len += 1

                while total_len > self.max_num_batched_tokens:
                    last_req = batch_req[-1]
                    total_len -= scheduled_tokens[last_req.id]
                    del scheduled_tokens[last_req.id]
                    batch_req = batch_req[:-1]
                    batch_len -= 1
            
            # Resume swapped decodes only after already resident work. A
            # swapped request cannot be a D2H victim for a second time.
            if self.physical_kv_accounting and self.cpu_kv_swap:
                if any(req.swap_state == 'swapped' for req in batch_req):
                    resident = [req for req in batch_req if req.swap_state != 'swapped'
                                and (not req.is_prefill() or req._prefix_locked)]
                    swapped = [req for req in batch_req if req.swap_state == 'swapped']
                    waiting = [req for req in batch_req if req.swap_state != 'swapped'
                               and req.is_prefill() and not req._prefix_locked]
                    batch_req = resident + swapped + waiting
                gen_req = [req for req in gen_req if req.swap_state != 'swapped']

            # ============ STEP 1.5: Lock prefix for scheduled requests ============
            newly_locked = set()
            for req in batch_req:
                # Fit counts existing GPU hits as zero new allocation. They
                # must not also be in evictable capacity while restoring KV.
                if req.swap_state == 'swapped' and not req._prefix_locked:
                    self.memory.match_swap_in_prefix(req)
                # if req.is_prefill() and req.num_computed_tokens == 0:
                if req.npu_last_node is not None and not req._prefix_locked:
                    self.memory.lock_prefix(req, Device.NPU)
                    req._prefix_locked = True
                    newly_locked.add(req.id)
            
            # ============ STEP 2: KV size calculation ============
            kv_size = 0
            evict_size = 0
            temp_len = batch_len
            temp_len = self._prefix_fit_length(batch_req, scheduled_tokens)
            
            # ============ STEP 3: Eviction if needed ============
            evicted_req = []
            swap_out_size = 0  # per-rank GPU->CPU bytes for swapped-out requests
            swap_out_reqs = []
            swap_in_reqs = []
            transfer_key = None
            recompute_victims = 0
            while temp_len == 0:
                # print("eviction occurs!!")
                if len(gen_req) == 0:
                    # print("gen_req length == 0 (No decode) => return None (No Batch)")
                    # No request to evict but no memory - rollback prefix cache lock
                    for req in batch_req:
                        if req.id in newly_locked and req._prefix_locked:
                            
                            self.memory.unlock_prefix(req, Device.NPU)
                            self.memory.erase_prefix_info(req)
                            req._prefix_locked = False
                    for req in batch_req:
                        self._rollback_prefix_credit(req)
                    if not self.inflight and recompute_victims == 0:
                        raise RuntimeError(
                            "KV admission cannot make progress: no decode victim or "
                            "inflight batch can release enough GPU memory for the "
                            "next prefill chunk"
                        )
                    return None
                
                victim = gen_req.pop()
                batch_req.remove(victim)
                scheduled_tokens.pop(victim.id, None)
                if self.physical_kv_accounting and self.cpu_kv_swap:
                    transfer_key = self.memory.begin_transfer_staging()
                    swapped_bytes = self.memory.swap_out(victim)
                    if not swapped_bytes and not swap_out_size:
                        self.memory.end_transfer_staging()
                        transfer_key = None
                else:
                    swapped_bytes = 0
                reclaimed = 0
                if swapped_bytes > 0:
                    victim.swap_state = 'swapping_out'
                    victim.evict = True
                    swap_out_reqs.append(victim)
                    victim.swap_out_count += 1
                    victim.swap_out_bytes += swapped_bytes * self.num_npus
                    swap_out_size += swapped_bytes
                    self.kv_offload_stats["swap_outs"] += 1
                    self.kv_offload_stats["swap_out_bytes"] += swapped_bytes * self.num_npus
                else:
                    if self.physical_kv_accounting and self.cpu_kv_swap:
                        self.kv_offload_stats["swap_fallbacks"] += 1
                    was_locked = victim._prefix_locked
                    reclaimed = self.memory.release_for_recompute(victim)
                    if reclaimed > 0 or (was_locked and not victim._prefix_locked):
                        victim.recompute_target_tokens = victim.num_computed_tokens
                        victim.num_computed_tokens = 0
                        victim.npu_cache_hit = 0
                        victim.storage_cache_hit = 0
                        victim.prefix_credit_pending = False
                        victim.pending_cpu_load_tokens = 0
                        victim.recompute_count += 1
                        self.kv_offload_stats["recompute_preemptions"] += 1
                        recompute_victims += 1
                    victim.swap_state = None
                    victim.evict = False

                if swapped_bytes > 0 or reclaimed > 0 or victim.recompute_target_tokens:
                    victim.preempt_count += 1
                    self.kv_offload_stats["preemptions"] += 1
                self.logger.info("Preemption of the request #%d", victim.id)
                batch_len = len(batch_req)
                temp_len = self._prefix_fit_length(batch_req, scheduled_tokens)

            # Unlock prefix for requests that didn't make it into the batch
            for req in batch_req[temp_len:]:
                if req.id in newly_locked and req._prefix_locked:
                    self.memory.unlock_prefix(req, Device.NPU)
                    self.memory.erase_prefix_info(req)
                    req._prefix_locked = False
                self._rollback_prefix_credit(req)

            batch_len = temp_len
            batch_req = batch_req[:batch_len]
            
            # Recompute kv_size for final batch
            kv_size = sum(self.memory.prefix_reservation_bytes(
                req, scheduled_tokens[req.id]) for req in batch_req)
            transfer_credit = (self.memory._pending_d2h_gpu_bytes.get(transfer_key, 0)
                               if transfer_key is not None else 0)
            evict_size = max(0, kv_size - self.memory.avail_size(Device.NPU) - transfer_credit)
            
            if evict_size > 0:
                self.memory.evict_prefix_cache(evict_size, Device.NPU)

            kv_size = self.memory.reserve_prefix_batch(batch_req, scheduled_tokens)

            # ============ STEP 4: Allocate memory & handle evicted requests ============
            evict_load_size = 0
            prefix_load_size = 0
            
            for req in batch_req:
                self._capture_first_schedule_state(req, current, batch_req, scheduled_tokens)
                req.recompute_prefix_credit_pending = False
                # Remove from request queue
                for i, req_ in enumerate(self.request):
                    if req_.id == req.id:
                        del self.request[i]
                        break

                if self.physical_kv_accounting:
                    if req.prefix_credit_pending:
                        self.kv_offload_stats["prefill_requested_tokens"] += req.original_input
                        self.kv_offload_stats["gpu_hit_tokens"] += req.gpu_prefix_hit_tokens
                        req.prefix_credit_pending = False
                    # CPU prefix-tier hit: loaded once, before the first chunk
                    if req.pending_cpu_load_tokens > 0:
                        load_bytes = self.memory._block_aligned_kv(req.pending_cpu_load_tokens)
                        prefix_load_size += load_bytes
                        req.cpu_prefix_hit_tokens += req.pending_cpu_load_tokens
                        req.cpu_kv_load_bytes += load_bytes * self.num_npus
                        self.kv_offload_stats["cpu_hit_tokens"] += req.pending_cpu_load_tokens
                        self.kv_offload_stats["prefix_load_bytes"] += load_bytes * self.num_npus
                        req.pending_cpu_load_tokens = 0
                    if req.evict:
                        if req.swap_state == 'swapped':
                            swap_in_bytes = self.memory.swap_in(req)
                            swap_in_reqs.append(req)
                            evict_load_size += swap_in_bytes
                            req.swap_in_bytes += swap_in_bytes * self.num_npus
                            self.kv_offload_stats["swap_ins"] += 1
                            self.kv_offload_stats["swap_in_bytes"] += swap_in_bytes * self.num_npus
                        # 'deferred' KV never left the GPU: nothing to reload
                        if req.swap_state != 'swapped':
                            req.swap_state = None
                        req.evict = False
                        self.logger.info("Resuming the request #%d", req.id)
                    continue

                # Load prefix cache from storage if needed
                if req.is_prefill() and req.storage_cache_hit > req.npu_cache_hit:
                    prefix_load_size += (req.storage_cache_hit - req.npu_cache_hit) * self.memory.get_kv(1)

                # Handle evicted requests
                if req.evict:
                    self.memory.prefix_match(req)
                    self.memory.lock_prefix(req, Device.NPU)
                    if self.prefix_storage is not None:
                        self.memory.unlock_prefix(req, Device.CPU)
                    evict_load_size += self.memory.get_evict_kv(req)
                    req.evict = False
                    self.logger.info("Loading the request #%d", req.id)

            # ============ STEP 5: Build batch with lists ============
            total_len = 0
            kv_len = 0
            num_prefill = 0
            num_decode = 0
            q_list = []
            k_list = []
            prefill_q_list = []
            prefill_k_list = []
            decode_k_list = []
            
            # Evict storage prefix cache if needed
            total_size = 0
            for req in batch_req:
                total_size += self.memory.get_total_kv(req) * self.num_npus
            for req in evicted_req:
                total_size += self.memory.get_total_kv(req) * self.num_npus
            
            if self.prefix_storage is not None and not getattr(self.memory, 'cpu_seed_only', False):
                storage_evict_size = (total_size - self.memory.avail_size(self.prefix_storage)) if total_size > self.memory.avail_size(self.prefix_storage) else 0
                if storage_evict_size > 0:
                    self.memory.evict_prefix_cache(storage_evict_size, self.prefix_storage)

            for req in batch_req:
                req.account_admission(current)
                if req.first_schedule_time_ns == -1:
                    req.first_schedule_time_ns = current
                # Update the prefix cache for incoming batch
                # NOTE: Moved to add_done() to ensure prefix cache is updated after chunk computation
                # self.memory.cache_unfinished_req(req, Device.NPU)
                # if self.prefix_storage is not None:
                #     self.memory.cache_unfinished_req(req, self.prefix_storage)

                if req.is_prefill():
                    # Use scheduled_tokens for chunk size. num_computed_tokens
                    # already includes any prefix-cache hit (memory_model.py
                    # bumps it on first prefix_match), so chunk_size is already
                    # the count of tokens actually computed this iteration —
                    # no further prefix-hit subtraction is needed downstream.
                    chunk_size = scheduled_tokens.get(req.id, req.original_input - req.num_computed_tokens)
                    if chunk_size > self.max_num_batched_tokens:
                        raise Exception("Chunk length exceeds max num batched tokens")

                    total_len += chunk_size
                    if req.is_init and req.queuing_delay == -1:
                        req.set_que_delay(current)

                    q_list.append(chunk_size)
                    num_prefill += 1
                    prefill_q_list.append(chunk_size)
                    # prefill_k_list: already computed tokens (k_cache from previous chunks)
                    prefill_k_list.append(req.num_computed_tokens)
                else:
                    # Decode: use num_computed_tokens (inevitable modification)
                    total_len += 1
                    q_list.append(1)
                    num_decode += 1
                    kv_len += req.num_computed_tokens  # inevitable modification: was req.input
                    decode_k_list.append(req.num_computed_tokens)  # inevitable modification: was req.input
                
                k_list.append(req.num_computed_tokens)  # inevitable modification: was req.input
            
            # Storage needs to hold evicted cache
            if self.prefix_storage is not None and not self.physical_kv_accounting:
                for req in evicted_req:
                    self.memory.storage_cache_evicted_req(req)

            
            # For debugging
            # self.memory.npu_prefix_cache.pretty_print()
            # self.memory.npu_prefix_cache.print_prefix_info()
            if self.physical_kv_accounting:
                # GPU prefix-cache drops are free; only swap-outs block compute.
                batch_evict = swap_out_size
                store_async = self.memory.pending_cpu_store_bytes // self.num_npus
                self.kv_offload_stats["prefix_store_bytes"] += self.memory.pending_cpu_store_bytes
                self.memory.pending_cpu_store_bytes = 0
                if evict_load_size + prefix_load_size > 0:
                    self.kv_offload_stats["h2d_transfers"] += 1
                if batch_evict > 0:
                    self.kv_offload_stats["d2h_blocking_transfers"] += 1
                if store_async > 0:
                    self.kv_offload_stats["d2h_async_transfers"] += 1
            else:
                batch_evict = evict_size if self.prefix_storage is not None else 0
                store_async = 0
            batch = Batch(self.get_batch_id(), self.model, total_len, kv_len, q_list, k_list, num_prefill, num_decode, prefill_q_list, prefill_k_list, decode_k_list, current, kv_size, batch_evict, evict_load_size + prefix_load_size, store_async)
            batch.transfer_key = self.memory.end_transfer_staging()
            batch.swap_out_reqs = swap_out_reqs
            batch.swap_in_reqs = swap_in_reqs
            batch.cpu_store_nodes = (self.memory.stage_cpu_prefix_store()
                                     if store_async > 0 else [])
            for req in swap_out_reqs:
                self.memory.protect_pending_swap_out(req)
            batch.fired.append(sys)
            batch.requests.extend(batch_req)
            self.inflight.append(batch)
            self.logger.info(
                "Scheduling new batch #%d to NPU[%d]",
                batch.batch_id,
                sys,
            )
            # print(f"[BATCH DEBUG] Batch: {len(new_batch_req)} reqs, scheduled_tokens: {scheduled_tokens}")
            batch.scheduled_tokens = scheduled_tokens
            # batch.log()
            return batch
        # Schedule already batched request
        else:
            if len(self.inflight) == 0:
                return None
            else:
                batch = None
                # find batch
                for b in self.inflight:
                    if b.batch_id == batch_id:
                        batch = b
                if batch is None or sys in batch.fired:
                    return None
                else:
                    batch.fired.append(sys)
                    self.logger.info(
                        "Scheduling existing batch #%d to NPU[%d]",
                        batch.batch_id,
                        sys,
                    )
                    return batch
        
    # pop inflight, add to done
    def add_done(
        self,
        id,
        sys,
        finish,
        gpu_compute_cycles=None,
        pp_comm_cycles=None,
    ):
        prompt_t = 0
        gen_t = 0
        end_reqs = []
        if len(self.inflight) == 0:
            return prompt_t, gen_t, end_reqs
        batch = None
        # find batch
        id -= 1
        idx = 0
        for i, b in enumerate(self.inflight):
            if b.batch_id == id:
                batch = b
                idx = i
        # no batch return
        if batch == None:
            return prompt_t, gen_t, end_reqs
        # already done
        if sys in batch.end:
            return prompt_t, gen_t, end_reqs
        else:
            if gpu_compute_cycles is not None:
                batch.gpu_compute_cycles_by_sys[sys] = gpu_compute_cycles
            if pp_comm_cycles is not None:
                batch.pp_comm_cycles_by_sys[sys] = pp_comm_cycles
            # add to done system
            batch.end.append(sys)
            # check all npus are done
            if self.pd_type != "prefill":
                if self.start_npu not in batch.end or (self.start_npu + self.num_npus - 1) not in batch.end:
                    return prompt_t, gen_t, end_reqs
            else:
                if self.start_npu not in batch.end or (self.start_npu + self.num_npus * 2 - 1) not in batch.end:
                    return prompt_t, gen_t, end_reqs
        self.logger.info(
            "Batch #%d is done",
            batch.batch_id,
        )
        batch.finish_time_ns = finish
        batch_dur = finish - batch.batch_time
        self.batch_busy_intervals_ns.append((batch.batch_time, finish))
        # Opt-in calibration trace for the BEA-inspired matching baseline.
        # Log batch composition at construction (before request state updates).
        if os.environ.get('MATCHING_TRACE_BEA') == '1':
            prefill_work = sum(q * k + q * (q + 1) // 2
                               for q, k in zip(batch.prefill_q_list, batch.prefill_k_list))
            self.logger.info(
                'MATCHING_BEA batch=%d duration_ns=%d tokens=%d decode=%d prefill=%d',
                batch.batch_id, batch_dur, batch.total_len,
                sum(batch.decode_k_list), prefill_work)


        if batch.gpu_compute_cycles_by_sys:
            batch_gpu_inference_ns = 0
            for stage in range(self.pp_size):
                stage_start = self.start_npu + stage * self.tp_size
                stage_cycles = [
                    batch.gpu_compute_cycles_by_sys.get(stage_start + rank, 0)
                    for rank in range(self.tp_size)
                ]
                batch_gpu_inference_ns += max(stage_cycles, default=0)
        else:
            # Compatibility path for direct Scheduler users that do not run
            # through Controller/ASTRA-Sim output parsing.
            batch_gpu_inference_ns = batch_dur

        batch_pp_transfer_ns = 0
        for stage in range(max(0, self.pp_size - 1)):
            sender_start = self.start_npu + stage * self.tp_size
            sender_cycles = [
                batch.pp_comm_cycles_by_sys.get(sender_start + rank, 0)
                for rank in range(self.tp_size)
            ]
            batch_pp_transfer_ns += max(sender_cycles, default=0)

        self.memory.complete_transfer_staging(getattr(batch, 'transfer_key', None))
        for req in getattr(batch, 'swap_out_reqs', []):
            self.memory.finish_swap_out(req)
            req.swap_state = 'swapped'
        for req in getattr(batch, 'swap_in_reqs', []):
            self.memory.finish_swap_in(req)
            req.swap_state = None
        if getattr(batch, 'cpu_store_nodes', None):
            self.memory.finish_cpu_prefix_store(batch.cpu_store_nodes)

        pool = []
        for req in batch.requests:
            if self.enable_prefix_caching:
                self.memory.commit_prefix_reservation(req)
            # For chunked prefill, use computed tokens to determine prefill vs decode
            # Use is_prefill() method which checks num_computed_tokens < original_input
            is_prefill_req = req.is_prefill()

            # Geographic Phase 1: attribute this batch's wall-clock duration to
            # prefill_service_ns or decode_active_ns. Discriminated by whether
            # TTFT is stamped yet (not is_prefill()) so the full-prefix-cache-hit
            # edge case still satisfies queueing_before_ttft+prefill_service==ttft.
            if req.ttft == -1:
                req.prefill_service_ns += batch_dur
                req.gpu_inference_ns += batch_gpu_inference_ns
                req.pp_transfer_ns += batch_pp_transfer_ns
            else:
                req.decode_active_ns += batch_dur

            if req.recompute_target_tokens and is_prefill_req:
                chunk_len = batch.scheduled_tokens[req.id]
                req.num_computed_tokens += chunk_len
                req.chunk_len = 0
                req.recomputed_tokens += chunk_len
                self.kv_offload_stats["recomputed_tokens"] += chunk_len
                self.memory.cache_unfinished_req(req, Device.NPU)
                if req.num_computed_tokens >= req.recompute_target_tokens:
                    req.recompute_target_tokens = 0
                    if req.ttft == -1:
                        req.prefix_cache_hit = req.original_input
                req.waiting_since_ns = finish
                pool.append(req)
                continue

            # change phase
            if is_prefill_req:
                # Get chunk_len from scheduling step
                chunk_len = req.chunk_len if req.chunk_len > 0 else (req.original_input - req.num_computed_tokens)
                if chunk_len > self.max_num_batched_tokens:
                    raise Exception("Chunk length exceeds max num batched tokens")

                # Optional matching-system diagnostic; no scheduling decisions depend on it.
                if req.ttft == -1 and os.environ.get('MATCHING_TRACE_PREFILL') == '1':
                    self.logger.info('MATCHING_PREFILL req=%d tokens=%d', req.id, chunk_len)

                # Update num_computed_tokens
                req.num_computed_tokens += chunk_len
                req.chunk_len = 0  # Reset for next step
                
                # Check if prefill is complete
                if req.num_computed_tokens >= req.original_input:
                    # Update prefix cache before clearing is_init (for stats tracking)
                    if self.enable_prefix_caching:
                        self.memory.cache_unfinished_req(req, Device.NPU)
                        if self.prefix_storage is not None:
                            self.memory.cache_unfinished_req(req, self.prefix_storage)
                    req.is_init = False
                    # Include prefix cache hit tokens in prompt throughput
                    prompt_t += chunk_len + req.prefix_cache_hit
                    req.set_ttft(finish)
                    
                    if self.pd_type == "prefill":
                        # Prefill instance: send to decode instance
                        self.logger.info("Request #%d is prefill done", req.id)
                        self.logger.info("Request #%d is sent to decode instance", req.id)
                        # req.num_computed_tokens += 1  # First decode token was generated
                        
                        # remove kv cache here
                        if self.enable_prefix_caching:
                            self.memory.unlock_prefix(req, Device.NPU)
                        else:
                            kv_size = self.memory.get_evict_kv(req)
                            self.memory.free(kv_size, Device.NPU)

                        end_reqs.append(req)
                        continue
                    else:
                        # Non-PD: prefill complete, first output token generated
                        # The last prefill token passing through lm_head generates the first output
                        gen_t += 1
                        # req.num_computed_tokens += 1  # Count the first generated token
                        # req.set_ttft(finish)
                        # pool.append(req)
                        # continue
                else:
                    # Prefill not complete, return to pool for next chunk
                    prompt_t += chunk_len
                    # pool.append(req)
                    # continue
            else:
                # Decode phase
                if req.is_init:
                    # Full prefix cache hit: all input tokens were cached, so the
                    # request never entered the prefill-complete path where is_init
                    # is cleared. Lock the prefix node (was skipped because
                    # is_prefill() returned False during scheduling), count prefix
                    # stats once, then clear is_init.
                    if self.enable_prefix_caching:
                        if req.npu_last_node is not None and not req._prefix_locked:
                            self.memory.lock_prefix(req, Device.NPU)
                            req._prefix_locked = True
                        self.memory.cache_unfinished_req(req, Device.NPU)
                        if self.prefix_storage is not None:
                            self.memory.cache_unfinished_req(req, self.prefix_storage)
                    req.is_init = False
                    req.set_ttft(finish)
                    # Full prefix hit: count all cached tokens as prompt throughput
                    prompt_t += req.prefix_cache_hit
                gen_t += 1
                req.add_itl(finish)
                req.num_computed_tokens += 1

            # Update computed tokens for decode
            # req.num_computed_tokens += 1

            # check done
            if req.output <= req.num_computed_tokens + 1:
                # print("Request #{} is done".format(req.id))
                self.logger.info("Request #%d is done", req.id)
                # remove kv cache here
                if self.enable_prefix_caching:
                    self.memory.cache_finished_req(req, Device.NPU) # insert happens here
                    if self.prefix_storage is not None:
                        self.memory.cache_finished_req(req, Device.CPU)
                else:
                    kv_size = self.memory.get_evict_kv(req)
                    self.memory.free(kv_size, Device.NPU)
                req.add_latency(finish)
                self.done.append(req)
                end_reqs.append(req)

            # return to pool
            else:
                # print("Request #{} is not finished => go to pool".format(req.id))
                # Update prefix cache after chunk completion (moved from schedule_with_prefix())
                if self.enable_prefix_caching:
                    self.memory.cache_unfinished_req(req, Device.NPU)
                    if self.prefix_storage is not None:
                        self.memory.cache_unfinished_req(req, self.prefix_storage)
                # Geographic Phase 1: re-arm the queueing timer -- this request
                # is waiting again until its next schedule() admission (captures
                # chunked-prefill inter-chunk waits and decode re-waits).
                req.waiting_since_ns = finish
                pool.append(req)
        # return to request pool, both are already sorted with arrival_time
        if self.prioritize_prefill:
            self.request = self._merge_by_arrival_id(pool, self.request)
        else:
            self.request = pool + self.request
        del self.inflight[idx]
        del batch

        return prompt_t, gen_t, end_reqs
    

    ##### Helper Functions ######
    # get new batch id
    def get_batch_id(self):
        self.batch_ids += 1
        return self.batch_ids

    # add a request
    def add_request(self, req, is_init=True, geo=None, failover=None):
        new_req = Request(*(req), is_init=is_init, geo=geo, failover=failover)
        new_req.scheduler_admission_time_ns = new_req.arrival
        new_req.scheduler_waiting_reqs_at_admission = len(self.request)
        new_req.scheduler_running_reqs_at_admission = sum(
            len(batch.requests) for batch in self.inflight
        )
        new_req.scheduler_running_decode_reqs_at_admission = sum(
            1 for batch in self.inflight for candidate in batch.requests
            if not candidate.is_prefill()
        )
        new_req.scheduler_token_budget_at_admission = self.max_num_batched_tokens

        inflight_prefill_tokens = 0
        inflight_decode_tokens = 0
        for batch in self.inflight:
            scheduled_tokens = batch.scheduled_tokens or {}
            for candidate in batch.requests:
                tokens = scheduled_tokens.get(candidate.id, candidate.chunk_len)
                if candidate.is_prefill():
                    inflight_prefill_tokens += max(0, int(tokens))
                else:
                    inflight_decode_tokens += max(1, int(tokens))
        new_req.scheduler_inflight_prefill_tokens_at_admission = inflight_prefill_tokens
        new_req.scheduler_inflight_decode_tokens_at_admission = inflight_decode_tokens
        new_req.scheduler_available_token_budget_at_admission = max(
            0,
            self.max_num_batched_tokens
            - inflight_prefill_tokens
            - inflight_decode_tokens,
        )

        new_key = (new_req.arrival, new_req.id)
        new_req.scheduler_prefill_tokens_ahead_at_admission = sum(
            max(0, candidate.original_input - candidate.num_computed_tokens)
            for candidate in self.request
            if (candidate.arrival, candidate.id) <= new_key and candidate.is_prefill()
        )
        # Maintain arrival-time sort order (required by schedule_base/schedule_with_prefix)
        bisect.insort(self.request, new_req, key=lambda r: (r.arrival, r.id))
        return
    
    # add decode request to decode instance from prefill instnace
    def add_decode(self, req):
        req.instance_id = self.instance_id
        self.request.append(req)
        if self.enable_prefix_caching:
            self.memory.prefix_match(req)
            kv_size = self.memory.get_evict_kv(req)
            evict_size = max(0, kv_size - self.memory.avail_size(Device.NPU))
            if evict_size > 0:
                self.memory.evict_prefix_cache(evict_size, Device.NPU)
            self.memory.cache_unfinished_req(req, Device.NPU)
        else:
            kv_size = self.memory.get_total_kv(req)
            self.memory.allocate(kv_size, Device.NPU)
    
    # get first request's arrival time
    def get_first_arrival_time(self):
        return self.first_arrival_time if self.first_arrival_time != 0 else 1 # need to add event handler at first
    
    # merge requests in the request pool, ensuring they are sorted by arrival time
    def _merge_by_arrival_id(self, left, right):
        if not left:  
            return right
        if not right: 
            return left

        # Fast path: if ranges don't overlap, just concatenate
        if (left[-1].arrival, left[-1].id) <= (right[0].arrival, right[0].id):
            return left + right
        if (right[-1].arrival, right[-1].id) <= (left[0].arrival, left[0].id):
            return right + left

        # General merge
        i = j = 0
        out = []
        while i < len(left) and j < len(right):
            li, rj = left[i], right[j]
            if (li.arrival, li.id) <= (rj.arrival, rj.id):
                out.append(li); i += 1
            else:
                out.append(rj); j += 1
        if i < len(left):  
            out.extend(left[i:])
        if j < len(right): 
            out.extend(right[j:])
        return out
    
    # print total system request metrics (TTFT, TPOT, ITL)
    def print_result(self):
        # Extract ttft, tpot, and itl values from the completed requests
        ttft_values = [req.ttft for req in self.done]
        tpot_values = [req.tpot for req in self.done]
        itl_values = [itl for req in self.done for itl in req.itl]

        def _render(title: str, values, num_space=0):
            print_rule(f"[sim.tagline]{title}[/]")
            if not values:
                print_markup(f"No {title.split()[0]} data available")
                return
            mean = np.mean(values) / 1_000_000
            median = np.median(values) / 1_000_000
            p99 = np.percentile(values, 99) / 1_000_000
            label = title.split()[-1] if title != "Time to First Token" else "TTFT"
            # Map to the metric short-name used in the detail rows.
            short = {
                "Time to First Token": "TTFT",
                "Time per Output Token (excl. 1st token)": "TPOT",
                "Inter-token Latency": "ITL",
                "End-to-End TTFT": "E2E-TTFT",
                "Queueing Before TTFT": "QUEUE-TTFT",
                "Prefill Service": "PREFILL",
                "Decode After TTFT": "DECODE",
            }[title]
            spacing = " " * num_space
            print_markup(f"Mean {short} (ms){spacing}:                                                     {mean:.2f}")
            print_markup(f"Median {short} (ms){spacing}:                                                   {median:.2f}")
            print_markup(f"P99 {short} (ms){spacing}:                                                      {p99:.2f}")

        _render("Time to First Token", ttft_values)
        _render("Time per Output Token (excl. 1st token)", tpot_values)
        _render("Inter-token Latency", itl_values, num_space=1)

        # --- Geographic Phase 1 (no-ops / "no data" for non-geographic workloads) ---
        e2e_ttft_values = [req.e2e_ttft_ns for req in self.done if req.e2e_ttft_ns >= 0]
        queueing_values = [req.queueing_before_ttft_ns for req in self.done if req.e2e_ttft_ns >= 0]
        prefill_values = [req.prefill_service_ns for req in self.done if req.e2e_ttft_ns >= 0]
        decode_values = [req.decode_after_ttft_ns for req in self.done if req.e2e_ttft_ns >= 0]
        _render("End-to-End TTFT", e2e_ttft_values)
        _render("Queueing Before TTFT", queueing_values, num_space=0)
        _render("Prefill Service", prefill_values, num_space=2)
        _render("Decode After TTFT", decode_values, num_space=1)

    # print each request results
    def print_request_result(self):
        # sort in id order
        self.done.sort(key=lambda x : x.id)
        for i in self.done:
            print(i)
        return

    # check all the request is done
    def is_request_empty(self):
        if len(self.request) == 0 and len(self.inflight) == 0:
            return True
        else:
            return False
        
    # save requests information to an output file
    def save_output(self, output_file, is_append=False):
        if not os.path.isabs(output_file):
            output_file = f'../{output_file}'
        output_dir = os.path.dirname(output_file)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        mode = 'a' if is_append else 'w'
        with open(output_file, mode=mode, newline='') as file:
            # Initialize the CSV writer
            writer = csv.writer(file)
            
            # Write the column headers
            if not is_append:
                writer.writerow(['instance id', 'request id', 'model', 'input', 'output',
                                'arrival', 'end_time', 'latency',
                                'queuing_delay', 'TTFT', 'TPOT', 'ITL',
                                # --- Geographic Phase 1 (blank/-1 for non-geographic workloads) ---
                                'user_id', 'gpu_id',
                                'user_x_m', 'user_y_m', 'gpu_x_m', 'gpu_y_m', 'distance_m',
                                'network_throughput_mbps', 'request_payload_bytes', 'first_token_payload_bytes',
                                'uplink_distance_latency_ns', 'uplink_serialization_latency_ns', 'uplink_latency_ns',
                                'downlink_distance_latency_ns', 'downlink_serialization_latency_ns', 'downlink_latency_ns',
                                'communication_latency_ns',
                                'request_send_time_ns', 'gpu_arrival_time_ns', 'first_schedule_time_ns',
                                'first_token_ready_time_ns', 'first_token_received_time_ns', 'request_end_time_ns',
                                'queueing_before_ttft_ns', 'prefill_service_ns',
                                'gpu_inference_ns', 'pp_transfer_ns',
                                'simulator_ttft_ns', 'e2e_ttft_ns',
                                'decode_queueing_ns', 'decode_active_ns', 'decode_after_ttft_ns',
                                'request_completion_latency_ns',
                                'ttft_bottleneck', 'total_latency_bottleneck',
                                'communication_ratio', 'queueing_ratio', 'prefill_ratio', 'decode_ratio',
                                # >>> SPEC: redirect-on-capacity routing — base column list ended at
                                # 'decode_ratio' above. 0/blank for every policy except
                                # NEAREST_REJECT/NEAREST_MIGRATE/NEAREST_MIGRATE_KV.
                                'nearest_gpu_id', 'rerouted', 'reject_penalty_ns', 'migration_latency_ns',
                                'redirect_capacity_reason',
                                'capacity_running_reqs', 'capacity_max_num_seqs',
                                'capacity_required_kv_bytes', 'capacity_free_npu_bytes',
                                'capacity_projected_active_kv_bytes',
                                'capacity_kv_budget_bytes', 'capacity_available_kv_bytes',
                                'router_capacity_wait_start_ns', 'router_decision_time_ns',
                                'router_capacity_wait_ns', 'router_candidate_gpu_count',
                                'router_capacity_retry_count',
                                'router_initial_instance_id',
                                'router_initial_waiting_reqs', 'router_initial_running_reqs',
                                'router_initial_max_num_seqs',
                                'router_initial_required_kv_bytes', 'router_initial_free_npu_bytes',
                                'router_initial_projected_active_kv_bytes',
                                'router_initial_kv_budget_bytes', 'router_initial_available_kv_bytes',
                                'router_initial_capacity_pressure', 'router_initial_slot_pressure',
                                'router_initial_admissible', 'router_initial_candidate_count',
                                'router_initial_admissible_candidate_count',
                                'router_initial_total_waiting_reqs',
                                'router_initial_max_waiting_reqs',
                                'router_initial_total_running_reqs',
                                'router_initial_max_running_reqs',
                                'router_initial_min_available_kv_bytes',
                                'router_initial_max_available_kv_bytes',
                                'router_initial_min_capacity_pressure',
                                'router_initial_max_capacity_pressure',
                                'router_initial_target_instance_id',
                                'router_initial_target_waiting_reqs',
                                'router_initial_target_running_reqs',
                                'router_initial_target_max_num_seqs',
                                'router_initial_target_required_kv_bytes',
                                'router_initial_target_free_npu_bytes',
                                'router_initial_target_projected_active_kv_bytes',
                                'router_initial_target_kv_budget_bytes',
                                'router_initial_target_available_kv_bytes',
                                'router_initial_target_capacity_pressure',
                                'router_initial_target_slot_pressure',
                                'router_initial_target_admissible',
                                'router_decision_instance_id',
                                'router_decision_waiting_reqs', 'router_decision_running_reqs',
                                'router_decision_max_num_seqs',
                                'router_decision_required_kv_bytes', 'router_decision_free_npu_bytes',
                                'router_decision_projected_active_kv_bytes',
                                'router_decision_kv_budget_bytes', 'router_decision_available_kv_bytes',
                                'router_decision_capacity_pressure', 'router_decision_slot_pressure',
                                'router_decision_admissible',
                                'router_first_block_reason', 'router_first_block_instance_id',
                                'adaptive_selected_route',
                                'adaptive_predicted_local_ttft_ns',
                                'adaptive_predicted_cold_ttft_ns',
                                'adaptive_predicted_kv_ttft_ns',
                                'adaptive_predicted_selected_ttft_ns',
                                'adaptive_target_reserved_kv_bytes',
                                'adaptive_target_reserved_prefill_tokens',
                                'oneshot_selected_route', 'oneshot_decision_reason',
                                'oneshot_decision_time_ns', 'oneshot_predicted_local_wait_ns',
                                'oneshot_predicted_local_ttft_ns',
                                'oneshot_predicted_redirect_ttft_ns',
                                'oneshot_redirect_margin_ns', 'oneshot_max_local_wait_ns',
                                'oneshot_target_admissible',
                                'oneshot_target_reservation_enabled',
                                'oneshot_prediction_model',
                                'oneshot_formula_local_route_probability',
                                'oneshot_formula_local_route_positive_ms',
                                'oneshot_formula_local_route_ms',
                                'oneshot_formula_local_scheduler_ms',
                                'oneshot_formula_local_compute_ms',
                                'oneshot_formula_redirect_route_probability',
                                'oneshot_formula_redirect_route_positive_ms',
                                'oneshot_formula_redirect_route_ms',
                                'oneshot_formula_redirect_scheduler_ms',
                                'oneshot_formula_redirect_compute_ms',
                                'scheduler_admission_time_ns',
                                'scheduler_waiting_reqs_at_admission',
                                'scheduler_running_reqs_at_admission',
                                'scheduler_running_decode_reqs_at_admission',
                                'scheduler_token_budget_at_admission',
                                'scheduler_inflight_prefill_tokens_at_admission',
                                'scheduler_inflight_decode_tokens_at_admission',
                                'scheduler_available_token_budget_at_admission',
                                'scheduler_prefill_tokens_ahead_at_admission',
                                'scheduler_waiting_reqs_at_first_schedule',
                                'scheduler_running_reqs_at_first_schedule',
                                'scheduler_running_decode_reqs_at_first_schedule',
                                'scheduler_token_budget_at_first_schedule',
                                'scheduler_scheduled_prefill_tokens',
                                'scheduler_scheduled_decode_tokens',
                                'scheduler_batch_num_seqs',
                                'scheduler_prefill_tokens_ahead',
                                # <<< SPEC: redirect-on-capacity routing
                                # --- User mobility (separate from the kv_migration_*/
                                # redirect_capacity_reason/rerouted load-balancing fields
                                # below; see experiments/2026-08-29-user-mobility) ---
                                'mobility_action', 'mobility_source_instance',
                                'mobility_target_instance', 'mobility_kv_migration_ns',
                                'mobility_request_forward_ns',
                                # --- KV-cache failover / migration (separate, pre-existing feature) ---
                                'failover_mode', 'failed_instance_id', 'failover_target_instance_id',
                                'reuse_prefix_toks', 'kv_migration_tokens', 'kv_migration_bytes',
                                'kv_migration_latency_ns', 'kv_migration_distance_latency_ns',
                                'kv_migration_serialization_latency_ns',
                                'kv_migration_bandwidth_gbps', 'kv_migration_distance_m',
                                # --- Scheduler-hide KV migration overlap (Method A) ---
                                'kv_ready_time_ns', 'kv_migration_effective_latency_ns',
                                'kv_migration_speculative_hidden_ns',
                                # --- Speculative KV pre-transfer (Method B) ---
                                'speculative_kv_target_instance_id', 'speculative_kv_pin_time_ns',
                                'speculative_kv_elapsed_ns', 'speculative_kv_wasted',
                                'speculative_kv_wasted_ns',
                                # --- Proactive KV pre-warm (Method C) ---
                                'proactive_kv_prewarm_hit', 'proactive_kv_prewarm_hit_tokens',
                                'proactive_kv_prewarm_seeded_tokens', 'proactive_kv_prewarm_wasted',
                                'proactive_kv_prewarm_pin_applied',
                                # --- CPU KV offload (populated with --kv-transfer-accounting physical) ---
                                'gpu_prefix_hit_tokens', 'cpu_prefix_hit_tokens', 'cpu_kv_load_bytes',
                                'preempt_count', 'swap_out_count', 'swap_out_bytes', 'swap_in_bytes',
                                'recompute_count', 'recomputed_tokens'])

            # Write each request's information
            for req in self.done:
                writer.writerow([
                    req.instance_id,
                    req.id,
                    req.model,
                    req.input,
                    req.output - req.input,
                    req.arrival,
                    req.end_time,
                    req.latency,
                    req.queuing_delay,
                    req.ttft,
                    req.tpot,
                    req.itl,
                    # --- Geographic Phase 1 ---
                    req.user_id if req.user_id is not None else '',
                    req.gpu_id if req.gpu_id is not None else '',
                    req.user_x_m if req.user_x_m is not None else '',
                    req.user_y_m if req.user_y_m is not None else '',
                    req.gpu_x_m if req.gpu_x_m is not None else '',
                    req.gpu_y_m if req.gpu_y_m is not None else '',
                    req.distance_m if req.distance_m is not None else '',
                    req.network_throughput_mbps if req.network_throughput_mbps is not None else '',
                    req.request_payload_bytes if req.request_payload_bytes is not None else '',
                    req.first_token_payload_bytes if req.first_token_payload_bytes is not None else '',
                    req.uplink_distance_latency_ns,
                    req.uplink_serialization_latency_ns,
                    req.uplink_latency_ns,
                    req.downlink_distance_latency_ns,
                    req.downlink_serialization_latency_ns,
                    req.downlink_latency_ns,
                    req.communication_latency_ns,
                    req.request_send_time_ns if req.request_send_time_ns is not None else -1,
                    req.arrival,  # gpu_arrival_time_ns == req.arrival under the geographic workload format
                    req.first_schedule_time_ns,
                    req.first_token_ready_time_ns,
                    req.first_token_received_time_ns,
                    req.request_end_time_ns,
                    req.queueing_before_ttft_ns,
                    req.prefill_service_ns,
                    req.gpu_inference_ns,
                    req.pp_transfer_ns,
                    req.ttft,  # simulator_ttft_ns == existing ttft (GPU-arrival to first-token-ready)
                    req.e2e_ttft_ns,
                    req.decode_queueing_ns,
                    req.decode_active_ns,
                    req.decode_after_ttft_ns,
                    req.request_completion_latency_ns,
                    req.ttft_bottleneck if req.ttft_bottleneck is not None else '',
                    req.total_latency_bottleneck if req.total_latency_bottleneck is not None else '',
                    req.communication_ratio,
                    req.queueing_ratio,
                    req.prefill_ratio,
                    req.decode_ratio,
                    # >>> SPEC: redirect-on-capacity routing (base row ended at req.decode_ratio above)
                    req.nearest_gpu_id if req.nearest_gpu_id is not None else '',
                    req.rerouted,
                    req.reject_penalty_ns,
                    req.migration_latency_ns,
                    req.redirect_capacity_reason,
                    req.capacity_running_reqs,
                    req.capacity_max_num_seqs,
                    req.capacity_required_kv_bytes,
                    req.capacity_free_npu_bytes,
                    req.capacity_projected_active_kv_bytes,
                    req.capacity_kv_budget_bytes,
                    req.capacity_available_kv_bytes,
                    req.router_capacity_wait_start_ns,
                    req.router_decision_time_ns,
                    req.router_capacity_wait_ns,
                    req.router_candidate_gpu_count,
                    req.router_capacity_retry_count,
                    req.router_initial_instance_id,
                    req.router_initial_waiting_reqs,
                    req.router_initial_running_reqs,
                    req.router_initial_max_num_seqs,
                    req.router_initial_required_kv_bytes,
                    req.router_initial_free_npu_bytes,
                    req.router_initial_projected_active_kv_bytes,
                    req.router_initial_kv_budget_bytes,
                    req.router_initial_available_kv_bytes,
                    req.router_initial_capacity_pressure,
                    req.router_initial_slot_pressure,
                    req.router_initial_admissible,
                    req.router_initial_candidate_count,
                    req.router_initial_admissible_candidate_count,
                    req.router_initial_total_waiting_reqs,
                    req.router_initial_max_waiting_reqs,
                    req.router_initial_total_running_reqs,
                    req.router_initial_max_running_reqs,
                    req.router_initial_min_available_kv_bytes,
                    req.router_initial_max_available_kv_bytes,
                    req.router_initial_min_capacity_pressure,
                    req.router_initial_max_capacity_pressure,
                    req.router_initial_target_instance_id,
                    req.router_initial_target_waiting_reqs,
                    req.router_initial_target_running_reqs,
                    req.router_initial_target_max_num_seqs,
                    req.router_initial_target_required_kv_bytes,
                    req.router_initial_target_free_npu_bytes,
                    req.router_initial_target_projected_active_kv_bytes,
                    req.router_initial_target_kv_budget_bytes,
                    req.router_initial_target_available_kv_bytes,
                    req.router_initial_target_capacity_pressure,
                    req.router_initial_target_slot_pressure,
                    req.router_initial_target_admissible,
                    req.router_decision_instance_id,
                    req.router_decision_waiting_reqs,
                    req.router_decision_running_reqs,
                    req.router_decision_max_num_seqs,
                    req.router_decision_required_kv_bytes,
                    req.router_decision_free_npu_bytes,
                    req.router_decision_projected_active_kv_bytes,
                    req.router_decision_kv_budget_bytes,
                    req.router_decision_available_kv_bytes,
                    req.router_decision_capacity_pressure,
                    req.router_decision_slot_pressure,
                    req.router_decision_admissible,
                    req.router_first_block_reason,
                    req.router_first_block_instance_id,
                    req.adaptive_selected_route,
                    req.adaptive_predicted_local_ttft_ns,
                    req.adaptive_predicted_cold_ttft_ns,
                    req.adaptive_predicted_kv_ttft_ns,
                    req.adaptive_predicted_selected_ttft_ns,
                    req.adaptive_target_reserved_kv_bytes,
                    req.adaptive_target_reserved_prefill_tokens,
                    req.oneshot_selected_route,
                    req.oneshot_decision_reason,
                    req.oneshot_decision_time_ns,
                    req.oneshot_predicted_local_wait_ns,
                    req.oneshot_predicted_local_ttft_ns,
                    req.oneshot_predicted_redirect_ttft_ns,
                    req.oneshot_redirect_margin_ns,
                    req.oneshot_max_local_wait_ns,
                    req.oneshot_target_admissible,
                    req.oneshot_target_reservation_enabled,
                    req.oneshot_prediction_model,
                    req.oneshot_formula_local_route_probability,
                    req.oneshot_formula_local_route_positive_ms,
                    req.oneshot_formula_local_route_ms,
                    req.oneshot_formula_local_scheduler_ms,
                    req.oneshot_formula_local_compute_ms,
                    req.oneshot_formula_redirect_route_probability,
                    req.oneshot_formula_redirect_route_positive_ms,
                    req.oneshot_formula_redirect_route_ms,
                    req.oneshot_formula_redirect_scheduler_ms,
                    req.oneshot_formula_redirect_compute_ms,
                    req.scheduler_admission_time_ns,
                    req.scheduler_waiting_reqs_at_admission,
                    req.scheduler_running_reqs_at_admission,
                    req.scheduler_running_decode_reqs_at_admission,
                    req.scheduler_token_budget_at_admission,
                    req.scheduler_inflight_prefill_tokens_at_admission,
                    req.scheduler_inflight_decode_tokens_at_admission,
                    req.scheduler_available_token_budget_at_admission,
                    req.scheduler_prefill_tokens_ahead_at_admission,
                    req.scheduler_waiting_reqs_at_first_schedule,
                    req.scheduler_running_reqs_at_first_schedule,
                    req.scheduler_running_decode_reqs_at_first_schedule,
                    req.scheduler_token_budget_at_first_schedule,
                    req.scheduler_scheduled_prefill_tokens,
                    req.scheduler_scheduled_decode_tokens,
                    req.scheduler_batch_num_seqs,
                    req.scheduler_prefill_tokens_ahead,
                    # <<< SPEC: redirect-on-capacity routing
                    req.mobility_action,
                    req.mobility_source_instance,
                    req.mobility_target_instance,
                    req.mobility_kv_migration_ns,
                    req.mobility_request_forward_ns,
                    req.failover_mode,
                    req.failed_instance_id,
                    req.failover_target_instance_id,
                    req.reuse_prefix_toks,
                    req.kv_migration_tokens,
                    req.kv_migration_bytes,
                    req.kv_migration_latency_ns,
                    req.kv_migration_distance_latency_ns,
                    req.kv_migration_serialization_latency_ns,
                    req.kv_migration_bandwidth_gbps,
                    req.kv_migration_distance_m,
                    req.kv_ready_time_ns,
                    req.kv_migration_effective_latency_ns,
                    req.kv_migration_speculative_hidden_ns,
                    req.speculative_kv_target_instance_id,
                    req.speculative_kv_pin_time_ns,
                    req.speculative_kv_elapsed_ns,
                    req.speculative_kv_wasted,
                    req.speculative_kv_wasted_ns,
                    req.proactive_kv_prewarm_hit,
                    req.proactive_kv_prewarm_hit_tokens,
                    req.proactive_kv_prewarm_seeded_tokens,
                    req.proactive_kv_prewarm_wasted,
                    req.proactive_kv_prewarm_pin_applied,
                    req.gpu_prefix_hit_tokens,
                    req.cpu_prefix_hit_tokens,
                    req.cpu_kv_load_bytes,
                    req.preempt_count,
                    req.swap_out_count,
                    req.swap_out_bytes,
                    req.swap_in_bytes,
                    req.recompute_count,
                    req.recomputed_tokens,
                ])


def main():
    pass

if __name__ == "__main__":
    main()
