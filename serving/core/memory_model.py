import os, threading, json
from .utils import get_config
from .radix_tree import *
import logging
from enum import Enum

GB_TO_BYTE = 1024 * 1024 * 1024
MB_TO_BYTE = 1024 * 1024
KB_TO_BYTE = 1024

class Device(Enum):
    NPU = 1
    CPU = 2
    CXL = 3

class MemoryModel():
    def __init__(self, model, instance_id, node_id, num_npus, tp_size, npu_mem, cpu_mem, block_size, fp, enable_prefix_caching, enable_prefix_sharing, prefix_pool, prefix_storage, cxl_mem=0, ep_size=1, pp_size=1, kv_cache_dtype='auto', physical_kv_accounting=False, cpu_prefix_tier=False):
        self.model = model
        self.node_id = node_id
        self.instance_id = instance_id
        self.num_npus = num_npus
        self.tp_size = tp_size
        self.pp_size = pp_size
        self.ep_size = ep_size
        # Memory capacities are byte counts throughout the model. Cluster
        # configs may specify fractional GiB values (for example, after
        # reserving part of VRAM for a colocated workload), so round once at
        # the boundary instead of letting floats leak into trace sizes.
        self.npu_mem = round(npu_mem * GB_TO_BYTE) # GB -> Byte
        self.cpu_mem = round(cpu_mem * GB_TO_BYTE) # GB -> Byte
        self.cxl_mem = round(cxl_mem * GB_TO_BYTE)
        self.block_size = block_size
        self.fp = fp // 8 # bit -> byte of floating point
        self.kv_fp = 1 if kv_cache_dtype == 'fp8' else self.fp  # KV cache bytes per element
        self.enable_prefix_caching = enable_prefix_caching
        self.enable_prefix_sharing = enable_prefix_sharing
        self.prefix_storage = prefix_storage
        # physical_kv_accounting: only bytes that really cross NVLink-C2C are
        # charged (see Scheduler); cpu_prefix_tier: per-instance write-through
        # CPU prefix tier whose GPU->CPU copies are charged asynchronously.
        self.physical_kv_accounting = physical_kv_accounting
        self.cpu_prefix_tier = cpu_prefix_tier
        self.cpu_seed_only = False  # read-only warm-prefix bank, opt-in by Router
        self.pending_cpu_store_bytes = 0   # full-cluster bytes awaiting a GPU->CPU copy
        self._suppress_cpu_store_charge = False
        self.stats = {
            "npu_evicted_tokens": 0,
            "npu_evict_calls": 0,
            "cpu_evicted_tokens": 0,
            "cpu_tier_store_bytes": 0,
            "cpu_tier_seeded_tokens": 0,
            "cpu_tier_seed_skipped": 0,
            "peak_npu_used_bytes": 0,
            "peak_cpu_used_bytes": 0,
        }

        self.config = get_config(model)
        self.n_embd = self.config['hidden_size']
        self.n_layer = self.config['num_hidden_layers']
        self.n_head = self.config['num_attention_heads']
        self.head_dim = self.config.get('head_dim', self.n_embd // self.n_head)
        self.kv_head = self.config.get("num_key_value_heads", self.n_head)  # fallback to n_head if not defined
        self.q_dim = self.n_head * self.head_dim       # total Q projection output dim
        self.kv_dim = self.kv_head * self.head_dim     # total KV projection output dim
        self.vocab_size = self.config['vocab_size']
        # Accept either the Mistral-style ``num_local_experts`` or the
        # HF/Qwen-style ``num_experts`` key — profiler configs track
        # upstream HF naming which varies per family.
        self.is_moe = 'num_local_experts' in self.config or 'num_experts' in self.config

        self.logger = get_logger(self.__class__, node_id=node_id, instance_id=instance_id)

        # Memory model
        self.weight = self.get_weight() # assume weight is loaded
        self.npu_used = self.weight
        self.cpu_used = 0
        if self.weight > self.npu_mem:
            raise RuntimeError(f"[MemoryModel] [node={self.node_id},inst={self.instance_id}]: Model size {self.weight*self.num_npus//GB_TO_BYTE}GB exceeds total NPU memory {self.npu_mem*self.num_npus//GB_TO_BYTE}GB")

        # The router's capacity signature reads this even without prefix caching.
        self.mem_for_kv = self.npu_mem - self.weight
        if enable_prefix_caching:
            one_token_kv_size = self.get_kv(1)
            self.npu_prefix_cache = RadixCache(device='NPU', 
                                               node_id=self.node_id,
                                               instance_id=self.instance_id,
                                               page_size=self.block_size,
                                               capacity=self.mem_for_kv,
                                               kv_size=one_token_kv_size,
                                               enable_kv_cache_events=True,
                                                )
            if prefix_storage is not None:
                if enable_prefix_sharing and prefix_pool is not None:
                    self.second_tier_prefix_cache = prefix_pool
                else:
                    prefix_cache_capacity = 0
                    if prefix_storage == Device.CPU:
                        device = "CPU"
                        prefix_cache_capacity = self.cpu_mem
                    elif prefix_storage == Device.CXL:
                        device = "CXL"
                        prefix_cache_capacity = self.cxl_mem
                    else:
                        raise RuntimeError(f"[MemoryModel] [node_id={self.node_id},inst={self.instance_id}]: Device {prefix_storage} is currently not supported as a second tier prefix cache storage")
                    # print("[instance {}] prefix_cache_capacity : {}".format(instance_id, prefix_cache_capacity // GB_TO_BYTE))
                    self.second_tier_prefix_cache = RadixCache(device=device, 
                                                    node_id=self.node_id,
                                                    instance_id=self.instance_id,
                                                    page_size=1,
                                                    capacity=prefix_cache_capacity,
                                                    kv_size=(one_token_kv_size * self.num_npus),
                                                    enable_kv_cache_events=True,
                                                    )
                
        # Hash id -> token length for corresponding prefix cache block
        self._npu_cache_hashtolen = {}
        self._cpu_cache_hashtolen = {}
        self._bytes_per_token = self.get_kv(1)  # bytes per token for kv cache
        # Per-rank GPU pages outside the shared radix tree. Pending pages are
        # reserved at admission; private pages belong to a running request.
        self._pending_kv_bytes = {}
        self._private_kv_bytes = {}
        # A transfer batch may reuse GPU pages only after its D2H node has
        # completed. Keep the old pages charged and track the new reservation
        # separately until the whole batch completes.
        self._active_transfer_key = None
        self._next_transfer_key = 0
        self._pending_d2h_gpu_bytes = {}
        self._conditional_kv_bytes = {}
        self._pending_h2d_cpu_bytes = {}
        self._pending_d2h_prefix_nodes = {}
        self._pending_cpu_store_nodes = []
        self._inflight_cpu_store_nodes = []

    def _resident_prefix_bytes(self, req):
        tokens = (req.input_hash_ids or []) + (req.output_hash_ids or [])
        computed = min(req.num_computed_tokens, len(tokens))
        return self.get_kv(self.npu_prefix_cache.peek_prefix_length(tokens[:computed]))

    def trace_request_ownership(self, req, stage):
        """Optionally capture ownership stages for one request."""
        trace_path = os.environ.get("KV_OWNER_TRACE_PATH")
        trace_id = os.environ.get("KV_OWNER_TRACE_REQUEST_ID")
        if not trace_path or trace_id is None or req.id != int(trace_id):
            return
        row = {
            "stage": stage, "request_id": req.id,
            "computed_tokens": req.num_computed_tokens,
            "tree_bytes": self.get_kv(self.npu_prefix_cache.total_size()),
            "resident_prefix_bytes": self._resident_prefix_bytes(req),
            "private_bytes": self._private_kv_bytes.get(req.id, 0),
            "inflight_bytes": self._pending_kv_bytes.get(req.id, 0),
            "pending_d2h_bytes": sum(self._pending_d2h_gpu_bytes.values()),
            "conditional_bytes": sum(self._conditional_kv_bytes.values()),
            "pending_h2d_cpu_bytes": self._pending_h2d_cpu_bytes.get(req.id, 0),
            "npu_used": self.npu_used, "cpu_used": self.cpu_used,
            "swapped_cpu_bytes": req.swapped_cpu_bytes,
        }
        with open(trace_path, "a") as stream:
            stream.write(json.dumps(row) + "\n")

    def prefix_reservation_bytes(self, req, scheduled_tokens):
        """Additional per-rank pages needed before the next batch can run."""
        # Decode allocates KV for the next generated token. Its scheduler-side
        # page calculation uses computed + 1 (rather than scheduled_tokens,
        # which is zero for some swap-in batches); keep the physical reservation
        # in sync so a partial tail page is not left unowned.
        target_tokens = req.num_computed_tokens + max(1, scheduled_tokens)
        target = self._block_aligned_kv(target_tokens)
        resident = self._resident_prefix_bytes(req)
        owned = self._private_kv_bytes.get(req.id, 0)
        pending = self._pending_kv_bytes.get(req.id, 0)
        return max(0, target - resident - owned - pending)

    def reserve_prefix_batch(self, requests, scheduled_tokens):
        """Atomically charge pages for all admitted requests."""
        for req in requests:
            self.trace_request_ownership(req, "reservation_before")
        needs = {req.id: self.prefix_reservation_bytes(
            req, scheduled_tokens[req.id]) for req in requests}
        total = sum(needs.values())
        for req in requests:
            if req.id in self._pending_kv_bytes:
                raise RuntimeError(f"Request {req.id} already has an inflight KV reservation")
        if self._active_transfer_key is not None:
            key = self._active_transfer_key
            physical = min(total, max(0, self.npu_mem - self.npu_used))
            conditional = total - physical
            if conditional > self._pending_d2h_gpu_bytes.get(key, 0):
                raise RuntimeError(
                    f"KV batch needs {conditional} conditional GPU bytes but "
                    f"only {self._pending_d2h_gpu_bytes.get(key, 0)} are held for D2H"
                )
            self.allocate(physical, Device.NPU)
            self._conditional_kv_bytes[key] = conditional
        else:
            # The scheduler's fit check may include evictable radix pages.
            # Eviction can remove a request's own previously resident prefix.
            # Recompute the reservation after each eviction so those pages are
            # charged to the active request instead of disappearing from its
            # ownership ledger.
            while True:
                needs = {req.id: self.prefix_reservation_bytes(
                    req, scheduled_tokens[req.id]) for req in requests}
                total = sum(needs.values())
                shortfall = max(0, total - self.avail_size(Device.NPU))
                if not shortfall:
                    break
                evictable = (self.evictable_size(Device.NPU)
                             if self.enable_prefix_caching else 0)
                if evictable < shortfall:
                    raise RuntimeError(
                        f"KV reservation needs {total} bytes with {self.avail_size(Device.NPU)} "
                        f"free and {evictable} evictable; refusing over-admission"
                    )
                self.evict_prefix_cache(shortfall, Device.NPU)
            self.allocate(total, Device.NPU)
        for req in requests:
            self._pending_kv_bytes[req.id] = needs[req.id]
            self.trace_request_ownership(req, "reservation_after")
        return total

    def commit_prefix_reservation(self, req):
        """Move an inflight reservation to request-owned pages."""
        if req.id not in self._pending_kv_bytes:
            raise RuntimeError(f"Request {req.id} has no inflight KV reservation")
        amount = self._pending_kv_bytes.pop(req.id)
        self._private_kv_bytes[req.id] = self._private_kv_bytes.get(req.id, 0) + amount
        self.trace_request_ownership(req, "commit_after")

    def rollback_prefix_reservation(self, req):
        amount = self._pending_kv_bytes.pop(req.id, 0)
        if amount:
            self.free(amount, Device.NPU)

    def _release_private_kv(self, req, amount=None):
        owned = self._private_kv_bytes.get(req.id, 0)
        released = owned if amount is None else min(owned, amount)
        remaining = owned - released
        if remaining:
            self._private_kv_bytes[req.id] = remaining
        else:
            self._private_kv_bytes.pop(req.id, None)
        if released:
            self.free(released, Device.NPU)
        return released

    def reconcile_prefix_ownership(self, req, finished=False):
        """Release private copies once the tree owns their complete pages."""
        if finished:
            self._release_private_kv(req)
            return
        desired = max(0, self._block_aligned_kv(req.num_computed_tokens)
                      - self._resident_prefix_bytes(req))
        owned = self._private_kv_bytes.get(req.id, 0)
        if owned < desired:
            raise RuntimeError(
                f"Request {req.id} is missing {desired - owned} GPU KV bytes "
                f"(computed={req.num_computed_tokens}, resident={self._resident_prefix_bytes(req)}, "
                f"owned={owned}, pending={self._pending_kv_bytes.get(req.id, 0)}, "
                f"npu_hit={req.npu_cache_hit}, locked={req._prefix_locked}, "
                f"evicted={req.evict}, swap_state={req.swap_state})"
            )
        self._release_private_kv(req, owned - desired)

    def kv_ownership_bytes(self):
        """Per-rank physical KV bytes by unique owner."""
        if not self.enable_prefix_caching:
            return {"tree": 0, "private": 0, "inflight": 0}
        return {
            "tree": self.get_kv(self.npu_prefix_cache.total_size()),
            "private": sum(self._private_kv_bytes.values()),
            "inflight": sum(self._pending_kv_bytes.values()),
        }

    def pending_transfer_ownership_bytes(self):
        return {
            "pending_d2h_gpu": sum(self._pending_d2h_gpu_bytes.values()),
            "conditional_inflight_gpu": sum(self._conditional_kv_bytes.values()),
            "pending_h2d_cpu": sum(self._pending_h2d_cpu_bytes.values()),
        }

    def assert_kv_ownership(self):
        if not self.enable_prefix_caching:
            return
        ownership = self.kv_ownership_bytes()
        pending = self.pending_transfer_ownership_bytes()
        owned = (sum(ownership.values()) + pending["pending_d2h_gpu"] -
                 pending["conditional_inflight_gpu"])
        actual = self.npu_used - self.weight
        if owned != actual or not 0 <= actual <= self.mem_for_kv:
            raise RuntimeError(
                f"NPU KV ownership mismatch: tree/private/inflight={ownership}, "
                f"pending_transfer={pending}, "
                f"allocated={actual}, capacity={self.mem_for_kv}"
            )

    def begin_transfer_staging(self):
        if self._active_transfer_key is not None:
            return self._active_transfer_key
        key = self._next_transfer_key
        self._next_transfer_key += 1
        self._active_transfer_key = key
        self._pending_d2h_gpu_bytes[key] = 0
        return key

    def end_transfer_staging(self):
        key = self._active_transfer_key
        self._active_transfer_key = None
        if key is not None and not self._pending_d2h_gpu_bytes.get(key, 0):
            self._pending_d2h_gpu_bytes.pop(key, None)
            self._conditional_kv_bytes.pop(key, None)
        return key

    def complete_transfer_staging(self, key):
        if key is None:
            return
        held = self._pending_d2h_gpu_bytes.pop(key, 0)
        conditional = self._conditional_kv_bytes.pop(key, 0)
        if held:
            self.free(held, Device.NPU)
        if conditional:
            self.allocate(conditional, Device.NPU)

    def finish_swap_in(self, req):
        pending = self._pending_h2d_cpu_bytes.pop(req.id, 0)
        if pending:
            self.free(pending, Device.CPU)
            req.swapped_cpu_bytes = 0

    def protect_pending_swap_out(self, req):
        """Pin surviving source pages until the D2H transfer completes."""
        tokens = (req.input_hash_ids + req.output_hash_ids)[:req.num_computed_tokens]
        result = self.npu_prefix_cache.match_prefix(tokens)
        node = result.last_device_node
        if node is not None and result.hit_length:
            self.npu_prefix_cache.inc_lock_ref(node)
            self._pending_d2h_prefix_nodes[req.id] = node

    def finish_swap_out(self, req):
        node = self._pending_d2h_prefix_nodes.pop(req.id, None)
        if node is not None:
            self.npu_prefix_cache.dec_lock_ref(node)

    def stage_cpu_prefix_store(self):
        nodes = self._pending_cpu_store_nodes
        self._pending_cpu_store_nodes = []
        self._inflight_cpu_store_nodes.extend(nodes)
        return nodes

    def finish_cpu_prefix_store(self, nodes):
        for node in nodes:
            self.second_tier_prefix_cache.dec_lock_ref(node)
            self._inflight_cpu_store_nodes.remove(node)

    def _protect_new_cpu_prefix_store(self, req, before_bytes):
        if not (self.physical_kv_accounting and self.cpu_prefix_tier):
            return
        if self.pending_cpu_store_bytes <= before_bytes:
            return
        tokens = (req.input_hash_ids + req.output_hash_ids)[:req.num_computed_tokens]
        result = self.second_tier_prefix_cache.match_prefix(tokens)
        if result.last_device_node is not None and result.hit_length:
            node = result.last_device_node
            self.second_tier_prefix_cache.inc_lock_ref(node)
            self._pending_cpu_store_nodes.append(node)

    def get_weight(self):
        """Per-GPU model weight in bytes.

        Conservative upper bound across PP ranks: assumes a single rank
        holds embedding + final_layernorm + lm_head along with its share
        of transformer blocks (n_layer // pp_size). In real PP these
        non-block weights live on the first/last rank only, so middle
        ranks are lighter — but using the heaviest-rank value here keeps
        the `weight > npu_mem` check safe.
        """
        tp = self.tp_size
        pp = max(self.pp_size, 1)
        ep = self.ep_size
        fp = self.fp
        weight = 0

        _, embedding, _ = calculate_sizes(self.model, 'embedding', 1, parallel=tp, fp=fp)
        weight += embedding
        weight += self._get_weight_per_block(tp, ep, fp) * (self.n_layer // pp)
        _, ln_f, _ = calculate_sizes(self.model, 'final_layernorm', 1, parallel=tp, fp=fp)
        weight += ln_f
        _, lm_head, _ = calculate_sizes(self.model, 'lm_head', 1, parallel=tp, fp=fp)
        weight += lm_head

        self.logger.info(
            "NPU: model weight %dMB loaded",
            weight * tp // MB_TO_BYTE,
        )
        return weight

    def _get_weight_per_block(self, tp, ep, fp):
        """Per-block weight: dense layers use TP, MoE experts use EP."""
        block_weight = 0
        _, ln_w, _ = calculate_sizes(self.model, 'layernorm', 1, parallel=tp, fp=fp)
        block_weight += ln_w  # input layernorm
        _, qkv_w, _ = calculate_sizes(self.model, 'qkv_proj', 1, parallel=tp, fp=fp)
        block_weight += qkv_w
        _, o_w, _ = calculate_sizes(self.model, 'o_proj', 1, parallel=tp, fp=fp)
        block_weight += o_w
        block_weight += ln_w  # post layernorm (same weight size)
        if self.is_moe:
            _, moe_w, _ = calculate_sizes(self.model, 'moe', 1, parallel=ep, fp=fp)
            block_weight += moe_w
        else:
            _, ffn1_w, _ = calculate_sizes(self.model, 'gate_up_proj', 1, parallel=tp, fp=fp)
            block_weight += ffn1_w
            _, ffn2_w, _ = calculate_sizes(self.model, 'down_proj', 1, parallel=tp, fp=fp)
            block_weight += ffn2_w
        return block_weight

    def get_kv(self, seq):
        # shape of kv cache
        # (kv_head, batch_size, n_embd//n_head, seq_len) per layer
        # return batch_size = 1 to caclulate max batch_size in scheduler

        # K & V multiply 2
        return 2 * self.kv_dim * seq * self.n_layer * self.kv_fp // self.num_npus

    def seed_local_cpu_prefix(self, token_ids, prefix_len):
        """Supply an oracle precomputed prefix in CPU RAM, never in GPU VRAM.

        Like the existing local GPU seed, preparation is outside the measured
        request. Unlike that seed, H2D is charged by the ordinary scheduler.
        This read-only bank never evicts or writes back: fail explicitly if the
        supplied corpus does not fit rather than inventing missing KV.
        """
        if not self.cpu_seed_only or not self.cpu_prefix_tier:
            raise RuntimeError('CPU seed requires the read-only CPU prefix bank')
        prefix_len = min(max(0, int(prefix_len)), len(token_ids or []))
        prefix_len = prefix_len // self.block_size * self.block_size
        if not prefix_len:
            return 0
        resident = self.second_tier_prefix_cache.peek_prefix_length(token_ids[:prefix_len])
        need = self.get_kv(prefix_len - resident) * self.num_npus
        if need > self.avail_size(Device.CPU):
            raise RuntimeError('Precomputed CPU prefix bank exceeds configured CPU capacity')
        self._suppress_cpu_store_charge = True
        try:
            self.second_tier_prefix_cache.insert(token_ids[:prefix_len])
            self.apply_kv_cache_events()
        finally:
            self._suppress_cpu_store_charge = False
        self.stats['cpu_tier_seeded_tokens'] += prefix_len - resident
        return prefix_len

    def seed_migrated_prefix(self, token_ids, prefix_len, mark_speculative=False, safe_admission=False):
        """Install a migrated prefix in this instance's NPU prefix cache.

        This models KV-cache migration at block granularity. The simulator
        stores prefix-cache metadata rather than real KV tensors, so migration
        means pre-populating the destination radix tree and charging the caller
        for the corresponding KV bytes on the inter-GPU link.

        mark_speculative (default False, preserves existing callers exactly):
        set True for a proactive/unconfirmed pre-warm (see
        Router.maybe_proactive_kv_prewarm) where no real request has claimed
        this content yet. RadixCache.evict() is a pure LRU over
        TreeNode.last_access_time, and _insert_helper stamps that to "now"
        for every node it touches -- so a just-seeded speculative node would
        otherwise look like the most-recently-used content and be evicted
        LAST, the opposite of what we want. Backdating it here makes it
        evict-first among leaves instead, without touching radix_tree.py's
        eviction algorithm at all. If a real request later actually hits
        this content (match_prefix), last_access_time gets naturally
        refreshed to "now" by that lookup, so genuinely-used content reverts
        to normal LRU behavior from that point on -- only content that's
        never actually claimed stays evict-first.
        """
        if not self.enable_prefix_caching:
            raise RuntimeError("KV migration requires prefix caching on the target instance")
        if token_ids is None:
            token_ids = []
        prefix_len = min(int(prefix_len), len(token_ids))
        if prefix_len <= 0:
            return 0

        if self.block_size > 1:
            prefix_len = prefix_len // self.block_size * self.block_size
        if prefix_len <= 0:
            return 0

        resident = self.npu_prefix_cache.peek_prefix_length(token_ids[:prefix_len])
        need = self.get_kv(prefix_len - resident)
        if need > self.avail_size(Device.NPU):
            self.evict_prefix_cache(need - self.avail_size(Device.NPU), Device.NPU)
        if safe_admission:
            # Recheck in case an eviction removed part of the seeded prefix.
            while True:
                resident = self.npu_prefix_cache.peek_prefix_length(token_ids[:prefix_len])
                need = self.get_kv(prefix_len - resident)
                shortfall = need - self.avail_size(Device.NPU)
                if shortfall <= 0:
                    break
                if shortfall > self.evictable_size(Device.NPU):
                    raise RuntimeError('Warm prefix cannot fit after safe admission')
                before = self.avail_size(Device.NPU)
                self.evict_prefix_cache(shortfall, Device.NPU)
                if self.avail_size(Device.NPU) <= before:
                    raise RuntimeError('Warm prefix eviction made no progress')
        if need > self.avail_size(Device.NPU):
            raise RuntimeError(
                f"[MemoryModel] [node={self.node_id},inst={self.instance_id}]: "
                f"not enough NPU memory to seed migrated KV prefix of {prefix_len} tokens"
            )

        self.npu_prefix_cache.insert(token_ids[:prefix_len])
        self.apply_kv_cache_events()
        if self.cpu_prefix_tier:
            # A pre-placed prefix was computed before the trace window, so a
            # write-through tier already holds a copy; mirroring it is free.
            cpu_need = self.get_kv(prefix_len) * self.num_npus
            if cpu_need > self.avail_size(Device.CPU):
                self.evict_prefix_cache(cpu_need - self.avail_size(Device.CPU), Device.CPU)
            if cpu_need <= self.avail_size(Device.CPU):
                self._suppress_cpu_store_charge = True
                self.second_tier_prefix_cache.insert(token_ids[:prefix_len])
                self.apply_kv_cache_events()
                self._suppress_cpu_store_charge = False
                self.stats["cpu_tier_seeded_tokens"] += prefix_len
            else:
                self.stats["cpu_tier_seed_skipped"] += 1
        if mark_speculative:
            result = self.npu_prefix_cache.match_prefix(token_ids[:prefix_len])
            if result.last_device_node is not None:
                result.last_device_node.last_access_time = 0.0
        return prefix_len
    
    # get the total size of current kv cache for the request
    # used when adding prefilled request to decode instance.
    def get_total_kv(self, req):
        # ceil division: (n + block_size - 1) // block_size
        num_blocks = (req.num_computed_tokens + self.block_size - 1) // self.block_size
        return self.get_kv(num_blocks * self.block_size)

    # get size of kv block that should be 'added'. including new init requests
    # also checks evicted request and include its kv cache
    # scheduled_tokens: dict mapping request id to number of tokens scheduled this step
    # 
    # vLLM-style cumulative allocation:
    #   blocks_after = ceil((computed + scheduled) / block_size)
    #   blocks_before = ceil(computed / block_size) if computed > 0 else 0
    #   new_blocks = blocks_after - blocks_before
    def get_block_kv(self, batch_req, batch_len, scheduled_tokens=None):
        # print("[get_block_kv] current batch_req length : {}".format(batch_len))
        block_kv_size = 0
        for i in range(batch_len):
            req = batch_req[i]
            if self.physical_kv_accounting:
                # GPU blocks that a CPU->GPU load will fill this step.
                if req.swap_state == 'swapped':
                    block_kv_size += self._block_aligned_kv(req.num_computed_tokens)
                elif req.pending_cpu_load_tokens > 0:
                    block_kv_size += self._block_aligned_kv(req.pending_cpu_load_tokens)
            if req.evict or req.is_prefill():
                # Prefill and reloaded decode requests may allocate newly
                # computed blocks. Existing evicted KV is reloaded separately
                # by Scheduler.load_size.
                hit = req.npu_cache_hit if self.enable_prefix_caching else 0
                
                if scheduled_tokens and req.id in scheduled_tokens:
                    tokens_this_step = scheduled_tokens[req.id]
                else:
                    raise RuntimeError("[MemoryModel] [node_id={self.node_id},inst={self.instance_id}]: scheduled_tokens cannot be None")
                
                # vLLM-style cumulative block allocation
                computed_before = req.num_computed_tokens
                
                total_after = computed_before + tokens_this_step
                
                # Calculate blocks needed (cumulative)
                blocks_after = (total_after + self.block_size - 1) // self.block_size
                blocks_before = (computed_before + self.block_size - 1) // self.block_size if computed_before > 0 else 0
                
                
                new_blocks = max(0, blocks_after - blocks_before)
                block_kv_size += self.get_kv(new_blocks * self.block_size)
                # print("[DEBUG] hit : {} | tokens_this_step : {} | computed_before : {} | total_after : {} | new_blocks : {} | block_kv_size : {}".format(
                #     hit, tokens_this_step, computed_before, total_after, new_blocks, block_kv_size
                # ))
            else:
                # Decode: use num_computed_tokens (or input for backwards compat)
                computed = req.num_computed_tokens
                num_before = (computed + self.block_size - 1) // self.block_size if computed > 0 else 0
                num_after = (computed + 1 + self.block_size - 1) // self.block_size
                if num_after > num_before: # difference of the block is maximum one block
                    block_kv_size += self.get_kv(self.block_size)
        return block_kv_size
    
    def _block_aligned_kv(self, tokens):
        num_blocks = (tokens + self.block_size - 1) // self.block_size
        return self.get_kv(num_blocks * self.block_size)

    def release_for_recompute(self, req):
        """Make a waiting request's private and exclusive tree pages reclaimable.

        Return the per-rank bytes newly free or evictable. Shared tree pages
        remain protected by their other owners. A zero-byte release may still
        remove one lock, allowing a later owner release to reclaim the page.
        """
        if self._pending_kv_bytes.get(req.id, 0):
            raise RuntimeError(f"Cannot preempt inflight request {req.id}")
        private = self._private_kv_bytes.get(req.id, 0)
        before_evictable = self.evictable_size(Device.NPU)
        node = req.npu_last_node if req._prefix_locked else None
        if node is not None:
            self.npu_prefix_cache.dec_lock_ref(node)
        newly_evictable = self.evictable_size(Device.NPU) - before_evictable
        if private + newly_evictable <= 0 and node is None:
            return 0
        self._release_private_kv(req)
        req.npu_last_node = None
        req._prefix_locked = False
        return private + newly_evictable

    def match_recompute_prefix(self, req):
        """Credit resident GPU pages from the already generated context."""
        tokens = (req.input_hash_ids or []) + (req.output_hash_ids or [])
        target = min(req.recompute_target_tokens, len(tokens))
        result = self.npu_prefix_cache.match_prefix(tokens[:target])
        req.num_computed_tokens = result.hit_length
        req.npu_last_node = result.last_device_node
        req.recompute_prefix_credit_pending = result.hit_length > 0
        return result.hit_length

    # -------------------- Running-request swap (physical accounting) --------------------

    def swap_out(self, req):
        """Copy a preempted request's KV to Grace memory and release its GPU blocks.

        Returns the per-rank bytes written GPU->CPU, or 0 when the CPU pool
        cannot hold the KV even after evicting unlocked CPU prefix-tier
        entries (the caller then keeps the KV resident on the GPU).
        """
        if req.swap_state in ('swapped', 'swapping_out') or req.swapped_cpu_bytes:
            raise RuntimeError(f"Request {req.id} already has a CPU swap allocation")
        full_bytes = self._block_aligned_kv(req.num_computed_tokens) * self.num_npus
        if self.cpu_prefix_tier and full_bytes > self.avail_size(Device.CPU):
            self.evict_prefix_cache(full_bytes - self.avail_size(Device.CPU), Device.CPU)
        if self.cpu_mem - self.cpu_used < full_bytes:
            return 0
        self.allocate(full_bytes, Device.CPU)
        req.swapped_cpu_bytes = full_bytes
        self._release_private_kv(req)
        # Unlocking turns the request's GPU blocks into reclaimable cache: the
        # batch-fit check counts them as usable and LRU eviction reuses them.
        if req.npu_last_node is not None and req._prefix_locked:
            self.npu_prefix_cache.dec_lock_ref(req.npu_last_node)
        req.npu_last_node = None
        req._prefix_locked = False
        return full_bytes // self.num_npus

    def match_swap_in_prefix(self, req):
        """Match surviving GPU pages before the scheduler locks and fits them."""
        tokens = (req.input_hash_ids + req.output_hash_ids)[:req.num_computed_tokens]
        result = self.npu_prefix_cache.match_prefix(tokens)
        req.npu_last_node = result.last_device_node
        return result.hit_length

    def swap_in(self, req):
        """Re-attach a swapped request. Returns per-rank CPU->GPU bytes.

        Blocks that survived on the GPU are re-locked and not reloaded.
        """
        self.trace_request_ownership(req, "swap_in_before")
        # The scheduler pins the surviving prefix before its fit check.
        # Direct callers may still use swap_in without that preparation.
        if not req._prefix_locked:
            self.match_swap_in_prefix(req)
            self.lock_prefix(req, Device.NPU)
            req._prefix_locked = True
        tokens = (req.input_hash_ids + req.output_hash_ids)[:req.num_computed_tokens]
        resident = self.npu_prefix_cache.peek_prefix_length(tokens)
        self._pending_h2d_cpu_bytes[req.id] = req.swapped_cpu_bytes
        self.trace_request_ownership(req, "swap_in_after")
        return self._block_aligned_kv(max(0, req.num_computed_tokens - resident))

    # get size of kv cache that should be evicted
    def get_evict_kv(self, req):
        evict_size = 0
        # Use num_computed_tokens if available, fallback to input for backwards compat
        computed = req.num_computed_tokens
        hit = req.npu_cache_hit if self.enable_prefix_caching else 0
        needed = max(0, computed - hit)
        # ceil division: (needed + block_size - 1) // block_size
        num_blocks = (needed + self.block_size - 1) // self.block_size
        evict_size += self.get_kv(num_blocks * self.block_size)
        return evict_size

    def free_weight(self):
        if self.npu_used - self.weight < 0:
            raise RuntimeError(
                f"[MemoryModel] [node={self.node_id}, inst={self.instance_id}] NPU: tried to free model weight {self.weight / MB_TO_BYTE:.2f}MB "
                f"but only {self.npu_used / MB_TO_BYTE:.2f}MB is used."
            )
        self.logger.info(
            "NPU: used: %.2fMB remove: %.2fMB after: %.2fMB",
            self.npu_used / MB_TO_BYTE,
            self.weight / MB_TO_BYTE,
            (self.npu_used - self.weight) / MB_TO_BYTE,
        )
        self.npu_used -= self.weight

    def is_free(self):
        is_free = self.npu_used == 0 and self.cpu_used == 0
        if not is_free:
            self.logger.error(
                "Memory leak detected: NPU used: %.2fMB, CPU used: %.2fMB",
                self.node_id,
                self.instance_id,
                self.npu_used / MB_TO_BYTE,
                self.cpu_used / MB_TO_BYTE,
            )
        return

    # -------------------- Memory Management --------------------
    
    def allocate(self, size, device):
        if device == Device.NPU:
            if self.npu_used + size > self.npu_mem:
                raise RuntimeError(
                    f"[MemoryModel] [node_id={self.node_id},inst={self.instance_id}] NPU: tried to load {size / MB_TO_BYTE:.2f}MB but only {(self.npu_mem - self.npu_used) / MB_TO_BYTE:.2f}MB is available."
                )
            self.logger.info(
                "NPU: used: %.2fMB load: %.2fMB after: %.2fMB",
                self.npu_used / MB_TO_BYTE,
                size / MB_TO_BYTE,
                (self.npu_used + size) / MB_TO_BYTE,
            )
            self.npu_used += size
            if self.npu_used > self.stats["peak_npu_used_bytes"]:
                self.stats["peak_npu_used_bytes"] = self.npu_used
        elif device == Device.CPU:
            if self.prefix_storage == Device.CPU and self.enable_prefix_sharing:
                self.second_tier_prefix_cache.allocate(size)
            else:
                if self.cpu_used + size > self.cpu_mem:
                    raise RuntimeError(
                        f"[MemoryModel] [node_id={self.node_id},inst={self.instance_id}] CPU: tried to load {size / MB_TO_BYTE:.2f}MB "
                        f"but only {(self.cpu_mem - self.cpu_used) / MB_TO_BYTE:.2f}MB is available."
                    )
                self.logger.info(
                    "CPU: used: %.2fMB load: %.2fMB after: %.2fMB",
                    self.cpu_used / MB_TO_BYTE,
                    size / MB_TO_BYTE,
                    (self.cpu_used + size) / MB_TO_BYTE,
                )
                self.cpu_used += size
                if self.cpu_used > self.stats["peak_cpu_used_bytes"]:
                    self.stats["peak_cpu_used_bytes"] = self.cpu_used
        elif device == Device.CXL:
            self.second_tier_prefix_cache.allocate(size)
        else:
            raise RuntimeError(f"[MemoryModel] [node_id={self.node_id},inst={self.instance_id}] Trying to allocate KV cache in unsupported device {device}")
    
    def free(self, size, device):
        if device == Device.NPU:
            if self._active_transfer_key is not None and size:
                key = self._active_transfer_key
                self._pending_d2h_gpu_bytes[key] += size
                return
            if self.npu_used - size < self.weight:
                raise RuntimeError(
                    f"[MemoryModel] [node_id={self.node_id},inst={self.instance_id}] NPU: tried to free {size / MB_TO_BYTE:.2f}MB but only {(self.npu_used - self.weight) / MB_TO_BYTE:.2f}MB is used."
                )
            self.logger.info(
                "NPU: used: %.2fMB remove: %.2fMB after: %.2fMB",
                self.npu_used / MB_TO_BYTE,
                size / MB_TO_BYTE,
                (self.npu_used - size) / MB_TO_BYTE,
            )
            self.npu_used -= size

        elif device == Device.CPU:
            if self.prefix_storage == Device.CPU and self.enable_prefix_sharing:
                self.second_tier_prefix_cache.free(size)
            else:
                if self.cpu_used - size < 0:
                    raise RuntimeError(
                        f"[MemoryModel] [node_id={self.node_id},inst={self.instance_id}] CPU: tried to free {size / MB_TO_BYTE:.2f}MB "
                        f"but only {self.cpu_used / MB_TO_BYTE:.2f}MB is used."
                    )
                self.logger.info(
                    "CPU: used: %.2fMB remove: %.2fMB after: %.2fMB",
                    self.cpu_used / MB_TO_BYTE,
                    size / MB_TO_BYTE,
                    (self.cpu_used - size) / MB_TO_BYTE,
                )
                self.cpu_used -= size
        elif device == Device.CXL:
            self.second_tier_prefix_cache.free(size)
        else:
            raise RuntimeError(f"[MemoryModel] [node_id={self.node_id},inst={self.instance_id}] Trying to free KV cache in unsupported device {device}")
    
    def is_avail(self, size, device):
        if device == Device.NPU:
            if self.npu_mem - self.npu_used >= size:
                return True
            else:
                return False 
        elif device == Device.CPU:
            if self.enable_prefix_sharing:
                return self.second_tier_prefix_cache.is_avail(size)
            else:
                if self.cpu_mem - self.cpu_used >= size:
                    return True
                else:
                    return False 
        elif device == Device.CXL:
            return self.second_tier_prefix_cache.is_avail(size)
        else:
            raise RuntimeError(f"[MemoryModel] [node_id={self.node_id},inst={self.instance_id}] Trying to check available size of unsupported device {device}")
    
    def need_size(self, size, device):
        if device == Device.NPU:
            needed = (size - (self.npu_mem - self.npu_used))
            if needed > 0:
                return needed
            else:
                return 0
        elif device == Device.CPU:
            if self.enable_prefix_sharing:
                return self.second_tier_prefix_cache.need_size(size)
            else:
                needed = (size - (self.cpu_mem - self.cpu_used))
                if needed > 0:
                    return needed
                else:
                    return 0
        elif device == Device.CXL:
            return self.second_tier_prefix_cache.need_size(size)
        else:
            raise RuntimeError(f"[MemoryModel] [node_id={self.node_id},inst={self.instance_id}] Trying to check available size of unsupported device {device}")

    def avail_size(self, device):
        if not self.enable_prefix_caching:
            return 0
        
        if device == Device.NPU:
            return max(self.npu_mem - self.npu_used, 0)
        elif device == Device.CPU or device == Device.CXL:
            if self.physical_kv_accounting and device == Device.CPU and not self.enable_prefix_sharing:
                # Prefix-tier blocks and swapped-out KV share one Grace pool.
                return max(self.cpu_mem - self.cpu_used, 0)
            return self.second_tier_prefix_cache.avail_size()
        else:
            raise RuntimeError(f"[MemoryModel] [node_id={self.node_id},inst={self.instance_id}] Trying to get available size of prefix cache in unsupported device {device}")
    
    # -------------------- Prefix Cache Management --------------------

    def storage_cache_evicted_req(self, req):
        if self.enable_prefix_caching:
            new_last_node = self.second_tier_prefix_cache.cache_unfinished_req(req, update=False) # do not update hit counts
            # should lock evicted kv cache in cpu
            self.second_tier_prefix_cache.inc_lock_ref(new_last_node)
            req.cpu_last_node = new_last_node
            self.apply_kv_cache_events()

    def evictable_size(self, device):
        if not self.enable_prefix_caching:
            return 0
        
        if device == Device.NPU:
            return self.npu_prefix_cache.evictable_size() * self._bytes_per_token
        elif device == Device.CPU or device == Device.CXL:
            return self.second_tier_prefix_cache.evictable_size() * self.second_tier_prefix_cache.kv_size
        else:
            raise RuntimeError(f"[MemoryModel] [node_id={self.node_id},inst={self.instance_id}] Trying to get evictable size of prefix cache in unsupported device {device}")


    def lock_prefix(self, req, device): 
        # Increment lock ref count on req.npu_last_node (set by prefix_match)
        if not self.enable_prefix_caching:
            return
        
        if device == Device.NPU and req.npu_last_node is not None:
            node = req.npu_last_node
            # print(f"[LOCK] req={req.id} lock_prefix node_id={node.id} lock_ref_BEFORE={node.lock_ref}")
            self.npu_prefix_cache.inc_lock_ref(req.npu_last_node)
            # print(f"[LOCK] req={req.id} lock_prefix node_id={node.id} lock_ref_AFTER={node.lock_ref}")
        elif (device == Device.CPU or device == Device.CXL) and req.cpu_last_node is not None:
            self.second_tier_prefix_cache.inc_lock_ref(req.cpu_last_node)
        else:
            raise RuntimeError(f"[MemoryModel] [node_id={self.node_id},inst={self.instance_id}] Trying to lock prefix cache in unsupported device {device}")
    
    def unlock_prefix(self, req, device):
        # Decrement lock ref count on req.npu_last_node (set by prefix_match)
        if not self.enable_prefix_caching:
            return
        
        if device == Device.NPU and req.npu_last_node is not None:
            node = req.npu_last_node
            # print(f"[UNLOCK] req={req.id} unlock_prefix node_id={node.id} lock_ref_BEFORE={node.lock_ref}")
            self.npu_prefix_cache.dec_lock_ref(req.npu_last_node)
            # print(f"[UNLOCK] req={req.id} unlock_prefix node_id={node.id} lock_ref_AFTER={node.lock_ref}")
            req.npu_last_node = None
            req._prefix_locked = False
        elif device == Device.CPU and req.cpu_last_node is not None:
            self.second_tier_prefix_cache.dec_lock_ref(req.cpu_last_node)
            req.cpu_last_node = None
        else:
            raise RuntimeError(f"[MemoryModel] [node_id={self.node_id},inst={self.instance_id}] Trying to unlock prefix cache in unsupported device {device}")
    
    def cache_unfinished_req(self, req, device):
        # Get new_last_node via cache_unfinished_req (replaces last node)
        # Decrement old node's lock ref count, increment new node's lock ref count
        if not self.enable_prefix_caching:
            return
        if self.cpu_seed_only and device == Device.CPU:
            return
        before_cpu_store = self.pending_cpu_store_bytes
        
        if device == Device.NPU:
            new_last_node = self.npu_prefix_cache.cache_unfinished_req(req)
            
            old_node = req.npu_last_node
            # print(f"[CACHE_UNFINISHED] req={req.id} old_node_id={old_node.id if old_node else None}(lock_ref={old_node.lock_ref if old_node else 'N/A'}) -> new_node_id={new_last_node.id}(lock_ref={new_last_node.lock_ref})")
            if old_node is not None and req._prefix_locked:
                self.npu_prefix_cache.dec_lock_ref(old_node)
            self.npu_prefix_cache.inc_lock_ref(new_last_node)
            # print(f"[CACHE_UNFINISHED] req={req.id} AFTER: old_node_id={old_node.id}(lock_ref={old_node.lock_ref}) new_node_id={new_last_node.id}(lock_ref={new_last_node.lock_ref})")
            req.npu_last_node = new_last_node
            req._prefix_locked = True
            if self.logger.isEnabledFor(logging.DEBUG):
                # print(f"cache_unfinished_req of req {req.id}")
                # print(f"===============NPU PREFIX CAHCE of Instance[{self.instance_id}]=================")
                self.npu_prefix_cache.pretty_print()
        elif device == Device.CPU or device == Device.CXL:
            self.second_tier_prefix_cache.cache_unfinished_req(req)
            if self.logger.isEnabledFor(logging.DEBUG):
                # print(f"cache_unfinished_req of req {req.id}")
                # print(f"===============AFTER INSERT: {self.second_tier_prefix_cache.device} PREFIX CAHCE at pid={os.getpid()} tid={threading.get_ident()} pool_id={id(self.second_tier_prefix_cache)}, size={self.second_tier_prefix_cache.total_size()}=================")
                self.second_tier_prefix_cache.pretty_print()
        else:
            raise RuntimeError(f"[MemoryModel] [node_id={self.node_id},inst={self.instance_id}] Trying to cache prefix cache of unfinished request to unsupported device {device}")
        
        self.apply_kv_cache_events(owner=req if device == Device.NPU else None)
        if device == Device.NPU:
            self.trace_request_ownership(req, "prefix_transfer_after")
        if device == Device.CPU:
            self._protect_new_cpu_prefix_store(req, before_cpu_store)
        if device == Device.NPU and not (req.is_init and not req.is_prefill()):
            self.reconcile_prefix_ownership(req)

    def cache_finished_req(self, req, device):
        if not self.enable_prefix_caching:
            return
        if self.cpu_seed_only and device == Device.CPU:
            return
        before_cpu_store = self.pending_cpu_store_bytes
        
        if device == Device.NPU:
            self.npu_prefix_cache.cache_finished_req(req)
            # Only dec_lock_ref if the request was locked
            node = req.npu_last_node
            if not req._prefix_locked:
                # Never locked → skip dec
                pass
                # print(f"[CACHE_FINISHED] req={req.id} node_id={node.id if node else None} lock_ref={node.lock_ref if node else 'N/A'} (SKIPPED dec - not locked)")
            else:
                # print(f"[CACHE_FINISHED] req={req.id} node_id={node.id if node else None} lock_ref_BEFORE={node.lock_ref if node else 'N/A'}")
                if node is not None:
                    self.npu_prefix_cache.dec_lock_ref(node)
                    req.npu_last_node = None
                req._prefix_locked = False
            # node = req.npu_last_node
            # print(f"[CACHE_FINISHED] req={req.id} node_id={node.id if node else None} lock_ref_BEFORE={node.lock_ref if node else 'N/A'}")
            # self.npu_prefix_cache.dec_lock_ref(req.npu_last_node)
                # print(f"[CACHE_FINISHED] req={req.id} node_id={node.id if node else None} lock_ref_AFTER={node.lock_ref if node else 'N/A'}")
            # print(f"[CACHE_FINISHED] req={req.id} evictable_size={self.npu_prefix_cache.evictable_size()} protected_size={self.npu_prefix_cache.protected_size()} total_size={self.npu_prefix_cache.total_size()}")
            if self.logger.isEnabledFor(logging.DEBUG):
                print(f"cache_finished_req of req {req.id}")
                print(f"===============NPU PREFIX CACHE of Instance[{self.instance_id}]=================")
                self.npu_prefix_cache.pretty_print()
        elif device == Device.CPU or device == Device.CXL:
            self.second_tier_prefix_cache.cache_finished_req(req)
            if self.logger.isEnabledFor(logging.DEBUG):
                # print(f"cache_finished_req of req {req.id}")
                # print(f"===============AFTER INSERT: {self.second_tier_prefix_cache.device} PREFIX CAHCE at pid={os.getpid()} tid={threading.get_ident()} pool_id={id(self.second_tier_prefix_cache)}, size={self.second_tier_prefix_cache.total_size()}=================")
                self.second_tier_prefix_cache.pretty_print()
        else:
            raise RuntimeError(f"[MemoryModel] [node_id={self.node_id},inst={self.instance_id}] Trying to cache prefix cache of finished request to unsupported device {device}")
        
        self.apply_kv_cache_events(owner=req if device == Device.NPU else None)
        if device == Device.CPU:
            self._protect_new_cpu_prefix_store(req, before_cpu_store)
        if device == Device.NPU:
            self.reconcile_prefix_ownership(req, finished=True)

    def evict_prefix_cache(self, bytes, device, track_stats=True):
        if not self.enable_prefix_caching or bytes <= 0:
            return

        if device == Device.NPU:
            cache = self.npu_prefix_cache
        elif device == Device.CPU or device == Device.CXL:
            cache = self.second_tier_prefix_cache
        else:
            raise RuntimeError(f"[MemoryModel] [node_id={self.node_id},inst={self.instance_id}] Trying to evict prefix cache to unsupported device {device}")

        # Each cache instance carries its own bytes-per-token in kv_size:
        # per-rank for NPU, full-cluster for the second-tier pool.
        space_needed = (bytes + cache.kv_size - 1) // cache.kv_size
        before = cache.total_size()
        cache.evict(space_needed)
        evicted = before - cache.total_size()
        if track_stats:
            if device == Device.NPU:
                self.stats["npu_evicted_tokens"] += evicted
                self.stats["npu_evict_calls"] += 1
            else:
                self.stats["cpu_evicted_tokens"] += evicted

        self.apply_kv_cache_events()

    # -------------------- Prefix Cache Helpers --------------------

    def prefix_match(self, req): # req.prefix_cache_hit initialization 
        if not self.enable_prefix_caching:
            return
        
        tokens = req.input_hash_ids
        if tokens is None:
            return
        old_node = req.npu_last_node
        res = self.npu_prefix_cache.match_prefix(tokens[:req.input])
        req.npu_cache_hit = res.hit_length
        req.npu_last_node = res.last_device_node
        # print(f"[PREFIX_MATCH] req={req.id} old_node_id={old_node.id if old_node else None}(lock_ref={old_node.lock_ref if old_node else 'N/A'}) -> new_node_id={res.last_device_node.id}(lock_ref={res.last_device_node.lock_ref}) hit={res.hit_length} num_computed={req.num_computed_tokens}")

        if self.prefix_storage is not None:
            if (self.physical_kv_accounting and self.cpu_prefix_tier and
                    (self._pending_cpu_store_nodes or self._inflight_cpu_store_nodes)):
                req.storage_cache_hit = 0
                req.storage_last_node = None
            else:
                res_storage = self.second_tier_prefix_cache.match_prefix(tokens[:req.input])
                req.storage_cache_hit = res_storage.hit_length
                req.storage_last_node = res_storage.last_device_node
        else:
            req.storage_cache_hit = 0
            req.storage_last_node = None
        
        req.prefix_cache_hit = max(req.npu_cache_hit, req.storage_cache_hit)
        # if req.num_computed_tokens < req.prefix_cache_hit:
        #     req.num_computed_tokens = req.prefix_cache_hit
        if req.num_computed_tokens == 0:
            req.num_computed_tokens = req.prefix_cache_hit
            if self.physical_kv_accounting:
                # Credit is only real once the request lands in a batch; the
                # scheduler rolls it back otherwise (see _rollback_prefix_credit).
                req.prefix_credit_pending = req.prefix_cache_hit > 0
                req.gpu_prefix_hit_tokens = req.npu_cache_hit
                req.pending_cpu_load_tokens = max(0, req.storage_cache_hit - req.npu_cache_hit)
            # print(f"Request[{req.id}] prefix cache hit: {req.prefix_cache_hit} tokens (NPU: {req.npu_cache_hit}, {self.prefix_storage}: {req.storage_cache_hit})")
        # for debugging
        
        # print(f"===============NPU PREFIX CAHCE of Instance[{self.instance_id}]=================")
        # self.npu_prefix_cache.pretty_print()
        # print("===============CPU PREFIX CAHCE=================")
        # self.second_tier_prefix_cache.pretty_print()
    
    def erase_prefix_info(self, req):
        if not self.enable_prefix_caching:
            return
        
        req.prefix_cache_hit = 0
        req.npu_cache_hit = 0
        req.storage_cache_hit = 0
        req.npu_last_node = None
        req.storage_last_node = None

    def free_prefix_cache(self):
        if not self.enable_prefix_caching:
            return
        # free evictable prefix cache, if evictable_size != total_size there is locked prefix cache
        self.evict_prefix_cache(self.evictable_size(Device.NPU), Device.NPU,
                                track_stats=False)
        if not self.enable_prefix_sharing and self.prefix_storage is not None:
            self.evict_prefix_cache(self.second_tier_prefix_cache.evictable_size()
                                    * self.second_tier_prefix_cache.kv_size,
                                    self.prefix_storage, track_stats=False)
    
    # Count load/unload events from prefix cache and update memory usage
    def apply_kv_cache_events(self, owner=None):
        # if not self.enable_prefix_caching:
        #     return
        npu_byte_alloc = 0
        npu_byte_free = 0
        cpu_byte_alloc = 0
        cpu_byte_free = 0
        # self.npu_prefix_cache.take_events() -> [BlockStored, BlockStored, BlockRemoved, ...]
        for ev in self.npu_prefix_cache.take_events():
            # print(f" current event block: {ev}")
            if isinstance(ev, BlockStored):
                tlen = len(ev.token_ids)
                for h in ev.block_hashes:
                    # self._npu_cache_hashtolen[h] = tlen
                    if h in self._npu_cache_hashtolen:
                        self._npu_cache_hashtolen[h][1] += 1
                        # if self._npu_cache_hashtolen[h][1] >= 2:
                        #     print("duplicated hash occurs!! h : {}".format(h))
                    else:
                        self._npu_cache_hashtolen[h] = [tlen, 1]
                npu_byte_alloc += self.get_kv(tlen)
            elif isinstance(ev, BlockRemoved):
                for h in ev.block_hashes:
                    # tlen = self._npu_cache_hashtolen.pop(h, 0)
                    # if tlen == 0:
                    if h in self._npu_cache_hashtolen:
                        tlen = self._npu_cache_hashtolen[h][0]
                        self._npu_cache_hashtolen[h][1] -= 1
                        if self._npu_cache_hashtolen[h][1] <= 0:
                            del self._npu_cache_hashtolen[h]
                        npu_byte_free += self.get_kv(tlen)
                    else:
                        print(f"[HASH_MISS] BlockRemoved hash={h} NOT FOUND in map (map_size={len(self._npu_cache_hashtolen)})")
                        self.logger.warning(f"NPU prefix cache remove unknown block hash {h}")
                    # else:
                    #     print(f"[HASH_HIT] BlockRemoved hash={h} tlen={tlen}")
                    # npu_byte_free += self.get_kv(tlen)
        # free first, then allocate
        if npu_byte_free > 0:
            self.free(npu_byte_free, Device.NPU)
        if npu_byte_alloc > 0:
            # Transfer ownership of newly cached pages from the request to
            # the shared tree. The physical allocation stays constant.
            if owner is not None:
                self._release_private_kv(owner, max(0, npu_byte_alloc - npu_byte_free))
            # A batch reserves the blocks it expects to add before execution,
            # but cache-tree updates can expose a small allocation delta only
            # after the batch completes (for example at a page boundary).
            # Reclaim unlocked, finished prefixes here as a final guard so a
            # valid active request does not fail merely because evictable cache
            # entries still occupy the physical NPU allocation counter.
            physical_free = self.npu_mem - self.npu_used
            shortfall = max(0, npu_byte_alloc - physical_free)
            if shortfall > 0:
                evictable_bytes = self.evictable_size(Device.NPU)
                if evictable_bytes > 0:
                    self.evict_prefix_cache(
                        min(shortfall, evictable_bytes), Device.NPU
                    )

            physical_free = self.npu_mem - self.npu_used
            if npu_byte_alloc > physical_free:
                raise RuntimeError(
                    f"[MemoryModel] [node_id={self.node_id},inst={self.instance_id}] "
                    f"NPU KV growth needs {npu_byte_alloc / MB_TO_BYTE:.2f}MB but "
                    f"only {physical_free / MB_TO_BYTE:.2f}MB is physically free "
                    "after evicting all unlocked prefix-cache entries; active KV "
                    "reservation or cache accounting is inconsistent."
                )
            self.allocate(npu_byte_alloc, Device.NPU)
        # if npu_byte_free > 0:
        #     self.free(npu_byte_free, Device.NPU)

        # Second-tier (CPU/CXL) prefix cache events.
        if self.prefix_storage is None:
            return

        if self.prefix_storage is Device.CPU and not self.enable_prefix_sharing:
            # Non-shared CPU second_tier: bridge events into the instance's
            # cpu_used counter so allocations are bounded by cpu_mem.
            for ev in self.second_tier_prefix_cache.take_events():
                if isinstance(ev, BlockStored):
                    tlen = len(ev.token_ids)
                    for h in ev.block_hashes:
                        if h in self._cpu_cache_hashtolen:
                            self._cpu_cache_hashtolen[h][1] += 1
                        else:
                            self._cpu_cache_hashtolen[h] = [tlen, 1]
                    cpu_byte_alloc += self.get_kv(tlen) * self.num_npus
                    if self.cpu_prefix_tier and not self._suppress_cpu_store_charge:
                        self.pending_cpu_store_bytes += self.get_kv(tlen) * self.num_npus
                        self.stats["cpu_tier_store_bytes"] += self.get_kv(tlen) * self.num_npus
                elif isinstance(ev, BlockRemoved):
                    for h in ev.block_hashes:
                        if h in self._cpu_cache_hashtolen:
                            tlen = self._cpu_cache_hashtolen[h][0]
                            self._cpu_cache_hashtolen[h][1] -= 1
                            if self._cpu_cache_hashtolen[h][1] <= 0:
                                del self._cpu_cache_hashtolen[h]
                            cpu_byte_free += self.get_kv(tlen) * self.num_npus
                        else:
                            self.logger.warning(f"CPU prefix cache remove unknown block hash {h}")

            if cpu_byte_free > 0:
                self.free(cpu_byte_free, Device.CPU)
            if cpu_byte_alloc > 0:
                if self.cpu_prefix_tier:
                    shortfall = max(0, cpu_byte_alloc - self.avail_size(Device.CPU))
                    if shortfall:
                        self.evict_prefix_cache(shortfall, Device.CPU)
                self.allocate(cpu_byte_alloc, Device.CPU)
        else:
            # Shared pool or CXL: the cache itself accounts via
            # total_memory_usage (= kv_stored + total_size * kv_size),
            # so no instance-side counter update is needed. Drain the
            # queue to prevent it from growing unboundedly.
            self.second_tier_prefix_cache.take_events()

    def return_prefix_info(self):
        if not self.enable_prefix_caching:
            return (0, 0, 0, 0)
        if self.prefix_storage is None:
            return (self.npu_prefix_cache.return_prefix_info(), (0, 0))
        return (self.npu_prefix_cache.return_prefix_info(), self.second_tier_prefix_cache.return_prefix_info())

        
def full_cluster_kv_bytes_per_token(model, fp, kv_cache_dtype='auto'):
    """Bytes of KV cache per token aggregated over the full TP cluster.

    Mirrors MemoryModel.get_kv(1) * num_npus but computes directly, avoiding
    the per-rank floor-division roundoff. ``fp`` is the model weight dtype
    in bits (16, 32, ...). ``kv_cache_dtype='fp8'`` forces 1 byte per element
    for the KV cache regardless of weight dtype.
    """
    config = get_config(model)
    n_embd = config['hidden_size']
    n_head = config['num_attention_heads']
    head_dim = config.get('head_dim', n_embd // n_head)
    kv_head = config.get('num_key_value_heads', n_head)
    kv_dim = kv_head * head_dim
    n_layer = config['num_hidden_layers']
    kv_fp = 1 if kv_cache_dtype == 'fp8' else fp // 8
    # 2 (K + V) * kv_dim * n_layer * bytes_per_elem
    return 2 * kv_dim * n_layer * kv_fp


# calculate the per-rank input, weight, output size of each layer
def calculate_sizes(model, layer_name, length, kv_len=None, pim=False, parallel=1, fp=2):
    """Calculate input, weight, and output tensor sizes for a given layer.

    Args:
        parallel: parallelism degree for weight/activation sharding.
            For dense layers this is TP; for MoE experts this is EP.
    """
    config = get_config(model)
    n_embd = config['hidden_size']
    n_head = config['num_attention_heads']
    head_dim = config.get('head_dim', n_embd // n_head)
    vocab_size = config['vocab_size']
    kv_head = config.get("num_key_value_heads", n_head)  # fallback to n_head if not defined
    q_dim = n_head * head_dim       # total Q projection output dim
    kv_dim = kv_head * head_dim     # total KV projection output dim
    ffn_dim = config.get("intermediate_size", config.get("ffn_dim"))  # dense FFN dim
    moe_ffn_dim = config.get("moe_intermediate_size", ffn_dim)  # per-expert FFN dim (may differ from dense)
    # Same both-name fallback as MemoryModel.__init__ — HF / Qwen use
    # ``num_experts`` while Mistral uses ``num_local_experts``.
    num_local_experts = config.get(
        "num_local_experts", config.get("num_experts", 1)
    )

    p = max(int(parallel), 1)

    # NOTE (vLLM-style assumptions):
    # NOTE (vLLM-style assumptions):
    # - Embedding / LM head: vocab-parallel → split vocab_size across ranks.
    # - Q/K/V: ColumnParallelLinear         → split output dim across ranks.
    # - o_proj: RowParallelLinear           → split input dim across ranks.
    # - LayerNorm weights: replicated (NOT sharded).
    # - MoE experts: parallel = EP degree, each rank holds num_local_experts // p experts.

    # ----------------- Embedding & Norms -----------------
    if layer_name == "embedding":
        input_size = length * fp * 2  # token_ids are int32 or int64
        weight_size = (vocab_size // p) * n_embd * fp
        output_size = length * n_embd * fp

    elif layer_name in ["input_layernorm", "post_layernorm", "final_layernorm", "layernorm"]:
        input_size = length * n_embd * fp
        weight_size = 1 * n_embd * fp  # scale only
        output_size = length * n_embd * fp

    elif layer_name == "qk_norm":
        input_size = length * (q_dim + kv_dim) // p * fp
        weight_size = 2 * head_dim * fp
        output_size = length * (q_dim + kv_dim) // p * fp

    # ----------------- RoPE & Attention Core -----------------
    elif layer_name == "rotary_emb":
        input_size = ((n_head // p) + (kv_head // p)) * length * head_dim * fp
        weight_size = 0
        output_size = ((n_head // p) + (kv_head // p)) * length * head_dim * fp

    elif layer_name == "attention":
        if not pim:
            input_size = (
                (n_head // p) * length * head_dim * fp +
                (kv_head // p) * kv_len * head_dim * fp * 2
            )
            weight_size = 0
            output_size = (n_head // p) * length * head_dim * fp
        else:
            input_size = (
                (n_head // p) * 1 * head_dim * fp +
                (kv_head // p) * 1 * head_dim * fp * 2
            )
            weight_size = 0
            output_size = (n_head // p) * 1 * head_dim * fp

    # ----------------- QKV Projection (fused) -----------------
    elif layer_name == "qkv_proj":
        input_size = length * n_embd * fp
        weight_size = n_embd * ((q_dim + 2 * kv_dim) // p) * fp
        output_size = length * ((q_dim + 2 * kv_dim) // p) * fp

    elif layer_name == "o_proj":
        input_size = length * (q_dim // p) * fp
        weight_size = (q_dim // p) * n_embd * fp
        output_size = length * n_embd * fp

    elif layer_name == "gate_up_proj":
        input_size = length * n_embd * fp
        weight_size = n_embd * 2 * (ffn_dim // p) * fp
        output_size = length * 2 * (ffn_dim // p) * fp

    elif layer_name == "act_fn":
        input_size = length * 2 * (ffn_dim // p) * fp
        weight_size = 0
        output_size = length * (ffn_dim // p) * fp

    elif layer_name == "down_proj":
        input_size = length * (ffn_dim // p) * fp
        weight_size = (ffn_dim // p) * n_embd * fp
        output_size = length * n_embd * fp

    elif layer_name == "sampler":
        input_size = length * (vocab_size // p) * fp
        weight_size = 0
        output_size = length * 4  # int32 token IDs

    elif layer_name == "moe":
        experts_per_rank = num_local_experts // p
        input_size = length * n_embd * fp
        weight_size = (n_embd * num_local_experts * fp  # gate (replicated)
                     + experts_per_rank * 3 * n_embd * moe_ffn_dim * fp)  # local experts
        output_size = length * n_embd * fp

    # ----------------- LM Head -----------------
    elif layer_name == "lm_head":
        input_size = length * n_embd * fp
        weight_size = n_embd * (vocab_size // p) * fp
        output_size = length * (vocab_size // p) * fp

    else:
        raise ValueError(f"No matching layer name {layer_name} found for model {model}.")

    return input_size, weight_size, output_size
