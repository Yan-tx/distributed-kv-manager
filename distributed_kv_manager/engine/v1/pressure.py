"""HBM-first, single-writer vLLM 0.26 connector for a persistent CUDA arena."""
from dataclasses import dataclass
import hashlib
import json
import os
import time
from pathlib import Path

import torch
import vllm
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1, KVConnectorMetadata, KVConnectorRole)
from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id

from . import arena_worker, latency, cohort
from .batch_scheduler import DirectScheduler
from .cuda_pages import CudaPages, PAGE_BYTES
from .tier_cache import Page, Shelf, TierCache


@dataclass
class Step(KVConnectorMetadata):
    recycled: list
    loads: list
    pages: list
    decode: bool
    tail: object = None


def cached_count(manager, *, audit=False):
    """Use the last full hash in the single 16-token full-attention group."""
    native = manager.estimate_cached_tokens

    def estimate(request):
        groups = manager.get_blocks(request.request_id).blocks
        if len(groups) == 1:
            pages = groups[0]
            # BlockPool.cache_full_blocks writes exactly (i+1)*16. Each
            # hash includes its parent, so a shared page retains its depth.
            # Lookahead slots have no hash. For partial hashes, unusual
            # metadata or a large uncommitted tail, use the stock scan.
            for i in range(len(pages)-1, max(-1,len(pages)-9), -1):
                page = pages[i]
                count = page.block_hash_num_tokens
                if count is None and page.block_hash is None:
                    continue
                if count != (i+1)*16 or page.block_hash is None:
                    break
                if audit and native(request) != count:
                    raise RuntimeError("cached token count mismatch")
                return count
        return native(request)
    return estimate


def join_limit(waiting, active, capacity, age_ns, length):
    """For FCFS shared-prefix suffixes only. No new pauses or reordering."""
    if not active:
        return min(capacity, 4)
    # A full 8-row prefill here costs about 130/230 ms at 128/256K.
    # While peers are still arriving, leave room to service decodes.
    # For a backlog a step old, avoid a tiny extra final prefill.
    remaining = min(waiting, capacity-active)
    if remaining <= 0:
        return capacity
    if age_ns >= (100 if length <= 131072 else 180)*1_000_000:
        target = 12
    elif remaining <= 8:
        target = 8
    else:
        target = 6
    steps = (remaining + target - 1) // target
    take = (remaining + steps - 1) // steps
    return min(capacity, active+take)


class PressureScheduler(DirectScheduler):
    """Native partial hits are safe because we restore only the missing suffix."""
    def __init__(self, *args, **kwargs):
        admission = os.getenv("DKV_GROUP_PREFILL","auto")
        self._group_inputs = (admission in ("1", "auto")
                              and os.getenv("DKV_SHARED_KV","1")=="1"
                              and os.getenv("DKV_MULTI_VERIFY")=="1"
                              and os.getenv("DKV_REUSE_HASHES")=="1")
        self._wide_admission = self._group_inputs
        self._short_admission = os.getenv("DKV_SHORT_ADMISSION", "1") == "1"
        self._short_batch = os.getenv("DKV_SHORT_BATCH", "1") == "1"
        self._limit_new = os.getenv("DKV_BOUND_ADMISSION", "1") == "1"
        self._opening = True
        age = os.getenv('DKV_AGE_ADMISSION', 'auto')
        self._age_admission = age in ('auto', '1')
        self._age_auto = age == 'auto'
        self._policy = os.getenv('DKV_COHORT', 'auto')
        self._earned = 0
        self._wait_four = os.getenv('DKV_WAIT_FOUR', '0') == '1'
        self._changed = 0
        self._arrivals = None
        self._incoming = None
        super().__init__(*args, **kwargs)
        # DirectScheduler has already required a single full-attention
        # group. In the 0.26 uni runner this count is consumed only by
        # cascade attention. The DKV split still validates physical IDs.
        if (self.vllm_config.model_config.disable_cascade_attn
                and len(self.kv_cache_config.kv_cache_groups) == 1
                and os.getenv("DKV_SKIP_CASCADE_SCAN", "1") == "1"):
            self.kv_cache_manager.get_num_common_prefix_blocks = lambda request_id: [0]
        if (self._snapshot.partial and os.getenv("DKV_TAIL_COUNT", "1") == "1"):
            manager = self.kv_cache_manager
            manager.estimate_cached_tokens = cached_count(
                manager, audit=os.getenv("DKV_PREFILL_AUDIT") == "1")
        self._wide_admission = self._wide_admission and 8 <= self.max_num_running_reqs <= 32
        if admission == "auto" and not self._wide_admission:
            self._group_inputs = False
        if (os.getenv("DKV_REUSE_HASHES") == "1" and os.getenv("DKV_PROMPT_FRAME","1") == "1"
                and arena_worker.active is not None):
            from .token_scan import initialize
            initialize()
            from .prompt_frame import install
            arena_worker.active.frames = install()
        self.hints = None
        if self.num_spec_tokens and os.getenv("DKV_PAGE_DRAFT") == "1":
            from .page_draft import PageDraft
            self.hints = PageDraft(self.num_spec_tokens)

    def _hold(self, now):
        if super()._hold(now):
            return True
        if not getattr(self, "_group_inputs", False):
            return False
        from vllm.v1.core.sched.interface import PauseState
        from .prompt_tail import plain
        wide = getattr(self, "_wide_admission", False)
        capacity = self.max_num_running_reqs
        if (self.running or self.skipped_waiting or not self.waiting
                or (capacity != 4 and not wide) or self.pause_state!=PauseState.UNPAUSED):
            self._arrivals = None
            return False
        first=self.waiting.peek_request()
        n=len(self.waiting)
        if (wide and getattr(self,'_short_batch',False) and first.num_prompt_tokens<=2048
                and not first.num_computed_tokens):
            # On the idle path only. Bound a single interval measured from
            # the first ready request, including time spent polling.
            if self._arrivals is None or self._arrivals[0] is not first:
                self._arrivals = (first,now)
            start = self._arrivals[1]
            deadline = 4_500_000 if n == 1 else 8_000_000
            if n >= 4 or start is None or now-start >= deadline:
                self._arrivals = (first,None)
                return False
            time.sleep(0.0002)
            return True
        if self._arrivals is None or self._arrivals[0] is not first:
            # A full hash match (including a serial repeat) goes immediately.
            # This hint never determines a hit, size, block ID or allocation.
            old=self._snapshot.saved[0]
            limit=min(len(old),len(first.block_hashes))
            if (n>=capacity or first.num_prompt_tokens<98304 or limit<6144
                    or first.num_computed_tokens or not plain(first)
                    or old[limit-64]!=first.block_hashes[limit-64]
                    or old[limit-1]==first.block_hashes[limit-1]):
                return False
            self._arrivals=(first,now)
            self._last_count, self._last_add = n, now
        start=self._arrivals[1]
        if start is None:
            return False
        incoming=self._incoming
        peer=(n>1 or (incoming and incoming[0]!=first.request_id
                      and start-30_000_000<=incoming[1]))
        budget=(35_000_000 if first.num_prompt_tokens<=131072 else 68_000_000) if peer else 2_000_000
        if wide:
            # An idle scheduler can collect a correlated burst without
            # charging the next prefill to a running user's decode time.
            # End on a quiet interval, a full batch or the fixed deadline.
            if self._last_count != n:
                self._last_count, self._last_add = n, now
            short = first.num_prompt_tokens <= 131072
            quiet = (28 if short else 45) if peer else (8 if short else 12)
            limit = 300 if short else 480
            # Only charge the shorter window once two requests are ready.
            # A hint from the input thread alone cannot change this bound.
            if n >= 2 and getattr(self, "_short_admission", False):
                quiet = 9 if short else 16
                limit = 42 if short else 76
                if n < 4 and getattr(self, '_wait_four', False):
                    quiet = 14 if short else 23
            budget = min(limit*1_000_000, self._last_add-start+quiet*1_000_000)
        if n>=capacity or now>=start+budget:
            self._arrivals=(first,None)
            if peer:
                print("DKV shared admission", n, (now-start)//1000, flush=True)
            return False
        time.sleep(0.0005)
        return True

    @staticmethod
    def wrap_lookup(lookup, block):
        return lookup

    def _age_quota(self, capacity, first, ready):
        # Larger prefills were counterproductive on longer contexts.
        # Only rebalance a burst larger than two standard entry steps.
        if not self.running:
            return min(capacity, 4)
        if not self._opening or (getattr(self, '_age_auto', False) and
                (first.num_prompt_tokens > 131072 or len(self.running) + len(self.waiting) <= 16)):
            return min(capacity, len(self.running)+8)
        return join_limit(len(self.waiting), len(self.running), capacity,
                          time.monotonic_ns()-ready, first.num_prompt_tokens)

    def _step_capacity(self):
        """Bound new work only. Never take a slot away from a running decode."""
        capacity = self.max_num_running_reqs
        if (not self._wide_admission or not self._limit_new or self.skipped_waiting
                or len(self.waiting) < 4):
            return capacity
        first = self.waiting.peek_request()
        if (first.num_prompt_tokens < 98304 or first.num_computed_tokens
                or first.num_preemptions or first.skip_reading_prefix_cache
                or first.cache_salt is not None or first.lora_request is not None
                or first.mm_features or first.prompt_embeds is not None):
            return capacity
        # This similarity hint only affects how many waiting rows can join
        # the step. Never use it to establish residency or a cache hit.
        old = self._snapshot.saved[0]
        h = first.block_hashes
        common = min(len(h),len(old))
        if (common < 6144 or old[common-64] != h[common-64]
                or old[common-1] == h[common-1]):
            return capacity
        ready = getattr(first, '_dkv_ready', None)
        if getattr(self, '_age_admission', False) and ready is not None:
            legacy = self._age_quota(capacity, first, ready)
            rule = getattr(self, '_policy', 'legacy')
            if rule == 'legacy':
                return legacy
            limit = cohort.quota(
                rule, waiting=len(self.waiting), running=len(self.running),
                capacity=capacity, opening=self._opening, earned=self._earned,
                length=first.num_prompt_tokens, legacy=legacy)
            if limit != legacy:
                self._changed += 1
                if self._changed & (self._changed - 1) == 0:
                    print("DKV cohort", rule, self._changed, int(self._opening),
                          len(self.running),len(self.waiting),legacy,limit,flush=True)
            return limit
        # Start promptly once a quartet has arrived on an idle engine.
        # Subsequent steps amortize the forward over a wider batch.
        return min(capacity, len(self.running)+8 if self.running else 4)

    def schedule(self, *args, **kwargs):
        tail = getattr(arena_worker.active, "tail", None)
        if tail is None:
            return super().schedule(*args, **kwargs)
        from .prompt_tail import budget, plain, target
        if not self.running:
            self._opening = True
        elif self.finished_req_ids:
            # The first completion ends the opening burst. Do not let
            # large initial groups turn into large replenishment groups.
            self._opening = False
        if getattr(self, '_policy', 'legacy') != 'legacy':
            self._earned = cohort.earned_slots(
                self._earned, len(self.running), len(self.finished_req_ids))
        saved = self.max_num_scheduled_tokens
        capacity = self.max_num_running_reqs
        self.max_num_scheduled_tokens = budget(self)
        try:
            self.max_num_running_reqs = self._step_capacity()
            result = super().schedule(*args, **kwargs)
        finally:
            self.max_num_running_reqs = capacity
            self.max_num_scheduled_tokens = saved
        if getattr(self, '_policy', 'legacy') != 'legacy':
            self._earned = max(0, self._earned - len(result.scheduled_new_reqs))
        if result.kv_connector_metadata is not None:
            result.kv_connector_metadata.tail = target(self, result)
        if tail.rows is not None:
            tail.rows.approved = None
            tail.rows.allowed.clear()
            for data in result.scheduled_new_reqs:
                req = self.requests.get(data.req_id)
                if req is not None and plain(req) and data.prompt_token_ids is req.prompt_token_ids:
                    if len(result.scheduled_new_reqs) == 1:
                        tail.rows.approved = data.prompt_token_ids
                    else:
                        ids = data.prompt_token_ids
                        tail.rows.allowed[id(ids)] = ids
        return result

    def update_from_output(self, scheduler_output, model_runner_output):
        # The base scheduler removes completed requests. Retain references
        # only across this method call, never after observing their final state.
        served = []
        if self.hints is not None:
            served = [self.requests[k] for k in scheduler_output.num_scheduled_tokens
                      if k in self.requests]
        result = super().update_from_output(scheduler_output, model_runner_output)
        step = scheduler_output.kv_connector_metadata
        if step.pages:
            self.connector.complete(step)
        if self.hints is not None:
            for req in served:
                self.hints.learn(req, self.connector.cache)
            if arena_worker.active is not None:
                arena_worker.active.page_stats = self.hints.stats
        return result

    def update_draft_token_ids(self, draft_token_ids):
        super().update_draft_token_ids(draft_token_ids)
        # Leave space for the target model's bonus token. No work may be
        # scheduled for a column beyond the output length requested.
        from .continuation import gate_batch
        active = [self.requests[key] for key in draft_token_ids.req_ids
                  if key in self.requests and not self.requests[key].is_finished()]
        if self.hints is None:
            gate_batch(active)
            return
        used = []
        for req in active:
            proposed = self.hints.propose(req, self.connector.cache)
            if proposed:
                req.spec_token_ids = proposed
                used.append(req)
        gate_batch(active)
        if getattr(self, '_group_inputs', False):
            from .continuation import preserve_four
            if preserve_four(active,used,short=getattr(self,'_short_batch',False)):
                s = self.hints.stats
                s['asymmetric_skipped']=s.get('asymmetric_skipped',0)+1
        submitted = sum(len(r.spec_token_ids) for r in used)
        if submitted:
            self.hints.stats['submitted'] += submitted
            self.hints.stats['steps'] += 1

    def reset_prefix_cache(self, reset_running_requests=False, reset_connector=False):
        if reset_connector:
            raise RuntimeError("use a fresh model namespace for a full persistent reset")
        ok = super().reset_prefix_cache(reset_running_requests, False)
        if ok:
            self.connector.reset_local()
            if getattr(arena_worker.active, "tail", None) is not None:
                arena_worker.active.tail.clear()
            if self.hints is not None:
                self.hints.clear()
        return ok


def namespace(cfg, layers):
    model, cache = cfg.model_config, cfg.cache_config
    identity = os.environ["DKV_ARENA_ID"]
    seed = os.environ.get("PYTHONHASHSEED")
    if (vllm.__version__.split("+")[0] != "0.26.0"
            or len(bytes.fromhex(identity)) != 32 or not seed or not seed.isdecimal()
            or cache.prefix_caching_hash_algo != "sha256"
            or getattr(model.hf_config, "model_type", None) != "qwen2"
            or model.dtype != torch.bfloat16
            or model.quantization is not None
            or cfg.parallel_config.distributed_executor_backend != "uni"
            or not str(cfg.scheduler_config.scheduler_cls).endswith("PressureScheduler")):
        raise ValueError("unsupported pressure cache configuration")
    info = ["dkv-nhd-v1", identity, model.max_model_len, str(model.dtype),
            cache.cache_dtype, cache.block_size, model.hf_config.to_dict().get("rope_parameters"),
            vllm.__version__, sorted(layers), seed, cache.prefix_caching_hash_algo]
    if os.getenv("VLLM_BATCH_INVARIANT") == "1":
        info.append("batch-invariant-v1")
        split = int(os.getenv("DKV_FIXED_PAGES", "0"))
        if split:
            info.extend(["generated-fa2-v1", split])
    spec = getattr(cfg, "speculative_config", None)
    if spec is not None:
        info.extend(["verified-v1", spec.model, spec.num_speculative_tokens])
    return hashlib.sha256(json.dumps(info, sort_keys=True).encode()).hexdigest()


class PressureConnector(KVConnectorBase_V1):
    @classmethod
    def get_required_kvcache_layout(cls, vllm_config):
        return "NHD"

    def __init__(self, vllm_config, role, kv_cache_config=None):
        super().__init__(vllm_config, role, kv_cache_config)
        self.cache = None
        self.matches, self.added, self.loads = {}, {}, []
        self._native, self.recycled = {}, {}
        self.options = self._kv_transfer_config.kv_connector_extra_config

    def register_kv_caches(self, kv_caches):
        lease = arena_worker.active
        if lease is None or hasattr(lease, "tiers"):
            raise RuntimeError("one ArenaWorker is required")
        device = CudaPages(lease, kv_caches)
        ns = namespace(self._vllm_config, kv_caches)
        opts = self.options
        root = Path(opts["ssd_root"])
        if not root.is_absolute() or not root.is_dir():
            raise ValueError("provide an existing private durable directory")
        shelf = Shelf(lease.root/"ram", root, ns, PAGE_BYTES,
                      int(opts["ram_bytes"]), int(opts["ssd_bytes"]),
                      layout=os.getenv("DKV_TIER_FORMAT", "auto"),
                      admission=os.getenv("DKV_TIER_ADMISSION", "overflow"))
        lease.tiers = self.cache = TierCache(shelf, device, int(opts.get("batch", 48)),
                                            int(opts.get("depth", 4)))
        lease.namespace = ns
        lease.completed_step = None
        lease.enabled = False

    def bind_gpu_block_pool(self, gpu_block_pool):
        lease = arena_worker.active
        pool = self.pool = gpu_block_pool
        if (lease is None or not hasattr(lease, "tiers") or not pool.enable_caching
                or pool.hash_block_size != 16 or len(pool.blocks) != lease.tiers.device.capacity):
            raise RuntimeError("require synchronous uni execution and one shared block pool")
        self.cache = lease.tiers
        prev = lease.previous
        if prev:
            if prev.get("namespace") != lease.namespace:
                raise ValueError("GPU snapshot identity changed")
            items = [(slot, Page(bytes.fromhex(key), n)) for slot, key, n in prev["pages"]]
            if len(set(slot for slot, page in items)) != len(items):
                raise ValueError("aliased GPU snapshot")
            self.cache.publish(items)
            blocks = []
            for slot, page in items:
                block = pool.blocks[slot]
                if block.is_null or block.block_hash is not None or block.ref_cnt:
                    raise RuntimeError("unexpected inherited page ownership")
                pool._insert_block_hash(make_block_hash_with_group_id(page.key, 0),
                                        block, page.tokens)
                blocks.append(block)
            pool.touch(blocks)
            pool.free_blocks(blocks)
            self.cache.shelf.stats["inherited_pages"] += len(blocks)
        allocate, insert = pool.get_new_blocks, pool._insert_block_hash

        def get_new_blocks(num_blocks):
            blocks = allocate(num_blocks)
            ids = [b.block_id for b in blocks]
            for slot in ids:
                self.added.pop(slot, None)
            self.recycled.update(dict.fromkeys(ids))
            return blocks

        def insert_hash(block_hash_with_group_id, block, num_tokens):
            insert(block_hash_with_group_id, block, num_tokens)
            if num_tokens and num_tokens % 16 == 0:
                if len(block_hash_with_group_id) != 36 or block_hash_with_group_id[-4:] != bytes(4):
                    raise RuntimeError("non-SHA256 or multiple KV groups")
                self.added[block.block_id] = Page(block_hash_with_group_id[:-4], num_tokens)

        pool.get_new_blocks = get_new_blocks
        pool._insert_block_hash = insert_hash
        lease.enabled = True

    def reset_local(self):
        self.cache.drain()
        with self.cache.lock:
            self.cache.live.clear()
            self.cache.shelf.redundant.intersection_update(self.cache.shelf.disk)
            self.cache.slots.clear()
            self.cache.fences.clear()
            self.added.clear()
            self.matches.clear()
            self.recycled.clear()

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        self._native[request.request_id] = num_computed_tokens
        self.matches.pop(request.request_id, None)
        if request.skip_reading_prefix_cache or num_computed_tokens % 16:
            return 0, False
        start = num_computed_tokens // 16
        end = max(0, (request.num_tokens - 1) // 16)
        if start >= end:
            return 0, False
        keys = self.cache.prefix(request.block_hashes, start=start, stop=end)
        if keys:
            self.matches[request.request_id] = (start, keys)
        return 16 * len(keys), False

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        matched = self.matches.pop(request.request_id, None)
        with self.cache.lock:
            self.cache.shelf.stats["native_tokens"] += self._native.get(request.request_id, 0)
        if num_external_tokens:
            start, keys = matched
            groups = blocks.get_block_ids()
            if len(groups) != 1 or len(keys) * 16 != num_external_tokens:
                raise RuntimeError("invalid external allocation")
            self.loads.extend(zip(groups[0][start:start+len(keys)], keys, strict=True))

    def build_connector_meta(self, scheduler_output):
        loads, self.loads = self.loads, []
        pages, self.added = list(self.added.items()), {}
        self.matches.clear()
        self._native.clear()
        recycled, self.recycled = list(self.recycled), {}
        return Step(recycled, loads, pages, not loads and latency.pure_decode(scheduler_output, lambda _: True))

    def start_load_kv(self, forward_context, **kwargs):
        step = self._get_connector_metadata()
        lease = arena_worker.active
        lease.decode = step.decode
        if getattr(lease, "tail", None) is not None:
            lease.tail.pending = step.tail
        if step.recycled or step.loads:
            self.cache.exchange(step.recycled, step.loads)

    def wait_for_layer_load(self, layer_name):
        pass

    def save_kv_layer(self, layer_name, kv_layer, attn_metadata, **kwargs):
        pass

    def wait_for_save(self):
        step = self._get_connector_metadata()
        if step.pages:
            self.cache.device.produced_on_current_stream()
            arena_worker.active.completed_step = step

    def complete(self, step):
        lease = arena_worker.active
        if lease.completed_step is not step:
            raise RuntimeError("missing forward completion")
        valid = [(slot, page) for slot, page in step.pages
                 if self.pool.blocks[slot].block_hash == page.key + bytes(4)]
        self.cache.publish(valid)
        lease.completed_step = None

    def shutdown(self):
        if self.role != KVConnectorRole.WORKER or self.cache is None or self.cache.closed:
            return
        lease = arena_worker.active
        try:
            self.cache.drain()
            if lease.enabled:
                if self.options.get("checkpoint_on_close", False) is True:
                    self.cache.checkpoint_async().result()
                pages = [[slot, page.key.hex(), page.tokens]
                         for slot, page in self.cache.slots.items()]
                lease.commit(dict(namespace=lease.namespace, pages=pages))
            if getattr(lease, "tail", None) is not None:
                print("DKV tail status", json.dumps(lease.tail.stats), flush=True)
                if lease.tail.rows is not None:
                    print("DKV row status", json.dumps(lease.tail.rows.stats), flush=True)
            print("DKV decode status", json.dumps(dict(
                frames=getattr(lease,"frames",None),
                page_draft=getattr(lease, "page_stats", None),
                packed=getattr(lease, "packed", None), attention=getattr(lease,"attention",None),
                captures=lease.captures, replays=lease.replays, checked=lease.checked)), flush=True)
            print("DKV tier status", json.dumps(self.cache.status()), flush=True)
        finally:
            self.cache.close()


class PressureWorker(arena_worker.ArenaWorker):
    """Control methods run via LLM.collective_rpc between scheduler steps."""
    context_draft = True

    def init_device(self):
        if os.getenv("DKV_REPRODUCIBLE") == "1":
            from vllm import envs
            if (not envs.VLLM_BATCH_INVARIANT or self.vllm_config.speculative_config is not None
                    or os.getenv("DKV_PREFILL", "off") != "off" or any(
                        os.getenv(flag) == "1" for flag in ("DKV_PROMPT_TAIL", "DKV_DECODE_GRAPH",
                                                            "DKV_PAGE_DRAFT", "DKV_PACK_INPUTS"))):
                raise ValueError("configure_reproducible before starting vLLM, without a speculative config")
        super().init_device()

    def initialize_from_config(self, kv_cache_config):
        super().initialize_from_config(kv_cache_config)
        split = int(os.getenv("DKV_FIXED_PAGES", "0"))
        if split:
            if os.getenv("DKV_REPRODUCIBLE") != "1":
                raise ValueError("fixed-page decode requires reproducible mode")
            from .fixed_decode import FixedDecode
            self._fixed = FixedDecode(self.model_runner, self.vllm_config, arena_worker.active, split)
        if os.environ.get("DKV_PACK_INPUTS") == "1":
            from .packed_inputs import PackedInputs
            self.model_runner._prepare_inputs = PackedInputs(
                self.model_runner, arena_worker.active)

        if os.getenv("DKV_PROMPT_TAIL") == "1":
            from .prompt_tail import install
            install(self.model_runner, arena_worker.active)

    def dkv_status(self, drain=False):
        cache = arena_worker.active.tiers
        if drain:
            cache.drain()
        return cache.status()

    def dkv_checkpoint(self, wait=False):
        cache = arena_worker.active.tiers
        job = cache.checkpoint_async()
        if wait:
            job.result()
        return cache.status()
