"""Optionally admit concurrent long-context restores together on vLLM 0.26.

A first restore can overwrite pages required by the next one. A single plan
can read each source before it is overwritten and fan out shared pages. Only
delay admission on an idle, synchronous scheduler. Never delay a running
decode or wait if there is no room for another similar-sized input.
"""
import logging
from .token_prefix import same_prefix
from operator import attrgetter, is_
from copy import copy
import time
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.scheduler import Scheduler

log = logging.getLogger(__name__)


class RestoreScheduler(Scheduler):
    # Bounded to 5 percent of a 2 s TTFT budget. The admission interval
    # includes all intervening polling steps and never slides on new peers.
    window_ns = 100_000_000
    min_prompt = 4096
    _gate = None

    def _hold(self, now):
        if (self.pause_state != PauseState.UNPAUSED or self.running
                or self.skipped_waiting or not self.waiting
                or self.max_num_running_reqs <= 1):
            self._gate = None
            return False
        first = self.waiting.peek_request()
        capacity = (self.kv_cache_config.num_blocks - 1) * self.block_size
        tokens = first.num_prompt_tokens
        if (tokens < self.min_prompt or first.num_computed_tokens
                or 2 * (tokens + self.block_size) > capacity):
            self._gate = None
            return False
        if self._gate is None or self._gate[0] is not first:
            self._gate = first, now, False
        _, opened, released = self._gate
        if released:
            return False
        limit = min(self.max_num_running_reqs, capacity // (tokens + self.block_size))
        if len(self.waiting) < limit and now < opened + self.window_ns:
            return True
        self._gate = first, opened, True
        log.info("DKV admission wait_us=%d queued=%d", (now-opened)//1000, len(self.waiting))
        return False

    def schedule(self, throttle_prefills=False):
        if not self._hold(time.monotonic_ns()):
            return super().schedule(throttle_prefills)
        # vLLM accepts more work on the next polling step. Use the stock
        # scheduler's no-admission step, including cleanup and KV events.
        self.set_pause_state(PauseState.PAUSED_NEW)
        try:
            return super().schedule(throttle_prefills)
        finally:
            self.set_pause_state(PauseState.UNPAUSED)


def only_complete(lookup, block):
    """Choose one owner for the whole prefix, before vLLM records any hits.

    A DKV restore owns *all* its destination slots. On a partial native hit,
    never mix reference-counted read-only pages with a writable DKV restore.
    """
    def find(block_hashes, max_cache_hit_length):
        blocks, hit, gap = lookup(block_hashes, max_cache_hit_length)
        if len(blocks) != 1 or gap:
            raise RuntimeError('expected one dense cache group')
        if hit != max_cache_hit_length // block * block:
            return ([],), 0, 0
        if len(blocks[0]) * block != hit:
            raise RuntimeError('partial page in native prefix')
        return blocks, hit, 0
    return find


def memoized_hashes(original, block, *, incremental=False):
    """Reuse stock hashes only on exact, plain-text, full-block ID equality.

    Cache at most one prefix per hasher, never KV data. Salts, adapters,
    embeddings, generated continuations and multimedia go through vLLM.
    """
    last = ((), ())
    def hashed(request):
        nonlocal last
        tok = request.prompt_token_ids
        if (request.block_hashes or not isinstance(tok, list) or len(tok) < 4096
                or request.num_tokens != len(tok) or request.cache_salt is not None
                or request.lora_request is not None or request.mm_features
                or request.prompt_embeds is not None):
            return original(request)
        full = len(tok) // block
        count = full * block
        prev, values = last
        if len(tok) == len(prev) and tok[-1024:] == prev[-1024:] and tok == prev:
            return values[:]
        if same_prefix(tok, prev, count):
            return values[:full]
        # The native v0.26 hasher accepts an existing chain and appends
        # only complete new blocks. Compare every reused ID, including the
        # first, before giving a private view to the native implementation.
        common = min(full, len(values)) - 64
        if (incremental and common >= 256 and not getattr(request, "resumable", False)
                and getattr(request, "prompt_is_token_ids", None) is None
                and same_prefix(tok, prev, common*block)):
            # Same short suffix workload as a page lookup. Check the
            # additional IDs independently before extending the hash chain.
            if (common >= 6144 and tok[common*block:(common+56)*block]
                    == prev[common*block:(common+56)*block]):
                common += 56
            view = copy(request)
            view.block_hashes = values[:common]
            tail = original(view)
            if len(tail) == full-common:
                result = values[:common] + tail
                # Preserve the existing private snapshot for a small
                # divergent tail. No request list is retained by reference.
                if common < 6144 or full-common > 8 or len(values)-common > 8:
                    last = tok.copy(), result[:]
                return result
        result = original(request)
        if len(result) == full:
            last = tok.copy(), result[:]
        return result
    return hashed


def evictable_reader(original, *, audit=False):
    """Private manager, one synchronous writer. No modification to the block pool."""
    from .token_scan import initialize
    from vllm.v1.core.kv_cache_utils import KVCacheBlock
    from types import MemberDescriptorType
    scan = initialize()
    slots = tuple(getattr(KVCacheBlock, k, None) for k in ('ref_cnt', 'is_null'))
    if scan is None or not all(isinstance(x, MemberDescriptorType) for x in slots):
        return original

    def count(pages):
        if type(pages) is list and len(pages) >= 256:
            value = scan.evictable(slots[0], slots[1], pages)
            if value is not None:
                if audit and value != original(pages):
                    raise RuntimeError('evictable count mismatch')
                count.calls += 1
                if count.calls & (count.calls - 1) == 0 and count.calls >= 64:
                    print("DKV live count", count.calls, int(audit), flush=True)
                return value
        return original(pages)
    count.calls = 0
    return count


class PageSnapshot:
    """A lookup hint only. Does not pin, reserve, copy or assign any KV."""
    def __init__(self, original, *, partial=False, pool=None):
        self.original = original
        self.partial = partial
        self.saved = ([], [], [])
        self.slot = None
        if partial and pool is not None:
            from vllm.v1.core.kv_cache_utils import KVCacheBlock
            from types import MemberDescriptorType
            # Only this fixed, single-writer 0.26 pool supplies the pages.
            # The block_hash property returns the unmodified slot. Use
            # Python's checked descriptor, never an ABI-dependent offset.
            slot = getattr(KVCacheBlock,"_block_hash",None)
            if (isinstance(slot,MemberDescriptorType)
                    and all(type(b) is KVCacheBlock for b in pool.blocks)):
                self.slot = slot

    def live(self, pages, keys, count):
        if self.slot is not None and count >= 256:
            from . import token_scan
            if token_scan._module is not None:
                valid = token_scan._module.live_keys(self.slot, pages, keys, count)
                if valid is not None:
                    return valid
        return (len(keys) >= count and len(pages) >= count
                and all(map(is_,map(attrgetter("block_hash"),pages[:count]),keys)))

    def observe(self, hashes, blocks, count):
        from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id
        if count < 256 or count > min(len(hashes), len(blocks)):
            return
        if len(self.saved[0]) > count:
            return
        # An unchanged observation need not rebuild thousands of group keys.
        # Membership is still proved afresh by __call__ using every live key.
        old, previous, old_keys = self.saved
        if (len(old) == count and old == hashes[:count]
                and all(map(is_, previous, blocks))):
            return
        # A changed last page need not rebuild the entire chain. Reuse
        # validated pairs only for equal hashes AND identical block objects.
        # A recycled key is still rejected by the live check at lookup.
        start = min(len(old), count) - 64
        if (not self.partial or start < 256 or old[:start] != hashes[:start]
                or not all(map(is_, previous[:start], blocks[:start]))):
            start = 0
        pages = list(blocks[:count])
        keys = [b.block_hash for b in pages[start:]]
        if all(k is not None and k == make_block_hash_with_group_id(h, 0)
               for h, k in zip(hashes[start:count], keys)):
            self.saved = list(hashes[:count]), pages, old_keys[:start] + keys

    def __call__(self, block_hashes, max_cache_hit_length):
        # A native block keeps its immutable hash object until eviction.
        # Compare *every* requested hash and *every* current block's key.
        # The synchronous allocator remains responsible for touch/refcount.
        n = max_cache_hit_length // 16
        old, pages, keys = self.saved
        if (0 < n <= min(len(old),len(block_hashes))
                and block_hashes[n-1] == old[n-1] and block_hashes[:n] == old[:n]):
            hit = pages[:n]
            if self.live(hit, keys, n):
                return (hit,), n * 16, 0
            self.saved = ([], [], [])
        elif self.partial and type(block_hashes) is list:
            # Unitary, full attention, hash granularity == block granularity,
            # no Eagle drop. The suffix still uses the original coordinator.
            first = min(n, len(old)) - 64
            if (first >= 256 and block_hashes[:first] == old[:first]
                    and self.live(pages, keys, first)):
                if (first >= 6144 and block_hashes[first:first+56] == old[first:first+56]
                        and all(map(is_, map(attrgetter("block_hash"), pages[first:first+56]),
                                    keys[first:first+56]))):
                    first += 56
                tail, length, gap = self.original(block_hashes[first:], max_cache_hit_length-first*16)
                if not gap and len(tail) == 1 and length == len(tail[0])*16:
                    return (pages[:first]+tail[0],), first*16+length, 0
        return self.original(block_hashes, max_cache_hit_length)


class DirectScheduler(RestoreScheduler):
    """Allow zero-copy immutable prefix sharing for supported DKV restores."""
    wrap_lookup = staticmethod(only_complete)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        import os
        from vllm.v1.engine import core
        from vllm.v1.core.kv_cache_coordinator import UnitaryKVCacheCoordinator
        from vllm.v1.kv_cache_interface import FullAttentionSpec
        c = self.kv_cache_manager.coordinator
        if (os.getenv('DKV_DIRECT_PREFIX') != '1' or not self.kv_cache_manager.enable_caching
                or not isinstance(c, UnitaryKVCacheCoordinator)
                or type(c.kv_cache_spec) is not FullAttentionSpec or c.block_size != 16
                or getattr(c.kv_cache_spec, 'sliding_window', None) is not None):
            raise RuntimeError('unsupported direct sharing configuration')
        lookup = self.wrap_lookup(c.find_longest_cache_hit, c.block_size)
        partial = (lookup == c.find_longest_cache_hit and not c.eagle_group_ids
                   and c.block_pool.hash_block_size == c.block_size
                   and c.dcp_world_size == c.pcp_world_size == 1)
        self._snapshot = PageSnapshot(lookup, partial=partial, pool=c.block_pool)
        c.find_longest_cache_hit = self._snapshot
        if partial and os.getenv('DKV_LIVE_COUNT','1') == '1':
            from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
            manager, = c.single_type_managers
            if type(manager) is FullAttentionManager:
                manager._get_num_evictable_blocks = evictable_reader(
                    manager._get_num_evictable_blocks,
                    audit=os.getenv('DKV_PREFILL_AUDIT')=='1')
        # EngineCore builds its private hasher after instantiating the scheduler.
        # No change to the algorithm, salt, input or any vLLM files.
        if os.getenv('DKV_REUSE_HASHES') == '1':
            from vllm.v1.core.kv_cache_utils import get_request_block_hasher
            def create(hash_block_size, caching_hash_fn):
                raw = get_request_block_hasher(hash_block_size, caching_hash_fn)
                reuse = memoized_hashes(raw, hash_block_size, incremental=True)
                if not getattr(self, '_group_inputs', False):
                    return reuse
                def observed(request):
                    # The input thread runs ahead of the idle scheduler. A
                    # hint may affect timing only. Never publish token data.
                    if not request.block_hashes and request.num_tokens>=98304:
                        ready = time.monotonic_ns()
                        self._incoming = (request.request_id, ready)
                        if getattr(self, '_age_admission', False):
                            request._dkv_ready = ready
                    return reuse(request)
                return observed
            core.get_request_block_hasher = create


    # Bound coalescing when clients arrive at different times. A full-length
    # request and the normal single-client engine never wait in this gate.
    window_ns = 40_000_000

    def _free_blocks(self, request):
        count = max(0, (request.num_prompt_tokens - 1) // 16)
        if count >= 256:
            groups = self.kv_cache_manager.get_blocks(request.request_id).blocks
            if len(groups) == 1:
                self._snapshot.observe(request.block_hashes, groups[0], count)
        super()._free_blocks(request)
