"""Bounded successor hints for confirmed 16-token pages within one engine.

This index neither returns responses nor changes a KV cache hit. It remembers
one observed next page per resident predecessor. The target must validate
every proposed token. No sampling state, KV address or text leaves the engine.
"""
from __future__ import annotations
from collections import OrderedDict
from hashlib import sha256
from struct import Struct
from .continuation import greedy

PAGE = Struct('<16I')


class PageDraft:
    def __init__(self, depth, capacity=4096):
        if not 1 <= depth <= 16 or capacity <= 0:
            raise ValueError('invalid page draft bounds')
        self.depth = depth
        self.capacity = capacity
        self.edges = OrderedDict()
        self.stats = dict(learned=0, evictions=0, stale=0, mismatches=0,
                          matches=0, submitted=0, steps=0, resets=0)

    def clear(self):
        self.edges.clear()
        self.stats['resets'] += 1

    @staticmethod
    def scope(r):
        if (not greedy(r) or r.skip_reading_prefix_cache or r.num_prompt_tokens < 16
                or r.num_output_tokens < 1 or r.prompt_token_ids is None
                or getattr(r, 'prompt_embeds', None) is not None
                or getattr(r, 'mm_features', None) or getattr(r, 'lora_request', None)):
            return None
        # Block hashes also cover the cache salt. Keep an independent scope
        # so a caller cannot observe hits across distinct cache domains.
        if r.cache_salt is None:
            return b''
        return sha256(r.cache_salt.encode()).digest()

    def learn(self, r, cache):
        if getattr(r.status,'name',None) not in ('FINISHED_LENGTH_CAPPED','FINISHED_STOPPED'):
            return
        scope = self.scope(r)
        if scope is None:
            return
        # Only pages produced during generation are eligible. Never index
        # prompt-only pages, unconfirmed positions or a partially filled tail.
        hashes = r.block_hashes
        last = min(len(hashes), (r.num_tokens-1)//16)
        start = max(1, r.num_prompt_tokens//16, last-self.capacity)
        with cache.lock:
            for i in range(start, last):
                parent, child = hashes[i-1], hashes[i]
                if not cache.live.get(parent) or not cache.live.get(child):
                    continue
                ids = r.all_token_ids[16*i:16*(i+1)]
                if len(ids)!=16 or any(t < 0 or t >= 2**32 for t in ids):
                    continue
                key = (scope, parent)
                self.edges[key] = (child, PAGE.pack(*ids))
                self.edges.move_to_end(key)
                self.stats['learned'] += 1
                if len(self.edges) > self.capacity:
                    self.edges.popitem(last=False)
                    self.stats['evictions'] += 1

    def propose(self, r, cache):
        scope = self.scope(r)
        if scope is None:
            return []
        i, offset = divmod(r.num_tokens,16)
        if not 1 <= i <= len(r.block_hashes):
            return []
        budget = min(self.depth, r.max_tokens-r.num_output_tokens-1)
        if budget <= 0:
            return []
        parent = r.block_hashes[i-1]
        tail = tuple(r.all_token_ids[16*i:r.num_tokens])
        found = []
        with cache.lock:
            while len(found) < budget:
                key = (scope, parent)
                candidate = self.edges.get(key)
                if candidate is None:
                    break
                child, packed = candidate
                if not cache.live.get(parent) or not cache.live.get(child):
                    del self.edges[key]
                    self.stats['stale'] += 1
                    break
                ids = PAGE.unpack(packed)
                if ids[:offset] != tail:
                    self.stats['mismatches'] += 1
                    break
                found.extend(ids[offset:offset+budget-len(found)])
                self.edges.move_to_end(key)
                parent, offset, tail = child, 0, ()
        if found:
            self.stats['matches'] += 1
        return found
