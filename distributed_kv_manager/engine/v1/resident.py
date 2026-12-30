"""Bounded GPU residency for an exclusive eager FlashAttention worker.

An etcd-authorized LOAD must match both the logical record and the exact
token slice. Invalidate on *every* forward, even when the connector metadata
is empty. No page ownership is inferred from allocator order.
"""
import ctypes
from dataclasses import replace
from functools import lru_cache
import hashlib
from pathlib import Path

import numpy as np
import torch

from . import kv_move


def swaps(src, dst, capacity):
    """Factor an injective page assignment into two disjoint swap rounds."""
    if (len(src) != len(dst) or len(set(dst)) != len(dst) or len(set(src)) != len(src)
            or any(k < 0 or k >= capacity for k in (*src, *dst))):
        raise ValueError('invalid page permutation')
    edges = {a:b for a,b in zip(src, dst) if a != b}
    # A path is closed by returning the old value of its tail to its head.
    # The planner restricts both ends of every swap to owned destinations.
    heads = set(edges).difference(edges.values())
    first, second = [], []
    while edges:
        k = heads.pop() if heads else next(iter(edges))
        chain = [k]
        while k in edges:
            k = edges.pop(k)
            if k == chain[0]:
                break
            chain.append(k)
        n = len(chain)
        # A right rotation by one equals reverse(all), reverse(tail).
        first.extend((chain[i], chain[-i-1]) for i in range(n//2))
        second.extend((chain[i+1], chain[-i-1]) for i in range((n-1)//2))
    return first, second


def plan(src, dst, capacity):
    """Write only the vLLM-assigned destinations, including for duplicate reads.

    Pick one representative per source. Rotate internal dependencies first,
    then fill from untouched sources, and only then fan out duplicate pages.
    No temporary KV allocation and no write to another sequence's pages.
    """
    if (len(src)!=len(dst) or len(set(dst))!=len(dst)
            or any(k<0 or k>=capacity for k in (*src,*dst))):
        raise ValueError('bad fanout map')
    primary = {}
    for a,b in zip(src,dst):
        if a==b or a not in primary:
            primary[a]=b
    owned = set(primary.values())
    inside = [k for k in primary if k in owned]
    first,second = swaps(inside, [primary[k] for k in inside], capacity)
    incoming = [(a,b) for a,b in primary.items() if a not in owned]
    duplicates = [(primary[a],b) for a,b in zip(src,dst) if primary[a]!=b]
    return first,second,incoming,duplicates


@lru_cache(None)
def _kernel(copy):
    lib = ctypes.CDLL(str(Path(__file__).with_name('_kv_move.so')))
    f = lib.dkv_fanout if copy else lib.dkv_swap
    p, i = ctypes.c_void_p, ctypes.c_int
    f.argtypes = p, p, i, i, i, p
    f.restype = i
    return f


def move(base, rounds, capacity):
    stream = torch.cuda.current_stream()
    for phase,batch in enumerate(rounds):
        if batch:
            ids = torch.tensor(batch, dtype=torch.int32, device='cuda')
            status = _kernel(phase >= 2)(base, ids.data_ptr(), len(batch), capacity, 28, stream.cuda_stream)
            if status:
                raise RuntimeError(f'CUDA page move status {status}')
    # Missing records may be filled on distinct streams, so finish both rounds first.
    if any(rounds):
        stream.synchronize()


def pages(req, capacity):
    m = req.slot_mapping
    if (m.device.type != 'cpu' or m.ndim != 1 or not m.numel() or m.numel() % 16
            or m.dtype not in (torch.int32, torch.int64)):
        raise ValueError('incomplete physical page')
    matrix = m.numpy().reshape(-1, 16)
    starts = matrix[:, 0]
    if (starts.min() < 0 or starts.max() >= capacity * 16 or np.any(starts % 16)
            or not np.all(matrix == starts[:,None] + np.arange(16))):
        raise ValueError('bad physical page map')
    ids = (starts // 16).tolist()
    if len(set(ids)) != len(ids):
        raise ValueError('aliased page map')
    return ids


def signatures(req, capacity):
    ids = pages(req, capacity)
    tokens = req.token_ids
    if (req.mm_hashes or tokens.device.type != 'cpu' or tokens.ndim != 1
            or tokens.dtype != torch.int64 or tokens.numel() != 16*len(ids)):
        raise ValueError('only exact text prefixes can be retained')
    spans = req.radix_chunk_ranges
    local = req.is_store and req.store_slots_local
    if not spans or (req.is_store and (not local or len(spans) != 1)):
        raise ValueError('unsupported record layout')
    base = spans[0][0] if local else 0
    end = base
    records = {}
    for a,b,key in spans:
        if (a != end or a < 0 or b <= a or a%16 or b%16 or not key or key in records):
            raise ValueError('non-contiguous logical prefix')
        digest = hashlib.sha256(tokens[a-base:b-base].numpy().tobytes()).hexdigest()
        records[key] = [a,b,digest,ids[(a-base)//16:(b-base)//16]]
        end = b
    if end-base != tokens.numel():
        raise ValueError('incomplete record coverage')
    return records


def partial(req, hit):
    if not hit:
        return req
    ranges, maps, tokens = [], [], []
    cursor = 0
    for a,b,k in req.radix_chunk_ranges:
        if k not in hit:
            ranges.append((cursor, cursor+b-a, k))
            maps.append(req.slot_mapping[a:b])
            tokens.append(req.token_ids[a:b])
            cursor += b-a
    if not ranges:
        return None
    donor = req.donor
    if donor is not None:
        if donor.name in hit:
            donor = None
        else:
            lo,hi,key = ranges[-1]
            if key != donor.name or hi-lo != donor.end-donor.start:
                raise ValueError('invalid donor in GPU prefix')
            donor = replace(donor, start=lo, end=hi, physical_end=lo+donor.record_tokens)
    return replace(req, slot_mapping=torch.cat(maps), token_ids=torch.cat(tokens),
                   radix_chunk_ranges=ranges, live_source=None, donor=donor)


def validate(index, capacity):
    seen = set()
    for key, (a,b,digest,ids) in index.items():
        if (not isinstance(key, str) or not key or not isinstance(digest, str) or len(digest)!=64
                or a < 0 or b <= a or a%16 or b-a != len(ids)*16
                or any(type(i) is not int or not 0 <= i < capacity for i in ids)
                or len(ids)!=len(set(ids)) or not seen.isdisjoint(ids)):
            raise ValueError('inconsistent GPU snapshot')
        seen.update(ids)


class Resident:
    def __init__(self, lease, layers):
        if (len(layers) != 28 or lease.ptrs != {k:v.data_ptr() for k,v in layers.items()}
                or not all(kv_move._supports(v) for v in layers.values())):
            raise ValueError('GPU arena does not back the registered layers')
        self.layers = layers
        self.capacity = next(iter(layers.values())).shape[0]
        self.lease = lease
        self.index = lease.previous
        validate(self.index, self.capacity)
        self.pending = None
        self.audit = []
        self._slot_copy = None
        self._slot_host = None
        self._slot_done = None
        self.deferred_steps = 0
        self.verify = None

    def _written_pages(self, writes):
        if writes.size and (writes.min() < -1 or writes.max() >= 16*self.capacity):
            raise ValueError('unexpected write outside KV allocation')
        return set((writes[writes >= 0] // 16).tolist())

    def _finish_writes(self):
        # No index lookup or handoff may see the index before invalidation.
        if getattr(self, '_slot_copy', None) is not None:
            self._slot_done.synchronize()
            self.invalidate(self._written_pages(self._slot_copy.numpy()))
            self._slot_copy = None

    def begin(self, context, reqs):
        self._finish_writes()
        if self.pending is not None:
            raise RuntimeError('prior GPU handoff was incomplete')
        slots = getattr(context, 'slot_mapping', None)
        # vLLM's kv_connector_no_forward uses an empty context and explicitly
        # suppresses wait_for_save. There is no KV write in that callback.
        if not reqs and getattr(context, 'attn_metadata', None) is None and (
                slots is None or (isinstance(slots, dict) and not slots)):
            return reqs
        self.pending = {} if reqs else None
        if not isinstance(slots, dict) or set(slots) != set(self.layers):
            self.index.clear()
            return reqs
        first = next(iter(slots.values()))
        if (not isinstance(first, torch.Tensor) or first.ndim!=1 or first.dtype!=torch.long
                or not all(v is first or (isinstance(v, torch.Tensor)
                            and v.data_ptr()==first.data_ptr() and v.shape==first.shape
                            and v.stride()==first.stride() and v.dtype==first.dtype)
                           for v in slots.values())):
            self.index.clear()
            return reqs
        if (not reqs and first.is_cuda and 0 < first.numel() <= 16
                and not torch.cuda.is_current_stream_capturing()):
            # Read the exact map on the model stream. Only the next prefix
            # lookup needs these CPU IDs, the current forward never does.
            if self._slot_host is None:
                self._slot_host = torch.empty(16, dtype=torch.long, pin_memory=True)
                self._slot_done = torch.cuda.Event()
            buf = self._slot_host[:first.numel()]
            buf.copy_(first, non_blocking=True)
            self._slot_done.record(torch.cuda.current_stream(first.device))
            self._slot_copy = buf
            self.deferred_steps += 1
            return reqs
        writes = first.cpu().numpy()
        written = self._written_pages(writes)
        if not reqs:
            self.invalidate(written)
            return reqs
        try:
            entries = [(r, signatures(r,self.capacity)) for r in reqs]
        except ValueError:
            self.index.clear()
            return reqs
        result = []
        src, dst, records = [], [], []
        for req, mappings in entries:
            if req.is_store:
                result.append(req)
                # Only admit full newly computed records.
                if np.isin(req.slot_mapping.numpy(), writes).all():
                    self.pending.update(mappings)
                continue
            target = {i for row in mappings.values() for i in row[3]}
            if not target.isdisjoint(written):
                self.pending.clear()
                self.index.clear()
                return reqs
            hit = {k for k,v in mappings.items() if self.index.get(k,[])[:3]==v[:3]}
            if hit:
                before = len(src)
                for k in mappings:
                    if k in hit:
                        src.extend(self.index[k][3])
                        dst.extend(mappings[k][3])
                records.append((req,dict(req=req.req_id, segments=[j for j,k in enumerate(mappings) if k in hit],
                                         pages=len(src)-before, layers=len(self.layers))))
            self.pending.update(mappings)
            written.update(target)
            missing = partial(req, hit)
            if missing is not None:
                result.append(missing)
        if src:
            rounds = plan(src, dst, self.capacity)
            move(self.lease.base.value, rounds, self.capacity)
            for i,(req,info) in enumerate(records):
                self.audit.append(dict(info, swaps=sum(map(len,rounds[:2])) if i==0 else 0,
                                       copies=sum(map(len,rounds[2:])) if i==0 else 0))
            self.verify = [r for r,_ in records]
        self.invalidate(written)
        validate(self.pending, self.capacity)
        return result

    def invalidate(self, pages):
        if pages:
            for k, row in list(self.index.items()):
                if not pages.isdisjoint(row[3]):
                    del self.index[k]

    def complete(self, core):
        if self.pending is None:
            return
        if self.verify is not None:
            if getattr(core, '_verify_live_copy', None) is not None:
                layers = [(name, v, None, None) for name,v in self.layers.items()]
                for req in self.verify:
                    core._verify_live_copy([(req, None)], layers)
            self.verify = None
        self.index.update(self.pending)
        self.pending = None

    def close(self):
        self._finish_writes()
        if self.pending is None:
            validate(self.index, self.capacity)
            self.lease.commit(self.index)
