"""Shared-prefix paged attention for small, synchronous Qwen2 batches.

Every query sees the complete common history and only its own causal suffix.
The split is determined from the live device page IDs, never from token counts
or text similarity. FlashInfer uses the same scale in both halves and combines
their normalized values with the corresponding log-sum-exp weights.
"""
from collections.abc import Sequence

import os
import numpy as np
from .linear_prefix import contiguous_start, prefer_view, LinearPrefix
import torch
from .attention_range import fi_query, fi_scale


def prefix_chunk(queries, pages):
    """FA2 0.6.14, A100, GQA=7, four KV heads, no causal mask.

    A CTA covers 128 packed query positions for these lengths. A wave
    covers 108 CTAs or 27 tiles across the four heads. Keep the default
    split when it already fills the last wave. The largest plan needs
    135 * 128 * 28 * (128 + 1) float32 values, below 256 MiB.
    """
    tiles = (queries*7 + 127)//128
    if pages < 6144 or not 8 <= tiles <= 67:
        return None
    default = max(1, 54//tiles)
    def cost(parts):
        return ((tiles*parts+26)//27)/parts
    best = min(range(default, 135//tiles+1), key=cost)
    if cost(best) < cost(default):
        return (pages+best-1)//best
    return None


def query_hint(q, lengths, tokens):
    """Suggest a subset from the new tokens. Never authorize sharing here.

    Keep the first query for each identical token path at the same position.
    An unseen path cannot have a previously seen child in this step. Only
    the noncausal common read may use the map, after verifying every Q bit.
    """
    if (type(tokens) is not np.ndarray or tokens.ndim != 2 or tokens.dtype != np.int32
            or tokens.shape[0] < len(lengths) or max(lengths) > tokens.shape[1]
            or q[-1] < 64):
        return None
    seen, keep, expand = {}, [], []
    for row, (a,b,end) in enumerate(zip(q,q[1:],lengths)):
        start = end-(b-a)
        if start < 0:
            return None
        if b-a <= 17:
            expand.extend(range(len(keep),len(keep)+b-a))
            keep.extend(range(a,b))
            continue
        parent = -start-1
        for j,token in enumerate(tokens[row,start:end].tolist(),a):
            key = (parent,token)
            parent = seen.get(key)
            if parent is None:
                seen[key] = parent = len(keep)
                keep.append(j)
            expand.append(parent)
    if len(keep) < 16 or len(keep)+16 > q[-1]:
        return None
    return keep, expand


def shared_pages(ids, prefix_pages, total_pages, min_pages=2048):
    """Conservative boundary. Never include a scheduled token or a partial page."""
    rows = len(prefix_pages)
    if (not 2 <= rows <= 32 or len(total_pages) != rows or ids.ndim != 2
            or ids.shape[0] != rows or ids.dtype != np.int32
            or min(prefix_pages) < min_pages or ids.shape[1] < min(prefix_pages)
            or any(prefix < 0 or prefix >= total
                   for prefix, total in zip(prefix_pages, total_pages))):
        return 0
    data = ids[:, :min(prefix_pages)]
    mismatch = np.flatnonzero((data[1:] != data[0]).any(axis=0))
    shared = int(mismatch[0]) if mismatch.size else data.shape[1]
    # Keep the split fixed across steps until another 2,048 positions
    # are shared. Decline uneven batches with little common work.
    # For wide batches the rounding cost is paid on every private row.
    granularity = 16 if rows > 4 else 128
    shared = shared // granularity * granularity
    if shared < min_pages or shared * 5 < max(total_pages) * 4:
        return 0
    return shared


class SharedDecode:
    def __init__(self, ws, scale, stats, *, graph_pages=0, graph_rows=4, waves=False):
        from flashinfer import BatchPrefillWithPagedKVCacheWrapper
        from flashinfer.cascade import merge_state_in_place
        self.merge = merge_state_in_place
        self.scale = scale
        self.stats = stats
        # The prefix and suffix execute serially on the current CUDA stream.
        # Only their floating-point scratch space can be shared.
        def wrapper(rows):
            buffers = {}
            if graph_pages:
                def ids(n):
                    return torch.empty(n, device=ws.device, dtype=torch.int32)
                buffers = dict(use_cuda_graph=True, qo_indptr_buf=ids(rows+1),
                    paged_kv_indptr_buf=ids(rows+1), paged_kv_indices_buf=ids(rows*graph_pages),
                    paged_kv_last_page_len_buf=ids(rows))
            return BatchPrefillWithPagedKVCacheWrapper(ws, "NHD", backend="fa2", **buffers)
        self.graph_pages = graph_pages
        self.waves = waves and not graph_pages and ws.nbytes >= 256 << 20
        self.common = wrapper(1)
        self.compact = self.mapping = None
        self.linear=self.linear_small=None
        self.begin=None
        self.can_view=(torch.cuda.get_device_capability(ws.device)==(8,0) and
                       torch.cuda.get_device_properties(ws.device).multi_processor_count==108)
        self.ws = ws
        self.prefix_host = None
        self.prefix_queries = None
        self.reused = False
        self.graph_rows = graph_rows
        self.suffix = wrapper(graph_rows)
        self.capacity = graph_rows if graph_pages else 2048
        self.tmp = torch.empty((self.capacity,28,128),dtype=torch.bfloat16,device=ws.device)
        self.lse = torch.empty((2,self.capacity,28),dtype=torch.float32,device=ws.device)

    def plan(self, table, plan, *, host=None, audit=False, tokens=None):
        self.mapping = None
        q, pages, last = plan
        rows = len(last)
        if (not 2 <= rows <= 32 or len(q) != rows+1 or len(pages) != rows+1
                or not 0 < q[-1] <= self.capacity or q[0] or pages[0]
                or table.ndim != 2 or table.shape[0] != rows or not table.is_cuda
                or table.dtype != torch.int32 or table.stride(1) != 1):
            return False
        if self.graph_pages and (rows != self.graph_rows or list(q) != list(range(rows+1))):
            return False
        totals = [b-a for a,b in zip(pages,pages[1:])]
        if self.graph_pages and max(totals) > self.graph_pages:
            return False
        lengths = [(p-1)*16+n for p,n in zip(totals,last)]
        starts = [(n-(b-a))//16 for n,a,b in zip(lengths,q,q[1:])]
        limit = min(starts)
        if (limit < 2048 or limit*5 < max(totals)*4 or max(totals)>table.shape[1]
                or any(not 1 <= n <= 16 for n in last)
                or any(not 1 <= b-a <= 64 for a,b in zip(q,q[1:]))):
            return False
        # The connector has committed this step's table. Read the active
        # rectangle once for all layers, including after row compaction.
        if host is None:
            data = table[:, :limit].cpu().numpy()
            self.stats["shared_readbacks"] += 1
        else:
            data = host[:, :limit]
            if audit:
                if not np.array_equal(data, table[:, :limit].cpu().numpy()):
                    raise RuntimeError("packed shared page table mismatch")
                self.stats["shared_audits"] += 1
            self.stats["shared_mirrors"] += 1
        k = shared_pages(data, starts, totals)
        if not k:
            return False
        self.tail_ids = torch.cat([table[j,k:n] for j,n in enumerate(totals)])
        def ints(x):
            return torch.tensor(x, dtype=torch.int32, device="cpu")
        dtype = torch.bfloat16
        args = dict(sm_scale=fi_scale(self.scale),q_data_type=dtype,kv_data_type=dtype)
        # The common plan only depends on total query count and the
        # physical page sequence. Its private integer workspace persists.
        # Never retain a view into the next submission's mutable row.
        self.reused = (self.prefix_queries == q[-1] and
                       np.array_equal(self.prefix_host, data[0, :k]))
        if not self.reused:
            self.prefix_host = None
            self.ids = table[0, :k].clone()
            common = {}
            if self.waves:
                chunk = prefix_chunk(q[-1], k)
                if chunk is not None:
                    common['fixed_split_size'] = chunk
                    self.stats['shared_split_plans'] += 1
            self.common.plan(ints([0,q[-1]]),ints([0,k]),self.ids,ints([16]),
                             28,4,128,16,causal=False,**args,**common)
            self.prefix_host = data[0, :k].copy()
            self.prefix_queries = q[-1]
        else:
            self.stats['shared_plan_reuses'] += 1
        self.begin=None
        self.verify_view=audit and not self.graph_pages
        if (self.can_view and os.getenv('DKV_LINEAR_PREFIX','1')=='1'
                and prefer_view(q[-1], k, bool(self.graph_pages))):
            self.begin=contiguous_start(self.prefix_host)
        if self.begin is not None:
            if self.linear is None:
                self.linear=LinearPrefix(self.ws,bool(self.graph_pages))
            choice=prefix_chunk(q[-1],k) if self.waves else None
            self.linear.plan(q[-1],k,args,choice)
            self.stats['linear_steps']+=1
        if tokens is not None and not self.graph_pages and k >= 6144:
            hint = query_hint(q, lengths, tokens)
            if hint is not None:
                if self.compact is None:
                    from flashinfer import BatchPrefillWithPagedKVCacheWrapper
                    self.compact = BatchPrefillWithPagedKVCacheWrapper(self.ws, "NHD", backend="fa2")
                keep, expand = hint
                m = len(keep)
                chunk = prefix_chunk(m, k) if self.waves else None
                extra = {} if chunk is None else {'fixed_split_size': chunk}
                self.compact.plan(ints([0,m]),ints([0,k]),self.ids,ints([16]),
                                  28,4,128,16,causal=False,**args,**extra)
                if self.begin is not None:
                    if self.linear_small is None:
                        self.linear_small=LinearPrefix(self.ws,False)
                    self.linear_small.plan(m,k,args,chunk)
                self.mapping = torch.tensor(keep+expand, dtype=torch.int64,
                    device=table.device).split([m, q[-1]])
                self.check = audit
                self.stats['compact_plans'] += 1
        self.suffix.plan(ints(q),ints([v-i*k for i,v in enumerate(pages)]),
                         self.tail_ids,ints(last),28,4,128,16,causal=True,**args)
        self.stats['shared_steps'] += 1
        self.stats['shared_ws_mib'] = self.ws.nbytes >> 20
        self.stats['shared_positions'] += k*16*(rows-1)
        return True

    def graph_key(self):
        # The graph owns the same workspaces and index tensors throughout.
        # FA2 may change the split plan. Never use a graph across changes
        # in its scalar dispatch metadata, even for identical batch shapes.
        if not self.graph_pages:
            return None
        plans = [getattr(v, "_plan_info", None) for v in (self.common, self.suffix)]
        if getattr(self, 'begin', None) is not None:
            plans.append(getattr(self.linear.op, "_plan_info", None))
            plans.append((self.begin,self.linear.pages,self.linear.split))
        # Depending on the binding these are Python lists or TVM FFI
        # Arrays. Snapshot their integer values, never container identity.
        if any(not isinstance(v, Sequence) or isinstance(v, (bytes, bytearray, str))
               or not 0 < len(v) <= 128 for v in plans):
            return None
        key = tuple(map(tuple, plans))
        return key if all(type(i) is int for part in key for i in part) else None

    def prefix_read(self,q,kv,pair,out,lse,small=False):
        paged=self.compact if small else self.common
        if self.begin is None:
            paged.run(q,pair,out=out,lse=lse,return_lse=True)
            return
        linear=self.linear_small if small else self.linear
        linear.run(q,kv,self.begin,out,lse)
        self.stats['linear_layers']+=1
        if self.verify_view:
            ref=torch.empty_like(out)
            logs=torch.empty_like(lse)
            paged.run(q,pair,out=ref,lse=logs,return_lse=True)
            if not torch.equal(ref,out) or not torch.equal(logs,lse):
                raise RuntimeError("contiguous prefix and paged output or LSE differ")
            self.stats['linear_checks']+=1

    def compact_read(self, q, kv, pair, out, a, buf, b):
        keep, expand = self.mapping
        m = len(keep)
        selected = q.index_select(0, keep)
        back = selected.index_select(0, expand)
        # The physical history is identical by construction. Check actual
        # scaled BF16 queries afresh at every layer, including signed zeros.
        if not torch.equal(q.view(torch.int16), back.view(torch.int16)):
            self.mapping = None
            self.stats['compact_declined'] += 1
            return False
        self.prefix_read(selected,kv,pair,buf[:m],b[:m],small=True)
        torch.index_select(buf[:m], 0, expand, out=out)
        torch.index_select(b[:m], 0, expand, out=a)
        if self.check:
            # Independent evaluation of each original Q using this exact
            # split and tile shape. Overlap the last chunk to avoid padding.
            for start in range(0,len(q),m):
                i = min(start,len(q)-m)
                self.compact.run(q[i:i+m], pair, out=buf[:m], lse=b[:m], return_lse=True)
                if not torch.equal(buf[:m],out[i:i+m]) or not torch.equal(b[:m],a[i:i+m]):
                    raise RuntimeError("shared prefix state or LSE mismatch")
            self.stats['compact_checks'] += 1
        self.stats['compact_layers'] += 1
        self.stats['compact_saved'] += len(q)-m
        return True

    def run(self, q, kv, out):
        t = len(q)
        buf = self.tmp[:t]
        a,b = self.lse[0,:t], self.lse[1,:t]
        pair = kv.split(128,dim=-1)
        q=fi_query(q)
        if self.mapping is None or not self.compact_read(q, kv, pair, out, a, buf, b):
            self.prefix_read(q,kv,pair,out,a)
        self.suffix.run(q, pair, out=buf, lse=b, return_lse=True)
        self.merge(out, a, buf, b)
        self.stats['shared_layers'] += 1
