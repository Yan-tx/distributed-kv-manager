"""Opt-in single-device CUDA capture for pure Qwen2 decode.

Prefills, mixed steps, KV lookups, writes and publication always go through
the ordinary layer hooks. A full forward is replayable only after the worker
confirms the absence of all connector work and stable CUDA input pointers.
"""
from dataclasses import fields
import os

import torch


def tensor_key(x):
    if not isinstance(x, torch.Tensor) or not x.is_cuda:
        raise ValueError('expected CUDA input')
    return (x.data_ptr(), x.shape, x.stride(), x.dtype, x.device)


def signature(md, ids, positions, mapping, max_len):
    if (md.max_query_len != 1 or not 1 <= md.num_actual_tokens <= 32
            or md.num_actual_tokens!=ids.numel() or positions.numel()!=ids.numel()
            or md.causal is not True or md.use_cascade or md.sliding_window not in (None,(-1,-1))
            or not 0 < md.max_seq_len <= max_len):
        return None
    # Match the native graph bound. Real lengths and block tables are CUDA
    # tensors, updated on the model stream by vLLM before every replay.
    if md.block_table.shape[-1]*16 < max_len:
        return None
    key = [tensor_key(ids), tensor_key(positions), tensor_key(mapping)]
    for prop in fields(md):
        v = getattr(md, prop.name)
        if prop.name=='max_seq_len':
            key.append(max_len)
        elif isinstance(v,torch.Tensor):
            key.append(tensor_key(v))
        elif v is None or isinstance(v,(bool,int,float)) or (prop.name=="sliding_window" and v==(-1,-1)):
            key.append(v)
        else:
            return None
    return tuple(key)


class Decode:
    def __init__(self, original, lease, max_len, *, bypass_at=0, route=None):
        self.original = original
        self.lease = lease
        self.max_len = max_len
        self.bypass_at = bypass_at
        self.stream = torch.cuda.Stream()
        self.graphs = {}
        self.route = route if os.getenv("DKV_SHARED_GRAPH", "1") == "1" else None
        self.long_graphs = {}
        self.long_warm = set()
        self.warm = set()
        self.validated = set()
        self.check = os.getenv('DKV_VERIFY_GRAPH') == '1'
        self.short_graph = os.getenv('DKV_SHORT_GRAPH', '1') == '1'

    def _shared(self, md, key, kwargs):
        route = self.route
        if route is None:
            return self.original(**kwargs)
        if md.num_actual_tokens in (4, 8, 16, 32):
            route.stats['shared_graph_candidates'] += 1
        plan_key = route.prepare_graph(md)
        if plan_key is None:
            return self.original(**kwargs)
        route.stats['shared_graph_plans'] += 1
        key = (key, plan_key)
        if key not in self.long_graphs and len(self.long_graphs) >= 8:
            return self.original(**kwargs)

        def execute():
            route.graph_md = md
            route.graph_layers = 0
            try:
                hidden = self.original(**kwargs)
                if not isinstance(hidden, torch.Tensor) or route.graph_layers != 28:
                    raise RuntimeError("incomplete shared graph forward")
                return hidden
            finally:
                route.graph_md = None

        s = route.stats
        s['shared_steps'] += 1
        s['shared_plan_reuses'] += int(route.graph_kernel.reused)
        s['shared_mirrors'] += 1
        s['shared_audits'] += int(route.audit)
        s['shared_layers'] += 28
        s['long_decode'] += 28
        s['shared_positions'] += route.graph_kernel.ids.numel()*16*(md.num_actual_tokens-1)
        if key not in self.long_warm:
            if len(self.long_warm) < 16:
                self.long_warm.add(key)
            return execute()
        if key not in self.long_graphs:
            graph = torch.cuda.CUDAGraph()
            current = torch.cuda.current_stream()
            self.stream.wait_stream(current)
            try:
                with torch.cuda.stream(self.stream):
                    graph.capture_begin(capture_error_mode='thread_local')
                    try:
                        out = execute()
                    finally:
                        graph.capture_end()
            finally:
                current.wait_stream(self.stream)
            self.long_graphs[key] = graph, out
            self.lease.captures += 1
            s['shared_graph_captures'] += 1
        graph, out = self.long_graphs[key]
        graph.replay()
        self.lease.replays += 1
        s['shared_graph_replays'] += 1
        if self.check:
            reference = self.original(**kwargs)
            if not torch.equal(reference, out):
                raise RuntimeError("shared graph differs from eager hidden states")
            self.lease.checked += 1
            s['shared_graph_checks'] += 1
        return out

    def __call__(self, *args, **kwargs):
        if not self.lease.decode or args:
            return self.original(*args, **kwargs)
        # The authorization is good for one model call only.
        self.lease.decode = False
        self.lease.eligible += 1
        from vllm.forward_context import get_forward_context
        ctx = get_forward_context()
        ids, pos = kwargs.get('input_ids'), kwargs.get('positions')
        if (not isinstance(ctx.attn_metadata, dict) or not isinstance(ctx.slot_mapping, dict)
                or len(ctx.attn_metadata)!=28 or set(ctx.slot_mapping)!=set(ctx.attn_metadata)
                or ids is None or pos is None or any(v is not None for k,v in kwargs.items()
                                                   if k not in ('input_ids','positions'))):
            return self.original(*args, **kwargs)
        md = next(iter(ctx.attn_metadata.values()))
        if (type(md).__name__!='FlashAttentionMetadata'
                or any(v is not md for v in ctx.attn_metadata.values())):
            return self.original(*args, **kwargs)
        mapping = next(iter(ctx.slot_mapping.values()))
        if any(x is not mapping for x in ctx.slot_mapping.values()):
            return self.original(*args, **kwargs)
        try:
            # Keep short pure decodes in a separate graph. Its upper bound
            # participates in the signature, including across the 2K edge.
            limit = (2048 if self.short_graph and md.max_seq_len <= 2048 < self.max_len
                     else self.max_len)
            key = signature(md, ids, pos, mapping, limit)
        except (AttributeError, ValueError, TypeError):
            key = None
        if self.bypass_at and md.max_seq_len >= self.bypass_at and key is not None:
            return self._shared(md, key, kwargs)
        if key is None or md.num_actual_tokens > 4 or (key not in self.graphs and len(self.graphs)>=4):
            return self.original(*args, **kwargs)
        if key not in self.warm:
            if len(self.warm)<8:
                self.warm.add(key)
            return self.original(*args, **kwargs)
        if key not in self.graphs:
            graph = torch.cuda.CUDAGraph()
            current = torch.cuda.current_stream()
            self.stream.wait_stream(current)
            saved = md.max_seq_len
            try:
                md.max_seq_len = limit
                with torch.cuda.stream(self.stream):
                    graph.capture_begin(capture_error_mode='thread_local')
                    try:
                        out = self.original(*args, **kwargs)
                    finally:
                        graph.capture_end()
            finally:
                md.max_seq_len = saved
                current.wait_stream(self.stream)
            if not isinstance(out, torch.Tensor):
                raise RuntimeError('unexpected decode output')
            self.graphs[key] = graph, out
            self.lease.captures += 1
        graph, out = self.graphs[key]
        graph.replay()
        self.lease.replays += 1
        if self.check:
            # An eager replay of the same step is idempotent for this backend.
            # Audit mode is excluded from timing summaries.
            reference = self.original(*args, **kwargs)
            if not torch.equal(reference,out):
                raise RuntimeError('decode graph differs from eager hidden states')
            self.lease.checked += 1
        return out
