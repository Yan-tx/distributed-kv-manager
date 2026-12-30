"""Single and ragged A100 BF16 attention for the vLLM 0.26 Qwen2 layout.

Runs inside the original forward hook, after the vLLM cache update and the
connector's layer-read fence. The persistent tensor and page order never
change. Only identical physical prefix plans can persist across steps.
"""
import os

import torch
from .attention_range import fi_query, fi_scale

from . import dense_sm80, last_rows


def route(md):
    if (md is None or md.max_query_len <= 1 or md.causal is not True
            or md.num_actual_tokens != md.max_query_len or md.use_cascade
            or md.sliding_window not in (None, (-1, -1))
            or md.query_start_loc.numel() != 2 or md.seq_lens.numel() != 1
            or md.mm_prefix_range_tensor is not None or md.rswa_prefix_lens is not None
            or md.dcp_context_kv_lens is not None or md.block_table.ndim != 2
            or md.block_table.shape[0] != 1 or md.block_table.dtype != torch.int32):
        return None
    if md.max_query_len >= 1024:
        return 'dense'
    if md.max_seq_len >= 4096:
        return 'paged'
    return None


LONG_QUERY = 32768


# Qwen2 GQA on A100. At a full 32 x 64, the native FA2 kernel
# wins both long-context sweeps. Leave the last band to native attention.
MAX_SHARED_QUERIES = 1920


def shared_candidate(plan):
    # A ragged admission can include many single-token decodes. Native FA2
    # otherwise makes every row pay for the longest query in the batch.
    q, pages, last = plan
    rows = len(last)
    if (not 2 <= rows <= 32 or len(pages) != rows + 1 or len(q) != rows+1
            or q[0] or q[-1] > MAX_SHARED_QUERIES):
        return False
    sizes = [b-a for a,b in zip(q,q[1:])]
    if min(sizes) < 1 or max(sizes) > 64:
        return False
    smallest = min(b-a for a,b in zip(pages,pages[1:]))
    if max(sizes) > 17:
        return smallest >= 6144
    if rows == 2:
        return False
    if rows == 3:
        return q[-1] == 3 and smallest >= 12288
    return smallest >= 6144


def verification_plan(md, runner, limit, *, long_decode=False, max_query=17, long_min=LONG_QUERY):
    """Build a ragged paged plan from the current synchronous vLLM step."""
    single_step = (long_decode and md is not None and md.max_query_len == 1
                   and md.max_seq_len >= long_min)
    if (runner is None or md is None or not (single_step or 1 < md.max_query_len <= max_query)
            or md.causal is not True or md.use_cascade or runner.use_async_scheduling
            or md.sliding_window not in (None, (-1,-1)) or md.mm_prefix_range_tensor is not None
            or md.rswa_prefix_lens is not None or md.dcp_context_kv_lens is not None
            or md.block_table.ndim != 2 or md.block_table.dtype != torch.int32
            or md.query_start_loc.data_ptr()!=runner.query_start_loc.gpu.data_ptr()
            or md.seq_lens.data_ptr()!=runner.seq_lens.data_ptr()):
        return None
    rows=md.seq_lens.numel()
    if (not (1 if single_step else 2) <= rows <= 32 or rows != md.block_table.shape[0]
            or md.query_start_loc.numel()!=rows+1 or rows != runner.input_batch.num_reqs):
        return None
    q=runner.query_start_loc.np[:rows+1].tolist()
    lens=runner.optimistic_seq_lens_cpu[:rows].tolist()
    sizes=[b-a for a,b in zip(q,q[1:])]
    if (q[0]!=0 or q[-1]!=md.num_actual_tokens or min(sizes)<1
            or max(sizes)!=md.max_query_len or max(lens)!=md.max_seq_len
            or max(lens)>min(limit,md.block_table.shape[1]*16)
            or any(size>n for size,n in zip(sizes,lens))):
        return None
    pages=[0]
    for n in lens:
        pages.append(pages[-1]+(n+15)//16)
    return q,pages,[1+(n-1)%16 for n in lens]


def host_table(md, runner, candidate):
    """Only the stock, synchronous single-row input commit owns this mirror."""
    if (runner is None or candidate is None or candidate[0] != md.max_query_len
            or runner.use_async_scheduling or runner.input_batch.num_reqs != 1
            or len(runner.input_batch.block_table.block_tables) != 1
            or md.query_start_loc.data_ptr() != runner.query_start_loc.gpu.data_ptr()
            or md.seq_lens.data_ptr() != runner.seq_lens.data_ptr()
            or runner.query_start_loc.np[:2].tolist() != [0, md.max_query_len]
            or int(runner.optimistic_seq_lens_cpu[0]) != md.max_seq_len):
        return None
    table = runner.input_batch.block_table[0]
    count = (md.max_seq_len + 15) // 16
    if (table.block_size != 16 or table.blocks_per_kv_block != 1
            or table.dcp_world_size != 1 or table.pcp_world_size != 1
            or table.num_blocks_per_row[0] < count
            or md.block_table.data_ptr() != table.block_table.gpu.data_ptr()
            or md.block_table.stride(1) != 1):
        return None
    return table.get_numpy_array()[0, :count]


def page_span(pages, count, capacity):
    """Return a linear base only for a complete run, plus its required extent."""
    if pages.shape != (count,) or count == 0:
        raise ValueError('incomplete KV page mapping')
    end = int(pages.max()) + 1
    if int(pages.min()) < 0 or end > capacity:
        raise ValueError('out-of-bounds KV page')
    start = int(pages[0]) if (pages[1:] == pages[:-1] + 1).all() else None
    return start, end


def prefer_direct(free, keep, n):
    """Budget for one layer, with a configurable reserve for the rest of the job."""
    return free < keep + ((n + 15) // 16) * 32768


class Prefill:
    def __init__(self, cfg, lease, mode, runner=None, *, long_decode=False, test_heads=False, output_runner=None, artifact=None):
        import flashinfer
        from vllm.v1.attention.backends.flash_attn import FlashAttentionImpl
        if (torch.cuda.get_device_capability() != (8, 0)
                or cfg.model_config.hf_config.model_type != 'qwen2'
                or str(cfg.model_config.dtype) != 'torch.bfloat16'
                or mode not in ('both', 'dense', 'paged')):
            raise ValueError('unsupported DKV attention profile')
        self.limit = cfg.model_config.max_model_len
        self.mode = mode
        self.runner = runner
        self.long_decode = long_decode
        self.heads = 4 if test_heads else 28
        self.stats = lease.attention = dict(dense=0, paged=0, multi=0, long_decode=0, fallback=0, views=0, peak_bytes=0)
        self.stats.update(sm80=0, last_blocks=0, skipped_rows=0)
        self.stats.update(aligned=0, direct_pages=0, avoided_gather_bytes=0,
                          host_tables=0, table_copies=0, audited_tables=0,
                          auto_direct=0, auto_gather=0, allocation_retries=0,
                          dense_plans=0, index_copies=0, index_waits=0)
        self.overlap = os.getenv("DKV_PREFILL_PIPELINE", "1") == "1"
        self.aligned = os.getenv("DKV_SM80_ALIGNED", "1") == "1"
        mode_pages = os.getenv("DKV_DIRECT_PAGES", "auto")
        if mode_pages not in ("0", "1", "auto"):
            raise ValueError("invalid DKV_DIRECT_PAGES")
        self.direct = None if mode_pages == "auto" else mode_pages == "1"
        self.keep = int(os.getenv("DKV_GATHER_HEADROOM_MIB", "4096")) << 20
        if self.keep < 0:
            raise ValueError("negative DKV_GATHER_HEADROOM_MIB")
        self.audit = os.getenv("DKV_PREFILL_AUDIT", "0") == "1"
        self.mirror = None
        self.last = None
        self.kernel = None
        waves = (self.long_decode and self.heads == 28 and self.runner is not None
                 and os.getenv("DKV_SHARED_KV", "1") == "1"
                 and os.getenv("DKV_PREFIX_WAVES", "1") == "1"
                 and getattr(flashinfer, '__version__', '') == '0.6.14'
                 and torch.cuda.get_device_capability() == (8,0)
                 and torch.cuda.get_device_properties(0).multi_processor_count == 108
                 and torch.cuda.mem_get_info()[0] > (2 << 30))
        if waves:
            try:
                self.ws = torch.empty(256 << 20, dtype=torch.uint8, device='cuda')
            except torch.cuda.OutOfMemoryError:
                waves = False
        if not waves:
            self.ws = torch.empty(128 << 20, dtype=torch.uint8, device='cuda')
        self.stats.update(shared_split_plans=0, shared_ws_mib=self.ws.nbytes >> 20)
        self.compact = os.getenv("DKV_COMPACT_QUERY", "1") == "1"
        self.stats.update(linear_steps=0,linear_layers=0,linear_checks=0,linear_graph_steps=0,compact_plans=0, compact_layers=0, compact_saved=0,
                          compact_declined=0, compact_checks=0)
        self.paged = flashinfer.BatchPrefillWithPagedKVCacheWrapper(self.ws, 'NHD', backend='fa2')
        self.dense = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(self.ws, 'NHD', backend='fa2')
        self.active = None
        self.shared = None
        self.graph_kernel = None
        self.graph_kernels = {}
        self.graph_md = None
        self.graph_layers = 0
        self.stats.update(shared_graph_candidates=0, shared_graph_plans=0,
                          shared_graph_replays=0, shared_graph_captures=0,
                          shared_graph_checks=0)
        self.use_shared = False
        self.declined = None
        self.stats.update(shared_plan_reuses=0, shared_steps=0, shared_layers=0, shared_positions=0,
                          shared_mirrors=0, shared_readbacks=0, shared_audits=0)
        layers = [m.impl for m in cfg.compilation_config.static_forward_context.values()
                  if type(getattr(m, 'impl', None)) is FlashAttentionImpl]
        if len(layers) != 28 or len({id(i) for i in layers}) != len(layers):
            raise ValueError('expected 28 independent attention layers')
        self.scale = layers[0].scale
        if (self.long_decode and self.heads == 28 and self.runner is not None
                and os.getenv("DKV_SHARED_KV", "1") == "1"):
            from .shared_decode import SharedDecode
            self.shared = SharedDecode(self.ws, self.scale, self.stats, waves=waves)
        for impl in layers:
            if ((impl.num_heads, impl.num_kv_heads, impl.head_size) != (self.heads, 4, 128)
                    or impl.scale != self.scale or impl.sliding_window != (-1, -1)
                    or impl.alibi_slopes is not None or impl.logits_soft_cap
                    or impl.sinks is not None or impl.dcp_world_size != 1
                    or impl.kv_sharing_target_layer_name is not None):
                raise ValueError('unsupported attention layer')
            impl.forward = self.wrap(impl.forward)
        if self.heads == 28 and mode in ('both', 'dense'):
            self.kernel = dense_sm80.initialize(os.getenv("DKV_DENSE_SM80", "auto"), artifact)
            if output_runner is not None and os.getenv("DKV_LAST_ROWS", "1") == "1":
                from vllm.v1.worker.gpu_model_runner import GPUModelRunner
                if (self.overlap and type(output_runner) is GPUModelRunner
                        and getattr(output_runner._prepare_inputs, '__func__', None)
                        is GPUModelRunner._prepare_inputs):
                    self.mirror = output_runner
                self.last = last_rows.install(output_runner, cfg, layers, overlap=self.overlap)
        # Compile both operators at engine initialization on synthetic tensors.
        # Neither reads the real arena, publishes KV nor preloads a test input.
        q = torch.zeros((8, self.heads, 128), dtype=torch.bfloat16, device='cuda')
        kv = torch.zeros((1, 16, 4, 256), dtype=q.dtype, device=q.device)
        for path in ('dense', 'paged'):
            self.plan(path, 8, 16, torch.zeros(1, device='cuda', dtype=torch.int32), len(kv))
            self.run(path, q, kv, torch.empty_like(q))
        torch.cuda.synchronize()
        self.stats.update(dict.fromkeys(self.stats, 0))

    def dense_plan(self, t, cut):
        if self.planned == (t, cut):
            return
        def pair(length):
            return torch.tensor([0, length], dtype=torch.int32, device='cpu')
        self.dense.plan(pair(t), pair(self.n), self.heads, 4, 128, causal=True,
                        sm_scale=fi_scale(self.scale), q_data_type=torch.bfloat16,
                        kv_data_type=torch.bfloat16, disable_split_kv=cut)
        self.planned = (t, cut)
        self.stats['dense_plans'] += 1

    def plan(self, path, t, n, idx, capacity, host=None):
        self.ids, self.n = idx, n
        self.planned = None
        if path == 'dense':
            if host is None:
                host = idx.cpu().numpy()
                self.stats['table_copies'] += 1
            else:
                self.stats['host_tables'] += 1
                if self.audit:
                    if not (idx.cpu().numpy() == host).all():
                        raise RuntimeError("KV block table mirror mismatch")
                    self.stats['audited_tables'] += 1
            self.start, self.extent = page_span(host, (n + 15) // 16, capacity)
            self.read_pages = self.direct
            if (self.start is None and self.kernel is not None and self.direct is None
                    and n % 64 == 0 and idx.is_cuda):
                # One free-memory query per fragmented step, never per layer.
                # Keep the contiguous fast path free of allocator queries.
                free, _ = torch.cuda.mem_get_info(idx.device)
                self.read_pages = prefer_direct(free, self.keep, n)
                self.stats['auto_direct' if self.read_pages else 'auto_gather'] += 1
            # FlashInfer plans are local to this step and built on first use.
            if not self.overlap or self.kernel is None:
                self.dense_plan(t, False)
        else:
            def ints(*args):
                return torch.tensor(args, dtype=torch.int32, device='cpu')
            self.paged.plan(ints(0, t), ints(0, idx.numel()), idx,
                            ints(1 + (n - 1) % 16), self.heads, 4, 128, 16, causal=True,
                            sm_scale=fi_scale(self.scale), q_data_type=torch.bfloat16,
                            kv_data_type=torch.bfloat16)

    def prepare_graph(self, md):
        if (self.shared is None or md.max_query_len != 1 or md.num_actual_tokens not in (4, 8, 16, 32)
                or self.mode not in ("both", "paged")):
            return None
        plan = verification_plan(md, self.runner, self.limit, long_decode=True)
        if plan is None or not shared_candidate(plan):
            return None
        from .packed_inputs import PackedInputs
        prepare = self.runner._prepare_inputs
        if not isinstance(prepare, PackedInputs):
            return None
        host = prepare.committed_table(md.block_table)
        if host is None:
            return None
        width = md.num_actual_tokens
        if width not in self.graph_kernels:
            from collections import Counter
            from .shared_decode import SharedDecode
            # Each captured batch size owns its fixed-address auxiliary arrays.
            self.graph_kernels[width] = SharedDecode(self.ws, self.scale, Counter(),
                graph_pages=(self.limit+15)//16, graph_rows=width)
        self.graph_kernel = self.graph_kernels[width]
        if self.graph_kernel.plan(md.block_table, plan, host=host, audit=self.audit):
            if self.graph_kernel.begin is not None:
                self.stats['linear_graph_steps']+=1
            return self.graph_kernel.graph_key()
        return None

    def plan_multi(self, md, plan):
        self.use_shared = False
        if self.shared is not None and shared_candidate(plan):
            from .packed_inputs import PackedInputs
            prepare = self.runner._prepare_inputs
            host = prepare.committed_table(md.block_table) if isinstance(prepare, PackedInputs) else None
            tokens = self.runner.input_batch.token_ids_cpu if self.compact and md.max_query_len > 17 else None
            self.use_shared = self.shared.plan(md.block_table, plan, host=host, audit=self.audit, tokens=tokens)
        if self.use_shared:
            return True
        if md.max_query_len > 17 or len(plan[2]) > 4:
            return False
        q,pages,last=plan
        # No KV gathering. Join only the page IDs, once for all 28 layers.
        self.ids=torch.cat([md.block_table[i,:b-a] for i,(a,b)
                            in enumerate(zip(pages,pages[1:]))])
        def ints(x):return torch.tensor(x, dtype=torch.int32,device="cpu")
        self.paged.plan(ints(q),ints(pages),self.ids,ints(last),self.heads,4,128,16,
                        causal=True,sm_scale=fi_scale(self.scale),q_data_type=torch.bfloat16,
                        kv_data_type=torch.bfloat16)
        return True

    def direct_layer(self, q, kv, out):
        if not dense_sm80._execute_checked_pages(
                self.kernel, q, kv, self.ids, self.n, out, self.scale):
            return False
        self.stats['sm80'] += 1
        self.stats['direct_pages'] += 1
        self.stats['avoided_gather_bytes'] += self.ids.numel() * 32768
        return True

    def run(self, path, q, kv, out):
        if path == 'dense':
            if self.extent > len(kv):
                raise ValueError('KV page exceeds this layer')
            cut = self.last.cut if self.last is not None else 0
            if cut:
                self.stats['last_blocks'] += 1
                self.stats['skipped_rows'] += cut
                out[:cut].zero_()
                q, out = q[cut:], out[cut:]
            if self.start is not None:
                part = kv.narrow(0, self.start, self.ids.numel())
                self.stats['views'] += 1
            else:
                if self.read_pages and self.direct_layer(q, kv, out):
                    return
                # Another workload can consume headroom between the budget
                # check and allocation. Retry only a failed empty allocation,
                # never an already submitted gather or attention kernel.
                try:
                    part = torch.empty((len(self.ids), 16, 4, 256),
                                       dtype=kv.dtype, device=kv.device)
                except torch.cuda.OutOfMemoryError:
                    if (self.direct is not None or self.read_pages
                            or not self.direct_layer(q, kv, out)):
                        raise
                    self.read_pages = True
                    self.stats['allocation_retries'] += 1
                    return
                torch.index_select(kv, 0, self.ids, out=part)
                self.stats['peak_bytes'] = max(self.stats['peak_bytes'], part.nbytes)
            active = part.view(-1, 4, 256)[:self.n]
            if (self.start is not None and dense_sm80.execute(
                    self.kernel, q, active, out, self.scale, aligned=self.aligned)):
                self.stats['sm80'] += 1
                self.stats['aligned'] += int(self.aligned and self.n % 64 == 0)
                return
            self.dense_plan(len(q), bool(cut))
            self.dense.run(fi_query(q), *active.split(128, dim=-1), out=out)
        elif path == 'multi' and self.use_shared:
            self.shared.run(q, kv, out)
        else:
            self.paged.run(fi_query(q), kv.split(128, dim=-1), out=out)

    def wrap(self, original):
        def forward(layer, query, key, value, kv_cache, attn_metadata, output,
                    output_scale=None, output_block_scale=None):
            md = attn_metadata
            if self.graph_md is not None:
                if (self.graph_md is not md or query.shape != (md.num_actual_tokens,28,128)
                        or query.dtype != torch.bfloat16 or kv_cache.dtype != query.dtype
                        or output.shape != query.shape or output.dtype != query.dtype
                        or output_scale is not None or output_block_scale is not None
                        or kv_cache.shape[1:] != (4,16,256)
                        or not kv_cache.transpose(1,2).is_contiguous()):
                    raise RuntimeError("incompatible shared graph attention")
                self.graph_kernel.run(query, kv_cache.transpose(1,2), output)
                self.graph_layers += 1
                return output
            path = route(md)
            plan = None
            if (path is None and self.declined is not md and self.runner is not None and self.mode in ('both','paged')
                    and not torch.cuda.is_current_stream_capturing()):
                if self.active is md and md is not None:
                    path = 'multi'
                else:
                    plan = verification_plan(md, self.runner, self.limit, long_decode=self.long_decode,
                                             max_query=64 if self.shared is not None else 17)
                    if plan is not None:
                        path = 'multi'
            if (path is None or (path != 'multi' and self.mode not in ('both', path))
                    or output_scale is not None or output_block_scale is not None
                    or kv_cache.shape[1:] != (4, 16, 256)
                    or query.dtype != torch.bfloat16 or kv_cache.dtype != query.dtype
                    or not kv_cache.transpose(1, 2).is_contiguous()
                    or torch.cuda.is_current_stream_capturing()):
                if md is not None and md.max_query_len > 1:
                    self.stats['fallback'] += 1
                return original(layer, query, key, value, kv_cache, md, output,
                                output_scale, output_block_scale)
            if plan is not None:
                if not self.plan_multi(md,plan):
                    self.declined = md
                    self.stats['fallback'] += 1
                    return original(layer, query, key, value, kv_cache, md, output,
                                    output_scale, output_block_scale)
                self.active=md
            if self.active is not md:
                # vLLM 0.26 _build_attention_metadata uses the maximum of
                # computed + scheduled on the CPU. Here there is exactly one
                # unpadded row, including any candidate tokens, and no CUDA capture.
                # Reading a device scalar here forces a mid-forward barrier.
                n = int(md.max_seq_len)
                pages = (n + 15) // 16
                if not md.max_query_len <= n <= self.limit or pages > md.block_table.shape[1]:
                    raise ValueError('invalid context length')
                indices = md.block_table[0, :pages].contiguous()
                host = None
                if path == 'dense' and self.last is not None:
                    host = host_table(md, self.mirror, self.last.candidate)
                self.plan(path, md.max_query_len, n, indices, len(kv_cache), host)
                self.active = md
            t = md.num_actual_tokens
            if (path == 'dense' and self.last is not None
                    and layer.impl is self.last.impl and t == query.shape[0] == output.shape[0]):
                self.last.cut = self.last.select(t, self.stats)
            self.run(path, query[:t], kv_cache.transpose(1, 2), output[:t])
            category = 'long_decode' if md.max_query_len == 1 else path
            self.stats[category] += 1
            return output
        return forward

    def bind(self, original):
        def call(*args, **kwargs):
            self.active = None
            if self.last is not None:
                self.last.begin()
            try:
                return original(*args, **kwargs)
            finally:
                self.active = self.declined = None
                if self.last is not None:
                    self.last.end()
        return call
