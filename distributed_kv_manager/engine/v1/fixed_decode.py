"""Optional fixed-page reductions for generated tokens in a reproducible service.

Input positions always use vLLM's original batch-invariant prefill. A single
generated query is reduced over groups of the same number of logical pages
whether or not other rows are prefilling or completing. No KV is rewritten.
"""
import torch
from .attention_range import fi_query, fi_scale


def selection(plan, prompts, minimum=16384):
    """Return (row, query offset, pages, last) for one-token generation only."""
    q, p, last = plan
    if (len(q)!=len(p) or len(prompts)!=len(last) or len(q)!=len(last)+1
            or q[0] or p[0] or not 1 <= len(last) <= 4):
        return ()
    selected = []
    for i, length in enumerate(last):
        pages = p[i+1]-p[i]
        count = q[i+1]-q[i]
        end = (pages-1)*16 + length
        if (pages<1 or not 1<=length<=16 or count<=0 or count>end or prompts[i]<=0):
            return ()
        if count==1 and end>prompts[i] and end>=minimum:
            selected.append((i,q[i],pages,length))
    return tuple(selected)


class FixedDecode:
    def __init__(self, runner, cfg, lease, size):
        from flashinfer import BatchPrefillWithPagedKVCacheWrapper
        from vllm.v1.attention.backends.flash_attn import FlashAttentionImpl
        if (size not in (128,256,512) or cfg.speculative_config is not None
                or torch.cuda.get_device_capability() != (8,0)
                or runner.use_async_scheduling or cfg.model_config.max_model_len>262144
                or cfg.scheduler_config.max_num_seqs>4):
            raise ValueError('unsupported fixed-page decode configuration')
        layers=[m.impl for m in cfg.compilation_config.static_forward_context.values()
                if type(getattr(m,'impl',None)) is FlashAttentionImpl]
        if (len(layers)!=28 or len({id(i) for i in layers})!=28 or any(
                (m.num_heads, m.num_kv_heads, m.head_size)!=(28,4,128)
                or m.scale!=layers[0].scale or m.sliding_window!=(-1,-1)
                or m.alibi_slopes is not None or m.logits_soft_cap or m.sinks is not None
                or m.dcp_world_size!=1 or m.kv_sharing_target_layer_name is not None
                or not m.batch_invariant_enabled for m in layers)):
            raise ValueError('incompatible attention implementation')
        self.runner=runner
        self.limit=cfg.model_config.max_model_len
        self.scale=layers[0].scale
        self.size=size
        self.ws=torch.empty(128<<20,dtype=torch.uint8,device='cuda')
        self.fi=BatchPrefillWithPagedKVCacheWrapper(self.ws,'NHD',backend='fa2')
        self.stats=lease.attention=dict(fixed_pages=size,fixed_steps=0,fixed_mixed=0,
                                        fixed_layers=0,fixed_rows=0,narrow_products=0)
        self.md=None
        self.enabled=False
        for m in layers:
            m.forward=self.wrap(m.forward)
        runner._model_forward=self.bind(runner._model_forward)

    def bind(self,forward):
        from vllm.model_executor.layers import batch_invariant as bi
        import threading
        original=bi.matmul_persistent
        def limited(a,b,bias=None):
            if threading.get_ident()!=self.thread:
                return original(a,b,bias)
            return narrow_product(a,b,bias,original,self.stats)

        def call(*a,**kw):
            self.md=None
            self.enabled=True
            self.thread=threading.get_ident()
            if bi.matmul_persistent is not original:
                raise RuntimeError('batch-invariant dispatch changed')
            bi.matmul_persistent=limited
            try:
                return forward(*a,**kw)
            finally:
                bi.matmul_persistent=original
                self.enabled=False
                self.md=None
        return call

    def plan(self,md):
        from .prefill import verification_plan
        self.rows=()
        plan=verification_plan(md,self.runner,self.limit,long_decode=True,max_query=self.limit,long_min=16384)
        if plan is None:
            return
        b=len(plan[-1])
        self.rows=selection(plan,self.runner.input_batch.num_prompt_tokens[:b])
        if not self.rows:
            return
        self.mixed=len(self.rows)!=md.num_actual_tokens
        if self.mixed:
            self.index=torch.tensor([v[1] for v in self.rows],device='cuda',dtype=torch.long)
        cuts=[0]
        ids=[]
        last=[]
        for i,offset,count,length in self.rows:
            cuts.append(cuts[-1]+count)
            ids.append(md.block_table[i,:count])
            last.append(length)
        self.ids=torch.cat(ids)
        def ints(x):
            return torch.tensor(x,dtype=torch.int32,device='cpu')
        self.fi.plan(ints(list(range(len(ids)+1))),ints(cuts),self.ids,ints(last),
                     28,4,128,16,causal=True,sm_scale=fi_scale(self.scale),
                     q_data_type=torch.bfloat16,kv_data_type=torch.bfloat16,
                     fixed_split_size=self.size)
        self.stats['fixed_steps']+=1
        self.stats['fixed_rows']+=len(self.rows)
        self.stats['fixed_mixed']+=int(self.mixed)

    def wrap(self,original):
        def call(layer,query,key,value,kv_cache,attn_metadata,output,
                 output_scale=None,output_block_scale=None):
            md=attn_metadata
            def native():
                return original(layer,query,key,value,kv_cache,md,output,output_scale,output_block_scale)
            if not self.enabled or md is None or torch.cuda.is_current_stream_capturing():
                return native()
            if self.md is not md:
                self.plan(md)
                self.md=md
            if not self.rows:
                return native()
            kv=kv_cache.transpose(1,2)
            if (output_scale is not None or output_block_scale is not None
                    or query.shape!=(md.num_actual_tokens,28,128) or output.shape!=query.shape
                    or query.dtype!=torch.bfloat16 or kv.dtype!=query.dtype or output.dtype!=query.dtype
                    or kv.shape[1:]!=(16,4,256) or not kv.is_contiguous()):
                raise RuntimeError('incompatible fixed-page tensors')
            if self.mixed:
                native()
                selected=query.index_select(0,self.index)
                result=self.fi.run(fi_query(selected),kv.split(128,-1))
                output.index_copy_(0,self.index,result)
            else:
                self.fi.run(fi_query(query),kv.split(128,-1),out=output)
            self.stats['fixed_layers']+=1
            return output
        return call


def narrow_product(a, b, bias, original, stats, tile=32, warps=2):
    """Use the installed vLLM kernel with fewer output rows, without split-K."""
    if tile not in (16,32,64) or warps not in (1,2,4):
        raise ValueError("unsupported projection tile")
    if (a.ndim!=2 or b.ndim!=2 or not a.is_cuda or a.device!=b.device
            or a.dtype!=torch.bfloat16 or b.dtype!=a.dtype
            or not 1<=a.shape[0]<=16 or a.shape[1]!=b.shape[0]
            or (a.shape[1],b.shape[1]) not in (
                (3584,4608), (3584,3584), (3584,37888), (18944,3584))
            or a.stride(1)!=1 or b.stride(0)!=1 or not b.t().is_contiguous()
            or (bias is not None and (bias.shape!=(b.shape[1],) or bias.dtype!=a.dtype
                                      or not bias.is_contiguous() or bias.device!=a.device))):
        return original(a,b,bias)
    from vllm.model_executor.layers.batch_invariant import matmul_kernel_persistent
    m,k=a.shape
    n=b.shape[1]
    c=torch.empty((m,n),device=a.device,dtype=a.dtype)
    # All admitted dimensions are divisible by the tile size. Every output
    # is still accumulated along K in one stream of 64-wide blocks.
    programs=n//tile
    matmul_kernel_persistent[(programs,)](
        a,b,c,bias,m,n,k,*a.stride(),*b.stride(),*c.stride(),
        NUM_SMS=programs,A_LARGE=False,B_LARGE=False,C_LARGE=False,
        HAS_BIAS=bias is not None,BLOCK_SIZE_M=16,BLOCK_SIZE_N=tile,
        BLOCK_SIZE_K=64,GROUP_SIZE_M=1,num_stages=3,num_warps=warps)
    stats['narrow_products']+=1
    return c
