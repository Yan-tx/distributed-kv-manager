"""Read a validated contiguous run of NHD pages as an unpaged KV view.

A route hint cannot authorize a read. Only a verified physical page table
with no gaps supplies the start, and every captured graph owns its span.
"""
import torch
import numpy as np


def contiguous_start(ids):
    if (not isinstance(ids,np.ndarray) or ids.ndim!=1
            or ids.dtype!=np.int32 or len(ids)<6144):
        return None
    first=int(ids[0])
    if first < 0 or first+len(ids)-1 > np.iinfo(np.int32).max:
        return None
    if not np.array_equal(ids[1:],ids[:-1]+1):
        return None
    return first


def prefer_view(queries, pages, graph):
    """Avoid a measured loss on the eight-row A100 decode graph near 256K."""
    return not (graph and queries == 8 and pages > 15360)


def split_tokens(queries, pages, fixed=None):
    """Match the one-sequence FA2 split on a 108-SM A100 with four KV heads.

    One CTA covers 128 packed Q positions for long queries. At <=64
    packed Q positions the selected smaller tile still fits the group.
    Use exactly the paged chunk measured in tokens, including page rounding.
    """
    if fixed is not None:
        return 16*fixed
    tiles=(queries*7+127)//128
    parts=max(1,54//tiles)
    return 16*((pages+parts-1)//parts)


class LinearPrefix:
    def __init__(self,ws,graph):
        from flashinfer import BatchPrefillWithRaggedKVCacheWrapper
        kwargs={}
        if graph:
            def buf():return torch.empty(2,dtype=torch.int32,device=ws.device)
            kwargs.update(use_cuda_graph=True,qo_indptr_buf=buf(),kv_indptr_buf=buf())
        self.op=BatchPrefillWithRaggedKVCacheWrapper(ws,'NHD',backend='fa2',**kwargs)
        self.pages=self.rows=self.split=None

    def plan(self, count, pages, options, fixed):
        split=split_tokens(count,pages,fixed)
        if (self.pages,self.rows,self.split)==(pages,count,split):
            return
        def pair(n):return torch.tensor([0,n],dtype=torch.int32,device='cpu')
        self.op.plan(pair(count),pair(16*pages),28,4,128,fixed_split_size=split,**options)
        self.pages,self.rows,self.split=pages,count,split

    def run(self,q,kv,start,out,lse):
        if (start < 0 or start+self.pages>len(kv) or len(q)!=self.rows
                or kv.shape[1:]!=(16,4,256) or not kv.is_contiguous()):
            raise ValueError('invalid contiguous prefix extent')
        active=kv.narrow(0,start,self.pages).view(-1,4,256)
        self.op.run(q,*active.split(128,dim=-1),out=out,lse=lse,return_lse=True)
