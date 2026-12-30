"""A100 NHD direct views, noncontiguous fallback and graph invalidation."""
from collections import Counter
import numpy as np
import pytest
import torch
from distributed_kv_manager.engine.v1.linear_prefix import contiguous_start,split_tokens,prefer_view
from distributed_kv_manager.engine.v1.shared_decode import SharedDecode


def test_require_complete_physical_run():
    ids=np.arange(1,8193,dtype=np.int32)
    assert contiguous_start(ids)==1
    assert contiguous_start(ids.astype(np.int64)) is None
    assert contiguous_start(ids[:6100]) is None
    assert contiguous_start(ids[::-1]) is None
    assert contiguous_start(ids-2) is None
    assert contiguous_start(ids.reshape(2,-1)) is None
    for n in [0,1,133,6120,8191]:
        bad=ids.copy()
        bad[n]+=1
        assert contiguous_start(bad) is None
    assert contiguous_start(np.arange(2**31-2048,2**31+6144,dtype=np.int64).astype(np.int32)) is None


def test_page_rounding_and_split_budget():
    for pages in (6144,8176,16368):
        for n in range(1,1921):
            tile=(7*n+127)//128
            span=split_tokens(n,pages)
            parts=(pages*16+span-1)//span
            assert span%16==0 and parts==max(1,54//tile)
            assert split_tokens(n,pages,201)==3216


@pytest.mark.skipif(not torch.cuda.is_available(),reason="CUDA required")
@pytest.mark.parametrize("rows",[4,8,16,32])
def test_linear_graph_and_remapping(rows,monkeypatch):
    if torch.cuda.get_device_properties(0).multi_processor_count!=108:pytest.skip("A100 only")
    torch.manual_seed(1212+rows)
    stats=Counter()
    ws=torch.empty(256<<20,device='cuda',dtype=torch.uint8)
    eager=SharedDecode(ws,128**-.5,stats,waves=True)
    static=SharedDecode(ws,128**-.5,Counter(),graph_pages=6208,graph_rows=rows)
    q=torch.randn(rows,36,128,dtype=torch.bfloat16,device='cuda')[:,:28]
    kv=torch.randn(6208,16,4,256,dtype=q.dtype,device=q.device)
    out=torch.empty_like(q,memory_format=torch.contiguous_format)
    compare=torch.empty_like(out)
    key=None
    for phase,start in enumerate([1,1,5,5]):
        table=torch.arange(start,start+6144,dtype=torch.int32,device='cuda').repeat(rows,1)
        if phase==3:table[:,1244]=0
        table=torch.cat([table,torch.arange(6160,6160+rows,device='cuda',dtype=torch.int32).view(rows,1)],1)
        plan=list(range(rows+1)),[i*6145 for i in range(rows+1)],[phase+1]*rows
        q.normal_()
        monkeypatch.setenv('DKV_LINEAR_PREFIX','0')
        assert eager.plan(table,plan) and eager.begin is None
        eager.run(q,kv,compare)
        monkeypatch.setenv('DKV_LINEAR_PREFIX','1')
        assert eager.plan(table,plan,audit=True)
        eager.run(q,kv,out)
        assert torch.equal(out,compare)
        assert static.plan(table,plan)
        assert static.begin==(start if phase!=3 else None)
        k=static.graph_key()
        assert k is not None
        if phase==0:
            key=k
            for _ in range(2):static.run(q,kv,out)
            torch.cuda.synchronize()
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):static.run(q,kv,out)
        if phase in (0,1):
            assert k==key
            out.fill_(float('nan'))
            graph.replay()
        else:
            assert k!=key
            static.run(q,kv,out)
        assert torch.equal(out,compare)
    assert stats['linear_checks']==3


def test_eight_row_graph_routing():
    assert prefer_view(8,15360,True)
    for pages in (15361,16128,16368):
        assert not prefer_view(8,pages,True)
        for rows in (4,16,32):
            assert prefer_view(rows,pages,True)
        assert prefer_view(8,pages,False)


@pytest.mark.skipif(not torch.cuda.is_available(),reason="CUDA required")
def test_long_eight_row_graph_reverts_to_paged(monkeypatch):
    if torch.cuda.get_device_properties(0).multi_processor_count!=108:pytest.skip("A100 only")
    monkeypatch.setenv('DKV_LINEAR_PREFIX','1')
    ws=torch.empty(256<<20,device='cuda',dtype=torch.uint8)
    kernel=SharedDecode(ws,128**-.5,Counter(),graph_pages=16384,graph_rows=8)
    keys=[]
    for n in (15360,16368,15360):
        table=torch.arange(1,n+2,dtype=torch.int32,device='cuda').repeat(8,1)
        plan=list(range(9)),[i*(n+1) for i in range(9)],[1]*8
        assert kernel.plan(table,plan)
        assert kernel.begin==(1 if n==15360 else None)
        keys.append(kernel.graph_key())
    assert None not in keys and keys[0]==keys[2] and keys[0]!=keys[1]
