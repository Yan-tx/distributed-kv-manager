"""The causal mask must not win against valid, highly negative logits."""
import pytest
import torch
from distributed_kv_manager.engine.v1 import dense_sm80

pytestmark=pytest.mark.skipif(not torch.cuda.is_available() or
                              torch.cuda.get_device_capability()!=(8,0),
                              reason='SM80-only CUDA implementation')


@pytest.fixture(scope="module")
def kernel():
    return dense_sm80.initialize("require")


@pytest.mark.parametrize("path",["dense","aligned","paged"])
@pytest.mark.parametrize("value",[-1.,-400.,-1024.])
def test_all_negative_visible_keys(kernel,path,value):
    # Each allowed key has exactly the same score. The expected result is
    # the causal mean, including the bottom-right offset of 64 or 63.
    n=191 if path=="dense" else 192
    q=torch.ones(128,28,128,dtype=torch.bfloat16,device="cuda")
    device=q.device
    kv=torch.ones(n,4,256,dtype=q.dtype,device=device)
    kv[:,:,:128]=value
    kv[:,:,128:]=torch.arange(n,device=device,dtype=q.dtype)[:,None,None]
    out=torch.empty_like(q)
    scale=128**-.5
    if path=="paged":
        ids=torch.arange(n//16-1,-1,-1,device=device,dtype=torch.int32)
        pages=kv.view(-1,16,4,256).flip(0)
        assert dense_sm80._execute_checked_pages(kernel,q,pages,ids,n,out,scale)
    else:
        assert dense_sm80.execute(kernel,q,kv,out,scale,aligned=path=="aligned")
    expected=torch.arange(n-128,n,device=device,dtype=torch.float32)/2
    torch.testing.assert_close(out,expected.to(q.dtype)[:,None,None].expand_as(out),rtol=0,atol=.5)


@pytest.mark.parametrize("variant",["equal","tail","prefix"])
def test_extreme_shared_negative_queries(variant):
    from collections import Counter
    from distributed_kv_manager.engine.v1.shared_decode import SharedDecode
    dev="cuda"
    ws=torch.empty(128<<20,device=dev,dtype=torch.uint8)
    shared=SharedDecode(ws,128**-.5,Counter())
    table=torch.arange(2049,device=dev,dtype=torch.int32).repeat(2,1)
    table[1,-1]=2049
    assert shared.plan(table,([0,1,2],[0,2049,4098],[1,1]))
    kv=torch.ones((2050,16,4,256),dtype=torch.bfloat16,device=dev)
    kv[:,:,:,:128]=-1024
    if variant!="equal":
        kv[-2:,:,:,128:]=2
        if variant=="tail":kv[-2:,:,:,:128]=-1000
        else:kv[:1,:,:,:128]=-1000
    q=torch.ones((2,36,128),device=dev,dtype=kv.dtype)[:,:28]
    out=torch.empty_like(q,memory_format=torch.contiguous_format)
    shared.run(q,kv,out)
    assert torch.all(q==1)
    expected=2 if variant=="tail" else 1
    torch.testing.assert_close(out,torch.full_like(out,expected),rtol=0,atol=.02)
