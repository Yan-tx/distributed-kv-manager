"""Regression checks for the fixed-page profile on Qwen2 BF16."""
import torch
import pytest
from distributed_kv_manager.engine.v1.fixed_decode import narrow_product


def test_narrow_fallback_keeps_arguments():
    x=torch.empty(3,3584,dtype=torch.bfloat16)
    y=torch.empty(3584,4608,device='meta',dtype=torch.bfloat16)
    marker=object()
    def original(a,b,bias):
        assert a is x and b is y and bias is marker
        return 17
    assert narrow_product(x,y,marker,original,{})==17


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA required')
@pytest.mark.parametrize('k,n',[(3584,4608),(3584,3584),(3584,37888),(18944,3584)])
def test_narrow_product_matches_large_row_tile(k,n):
    from vllm.model_executor.layers.batch_invariant import matmul_persistent
    generator=torch.Generator(device='cuda').manual_seed(9245)
    def rand(*sizes):
        return torch.randn(*sizes,dtype=torch.bfloat16,device='cuda',generator=generator)
    x=rand(17,k)
    y=rand(n,k).t()
    bias=rand(n) if n==4608 else None
    stats={'narrow_products':0}
    full=matmul_persistent(x,y,bias)
    for m in (1,4,15,16,17):
        actual=narrow_product(x[:m],y,bias,matmul_persistent,stats)
        assert torch.equal(actual,full[:m])
    assert stats['narrow_products']==4


def test_graph_plan_is_a_snapshot_and_rejects_unknown_bindings():
    from types import SimpleNamespace
    from distributed_kv_manager.engine.v1.shared_decode import SharedDecode
    kernel=object.__new__(SharedDecode)
    kernel.graph_pages=2048
    kernel.common=SimpleNamespace(_plan_info=[0,1,3])
    kernel.suffix=SimpleNamespace(_plan_info=[4,5])
    key=kernel.graph_key()
    assert key==((0,1,3),(4,5))
    kernel.common._plan_info[1]=2
    assert kernel.graph_key()!=key and key[0][1]==1
    for token in (None,[],[True,1],['x'],[1]*129,b'abc'):
        kernel.common._plan_info=token
        assert kernel.graph_key() is None
