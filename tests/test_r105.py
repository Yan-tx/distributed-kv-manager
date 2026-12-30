"""Single-row generation guards and SM80 causal attention regression tests."""
from types import SimpleNamespace as NS

import pytest
import torch

from distributed_kv_manager.engine.v1 import dense_sm80, last_rows
from distributed_kv_manager.engine.v1.prefill import Prefill


def batch(t=4096):
    runner = NS(input_batch=NS(num_reqs=1), num_prompt_logprobs={},
                is_pooling_model=False, use_async_scheduling=False,
                use_aux_hidden_state_outputs=False)
    step = NS(total_num_scheduled_tokens=t, scheduled_spec_decode_tokens={})
    return runner, step, torch.tensor([t-1], dtype=torch.int32)


@pytest.mark.parametrize("case", ["prompt", "pool", "aux", "async", "multi", "draft",
                                 "spec", "several", "ndim", "dtype", "short"])
def test_require_single_sampler(case):
    r, step, ids = batch(2047 if case=="short" else 8192)
    if case=="prompt": r.num_prompt_logprobs={"q": 5}
    if case=="pool": r.is_pooling_model=True
    if case=="aux": r.use_aux_hidden_state_outputs=True
    if case=="async": r.use_async_scheduling=True
    if case=="multi": r.input_batch.num_reqs=2
    if case=="draft": step.scheduled_spec_decode_tokens={"q":[432]}
    if case=="several": ids=ids.repeat(2)
    if case=="ndim": ids=ids.view(1,1)
    if case=="dtype": ids=ids.float()
    assert last_rows.trim_for(r,step,ids,object() if case=="spec" else None) is None


@pytest.mark.parametrize('length',[2048,2049,2175,16384,16263,32768])
def test_only_selects_the_final_tile(length):
    r, step, ids = batch(length)
    item=last_rows.trim_for(r,step,ids,None)
    cut=last_rows.selected_rows(item,length)
    assert 128<=length-cut<=255 and cut%128==0
    assert not last_rows.selected_rows(item,length+1)
    ids[0]-=1
    assert not last_rows.selected_rows(item,length)


def test_once_and_reset_after_error():
    r,step,ids=batch()
    r._prepare_inputs=lambda step: (ids,None)
    mod=NS(self_attn=NS(attn=NS(impl=object()),o_proj=NS(forward=lambda x:(x+1,None))),
           mlp=NS(forward=lambda x: x*2))
    pre=Prefill.__new__(Prefill)
    last=pre.last=last_rows.LastRows(r,mod)
    x=torch.randn((4096,8))
    def step_forward():
        assert last.candidate is not None
        last.cut=last_rows.selected_rows(last.candidate,len(x))
        o,bias=mod.self_attn.o_proj.forward(x)
        z=mod.mlp.forward(o)
        assert torch.equal(z[-128:], (x[-128:]+1)*2) and z[:-128].count_nonzero()==0
        assert bias is None
        raise RuntimeError("simulated failure")
    r._prepare_inputs(step)
    with pytest.raises(RuntimeError,match="simulated failure"):
        pre.bind(step_forward)()
    assert last.pending is None and last.candidate is None and last.cut==0
    assert torch.equal(pre.bind(mod.mlp.forward)(x),x*2)


def test_fallback(monkeypatch):
    assert dense_sm80.initialize('off') is None
    with pytest.raises(ValueError): dense_sm80.initialize('wrong')
    def broken():raise OSError('no compiler')
    monkeypatch.setattr(dense_sm80,'build',broken)
    assert dense_sm80.initialize('auto') is None
    with pytest.raises(OSError): dense_sm80.initialize('require')
    x=torch.zeros(128,28,128,dtype=torch.bfloat16)
    assert not dense_sm80.execute(object(),x,x,x,1.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='GPU attention')
def test_causal_kernel():
    import flashinfer
    if torch.cuda.get_device_capability()!=(8,0) or flashinfer.__version__!='0.6.14':
        pytest.skip("SM80 on pinned FlashInfer")
    op=dense_sm80.initialize('require')
    torch.manual_seed(819)
    d=torch.bfloat16
    w=flashinfer.BatchPrefillWithRaggedKVCacheWrapper(
        torch.empty(32<<20,device='cuda',dtype=torch.uint8),'NHD',backend='fa2')
    def ind(n):return torch.tensor([0,n],dtype=torch.int32,device='cpu')
    for t,n in [(1024,1024),(2053,2341),(2175,16381),(4096,32768)]:
        q=torch.randn(t,36,128,device='cuda',dtype=d)[:,:28]
        kv=torch.randn(n+37,4,256,device='cuda',dtype=d)[37:]
        v=kv.clone()
        w.plan(ind(t),ind(n),28,4,128,causal=True,q_data_type=d,kv_data_type=d,sm_scale=128**-.5)
        y=w.run(q,*kv.split(128,-1))
        out=torch.empty_like(y)
        assert dense_sm80.execute(op,q,kv,out,128**-.5)
        assert torch.equal(out,y)
        cut=last_rows.selected_rows((t,ind(t-1)[1:]),t)
        if cut:
            out.fill_(float('nan'))
            assert dense_sm80.execute(op,q[cut:],kv,out[cut:],128**-.5)
            assert torch.equal(out[cut:],y[cut:]) and out[:cut].isnan().all()
        assert torch.equal(kv,v)
        assert not dense_sm80.compatible(q,kv.transpose(0,1),out)
        assert not dense_sm80.compatible(q,kv,out.transpose(0,1))
