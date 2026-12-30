"""R10.14 differential tests using vLLM's actual wire encoder."""
import asyncio
import msgspec
import pytest
from vllm import SamplingParams
from vllm.v1.engine import EngineCoreRequest as Req
from vllm.v1.serial_utils import MsgpackEncoder, MsgpackDecoder
from distributed_kv_manager.engine.v1 import prompt_dispatch as d, token_scan
from distributed_kv_manager.engine.v1.pressure import join_limit


@pytest.fixture
def prefix(monkeypatch):
    if token_scan.initialize() is None:
        pytest.skip('no native checks')
    data = [i % 151643 for i in range(65535)]
    obj = d.TokenHead(data, len(data))
    monkeypatch.setattr(d, "head", obj)
    monkeypatch.setattr(d, "enabled", True)
    return data, obj


@pytest.mark.parametrize("extra", [0,1,15,16,17,256,1024,4096])
def test_wire_headers_and_maximum(prefix,extra):
    ids,p = prefix
    current = ids+[150000]*extra
    assert d.maximum(current) == max(current)
    assert bytes(p.packed(current)) == msgspec.msgpack.encode(current)
    assert d.maximum(current[:-1]) == (None if not extra else max(current[:-1]))


@pytest.mark.parametrize("v", [True, -1, 2**31, 2**100, 3.0, [1], 'x', None])
def test_recheck_current_input(prefix,v):
    ids,p = prefix
    ids[1]=v
    assert p.packed(ids) is None and d.maximum(ids) is None
    ids[1]=1
    for item in (ids+[v],ids+[42]*4097,ids[:-1],tuple(ids)):
        assert p.packed(item) is None and d.maximum(item) is None
    ids[101]=101000
    assert p.packed(ids) is None and d.maximum(ids) is None


def test_owned_prefix_and_fallback(prefix,monkeypatch):
    ids,p = prefix
    ids[0]=100
    assert p.ids[0]==0 and d.maximum(ids) is None
    assert d.maximum(p.ids)==65534
    with pytest.raises(ValueError):d.TokenHead([True]*10000,9999)
    with pytest.raises(ValueError):d.TokenHead([1]*10,10)
    monkeypatch.setattr(d,'enabled',False)
    assert d.maximum(p.ids) is None
    monkeypatch.setattr(d,'enabled',True)
    monkeypatch.setattr(token_scan,'_module',None)
    assert d.maximum(p.ids) is None


def test_full_request_unchanged(prefix,monkeypatch):
    from distributed_kv_manager.engine.v1 import completion_input
    ids,p = prefix
    req=Req(request_id="x",prompt_token_ids=ids+[1,2,3],mm_features=None,
            sampling_params=SamplingParams(max_tokens=32,temperature=0),
            pooling_params=None,arrival_time=1.,lora_request=None,cache_salt=None,
            data_parallel_rank=None)
    encoder=MsgpackEncoder()
    original=MsgpackEncoder.encode
    native=getattr(original,'__wrapped__',original)
    monkeypatch.setattr(MsgpackEncoder,'encode',original)
    d.install(completion_input.active)
    current=req.prompt_token_ids
    for allow,salt,change in [(True,None,False),(False,None,False),
                               (True,'private',False),(True,None,True)]:
        before=d.counters['wire']
        req.cache_salt=salt
        if change:current[0]=150000
        ctx=completion_input.active.set(allow)
        try:
            data=encoder.encode(req)
            assert list(map(bytes,data))==list(map(bytes,native(encoder,req)))
            assert MsgpackDecoder(Req).decode(data).prompt_token_ids==current
            assert req.prompt_token_ids is current
            assert d.counters['wire']==before+int(allow and not salt and not change)
        finally:completion_input.active.reset(ctx)


def test_window_cancel_expire_and_double_release():
    async def main():
        gate=d.Window()
        async def operation(event):
            tok=d.ticket.set(None)
            try:
                await gate.enter()
                await event.wait()
            finally:
                d.leave()
                d.leave()
                d.ticket.reset(tok)
        event=asyncio.Event()
        tasks=[asyncio.create_task(operation(event)) for _ in range(3)]
        await asyncio.sleep(0)
        assert gate.slots.locked()
        tasks[2].cancel()
        tasks[1].cancel()
        await asyncio.gather(*tasks[1:],return_exceptions=True)
        assert gate.slots._value==1
        await asyncio.sleep(.06)
        assert gate.slots._value==2
        event.set()
        await tasks[0]
        assert gate.slots._value==2
    asyncio.run(main())


@pytest.mark.parametrize('length,boundary',[(131071,100),(262100,180)])
def test_aged_admission_preserves_slots(length,boundary):
    for active in range(33):
        for ready in range(1,70):
            for ns in (0,(boundary-1)*10**6,boundary*10**6):
                cap=join_limit(ready,active,32,ns,length)
                assert active<=cap<=32
                assert cap-active<=12
                assert cap>active or active==32
    assert join_limit(22,0,32,10**9,length)==4
    assert join_limit(22,3,32,(boundary-1)*10**6,length)==9
    assert join_limit(22,3,32,boundary*10**6,length)==14


@pytest.mark.parametrize("changed",[0,4096,65534,65535,130000,262143])
def test_pointer_comparison_checks_entire_range(prefix,changed):
    left=[int(str(i%130000)) for i in range(262144)]
    right=left.copy()
    impl=token_scan._module
    assert impl.prefix(left,right,len(left))
    right[changed]=int(str(left[changed]))
    assert impl.prefix(left,right,len(left))
    right[changed]+=7
    assert not impl.prefix(left,right,len(left))
    assert impl.prefix(left,right,changed)
    assert not impl.prefix(left,right,changed+1)
    assert not impl.prefix(left,right,len(left)+1)
