import asyncio
from types import SimpleNamespace as NS
from copy import deepcopy

import pytest
from distributed_kv_manager.engine.v1 import completion_input as inp
from distributed_kv_manager.engine.v1 import token_scan
from distributed_kv_manager.engine.v1.token_prefix import same_prefix


@pytest.fixture(scope="module")
def compiled():
    impl=token_scan.initialize()
    if impl is None:
        pytest.skip("native CPython helper not installed")
    return impl


@pytest.mark.parametrize("invalid", [-1,2**31,2**63,2**100,True,False,None,"3",1.0,[0],object()])
def test_strict_primitive_list(compiled,invalid):
    assert compiled.valid_ids([0,1,2**31-1])
    assert not compiled.valid_ids([0,invalid,2])
    assert not compiled.valid_ids((1,2))


@pytest.mark.parametrize('position',[0,1,4095,4096,12000,16382,16383])
def test_native_comparison(compiled,position):
    a=list(range(16384))
    b=list(range(16384))
    assert same_prefix(a,b,len(a))
    b[position]=-1
    assert same_prefix(a,b,position)
    assert not same_prefix(a,b,position+1)
    assert not same_prefix(a,b,len(a)+1)
    assert compiled.prefix(a,b,-1) is False
    assert compiled.prefix(a,tuple(b),12) is None
    b[position]=str(a[position])
    assert not same_prefix(a,b,len(a))


def test_native_fallback(monkeypatch):
    monkeypatch.setattr(token_scan, '_module',None)
    assert token_scan.valid_ids([1,2**31-1])
    assert not token_scan.valid_ids([0,True])
    assert same_prefix([12]*9000,[12]*9000,8192)
    assert not same_prefix([13]+[12]*8999,[12]*9000,8192)


@pytest.fixture(scope="module")
def http(compiled):
    from fastapi._compat.v2 import ModelField
    from fastapi import params
    from vllm.entrypoints.openai.completion.protocol import CompletionRequest
    f=ModelField(field_info=params.Body(annotation=CompletionRequest),name="request")
    original=ModelField.validate
    inp.install_field()
    try:
        yield f,original
    finally:
        ModelField.validate=original


@pytest.mark.parametrize('change',['valid','negative','boolean','mixed','huge','nested','empty','logprobs','stream','params','other','tail'])
def test_model_contract(http,change):
    field,original=http
    raw=dict(model='qwen',prompt=list(range(8192)),stream=True,
             temperature=0,top_p=1,max_tokens=32,ignore_eos=True,
             stream_options=dict(include_usage=True))
    if change=='negative':raw['prompt'][-1]=-3
    if change=='boolean':raw['prompt'][13]=False
    if change=='mixed':raw['prompt'][0]='12'
    if change=='huge':raw['prompt'][20]=2**78
    if change=='nested':raw['prompt']=[[12,15],[17,19]]
    if change=='empty':raw['prompt']=[]
    if change=='logprobs':raw['logprobs']=-99
    if change=='stream':raw['stream']=False
    if change=='params':raw.update(n=-1,temperature=-1)
    if change=='other':raw['prompt']=['hello','world']
    if change=='tail':raw['prompt'].extend([6,7])
    ref,err=original(field,deepcopy(raw),loc=('body',))
    before=inp.counts['validated']
    key=inp.active.set(True)
    try:
        obj,errors=field.validate(raw,loc=('body',))
    finally:
        inp.active.reset(key)
    assert [(e['type'],e['loc']) for e in errors]==[(e['type'],e['loc']) for e in err]
    if err:
        assert obj is ref is None
    else:
        assert type(obj) is type(ref)
        assert obj.model_dump(exclude={'request_id'})==ref.model_dump(exclude={'request_id'})
        assert obj.prompt is not raw['prompt']
        if change in ('valid','tail'):
            assert inp.counts['validated']==before+1
            obj.prompt[0]=-1
            assert raw['prompt'][0]==0
    if change in ('boolean','negative','mixed','huge','nested','empty','other'):
        assert before==inp.counts['validated']


def test_model_inactive(http):
    f,_=http
    before=inp.counts.copy()
    r,e=f.validate({'prompt':[3]*16384})
    assert not e and len(r.prompt)==16384 and inp.counts==before


def test_unknown_constraint_abstains(http):
    f,_=http
    model=f.field_info.annotation
    sc=model.__pydantic_core_schema__
    while sc['type']!='model-fields':
        sc=sc['schema']
    local=deepcopy(sc)
    x=local['fields']['prompt']['schema']['schema']['schema']['choices'][0]
    x['items_schema']['le']=7
    assert inp._specialize(local,model) is None


@pytest.mark.parametrize('case',['direct','disabled','small','extras','detokenize'])
def test_async_singleton(case,monkeypatch):
    from vllm.renderers.base import BaseRenderer
    raw=BaseRenderer.render_cmpl_async
    monkeypatch.setattr(BaseRenderer,'render_cmpl_async',raw)
    inp.install_renderer()
    class Probe:
        render_prompts_async=BaseRenderer.render_prompts_async
        tokenize_prompts_async=BaseRenderer.tokenize_prompts_async
        _render_prompt_async=BaseRenderer._render_prompt_async
        async def tokenize_prompt_async(self,p,t):
            return dict(p)
        def _apply_prompt_extras(self,ps,extras):
            if extras:ps[0].update(extras)
        async def process_for_engine_async(self,p,t,skip_mm_cache=False):
            return p,skip_mm_cache
    async def run():
        p=[{'prompt_token_ids':[737]*(7 if case=='small' else 8192)}]
        args=dict(tok_params=NS(needs_detokenization=case=='detokenize'),skip_mm_cache=True,
                  prompt_extras={'cache_salt':'X'} if case=='extras' else None)
        before=inp.counts['direct']
        token=inp.active.set(case!='disabled')
        try:
            assert await raw(Probe(),p,**args)==await BaseRenderer.render_cmpl_async(Probe(),p,**args)
            assert inp.counts['direct']==before+(case=='direct')
        finally:
            inp.active.reset(token)
    asyncio.run(run())


@pytest.mark.parametrize('rows,cols',[(1,8192),(4,16384),(16,8192),(32,16384)])
def test_table_comparison(compiled,rows,cols):
    import numpy as np
    a=np.arange(rows*cols,dtype=np.int32).reshape(rows,cols)
    b=a.copy()
    assert compiled.same_table(a,b)
    assert not compiled.same_table(a,b.view(np.uint8))
    assert not compiled.same_table(a,b.reshape(-1))
    assert not compiled.same_table(a,b.reshape(2*rows,cols//2))
    b[-1,-1]+=1
    assert not compiled.same_table(a,b)
    with pytest.raises((BufferError,ValueError)):
        compiled.same_table(a[:,::2],b)


@pytest.mark.parametrize('path,header,enabled', [
    ('/v1/completions',None,True),
    ('/v1/chat/completions',None,False),
    ('/v1/completions',b'authorization',False),
    ('/v1/completions',b'Cookie',False),
    ('/v1/completions',b'x-api-key',False),
])
def test_scope_isolation(path,header,enabled):
    from distributed_kv_manager.engine.v1.stream_context import StreamContext
    async def check(scope,receive,send):
        assert inp.active.get() is enabled
        raise asyncio.CancelledError
    async def run():
        handler=StreamContext.__new__(StreamContext)
        handler.app=check
        headers=[] if header is None else [(header,b'example')]
        state=inp.active.set(not enabled)
        try:
            with pytest.raises(asyncio.CancelledError):
                await handler(dict(type='http',path=path,method='POST',headers=headers),None,None)
            assert inp.active.get() is not enabled
        finally:
            inp.active.reset(state)
    asyncio.run(run())
