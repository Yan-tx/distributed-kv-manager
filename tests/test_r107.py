"""Tail isolation, key coverage, independent buffers and request-level fallback."""
from types import SimpleNamespace as NS
import pytest
import numpy as np
import torch
from distributed_kv_manager.engine.v1.prompt_tail import Tail, plan, valid_batch, target


def sample(r=7, base=4096):
    n=base+r
    req=NS(request_id='a',num_prompt_tokens=n,num_tokens=n,num_computed_tokens=n,num_output_tokens=0,
           num_preemptions=0, skip_reading_prefix_cache=False,cache_salt=None,lora_request=None,
           mm_features=[],prompt_embeds=None,prompt_token_ids=[4]*n,
           sampling_params=NS(prompt_logprobs=None), block_hashes=[b'h'*32]*(n//16))
    group=([None]*(base//16)+[NS(is_null=False,ref_cnt=1,block_hash=None,block_id=3)],)
    return req,group,NS(loads=[],decode=False,recycled=[3])


@pytest.mark.parametrize('change', [
    dict(cache_salt="scope"),dict(lora_request=1),dict(prompt_embeds=True),dict(mm_features=[1]),
    dict(skip_reading_prefix_cache=True),dict(num_output_tokens=1),dict(num_preemptions=1),
    dict(num_computed_tokens=4096),dict(sampling_params=None),dict(sampling_params=NS(prompt_logprobs=1)),
    dict(block_hashes=[]),dict(block_hashes=[b'short']*256),dict(prompt_token_ids=None),
    dict(num_tokens=5000),dict(prompt_token_ids=[1]*4096)])
def test_no_special_path(change):
    req,g,step=sample()
    vars(req).update(change)
    assert plan(req,7,g,step) is None


@pytest.mark.parametrize('n',[1,2,3,7,8,9,14,15])
def test_hash_and_every_tail_token(n):
    req,g,step=sample(n)
    a=plan(req,n,g,step)
    assert a.native and a.count==n
    req.block_hashes[-1]=b'b'*32
    assert plan(req,n,g,step).key!=a.key
    req.block_hashes[-1]=b'h'*32
    for j in range(-n,0):
        req.prompt_token_ids[j]=33
        assert plan(req,n,g,step).key!=a.key
        req.prompt_token_ids[j]=4
    step.recycled=[]
    assert not plan(req,n,g,step).native
    step.loads=[3]
    assert plan(req,n,g,step) is None


def test_page_boundary_and_ownership():
    req,g,step=sample(0)
    assert plan(req,16,g,step) is None
    req,g,step=sample()
    assert plan(req,6,g,step) is None
    assert plan(req,23,g,step) is None
    for field,v in [('ref_cnt',2),('ref_cnt',0),('is_null',True),('block_hash',b'x')]:
        req,g,step=sample()
        setattr(g[0][-1],field,v)
        assert plan(req,7,g,step) is None
    req,g,step=sample()
    assert plan(req,7,(),step) is None
    assert plan(req,7,(g[0][:-1],),step) is None
    step.decode=True
    assert plan(req,7,g,step) is None


def test_no_mixed_step():
    req,g,step=sample()
    sched=NS(requests={'a':req},kv_cache_manager=NS(get_blocks=lambda rid:NS(blocks=g)))
    output=NS(num_scheduled_tokens={'a':7},scheduled_spec_decode_tokens={},
              scheduled_encoder_inputs={},preempted_req_ids=None,kv_connector_metadata=step)
    assert target(sched,output).slot==3
    for attr,val in [('preempted_req_ids',{'a'}),('scheduled_encoder_inputs',{'a':[1]}),
                     ('scheduled_spec_decode_tokens',{'a':[1]}),('num_scheduled_tokens',{'a':7,'b':2})]:
        assert target(sched,NS(**{**vars(output),attr:val})) is None


def test_restore_realloc_and_mutation(monkeypatch):
    req,g,step=sample()
    job=plan(req,7,g,step)
    monkeypatch.setattr(torch.cuda,'is_current_stream_capturing',lambda:False)
    pages=torch.full((28,5,32768),-7,dtype=torch.int8).transpose(0,1)
    lease=NS(tiers=NS(device=NS(pages=pages)))
    ids=np.array([req.prompt_token_ids])
    idx=np.array([[0]*256+[3]])
    table=NS(block_size=16,num_blocks_per_row=[257],get_numpy_array=lambda:idx)
    batch=NS(num_reqs=1,req_ids=['a'],num_computed_tokens_cpu=[4096],num_tokens_no_spec=[4103],
             block_table=[table],token_ids_cpu=ids)
    class Layer:
        def __init__(self):self.calls=0
        def __call__(self,*a):return self.forward(*a)
        def forward(self,pos,x,res):
            self.calls+=1
            res.add_(x)
            x.mul_(2)
            return x,res
    last=Layer()
    class Model:
        layers=[last]
        def norm(self,x,res):return x+res,None
        def forward(self,inp,pos,inter,emb):
            pages[int(idx[0,-1]),:,:7*2048].fill_(10)
            return self.norm(*last(pos,inp.clone(),pos.clone()))[0]
    m=Model()
    runner=NS(input_batch=batch,num_prompt_logprobs={},get_model=lambda:NS(model=m))
    tail=Tail(runner,lease)
    x=torch.arange(7)
    tail.pending=job
    ref=m.forward(x,x)
    assert tail.stats['saved']==1 and tail.stats['hits']==0
    pages[3].zero_()
    idx[0,-1]=4
    assert not valid_batch(batch,job)
    g[0][-1].block_id=4
    step.recycled=[4]
    reuse=plan(req,7,g,step)
    for _ in range(2):
        tail.pending=reuse
        assert torch.equal(m.forward(x,x),ref)
        assert (pages[4,:,:7*2048]==10).all()
        assert (pages[4,:,7*2048:]==-7).all()
        assert (pages[3]==0).all()
    assert last.calls==3 and tail.stats['hits']==2
    ids[0,-1]+=1
    assert not valid_batch(batch,reuse)
    tail.pending=reuse
    m.forward(x,x)
    assert tail.stats['rejected']==1
    tail.clear()
    assert tail.saved is tail.pending is None and tail.stats['bytes']==0


@pytest.mark.parametrize('rows', range(1, 16))
def test_split_last_step_only(rows):
    from distributed_kv_manager.engine.v1.prompt_tail import budget
    req,_,_=sample(rows,65536)
    req.num_computed_tokens=65536-4096
    s=NS(running=[req],waiting=[],skipped_waiting=[],max_num_scheduled_tokens=16384)
    assert budget(s)==4096
    req.num_computed_tokens+=4096
    assert budget(s)==16384
    req.num_computed_tokens=16384
    assert budget(s)==16384
    req.num_computed_tokens=65536-4096
    s.waiting.append(req)
    assert budget(s)==16384
    s.waiting.clear()
    req.cache_salt='isolate'
    assert budget(s)==16384


@pytest.mark.parametrize('attr', ['resumable','prompt_is_token_ids'])
def test_resumable_or_mixed(attr):
    req,g,step=sample()
    setattr(req,attr,True)
    assert plan(req,7,g,step) is None


def test_pack_rows():
    from distributed_kv_manager.engine.v1.prompt_rows import PromptRows
    buf=np.full((2,5000),-1,dtype=np.int32)
    batch=NS(token_ids_cpu=buf)
    events=[]
    def add(request):
        ids=request.prompt_token_ids
        assert type(ids) is list
        events.append(ids)
        batch.token_ids_cpu[1,:len(ids)] = ids
        batch.token_ids_cpu[1,len(ids):len(ids)+2] = [8,9]
        if getattr(request,'fail',False):
            raise RuntimeError('stop')
        return 1
    batch.add_request=add
    rows=PromptRows(batch)
    seq=list(range(4103))
    for i in range(3):
        ids=seq.copy()
        buf.fill(-1)
        if i!=1:
            rows.approved=ids
        batch.add_request(NS(prompt_token_ids=ids))
        assert events[-1] is ids and buf[1,:4105].tolist()==seq+[8,9]
        assert batch.token_ids_cpu is buf and (buf[0]==-1).all()
        ids[1]=-1
    assert rows.stats==dict(saved=1,hits=1)
    rows.approved=seq
    with pytest.raises(RuntimeError):
        batch.add_request(NS(prompt_token_ids=seq,fail=True))
    assert batch.token_ids_cpu is buf
    seq[-1]=16
    rows.approved=seq
    batch.add_request(NS(prompt_token_ids=seq))
    assert rows.stats['saved']==2 and buf[1,4102]==16
    rows.clear()
    assert rows.saved is rows.approved is None


def test_canonical_array_decode():
    import msgspec
    from distributed_kv_manager.engine.v1.stream_context import PromptJSON
    body=dict(model='m', prompt=list(range(4103)), stream=True, temperature=0,
              stream_options=dict(include_usage=True))
    raw=msgspec.json.encode(body)
    fast=PromptJSON()
    for _ in range(3):
        x=fast.decode(raw)
        assert x==body and fast.saved is not None
        x['prompt'][0]=-1
        x['stream_options']['include_usage']=False
    z=raw.replace(b'4102]',b'4103]')
    assert fast.decode(z)['prompt'][-1]==4103
    with pytest.raises(msgspec.DecodeError):
        fast.decode(raw[:-1])
    for meta in [dict(cache_salt='s'),dict(extra=True),dict(user='u'),
                 dict(stream_options={'x':'a'}),dict(prompt=[1,True]*2048),
                 dict(prompt=[-1]*4103), dict(prompt=[0]*10)]:
        fast=PromptJSON()
        x=dict(body,**meta)
        assert fast.decode(msgspec.json.encode(x))==x
        assert fast.saved is None
    fast=PromptJSON()
    assert fast.decode(raw.replace(b'{"model"',b'{"model":"q","model"'))==body
    assert fast.saved is None
