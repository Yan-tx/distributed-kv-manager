from types import SimpleNamespace as Obj
import msgspec,numpy as np,pytest
from distributed_kv_manager.engine.v1.stream_context import PromptJSON
from distributed_kv_manager.engine.v1.prompt_rows import PromptRows
from distributed_kv_manager.engine.v1.batch_scheduler import PageSnapshot,memoized_hashes


def row(ids):
    return Obj(prompt_token_ids=ids,all_token_ids=ids.copy(),block_hashes=[],num_tokens=len(ids),
               cache_salt=None,lora_request=None,mm_features=[],prompt_embeds=None)


def test_native_partial_hashes():
    from vllm.v1.core import kv_cache_utils as u
    from vllm.utils.hashing import sha256
    u.init_none_hash(sha256)
    stock=u.get_request_block_hasher(16,sha256)
    starts=[]
    def log(x):
        starts.append(len(x.block_hashes))
        return stock(x)
    h=memoized_hashes(log,16,incremental=True)
    tokens=list(range(16387))
    for change in [None,16000,16375,15359,0,8192,16386,16383]:
        if change is not None:tokens[change]+=7
        r=row(tokens)
        assert h(r)==stock(r)
        assert r.block_hashes==[]
    assert starts[0]==0 and starts[1]==960 and starts.count(0)>=3
    r=row(tokens[:8701]+[101,102]*900)
    assert h(r)==stock(r)
    r=row(tokens[:12345]+[1]*5001)
    assert h(r)==stock(r)
    r.cache_salt='different'
    assert h(r)==stock(r) and starts[-1]==0


def test_partial_snapshot_delegates_the_changed_tail():
    from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id as key
    hashes=[i.to_bytes(32,'big') for i in range(2048)]
    pages=[Obj(block_hash=key(k,0)) for k in hashes]
    cache=dict(zip(hashes,pages))
    lengths=[]
    def raw(hashes,limit):
        lengths.append(len(hashes))
        result=[]
        for h in hashes[:limit//16]:
            page=cache.get(h)
            if page is None or page.block_hash!=key(h,0):break
            result.append(page)
        return (result,),len(result)*16,0
    saved=PageSnapshot(raw,partial=True)
    saved.observe(hashes,pages,len(pages))
    for j in [2047,2040,1984,1983,100]:
        h=hashes.copy()
        h[j]=b'x'*32
        assert saved(h,32768)==raw(h,32768)
        assert lengths[-2]==(64 if j>=1984 else 2048)
    h=hashes+[b'z'*32]
    assert saved(h,32784)==raw(h,32784)
    pages[456].block_hash=None
    assert saved(h,32784)==raw(h,32784) and lengths[-2]==2049


@pytest.mark.parametrize('extra',[dict(model='changed'),dict(cache_salt='new'),dict(echo=True),dict(user='a'),
                                 dict(seed=123),dict(stream_options=dict(include_usage=False))])
def test_framed_prefix_never_inherits_parameters(extra):
    obj=dict(model='old',prompt=list(range(9000)),max_tokens=32,stream_options=dict(include_usage=True))
    front=PromptJSON()
    raw=msgspec.json.encode(obj)
    assert front.decode(raw)==obj
    result=front.decode(msgspec.json.encode(dict(obj,**extra)))
    assert result==dict(obj,**extra) and not front.partial_hits


def test_framed_tail_validation_and_ownership():
    a=list(range(11001))
    body=dict(prompt=a,model='m',stream=True)
    fast=PromptJSON()
    raw=msgspec.json.encode(body)
    assert fast.decode(raw)==body
    assert fast.frame is not None
    for ids in (a[:-6]+[2],a+[1,2,3],a[:10248],a[:-1]+[172]):
        obj=dict(body,prompt=ids)
        result=fast.decode(msgspec.json.encode(obj))
        assert result==obj
        result['prompt'][0]=-1
    assert fast.partial_hits==4
    for ids in ([31]+a[1:],a+[True],a+[None],a+[2**32],a+[[]],a+[-1]):
        obj=dict(body,prompt=ids)
        assert fast.decode(msgspec.json.encode(obj))==obj
    assert fast.partial_hits==4
    assert fast.decode(raw)==body
    left,right,_=fast.frame
    for bad in (b'',b'0,',b'0]',b',',b'0 0',b'0,"',b'01'):
        with pytest.raises(msgspec.DecodeError):
            fast.decode(left+bad+right)


def test_multi_row_private_copy():
    buf=np.full((4,10000),-1,dtype=np.int32)
    b=Obj(token_ids_cpu=buf)
    def add(r):
        b.token_ids_cpu[r.pos,:len(r.prompt_token_ids)]=r.prompt_token_ids
        return r.pos
    b.add_request=add
    rows=PromptRows(b)
    ids=[list(range(9000))+[k,47+k] for k in range(4)]
    rows.allowed={id(x):x for x in ids}
    for k,x in enumerate(ids):
        b.add_request(Obj(prompt_token_ids=x,pos=k))
        assert buf[k,:len(x)].tolist()==x and b.token_ids_cpu is buf
    assert rows.stats==dict(saved=1,hits=3)
    assert not rows.allowed
    rows.clear()
    assert not rows.allowed
