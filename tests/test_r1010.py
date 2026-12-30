"""Guards for continuous batches, shared plan invalidation and ragged inputs."""
from types import SimpleNamespace as NS
from collections import Counter
import numpy as np
import torch
import pytest
from distributed_kv_manager.engine.v1 import continuation as c
from distributed_kv_manager.engine.v1.packed_inputs import shape_for_step,indices
from distributed_kv_manager.engine.v1.prefill import shared_candidate,verification_plan
from distributed_kv_manager.engine.v1.shared_decode import SharedDecode, shared_pages
from distributed_kv_manager.engine.v1.token_prefix import same_prefix


@pytest.mark.parametrize('width',[4,5,8,13,16,31,32])
def test_ragged_batch_bounds(width):
    assert c.supported(NS(**c.options(16,width)))
    lengths=np.arange(width,dtype=np.int32)%17+1
    starts=np.arange(width,dtype=np.int32)*32
    req=[f'text-{i}' for i in range(width)]
    ids=np.arange(width*1024,dtype=np.int32).reshape(width,-1)
    extra={k:ids[i,s+1:s+n].tolist() for i,(k,s,n) in enumerate(zip(req,starts,lengths)) if n>1}
    batch=NS(num_reqs=width,req_ids=req,prev_sampled_token_ids=None,req_prompt_embeds={},
             num_computed_tokens_cpu=starts,num_tokens_no_spec=starts+1,token_ids_cpu=ids)
    step=NS(scheduled_new_reqs=[],preempted_req_ids=set(),scheduled_spec_decode_tokens=extra,
            total_num_scheduled_tokens=sum(lengths))
    assert np.array_equal(shape_for_step(step,batch,lengths),starts)
    pages=np.arange(width*64,dtype=np.int32).reshape(width,64)
    cu,rows,lin,qpos,pos,slots=indices(starts,lengths,pages)
    assert len(lin)<=width*17 and np.array_equal(slots,rows*1024+pos)
    q=torch.tensor([0]+cu.tolist(),dtype=torch.int32)
    lens=torch.tensor(starts+lengths)
    md=NS(seq_lens=lens,query_start_loc=q,num_actual_tokens=sum(lengths),block_table=torch.tensor(pages),
          max_query_len=max(lengths),causal=True,use_cascade=False,sliding_window=None,max_seq_len=int(lens.max()),
          dcp_context_kv_lens=None,mm_prefix_range_tensor=None,rswa_prefix_lens=None)
    runner=NS(use_async_scheduling=False,seq_lens=lens,query_start_loc=NS(gpu=q,np=q.numpy()),
         input_batch=batch,optimistic_seq_lens_cpu=lens)
    assert verification_plan(md,runner,1024)[0]==q.tolist()
    step.preempted_req_ids.add(req[-1])
    assert shape_for_step(step,batch,lengths) is None


@pytest.mark.parametrize('invalid',[-1,0,33,1.0,True,None])
def test_width_guard(invalid):
    with pytest.raises(ValueError):c.options(16,invalid)


def test_every_reused_token_checked():
    a=list(range(262144))
    b=a.copy()
    for pos in [0,1,4095,4096,55555,131072,261887,262143]:
        b[pos]=-1
        assert same_prefix(a,b,pos)
        assert not same_prefix(a,b,pos+1)
        b[pos]=a[pos]
    assert not same_prefix(a,b,262145) and not same_prefix(a,b,-1)


def test_share_limit_and_private_divergence():
    for n in (5,8,16,32,33):
        table=np.tile(np.arange(8192,dtype=np.int32),(n,1))
        table[-1,8162]=-1
        plan=list(range(n+1)),[8192*j for j in range(n+1)],[11]*n
        k=shared_pages(table,[8189]*n,[8192]*n)
        assert bool(k)==shared_candidate(plan)==(n<=32)
        assert k<=8162
        table[2,0]=-2
        assert shared_pages(table,[8189]*n,[8192]*n)==0


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA required')
@pytest.mark.parametrize('width',[4,8,16,32])
def test_common_replan_and_private_pages(width):
    torch.manual_seed(1010)
    dev='cuda'
    kv=torch.randn(2082,16,4,256,dtype=torch.bfloat16,device=dev)
    q=torch.randn(width,28,128,device=dev,dtype=kv.dtype)
    out=torch.empty_like(q)
    table=torch.arange(2049,dtype=torch.int32,device=dev).repeat(width,1)
    table[:,-1]+=torch.arange(width,device=dev,dtype=torch.int32)
    host=table.cpu().numpy()
    ws=torch.empty(128<<20,device=dev,dtype=torch.uint8)
    op=SharedDecode(ws,128**-.5,Counter(),graph_pages=2049,graph_rows=width)
    plan=list(range(width+1)),[2049*i for i in range(width+1)],[11]*width
    for i in range(4):
        if i==1:
            table[:,-1]=table[:,-1].roll(1)
        if i==2:
            table[:,18]=2081
        host[:]=table.cpu().numpy()
        assert op.plan(table,plan,host=host,audit=True)
        assert op.reused==(i in [1,3])
        op.run(q,kv,out)
        for j in {0,width-1}:
            k,v=kv.index_select(0,table[j]).view(-1,4,256)[:-5].float().chunk(2,-1)
            scores=torch.einsum('hgd,nhd->hgn',q[j].reshape(4,7,128).float(),k)*128**-.5
            ref=torch.einsum('hgn,nhd->hgd',scores.softmax(-1),v)
            torch.testing.assert_close(out[j].float(),ref.reshape(28,128),rtol=.02,atol=.001)
    host[1,4]=-1
    with pytest.raises(RuntimeError,match='table mismatch'):
        op.plan(table,plan,host=host,audit=True)

@pytest.mark.parametrize('size',[9007,65535,65536,130951,262023])
def test_frame_preserves_native_validation_and_identity(size):
    import msgspec
    from vllm import SamplingParams
    from vllm.v1.engine import EngineCoreRequest as Req
    from vllm.v1.serial_utils import MsgpackEncoder,MsgpackDecoder
    from distributed_kv_manager.engine.v1.prompt_frame import PromptFrame
    memo=PromptFrame()
    enc=MsgpackEncoder()
    raw=MsgpackDecoder(Req)
    ids=list(range(size))
    def frame(tokens,salt=None,length=5):
        req=Req(request_id='r'*length,prompt_token_ids=tokens,mm_features=None,
            sampling_params=SamplingParams(max_tokens=length,temperature=0),pooling_params=None,
            arrival_time=1.,lora_request=None,cache_salt=salt,data_parallel_rank=None)
        return [bytes(x) for x in enc.encode(req)]
    data=frame(ids)
    first=memo.decode(data,raw.decode)
    first.prompt_token_ids[0]=-5
    for j in (5,50,280):
        d=frame(ids[:-13]+[9999]*j,length=j)
        r=memo.decode(d,raw.decode)
        # vLLM normalizes temperature=0 to 0.0 in its typed decoder.
        native=raw.decode(d)
        assert r.prompt_token_ids==native.prompt_token_ids
        assert [bytes(x) for x in enc.encode(r)]==[bytes(x) for x in enc.encode(native)]
        r.prompt_token_ids[0]+=123
    expected=sum(size-13+j<=262144 for j in (5,50,280))
    assert memo.hits==expected
    salt=memo.decode(frame(ids,'different'),raw.decode)
    assert memo.hits==expected and salt.cache_salt=='different'
    changed=ids.copy()
    changed[len(changed)//2]=77
    assert memo.decode(frame(changed),raw.decode).prompt_token_ids==changed
    assert memo.hits==expected
    with pytest.raises(msgspec.DecodeError):
        memo.decode(frame(changed+['bad']),raw.decode)
    with pytest.raises(msgspec.DecodeError):
        memo.decode([data[0][:-1]],raw.decode)


def test_unknown_framing_uses_native_path():
    from distributed_kv_manager.engine.v1.prompt_frame import PromptFrame,token_array
    memo=PromptFrame()
    for b in [b'',b'1',b'\xff'*10000,b'\xdc\x00\x10\xda\xff\xff'+b'x'*9000,b'\xdd'*9000]:
        assert token_array(b) is None
        for item in ([b],[b,b],b):
            assert memo.decode(item,lambda x:x) is item


@pytest.mark.parametrize('size',[8192,16384])
def test_shared_crossover(size):
    pages=[i*size for i in range(33)]
    q=[i*60 for i in range(33)]
    assert shared_candidate((q,pages,[16]*32))
    assert not shared_candidate((q[:-1]+[1921],pages,[16]*32))
    assert not shared_candidate(([i*64 for i in range(33)],pages,[16]*32))
    assert shared_candidate((list(range(29))+[64,100,136,172],pages,[16]*32))
