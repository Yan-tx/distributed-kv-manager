from collections import Counter
import numpy as np
import pytest
import torch
from distributed_kv_manager.engine.v1.shared_decode import shared_pages, SharedDecode


def test_shared_prefix_bounded_by_immutable_history():
    x=np.tile(np.arange(3100,dtype=np.int32),(4,1))
    assert shared_pages(x,[3072]*4,[3073]*4)==3072
    assert shared_pages(x,[3072,3000,3020,3030],[3073]*4)==2944
    x[2,2800] += 500
    assert shared_pages(x,[3072]*4,[3073]*4)==2688
    x[1,1900] += 500
    assert shared_pages(x,[3072]*4,[3073]*4)==0
    assert shared_pages(x[:,:256],[3072]*4,[3073]*4)==0
    assert shared_pages(x[:1],[3072],[3073])==0
    assert shared_pages(x,[3072]*4,[3072]*4)==0
    assert shared_pages(x,[3072]*4,[10000]*4)==0


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA required')
def test_shared_cuda_mask_scale_and_permutation():
    dev='cuda'
    torch.manual_seed(98413)
    stats=Counter()
    ws=torch.empty(128<<20,dtype=torch.uint8,device=dev)
    kernel=SharedDecode(ws,128**-.5,stats)
    kv=torch.randn(2112,16,4,256,device=dev,dtype=torch.bfloat16)
    table=torch.randperm(len(kv),device=dev,dtype=torch.int32)[:2048].repeat(4,1)
    suffix=torch.arange(8,device=dev,dtype=torch.int32).view(4,2)+len(kv)
    table=torch.cat((table,suffix),dim=1)
    more=torch.randn(8,16,4,256,device=dev,dtype=kv.dtype)
    kv=torch.cat((kv,more))
    for sizes in ([1,1,1,1],[3,1,6,2],[15,12]):
        n=len(sizes)
        last=[15,2,13,16][:n]
        starts=[0]
        for s in sizes:starts.append(starts[-1]+s)
        q=torch.randn(sum(sizes),36,128,device=dev,dtype=kv.dtype)[:,:28]
        out=torch.empty_like(q,memory_format=torch.contiguous_format)
        plan=starts,[2050*i for i in range(n+1)],last
        host=table[:n].cpu().numpy().copy()
        if n==2:
            host[1,0]=-1
            with pytest.raises(RuntimeError,match='table mismatch'):
                kernel.plan(table[:n],plan,host=host,audit=True)
            host[1,0]=host[0,0]
        assert kernel.plan(table[:n],plan,host=host if n==2 else None,audit=True)
        kernel.run(q,kv,out)
        for i,(a,b) in enumerate(zip(starts,starts[1:])):
            # Independently evaluate attention with per-row causal masks.
            length=2049*16+last[i]
            seq=kv.index_select(0,table[i]).view(-1,4,256)[:length]
            k,v=seq.float().chunk(2,dim=-1)
            query=q[a:b].float().reshape(b-a,4,7,128)
            scores=torch.einsum('thgd,nhd->thgn',query,k)*(128**-.5)
            for j in range(b-a):
                scores[j,:,:,length-(b-a-1-j):]=-torch.inf
            expected=torch.einsum('thgn,nhd->thgd',scores.softmax(-1),v)
            torch.testing.assert_close(out[a:b].float(),expected.reshape(b-a,28,128),rtol=.02,atol=.001)
        unrelated=table[:n].clone()
        unrelated[-1,7]=unrelated[-1,17]
        assert not kernel.plan(unrelated,plan)
    assert stats['shared_steps']==stats['shared_layers']==3
    assert stats['shared_mirrors']==stats['shared_audits']==1


def test_reproducible_profile_does_not_depend_on_ambient_switches():
    from pressure_profile import configure_reproducible
    off={"DKV_PREFILL":"both"}
    assert not configure_reproducible(off) and off=={"DKV_PREFILL":"both"}
    env={"DKV_REPRODUCIBLE":"1","DKV_PAGE_DRAFT":"1","DKV_PROMPT_TAIL":"1",
         "DKV_PREFILL":"both","DKV_DRAFT_TOKENS":"12","DKV_PACK_INPUTS":"1"}
    assert configure_reproducible(env)
    assert env["VLLM_BATCH_INVARIANT"]=="1" and env['DKV_PREFILL']=='off'
    assert all(env[k]=="0" for k in ("DKV_PAGE_DRAFT","DKV_DRAFT_TOKENS","DKV_PROMPT_TAIL",
                                      "DKV_SHARED_KV","DKV_PACK_INPUTS","DKV_DECODE_GRAPH"))
    with pytest.raises(ValueError):
        configure_reproducible({"DKV_REPRODUCIBLE":"typo"})


def test_shared_candidate_amortization():
    from distributed_kv_manager.engine.v1.prefill import shared_candidate
    assert not shared_candidate(([0,1,2],[0,8192,16384],[1,1]))
    assert not shared_candidate(([0,1,2],[0,16384,32768],[1,1]))
    assert not shared_candidate(([0,13,26],[0,16384,32768],[1,1]))
    assert not shared_candidate(([0,1,2,3],[0,8192,16384,24576],[1]*3))
    assert shared_candidate(([0,1,2,3],[0,16384,32768,49152],[1]*3))
    assert not shared_candidate(([0,1,2,4],[0,16384,32768,49152],[1]*3))
    assert not shared_candidate(([0,1,2,3,4],[0,4096,8192,12288,16384],[1]*4))
    assert shared_candidate(([0,1,2,3,4],[0,6144,12288,18432,24576],[1]*4))
    assert shared_candidate(([0,1,2,3,4],[0,8192,16384,24576,32768],[1]*4))
    assert not shared_candidate(([0,1],[0,16384],[1]))
    assert not shared_candidate(([0,65,130,195],[0,8192,16384,24576],[1]*3))
    assert shared_candidate(([0,60,120,180],[0,8192,16384,24576],[1]*3))


def test_stale_or_unrelated_packed_tables_not_used():
    from distributed_kv_manager.engine.v1.packed_inputs import PackedInputs
    obj=PackedInputs.__new__(PackedInputs)
    buf=torch.arange(4*64,dtype=torch.int32).reshape(4,64)
    obj.g={'table':buf}
    obj.a={'table':buf.numpy()}
    obj.committed_rows=3
    assert np.array_equal(obj.committed_table(buf[:3]),buf[:3].numpy())
    assert obj.committed_table(buf[:2]) is None
    assert obj.committed_table(buf[1:]) is None
    assert obj.committed_table(buf[:3].clone()) is None
    assert obj.committed_table(buf.as_strided((3,64),(1,3))) is None
    obj.committed_rows=0
    assert obj.committed_table(buf[:3]) is None
