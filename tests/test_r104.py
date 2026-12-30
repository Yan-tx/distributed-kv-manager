"""Pressure-only draft checks and packing equivalence for ragged TP1 decoding."""
from types import SimpleNamespace as NS
import numpy as np
import pytest
import torch
from distributed_kv_manager.engine.v1 import continuation as c, live_prefix
from distributed_kv_manager.engine.v1.packed_inputs import indices,shape_for_step
from distributed_kv_manager.engine.v1.prefill import verification_plan

@pytest.mark.parametrize('k',[0, -2, 17, 2.5, True])
def test_invalid_limits(k):
    with pytest.raises(ValueError):
        c.options(k)

def test_lookup_is_row_local_and_bounded():
    spec=NS(**c.options(12))
    prop=c.ContextProposer(NS(speculative_config=spec,model_config=NS(max_model_len=30)))
    seq=np.array([[1,2,3,4,5,6,7,8,9,10,1,2,3,4,5,6]+[999]*14,
                  [12,34,56,78]*4+[888]*14],dtype=np.int32)
    out=prop.propose([[6],[78]],[16,16],seq)
    assert out==[[7,8,9,10,1,2,3,4],[12,34,56,78]*3]
    assert prop.propose([[],[13]],[16,16],seq)==[[],[]]
    assert prop.propose([[888]],[29],seq[1:])==[[]]
    seq[:]=7
    assert prop.propose([[7],[7]],[28,30],seq)==[[7],[]]
    assert prop.propose([[7]],[2],seq)==[[]]

def test_no_unobserved_or_future_tokens():
    for seed in range(10):
        rng=np.random.default_rng(seed)
        ids=rng.integers(0,10,size=1300,dtype=np.int32)
        for n in range(1,1300,9):
            tokens=c.propose_row(ids[:n],16)
            assert len(tokens)<=16 and set(tokens)<=set(ids[:n])
            assert tokens==c.propose_row(ids[:n].copy(),16)
    assert c.propose_row(np.arange(260000),16)==[]
    assert c.propose_row(np.array([4]*9),12)==[4]*8
    assert c.propose_row(np.array([1,2,3]*6),13)==[1,2,3]*4+[1]

def test_only_pressure_sync_and_real_verifier():
    cfg=NS(speculative_config=NS(**c.options(12)),
           scheduler_config=NS(async_scheduling=False),parallel_config=NS(world_size=1),
           cache_config=NS(enable_prefix_caching=True),model_config=NS())
    assert not live_prefix.supported(cfg,direct=True)
    assert live_prefix.supported(cfg,direct=True,context_draft=True)
    for k,v in [('method','eagle'),('model','another.Path'),('num_speculative_tokens',17),
                ('rejection_sample_method','synthetic'),('synthetic_acceptance_rates',[1.0])]:
        cfg.speculative_config=NS(**{**c.options(12),k:v})
        assert not live_prefix.supported(cfg,direct=True,context_draft=True)
    cfg.speculative_config=NS(**c.options(12))
    cfg.scheduler_config.async_scheduling=True
    assert not live_prefix.supported(cfg,direct=True,context_draft=True)

@pytest.mark.parametrize('capacity',[128*1024,256*1024])
def test_positions_ragged_pages(capacity):
    rng=np.random.default_rng(74)
    for _ in range(100):
        n=int(rng.integers(1,5))
        starts=rng.integers(0,capacity-18,size=n,dtype=np.int32)
        counts=rng.integers(1,18,size=n,dtype=np.int32)
        pages=rng.integers(1,capacity//16,size=(n,capacity//16),dtype=np.int32)
        cu,rows,linear,qpos,pos,slot=indices(starts,counts,pages)
        assert cu.tolist()==np.cumsum(counts).tolist()
        want=[]
        for i in range(n):
            for j in range(counts[i]):
                p=starts[i]+j
                want.append((i,len(want),j,p,16*int(pages[i,p//16])+p%16))
        assert list(zip(rows,linear,qpos,pos,slot))==want

def test_only_confirmed_rows_and_current_drafts():
    batch=NS(num_reqs=2,req_ids=['B','A'],prev_sampled_token_ids=None,req_prompt_embeds={},
             num_computed_tokens_cpu=np.array([0,4]),num_tokens_no_spec=np.array([1,5]),
             token_ids_cpu=np.array([[1,7,2,1,9,3],[9,4,2,3,5,7]]))
    step=NS(scheduled_new_reqs=[],preempted_req_ids=set(),scheduled_spec_decode_tokens={'B':[7,2]},
            total_num_scheduled_tokens=4)
    counts=np.array([3,1])
    assert shape_for_step(step,batch,counts).tolist()==[0,4]
    step.scheduled_spec_decode_tokens['B'][0]=42
    assert shape_for_step(step,batch,counts) is None
    step.scheduled_spec_decode_tokens['B'][0]=7
    batch.num_tokens_no_spec[0]=2
    assert shape_for_step(step,batch,counts) is None
    batch.num_tokens_no_spec[0]=1
    step.scheduled_new_reqs=['B']
    assert shape_for_step(step,batch,counts) is None

def test_ragged_plan_requires_current_buffers():
    q=torch.tensor([0,1,6],dtype=torch.int32)
    lens=torch.tensor([17,48],dtype=torch.int32)
    md=NS(seq_lens=lens,query_start_loc=q,num_actual_tokens=6,block_table=torch.ones(2,4,dtype=torch.int32),
          max_query_len=5,causal=True,use_cascade=False,sliding_window=None,max_seq_len=48,
          dcp_context_kv_lens=None,mm_prefix_range_tensor=None,rswa_prefix_lens=None)
    r=NS(use_async_scheduling=False,seq_lens=lens,query_start_loc=NS(gpu=q,np=q.numpy()),
         input_batch=NS(num_reqs=2),optimistic_seq_lens_cpu=lens)
    assert verification_plan(md,r,64)==([0,1,6],[0,2,5],[1,16])
    for k,v in [('max_query_len',6),('causal',False),('use_cascade',True),('seq_lens',lens.clone()),
                ('max_seq_len',47),('query_start_loc',q.clone()),('num_actual_tokens',5)]:
        assert verification_plan(NS(**{**vars(md),k:v}),r,64) is None

def test_no_draft_beyond_output_cap():
    p=NS(temperature=0,min_p=0,logit_bias=None,prompt_logprobs=None,logprobs=None,frequency_penalty=0,
         presence_penalty=0,repetition_penalty=1,bad_words=[],allowed_token_ids=None,structured_outputs=None)
    r=NS(max_tokens=8,num_output_tokens=5,spec_token_ids=list(range(8)),sampling_params=p)
    assert c.remaining(r)==[0,1]
    r.num_output_tokens=7
    assert c.remaining(r)==[]
    r.num_output_tokens=0
    p.temperature=.2
    assert c.remaining(r)==[]
    p.temperature=0
    p.logit_bias={1:2}
    assert c.remaining(r)==[]


def test_no_drafts_for_weak_suffix_or_low_batch_coverage():
    assert c.propose_row(np.array([1,2,3,4,5,6,1,2,3,4,5]), 12)==[]
    assert c.propose_row(np.array([1,2,3,4,5,6,1,2,3,4,5,6]), 12)==[1,2,3,4,5,6,1,2]
    p=NS(temperature=0,min_p=0,logit_bias=None,prompt_logprobs=None,logprobs=None,frequency_penalty=0,
         presence_penalty=0,repetition_penalty=1,bad_words=[],allowed_token_ids=None,structured_outputs=None)
    active=[NS(max_tokens=6,num_output_tokens=2,spec_token_ids=[],sampling_params=p) for i in range(4)]
    active[0].spec_token_ids=[7]*6
    c.gate_batch(active)
    assert not any(r.spec_token_ids for r in active)
    active[0].spec_token_ids=[7]*6
    active[3].spec_token_ids=[2]*5
    c.gate_batch(active)
    assert [r.spec_token_ids for r in active]==[[7]*3,[],[],[2]*3]


@pytest.mark.parametrize('n',[1,4])
def test_long_decode_only_after_threshold(n):
    q=torch.arange(n+1,dtype=torch.int32)
    lens=torch.full((n,),32769,dtype=torch.int32)
    md=NS(seq_lens=lens,query_start_loc=q,num_actual_tokens=n,block_table=torch.ones(n,4096,dtype=torch.int32),
          max_query_len=1,causal=True,use_cascade=False,sliding_window=None,max_seq_len=32769,
          dcp_context_kv_lens=None,mm_prefix_range_tensor=None,rswa_prefix_lens=None)
    r=NS(use_async_scheduling=False,seq_lens=lens,query_start_loc=NS(gpu=q,np=q.numpy()),
         input_batch=NS(num_reqs=n),optimistic_seq_lens_cpu=lens)
    assert verification_plan(md,r,65536) is None
    assert verification_plan(md,r,65536,long_decode=True)==(list(range(n+1)),[i*2049 for i in range(n+1)],[1]*n)
    lens.fill_(32767)
    md.max_seq_len=32767
    assert verification_plan(md,r,65536,long_decode=True) is None


def test_decode_join_does_not_request_padding_or_change_budget():
    for k in [1,8,12,16]:
        spec=c.options(k)
        assert spec['num_speculative_tokens_per_batch_size']==[(1,4,k)]
        assert c.supported(NS(**spec))
        for ranges in (None, [], [(1,4,k+1)], [(1,2,k),(3,4,k//2)]):
            assert not c.supported(NS(**{**spec,'num_speculative_tokens_per_batch_size':ranges}))
