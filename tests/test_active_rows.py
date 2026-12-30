"""Active-row transfer bounds for the stable-address decode slab."""
import pytest
from distributed_kv_manager.engine.v1.packed_inputs import transfer_bytes


@pytest.mark.parametrize('width',[1,2,4,8,16,31,32])
@pytest.mark.parametrize('cols',[8192,16384])
def test_table_extent(width,cols):
    prefix = 1280
    row = 4*cols
    end = transfer_bytes(prefix,row,width,32)
    assert end-prefix==4*cols*width
    assert 0 < end <= prefix+row*32


@pytest.mark.parametrize('args',[(1,128,33,32),(256,0,4,4),(256,128,0,32),(-1,16,1,1)])
def test_invalid_transfer(args):
    with pytest.raises(ValueError):
        transfer_bytes(*args)


@pytest.mark.parametrize("cols",[8192,16384])
def test_packed_gpu_rows_shrink_grow_and_change(cols):
    import numpy as np
    import torch
    from types import SimpleNamespace as NS
    from distributed_kv_manager.engine.v1.packed_inputs import PackedInputs
    if not torch.cuda.is_available():
        pytest.skip("requires GPU")
    m=32
    def buffer(shape,dtype=torch.int32):
        cpu=torch.zeros(shape,dtype=dtype)
        return NS(np=cpu.numpy(),gpu=cpu.cuda())
    class Table:
        def __getitem__(self,i):
            assert i==0
            return b
    table=buffer((m,cols))
    b=NS(block_size=16,blocks_per_kv_block=1,cp_kv_cache_interleave_size=1,
         dcp_world_size=1,pcp_world_size=1,slot_mapping_mode=NS(value="token_to_kv_slot"),
         block_table=table,slot_mapping=buffer(16384,torch.int64),
         num_blocks_per_row=np.full(m,cols),get_numpy_array=lambda:table.np)
    ids=Table();ids.block_tables=[b]
    batch=NS(block_table=ids,prev_sampled_token_ids=None,req_prompt_embeds={},
             token_ids_cpu=np.arange(m*64,dtype=np.int32).reshape(m,64),
             num_computed_tokens_cpu=np.full(m,31,dtype=np.int32),
             num_tokens_no_spec=np.full(m,32,dtype=np.int32))
    fields={k:buffer(16384 if k in ('input_ids','req_indices','query_pos') else
                     33 if k=='query_start_loc' else m) for k in PackedInputs.fields}
    runner=NS(input_batch=batch,_prepare_inputs=lambda *x:pytest.fail("fallback"),
              use_async_scheduling=False,enable_prompt_embeds=False,uses_mrope=False,
              uses_xdrope_dim=False,lora_config=None,mamba_prev_last_scheduled_idx=None,
              max_num_tokens=16384,max_num_reqs=m,device='cuda',positions=buffer(16384,torch.int64).gpu,
              seq_lens=buffer(m).gpu,num_computed_tokens=buffer(m).gpu,
              optimistic_seq_lens_cpu=torch.zeros(m,dtype=torch.int32),num_accepted_tokens_event=None,
              _compute_prev_positions=lambda n:None,**fields)
    op=PackedInputs(runner,NS())
    op.verify=False
    submission=NS(scheduled_new_reqs=[],preempted_req_ids=set(),scheduled_spec_decode_tokens={})
    base=table.gpu.data_ptr()
    for i,n in enumerate((32,1,4,16,8,32)):
        batch.req_ids=[str(j) for j in range(n)]
        batch.num_reqs=n
        runner.requests={k:NS(num_tokens=32) for k in batch.req_ids}
        submission.total_num_scheduled_tokens=n
        table.np[:]=np.arange(cols,dtype=np.int32)+i*100
        table.np[:,1]+=np.arange(m,dtype=np.int32)
        op(submission,np.ones(n,dtype=np.int32))
        assert table.gpu.data_ptr()==base
        np.testing.assert_array_equal(table.gpu[:n].cpu().numpy(),table.np[:n])
        np.testing.assert_array_equal(op.committed_table(table.gpu[:n]),table.np[:n])
        np.testing.assert_array_equal(b.slot_mapping.gpu[:n].cpu().numpy(),table.np[:n,1]*16+15)
    assert op.stats["omitted_bytes"]==(31+28+16+24)*cols*4
    # Shadow memory is private. Even a fallback that overwrites the
    # consumer table must not corrupt the next mirrored step.
    if op.shadow is not None:
        assert op.shadow.data_ptr()!=base
        assert not op.committed_table(table.gpu[:n]).flags.writeable
        old=op.stats['sent_bytes']
        table.gpu.fill_(-1)
        op(submission,np.ones(n,dtype=np.int32))
        assert op.stats['mirror_hits']==1 and op.stats['sent_bytes']-old==op.header
        np.testing.assert_array_equal(table.gpu.cpu().numpy(),table.np)
        submission.preempted_req_ids={'stale'}
        def fallback(*args):
            table.gpu.zero_()
            return 'fallback'
        op.original=fallback
        assert op(submission,np.ones(n,dtype=np.int32))=='fallback'
        assert op.committed_table(table.gpu) is None
        submission.preempted_req_ids=set()
        op(submission,np.ones(n,dtype=np.int32))
        assert op.stats['mirror_hits']==2
        np.testing.assert_array_equal(table.gpu.cpu().numpy(),table.np)
        for row,col in [(0,0),(n//2,1),(n-1,cols-1)]:
            table.np[row,col]+=100
            op(submission,np.ones(n,dtype=np.int32))
            assert op.stats['mirror_hits']==2
            np.testing.assert_array_equal(table.gpu.cpu().numpy(),table.np)
        table.np[[1,28]]=table.np[[28,1]]
        op(submission,np.ones(n,dtype=np.int32))
        assert op.stats['mirror_hits']==2
        np.testing.assert_array_equal(table.gpu.cpu().numpy(),table.np)
        assert op.stats['mirror_bytes']==2*m*cols*4
        assert table.gpu.data_ptr()==base
        assert op.stats['mirror_bypass']>=3
        assert op.cooldown>0
        for _ in range(11):
            table.gpu.fill_(-7)
            op(submission,np.ones(n,dtype=np.int32))
            np.testing.assert_array_equal(table.gpu.cpu().numpy(),table.np)
        assert op.stats['mirror_hits']>2 and op.cooldown==0
        assert (op.stats['mirror_hits'] + op.stats['mirror_fills'] +
                op.stats['mirror_bypass'] == op.stats['steps'])
        # Transition from a known large table to a small live batch must
        # use one contiguous H2D and invalidate the old host comparison.
        n=8
        batch.req_ids=batch.req_ids[:n]
        batch.num_reqs=n
        submission.total_num_scheduled_tokens=n
        old=op.stats['sent_bytes']
        for _ in range(2):
            table.gpu.zero_()
            op(submission,np.ones(n,dtype=np.int32))
            np.testing.assert_array_equal(table.gpu[:n].cpu().numpy(),table.np[:n])
        assert not op.known_rows and op.stats['sent_bytes']-old==2*(op.header+n*4*cols)
