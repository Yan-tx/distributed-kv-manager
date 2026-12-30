"""A waiting host writer must never retain a readable reference to GPU source pages."""
from concurrent.futures import Future, ThreadPoolExecutor
import threading
from types import SimpleNamespace as NS
import pytest
import torch
from test_dkv_radix_baseline import LAYER, engine, request, schedule

OPTIONS = dict(v1_batch_publish=True, radix_compact_store_meta=True,
               v1_async_save_workers=2, v1_retire_published_stores=True, v1_overlap_save=True,
               v1_async_stage_workers=1, v1_skip_empty_save=True, v1_balance_save_layers=True)


@pytest.mark.parametrize('change',[
    {'v1_overlap_save':'true'}, {'v1_overlap_save':1}, {'v1_overlap_save':False},
    {'v1_async_store_publish':True}, {'v1_pipeline_writes':True}, {'v1_async_save_workers':0},
    {'v1_async_stage_workers':0}, {'v1_retire_published_stores':False},
    {'v1_defer_save_commit':False}, {'v1_batch_publish':False}])
def test_guard(engine,change):
    with engine(**(OPTIONS|change)) as (core,_):
        assert not core._overlap_save


def test_waits_for_all_copies(engine):
    from distributed_kv_manager.engine.v1.copy_fence import CopyFence
    f=CopyFence()
    a,b=NS(folder_abs='one',layer_name='a'),NS(folder_abs='one',layer_name='b')
    f.add([a,a,b])
    f.copied(1)
    assert not f.detached({'a','b','c'})
    with ThreadPoolExecutor(1) as pool:
        job=pool.submit(f.detached,{'a','b'})
        f.copied(1)
        assert not job.done()
        f.copied(1)
        assert job.result(timeout=2)
    with pytest.raises(RuntimeError):
        f.copied(1)


@pytest.mark.parametrize('mode',['fail','cancel'])
def test_failed_worker_wakes_model(engine,mode):
    from distributed_kv_manager.engine.v1.copy_fence import CopyFence
    f=CopyFence()
    f.add([NS(folder_abs='one',layer_name='a')])
    j=Future()
    j.add_done_callback(f.worker_done)
    with ThreadPoolExecutor(1) as pool:
        job=pool.submit(f.detached,{'a'})
        if mode=='fail':
            j.set_exception(ValueError('failed copy'))
        else:
            j.cancel()
        assert job.result(timeout=2) is False


def test_cpu_full_join(engine):
    with engine(**OPTIONS) as (core,_):
        assert core._overlap_save
        cache=torch.arange(4096,dtype=torch.float32).view(2,128,16,1)
        core.register_kv_caches({LAYER:cache})
        meta=schedule(core, request('a',2048,range(128)),2048)
        core.bind_connector_metadata(meta)
        core.save_kv_layer(LAYER,cache,None)
        core.wait_for_save()
        assert core._overlap_returns==0 and core._host_batch is None
        assert core._empty_sync_save()


@pytest.mark.parametrize('how',['close','next_step','match','finish','fail'])
def test_join_boundaries(engine,how,monkeypatch):
    with engine(**OPTIONS) as (core,_):
        entered=threading.Event()
        release=threading.Event()
        def task():
            entered.set()
            assert release.wait(6)
        core._host_batch=core._stage_executor.submit(task)
        assert entered.wait(2)
        req=request('x',2048,range(128))
        core.bind_connector_metadata(NS(requests=[]))
        actions={'close':core.close,'next_step':lambda:core.save_kv_layer(LAYER,None,None),
                 'finish':lambda:core.request_finished(req,[]),
                 'match':lambda:core.get_num_new_matched_tokens(req,0),'fail':core.wait_for_save}
        if how=='fail':
            release.set()
            core._host_batch.result()
            core._host_batch=Future()
            core._host_batch.set_exception(OSError('test'))
            with pytest.raises(OSError,match='test'):
                core.wait_for_save()
            core._host_batch=None
            return
        with ThreadPoolExecutor(1) as pool:
            waiting=threading.Event()
            orig=core._join_host_batch
            def observed():
                waiting.set()
                orig()
            monkeypatch.setattr(core,'_join_host_batch',observed)
            job=pool.submit(actions[how])
            try:
                assert waiting.wait(2)
                assert not job.done()
            finally:
                release.set()
            job.result(timeout=4)
        assert core._host_batch is None


@pytest.mark.skipif(not torch.cuda.is_available(),reason='requires GPU')
@pytest.mark.parametrize('length',[2048,4096])
def test_gpu_overwrite_after_return(engine,monkeypatch,length):
    monkeypatch.setenv('DKV_KV_LAYOUT','flash026')
    from distributed_kv_manager.engine.v1 import packed_kv
    with engine(**OPTIONS,v1_block_save_wait=True,v1_fused_kv_move=True,
                v1_share_layer_buffers=True) as (core,store):
        names=[LAYER,LAYER.replace('.0.','.1.')]
        pages=torch.randint(-30000,30000,(length//16,16,4,256),device='cuda',
                            dtype=torch.int16).view(torch.bfloat16).transpose(1,2)
        core.register_kv_caches(dict.fromkeys(names,pages))
        meta=schedule(core,request('a',length,range(length//16)),length)
        assert len(meta.requests)==length//2048
        expected=[packed_kv.gather(pages,r.slot_mapping).cpu().view(torch.uint8).numpy().tobytes()
                  for r in meta.requests]
        core.bind_connector_metadata(meta)
        gate=threading.Event()
        original=core._serialize_kv_raw
        def block(data):
            assert gate.wait(8)
            return original(data)
        monkeypatch.setattr(core,'_serialize_kv_raw',block)
        try:
            for n in names:
                core.save_kv_layer(n,pages,None)
            core.wait_for_save()
            assert core._overlap_returns==1 and not core._host_batch.done()
            pages.zero_()
            torch.cuda.synchronize()
            for r in meta.requests:
                state=core._v1_meta.get_frontier_state(r.folder_abs)
                assert not state or state.get("readiness")!="FULL_READY"
        finally:
            gate.set()
        core.wait_for_save()
        assert core._empty_sync_save()
        for r,ref in zip(meta.requests,expected):
            assert core._v1_meta.get_frontier_state(r.folder_abs)['readiness']=='FULL_READY'
            for name in names:
                path=r.folder_abs.split('/')[-1]+'/'+name+'.kvbin'
                assert store.download(path)[19:]==ref


def test_each_folder_must_be_complete(engine):
    from distributed_kv_manager.engine.v1.copy_fence import CopyFence
    f=CopyFence()
    f.add([NS(folder_abs='first',layer_name='a'),NS(folder_abs='second',layer_name='b')])
    f.copied(2)
    assert not f.detached({'a','b'})


def test_selective_lookup_waits_for_shared_chunks(engine,monkeypatch):
    with engine(2048,1,**OPTIONS,v1_selective_save_wait=True) as (core,_):
        assert core._selective_save_wait
        first=request('a',4096)
        keys=core._radix_build_chain(first.prompt_token_ids[:-1],[])[1]
        assert len(keys)==2
        job=Future()
        core._host_batch=job
        core._host_folders=frozenset(keys)
        other=request('b',4096)
        other.prompt_token_ids[0]+=123
        shared=request('c',4096)
        shared.prompt_token_ids[-2]+=123
        waiting=threading.Event()
        join=core._join_host_batch
        def observed():
            waiting.set()
            return join()
        monkeypatch.setattr(core,'_join_host_batch',observed)
        with ThreadPoolExecutor(1) as pool:
            try:
                assert pool.submit(core.get_num_new_matched_tokens,other,0).result(2)==(0,False)
                assert not waiting.is_set()
                query=pool.submit(core.get_num_new_matched_tokens,shared,0)
                assert waiting.wait(2) and not query.done()
            finally:
                job.set_result(None)
            assert query.result(2)==(0,False)
        assert core._host_batch is None and not core._host_folders


def test_unconfirmed_stops_worker(engine):
    with engine(**OPTIONS) as (core,_):
        core._host_batch=core._stage_executor.submit(core._complete_host_batch,('missing',))
        for _ in range(2):
            with pytest.raises(RuntimeError,match="publication incomplete"):
                core.wait_for_save()
        core._host_batch=None


@pytest.mark.skipif(not torch.cuda.is_available(),reason='requires GPU')
@pytest.mark.parametrize('count',[2,5])
def test_deferred_layers_stay_in_current_forward(engine,monkeypatch,count):
    monkeypatch.setenv('DKV_KV_LAYOUT','flash026')
    from distributed_kv_manager.engine.v1 import packed_kv
    with engine(**OPTIONS,v1_selective_save_wait=True,v1_block_save_wait=True,
                v1_fused_kv_move=True,v1_share_layer_buffers=True) as (core,store):
        names=[LAYER.replace('.0.',f'.{i}.') for i in range(count)]
        assert len(set(names))==count
        pages=torch.randint(-30000,30000,(128,16,4,256),device='cuda',
                            dtype=torch.int16).view(torch.bfloat16).transpose(1,2)
        core.register_kv_caches(dict.fromkeys(names,pages))
        meta=schedule(core,request('a',2048,range(128)),2048)
        r,=meta.requests
        expected=packed_kv.gather(pages,r.slot_mapping).cpu().view(torch.uint8).numpy().tobytes()
        core.bind_connector_metadata(meta)
        job=Future()
        core._host_batch=job
        try:
            for n in names[:4]:
                core.save_kv_layer(n,pages,None)
            assert core._early_count==min(count,4)
            assert core._copy_fence is None
        finally:
            job.set_result(None)
        for n in names[4:]:
            core.save_kv_layer(n,pages,None)
        core.wait_for_save()
        assert not core._early_layers and core._overlap_returns==1
        pages.zero_()
        core.wait_for_save()
        for n in names:
            path=r.folder_abs.split('/')[-1]+'/'+n+'.kvbin'
            assert store.download(path)[19:]==expected


@pytest.mark.skipif(not torch.cuda.is_available(),reason='requires GPU')
def test_failed_index_after_copy_never_retries_pages(engine,monkeypatch):
    monkeypatch.setenv('DKV_KV_LAYOUT','flash026')
    with engine(**OPTIONS,v1_selective_save_wait=True,v1_block_save_wait=True,
                v1_fused_kv_move=True,v1_share_layer_buffers=True) as (core,_):
        pages=torch.zeros((128,16,4,256),device='cuda',dtype=torch.bfloat16).transpose(1,2)
        core.register_kv_caches({LAYER:pages})
        meta=schedule(core,request('a',2048,range(128)),2048)
        core.bind_connector_metadata(meta)
        def reject(batch):
            raise OSError('index unavailable')
        monkeypatch.setattr(core._v1_meta,'mark_batch_stored',reject)
        core.save_kv_layer(LAYER,pages,None)
        core.wait_for_save()
        assert core._overlap_returns==1
        pages.fill_(1)
        for action in (core.wait_for_save,lambda:core.save_kv_layer(LAYER,pages,None)):
            with pytest.raises(RuntimeError,match='publication incomplete'):
                action()
        state=core._v1_meta.get_frontier_state(meta.requests[0].folder_abs)
        assert not state or state.get('readiness')!='FULL_READY'
        core._host_batch=None


MIDDLE = OPTIONS | dict(v1_selective_save_wait=True, v1_overlap_prefill_only=True)


@pytest.mark.parametrize('budget,with_decode,expected',[
    (2048,False,True),(4096,False,False),(2048,True,False)])
def test_prompt_boundary(engine,budget,with_decode,expected):
    with engine(**MIDDLE) as (core,_):
        assert core._prefill_only
        req=request("first",4096,range(256))
        core.update_state_after_alloc(req,None,0)
        budgets={"first":budget}
        if with_decode:
            budgets["another"]=1
        meta=core.build_connector_meta(NS(scheduled_new_reqs=[req],num_scheduled_tokens=budgets))
        assert meta.requests and meta.more_prompt is expected


@pytest.mark.skipif(not torch.cuda.is_available(),reason='requires GPU')
@pytest.mark.parametrize('partial',[False,True])
def test_prompt_boundary_gpu(engine,monkeypatch,partial):
    monkeypatch.setenv('DKV_KV_LAYOUT','flash026')
    with engine(**MIDDLE,v1_block_save_wait=True,v1_fused_kv_move=True,
                v1_share_layer_buffers=True) as (core,store):
        pages=torch.ones((256,16,4,256),device='cuda',dtype=torch.bfloat16).transpose(1,2)
        core.register_kv_caches({LAYER:pages})
        meta=schedule(core,request('a',4096,range(256)),2048 if partial else 4096)
        core.bind_connector_metadata(meta)
        core.save_kv_layer(LAYER,pages,None)
        core.wait_for_save()
        assert core._overlap_returns==int(partial)
        assert (core._host_batch is not None)==partial
        pages.zero_()
        core.wait_for_save()
        for r in meta.requests:
            assert core._v1_meta.get_frontier_state(r.folder_abs)['readiness']=='FULL_READY'


def test_remote_flush_timeout_propagates(engine,monkeypatch):
    with engine(**MIDDLE) as (core,store):
        def timeout():
            raise TimeoutError('append queue')
        with monkeypatch.context() as patch:
            patch.setattr(store,'flush',timeout)
            with pytest.raises(TimeoutError,match='append queue'):
                core._complete_host_batch(('missing',))
