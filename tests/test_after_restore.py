"""Only a continuing one-request prefill with all layer acknowledgments can defer."""
from types import SimpleNamespace as NS
import threading
import pytest
import torch
from test_dkv_radix_baseline import engine, LAYER, request, schedule
from test_attention_entry import PARAMS, context
from test_branch import prepare
from distributed_kv_manager.engine.v1 import attention_entry, packed_kv

PARAM = PARAMS | dict(v1_overlap_after_restore=True, radix_reuse_store_plan=True,
                      radix_branch_pages=True)

def split_request(core, budget, other=False):
    q=request("read",8192,range(512))
    q.prompt_token_ids[3199]=90001
    assert core.get_num_new_matched_tokens(q,0)==(3184,False)
    core.update_state_after_alloc(q,None,0)
    scheduled={q.req_id:budget}
    if other:scheduled['other']=1
    return core.build_connector_meta(NS(scheduled_new_reqs=[q],num_scheduled_tokens=scheduled))

@pytest.mark.parametrize("flag,budget,other,want",[
    (True,4096,False,True),(True,8192,False,False),(True,4096,True,False),
    (False,4096,False,False),(1,4096,False,False),("yes",4096,False,False)])
def test_mixed_boundary(engine,flag,budget,other,want):
    with engine(**(PARAM|dict(v1_overlap_after_restore=flag))) as (core,_):
        prepare(core,8192)
        meta=split_request(core,budget,other)
        assert any(r.is_store for r in meta.requests) and any(not r.is_store for r in meta.requests)
        assert not meta.more_prompt and meta.defer_after_restore is want

@pytest.mark.parametrize("fault",[None,"missing","wrong_forward","outstanding","unpaired","pending_event"])
def test_worker_agreement(engine,fault):
    with engine(**PARAM) as (core,_):
        original,_=prepare(core)
        meta=split_request(core,4096)
        core.bind_connector_metadata(meta)
        core._restore_meta=original if fault=='wrong_forward' else meta
        if fault!='missing':core._restore_ready_layers.add(LAYER)
        if fault=='outstanding':core._layer_load_futures[LAYER]=[]
        if fault=='unpaired':core._entry_sources[LAYER]=object()
        if fault=='pending_event':core._entry_ready=(meta,LAYER,None,None)
        assert core._restore_complete() is (fault is None)
        core._layer_load_futures.clear()
        core.wait_for_save()
        assert core._restore_meta is None and not core._restore_ready_layers

@pytest.mark.skipif(not torch.cuda.is_available(),reason='requires GPU')
@pytest.mark.parametrize("mode",["enabled","old","missing_slot","late_event","private","failed_copy","unpinned"])
def test_released_pages_never_read_again(engine,monkeypatch,mode):
    monkeypatch.setenv('DKV_KV_LAYOUT','flash026')
    backend=NS(forward_includes_kv_cache_update=False)
    monkeypatch.setattr(attention_entry,'flash_backend',lambda:backend)
    opts=PARAM|dict(v1_overlap_after_restore=mode!='old',v1_block_save_wait=True)
    with engine(**opts) as (core,store):
        seed=torch.randint(-16000,16000,(512,16,4,256),device='cuda',dtype=torch.int16)
        pages=seed.view(torch.bfloat16).transpose(1,2)
        core.register_kv_caches({LAYER:pages})
        a=schedule(core,request('a',8192,range(512)),8192)
        core.bind_connector_metadata(a)
        core.save_kv_layer(LAYER,pages,None)
        core.wait_for_save()
        assert core._host_batch is None
        old=pages.clone()
        pages.zero_()
        meta=split_request(core,4096)
        core.bind_connector_metadata(meta)
        stores=[r for r in meta.requests if r.is_store]
        assert stores
        ctx=context(backend,pages)
        if mode=='missing_slot':ctx.slot_mapping=None
        core.start_load_kv(ctx)
        core.wait_for_layer_load(LAYER)
        assert torch.equal(pages[:199].view(torch.int16),old[:199].view(torch.int16))
        pages[199:].fill_(42)
        expected={r.folder_abs.split('/')[-1]+'/'+LAYER+'.kvbin':
                  packed_kv.gather(pages,r.slot_mapping).cpu().view(torch.uint8).numpy().tobytes()
                  for r in stores}
        if mode=='late_event':core._entry_ready=None
        if mode in ("private","failed_copy","unpinned"):
            monkeypatch.setattr(core,"_take_shared_slot",lambda *,load:None)
            if mode=="failed_copy":
                monkeypatch.setattr(core,"_copy_to_pinned_cpu",lambda x:x)
            elif mode=="unpinned":
                monkeypatch.setattr(core,"_copy_to_pinned_cpu",lambda x:x.cpu())
        waiting=threading.Event()
        unblock=threading.Event()
        finish=core._complete_host_batch
        def stall(folders):
            waiting.set()
            assert unblock.wait(timeout=12)
            finish(folders)
        monkeypatch.setattr(core,'_complete_host_batch',stall)
        try:
            core.save_kv_layer(LAYER,pages,None)
            core.wait_for_save()
            assert core._restore_returns==int(mode in ('enabled','private'))
            assert bool(core._private_copies)==(mode=='private')
            if mode in ('enabled','private'):
                assert waiting.wait(timeout=3) and not core._host_batch.done()
            else:
                assert not waiting.is_set() and core._host_batch is None
            pages.zero_()
            torch.cuda.synchronize()
        finally:
            unblock.set()
        core.wait_for_save()
        for path,record in expected.items():
            assert store.download(path)[19:]==record
