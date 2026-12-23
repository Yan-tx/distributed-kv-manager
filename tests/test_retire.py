from types import SimpleNamespace as NS
import pytest
import torch
from test_dkv_radix_baseline import engine, LAYER, request, schedule


@pytest.mark.parametrize("failure", ["none", "metadata", "write", "missing"])
def test_retire_only_published(engine, monkeypatch, failure):
    with engine(v1_retire_published_stores=True, radix_compact_store_meta=True,
                v1_batch_publish=True) as (core, append):
        assert core._retire_published_stores
        cache=torch.arange(4096,dtype=torch.float32).view(2,128,16,1)
        layers=[LAYER,LAYER.replace(".0.",".1.")]
        core.register_kv_caches(dict.fromkeys(layers, cache))
        meta=schedule(core,request("writer",2048,range(128)),2048)
        core.bind_connector_metadata(meta)
        assert len(core._pending_store_reqs)==1
        with monkeypatch.context() as m:
            def reject(*args,**kwargs):
                raise OSError("failure")
            if failure=="metadata":
                m.setattr(core._v1_meta,"mark_batch_stored",reject)
            if failure=="write":
                m.setattr(append,"_append_record_locked",reject)
            for name in (layers[:1] if failure=="missing" else layers):
                core.save_kv_layer(name,cache,None)
            core.wait_for_save()
        assert len(core._pending_store_reqs)==int(failure!="none")
        if failure!="none":
            core.bind_connector_metadata(NS(requests=[]))
            for name in layers:
                assert not core._can_skip_layer_save(name)
                core.save_kv_layer(name,cache,None)
            core.wait_for_save()
        assert not core._pending_store_reqs
        assert all(core._can_skip_layer_save(name) for name in layers)
        assert core._v1_meta.get_frontier_state(meta.requests[0].folder_abs)["readiness"]=="FULL_READY"


def test_retire_exact_match(engine):
    with engine(v1_retire_published_stores=True,radix_compact_store_meta=True,
                v1_batch_publish=True) as (core,_):
        a,b=schedule(core,request("writer",4096,range(256)),4096).requests
        assert len(core._pending_store_reqs)==2
        core._retire_confirmed_stores([(a.folder_abs,4096)])
        assert len(core._pending_store_reqs)==2
        core._retire_confirmed_stores([(a.folder_abs,2048)])
        assert list(core._pending_store_reqs.values())==[b]


def test_no_async_retire(engine):
    with engine(v1_retire_published_stores=True,radix_compact_store_meta=True,
                v1_batch_publish=True,v1_async_store_publish=True) as (core,_):
        assert not core._retire_published_stores
