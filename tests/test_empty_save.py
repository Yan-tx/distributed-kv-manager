import pytest
import torch
from types import SimpleNamespace as NS
from test_dkv_radix_baseline import engine, request, schedule, LAYER
from test_radix261222_share import request as other_request


def test_unrelated_prefix_shortcuts(engine, monkeypatch):
    with engine() as (core, _):
        from distributed_kv_manager.engine.v1 import live_prefix as lp
        def invalid(*a,**kw):
            raise AssertionError("unrelated requests cannot be sources")
        prior = other_request(0)
        load = other_request(1)
        load.folder_abs = "/different"
        monkeypatch.setattr(lp, "key", invalid)
        class BadStep:
            @property
            def scheduled_cached_reqs(self):
                invalid()
        lp.authorize({"0":prior},[load],BadStep(),{},16)
        assert load.live_source is None

@pytest.mark.parametrize("unsafe", [
    "_pending_store_reqs", "_save_futures", "_pending_meta", "_offset_manifest_pending",
    "_pending_write_shards", "_pending_write_shard_scheduled", "_write_reserved_tokens",
    "_radix_buffered_writes_map", "_radix_buffered_total_bytes", "_async_store_publish",
    "_write_pipeline", "_closing", "_defer_save_commit", "_retire_published_stores",
])
def test_empty_save_guards(engine, unsafe, monkeypatch):
    with engine(v1_batch_publish=True,radix_compact_store_meta=True,v1_async_save_workers=2,
                v1_skip_empty_save=True,v1_retire_published_stores=True) as (core,_):
        core.register_kv_caches({LAYER:torch.empty(2,128,16,1)})
        assert core._empty_sync_save()
        with monkeypatch.context() as m:
            bad={"_closing":NS(is_set=lambda:True), "_defer_save_commit":False,
                 "_retire_published_stores":False}.get(unsafe,[True])
            m.setattr(core,unsafe,bad)
            assert not core._empty_sync_save()

@pytest.mark.parametrize("error", ["publication","missing","write"])
def test_idle_retry(engine, error, monkeypatch):
    with engine(v1_batch_publish=True,radix_compact_store_meta=True,v1_async_save_workers=2,
                v1_skip_empty_save=True,v1_retire_published_stores=True) as (core,store):
        cache=torch.arange(4096,dtype=torch.float32).view(2,128,16,1)
        layers=[LAYER,LAYER.replace(".0.",".1.")]
        core.register_kv_caches(dict.fromkeys(layers,cache))
        meta=schedule(core,request("writer",2048,range(128)),2048)
        core.bind_connector_metadata(meta)
        assert not core._empty_sync_save()
        with monkeypatch.context() as m:
            def fail(*args,**kwargs):
                raise OSError("injected error")
            if error=="publication":
                m.setattr(core._v1_meta,"mark_batch_stored",fail)
            if error=="write":
                m.setattr(store,"_append_record_locked",fail)
            for name in (layers[:1] if error=="missing" else layers):
                core.save_kv_layer(name,cache,None)
            core.wait_for_save()
        assert not core._empty_sync_save()
        core.bind_connector_metadata(NS(requests=[]))
        for name in layers:
            core.save_kv_layer(name,cache,None)
        core.wait_for_save()
        assert core._empty_sync_save()
        assert core._v1_meta.get_frontier_state(meta.requests[0].folder_abs)["readiness"]=="FULL_READY"
        with monkeypatch.context() as m:
            m.setattr(core,"_flush_storage_writes",lambda:pytest.fail("redundant flush"))
            core.wait_for_save()
