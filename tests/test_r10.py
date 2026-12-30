"""R10 safety boundaries, queue policy, and two-source transfers."""
from concurrent.futures import Future
from types import SimpleNamespace as NS
import threading
import time

import pytest
import torch

from test_dkv_radix_baseline import engine, LAYER, request, schedule
from test_r8e import shm
from test_r8f import params, simulate_ready_event
from test_radix261222_share import request as peer


def settings(shm):
    return params(shm) | dict(v1_protect_hot=True, v1_balance_cold=True,
                              v1_decode_overlap=True, v1_parallel_sync=True,
                              v1_ttft_slo_ms=2000)


def test_cold_sample_and_restart(shm):
    from distributed_kv_manager.storage.v1.shared_cache import SharedCache
    def new():
        return SharedCache(shm, "sample", 80*256, 64, protect_hot=True, balance_cold=True)
    cache = new()
    keys = [f"{d}/{i}" for d in range(4) for i in range(128)]
    for key in keys:
        cache.put(key, key.encode(), source="write")
    assert set(cache._lookup(keys)) == set(sorted(keys, key=cache._rank)[-256:])
    assert cache.stats()["cold_bypass"] > 0
    assert cache._rank("@draft/any/1/23") == cache._rank("1/23")
    cache.close()
    with pytest.raises(ValueError):
        SharedCache(shm, "sample", 80*256, 64, protect_hot=True)
    cache = new()
    kept = cache._lookup(keys)
    assert min(sum(k.startswith(f"{d}/") for k in kept) for d in range(4)) >= 45
    for k in kept:
        assert cache.get(k) == k.encode()
    assert not cache.put("another", b"x", source="write")
    for _ in range(513):
        assert cache.get("missing") is None
    assert cache.put("other", b"abcd", source="reuse")
    cache.close()


def test_priorities(engine):
    from distributed_kv_manager.engine.v1.latency import order
    a,b,c = (peer(i) for i in range(3))
    jobs = [(a,None),(b,None)]
    def run(jobs, due):
        return order(jobs,due,lambda x: float(x is a),28,2048,16)
    assert run(jobs, {"0":1000,"1":1000})[0][0] is b
    assert run(jobs, {"0":1000,"1":10**9})[0][0] is a
    group = [((a, c),None), (b,None)]
    assert run(group, {"0":10**9,"1":10**9,"2":1})[0][0][0] is a
    assert run(jobs, {"0":1}) is jobs
    b.slot_mapping = a.slot_mapping
    assert run(jobs, {"0":1000,"1":1}) is jobs


@pytest.mark.parametrize("reason", ["ok","prefill","resume","draft","unknown","mixed","partial"])
def test_decode_classification(engine,reason):
    from distributed_kv_manager.engine.v1.latency import pure_decode
    cached=NS(req_ids=["a"],num_output_tokens=[1])
    output=NS(scheduled_cached_reqs=cached,num_scheduled_tokens={"a":1})
    if reason=="prefill": cached.num_output_tokens=[0]
    if reason=="resume": cached.resumed_req_ids={"a"}
    if reason=="draft": output.scheduled_spec_decode_tokens={"a":[3]}
    if reason=="unknown": del cached.num_output_tokens
    if reason=="mixed": output.num_scheduled_tokens["b"]=1
    assert pure_decode(output,lambda key: reason!="partial") == (reason=="ok")


@pytest.mark.parametrize("boundary", ["done","failed","expired","nonempty","shutdown","finish"])
def test_outstanding_final(engine,shm,boundary):
    from distributed_kv_manager.engine.v1.v1_engine import _V1Metadata
    with engine(**settings(shm)) as (e,_):
        assert e._parallel_sync and e._decode_overlap and e._local_l1.balance_cold
        e.bind_connector_metadata(_V1Metadata(decode_only=True))
        job=e._host_batch=Future()
        e._decode_until=time.monotonic_ns()+10**9
        e.wait_for_save()
        assert e._decode_skips==1 and e._host_batch is job
        if boundary=="expired": e._decode_until=1
        if boundary=="nonempty":
            e.bind_connector_metadata(_V1Metadata(decode_only=True,requests=[NS(is_store=True)]))
        action={"shutdown":e.close, "finish":lambda:e.get_finished({"a"})}.get(boundary,e.wait_for_save)
        if boundary=="failed":
            job.set_exception(OSError("disk error"))
            with pytest.raises(OSError,match="disk error"):
                action()
            e._host_batch=None
        elif boundary=="done":
            job.set_result(None)
            action()
        else:
            timer=threading.Timer(.05, job.set_result,args=[None])
            timer.start()
            action()
            timer.join()
        assert e._host_batch is None and e._decode_skips==1


@pytest.mark.parametrize("fail", [False,True])
def test_parallel_sync_and_commit(engine,shm,monkeypatch,fail):
    with engine(**settings(shm)) as (e,app):
        layers=[LAYER,LAYER.replace(".0.",".1.")]
        pages=torch.arange(4096,dtype=torch.float32).view(2,128,16,1)
        e.register_kv_caches(dict.fromkeys(layers,pages))
        meta=schedule(e,request("a",2048,range(128)),2048)
        e.bind_connector_metadata(meta)
        simulate_ready_event(e,monkeypatch)
        rendezvous=threading.Barrier(2)
        original=app._sync_file
        calls=[]
        def sync(file):
            i=rendezvous.wait(timeout=4)
            if fail and i: raise OSError("broken fd")
            original(file)
            calls.append(file)
        monkeypatch.setattr(app,"_sync_file",sync)
        for layer in layers:
            e.save_kv_layer(layer,pages,None)
        e.wait_for_save()
        assert e._decode_until
        if fail:
            with pytest.raises(OSError,match="broken fd"):
                e._join_host_batch()
            e._host_batch=None
            assert len(calls)==1 and e._local_l1.stats()["groups"]==0
        else:
            e._join_host_batch()
            assert e._sync_files==len(set(calls))==2
        assert e._frontier_exists(meta.requests[0].folder_abs) is (not fail)


@pytest.mark.skipif(not torch.cuda.is_available(),reason="A100 data transfer")
@pytest.mark.parametrize("mode", ["hit","file","fault"])
def test_double_buffer(engine,shm,monkeypatch,mode):
    monkeypatch.setenv("DKV_KV_LAYOUT","flash026")
    from test_file_windows import OPTIONS
    from distributed_kv_manager.engine.v1.v1_engine import _DirectLayer
    from distributed_kv_manager.engine.v1 import packed_kv
    opts=settings(shm)|OPTIONS|dict(v1_fused_kv_move=True,v1_dynamic_staging=True,
        v1_pipeline_hits=True, v1_mapped_windows=True, v1_block_save_wait=True, v1_shared_record_bytes=(4<<20)+19,
        mem_cache_capacity_gb=.45,radix_parallel_layer_reads=True,radix_layer_read_helpers=4)
    with engine(**opts) as (e,app):
        assert e._pipeline_hits
        n=130944
        ranges=[(i,min(i+2048,n),str(i)) for i in range(0,n,2048)]
        paths=[f"{k}/{LAYER}.kvbin" for a,b,k in ranges]
        src=torch.randint(-32768,32768,(2,n,512),dtype=torch.int16)
        for path,(i,j,_) in zip(paths,ranges):
            data=e._serialize_kv_raw(src[:,i:j].view(torch.bfloat16))
            (info,)=e._v1_storage.upload_batch_with_info([(path,data)])
            assert info and info[1]==len(data)
            if mode=="file": e._local_l1.delete(path)
        dst=torch.zeros((8192,16,4,256),dtype=torch.bfloat16,device="cuda").transpose(1,2)
        e.register_kv_caches({LAYER:dst})
        torch.cuda.synchronize()
        req=NS(slot_mapping=torch.randperm(131072)[:n])
        rec=_DirectLayer(paths)
        def load():
            return e._inject_raw_layer(dst,req,ranges,rec,None)
        if mode=="fault":
            stage=e._stage_raw_layer
            def broken(*args):
                if rec.overlapped==2: raise RuntimeError("bad third read")
                return stage(*args)
            monkeypatch.setattr(e,"_stage_raw_layer",broken)
            with pytest.raises(RuntimeError,match="bad third read"): load()
            assert all(s.copied.query() for s in e._save_staging_pool)
        else:
            assert load() and rec.overlapped==3
            assert rec.from_file==(64 if mode=="file" else 0)
            assert e._ahead_hits==(0 if mode=="file" else 3)
            assert torch.equal(packed_kv.gather(dst,req.slot_mapping).view(torch.int16).cpu(),src)
        assert len(e._save_staging_pool)==6 and e._ahead_active==0


@pytest.mark.parametrize("reason", ["good","generation","wrong_header"])
def test_mapped_window_validation(shm,monkeypatch,reason):
    from distributed_kv_manager.storage.v1.shared_cache import SharedCache
    from distributed_kv_manager.storage.v1.layer_read import LayerRead
    c=SharedCache(shm,"mapped",80,64,mapped_windows=True)
    t=LayerRead("old",b"H",memoryview(bytearray(2)),memoryview(bytearray(2)),True)
    assert c.put("old",b"X1234" if reason=="wrong_header" else b"H1234",source="write")
    copy=LayerRead.copy_from
    def race(self,view):
        ok=copy(self,view)
        if reason=="generation":
            assert c.put("new",b"H5678",source="write")
        return ok
    monkeypatch.setattr(LayerRead,"copy_from",race)
    assert c.read_windows([t])==([] if reason=="good" else [t])
    assert c.stats()["hits"]==int(reason=="good")
    if reason=="good":
        assert bytes(t.key)==b"12" and bytes(t.value)==b"34"
    c.close()


def test_pinned_drafts_do_not_hide_victims(shm):
    from contextlib import ExitStack
    from distributed_kv_manager.storage.v1.shared_cache import SharedCache
    cache=SharedCache(shm,'many_drafts',80*64,64,protect_hot=True,balance_cold=True)
    candidates=sorted((str(i) for i in range(256)),key=cache._rank)
    try:
        for key in candidates[:64]:
            assert cache.put(key,key.encode(),source='write')
        with ExitStack() as pins:
            for key in candidates[-48:]:
                assert cache._reserve('@draft/transient/'+key,False,pins) is not None
    finally:
        cache.close()


@pytest.mark.parametrize('broken',[False,True])
def test_early_log_before_final_manifest(engine,shm,monkeypatch,broken):
    with engine(**(settings(shm)|dict(v1_sync_prefill=True, v1_early_final_sync=True,
                                       v1_stream_writeback=True))) as (e,app):
        layers=[LAYER,LAYER.replace(".0.",".1.")]
        pages=torch.arange(4096,dtype=torch.float32).view(2,128,16,1)
        e.register_kv_caches(dict.fromkeys(layers,pages))
        meta=schedule(e,request("early",2048,range(128)),2048)
        e.bind_connector_metadata(meta)
        simulate_ready_event(e,monkeypatch)
        original=app.sync_records
        touched=[]
        def fence(paths):
            if broken:
                raise OSError("early fence failed")
            touched.extend(paths)
            original(paths)
        monkeypatch.setattr(app,'sync_records',fence)
        for layer in layers:
            e.save_kv_layer(layer,pages,None)
        if broken:
            with pytest.raises((RuntimeError,OSError)):
                e.wait_for_save()
            assert not e._frontier_exists(meta.requests[0].folder_abs)
            assert e._local_l1.stats()['groups']==0
        else:
            e.wait_for_save()
            e._join_host_batch()
            assert len(touched)==len(set(touched))==2
            assert e._early_final_groups>0 and e._sync_files==2
            assert e._frontier_exists(meta.requests[0].folder_abs)
