"""CPU regression coverage with real append records and process-local test metadata."""
from types import SimpleNamespace as NS
from test_dkv_radix_baseline import engine, LAYER, request, schedule
from test_radix261218_load import slot
import torch
import pytest

OPTIONS = dict(v1_retire_published_stores=True, radix_compact_store_meta=True,
               v1_batch_publish=True, v1_pinned_layer_load=True, v1_direct_layer_read=True,
               layer_split_front=0, layer_stage_remote_to_local=False,
               radix_reuse_store_plan=True, radix_branch_lookup=True)


def test_store_continuation(engine, monkeypatch):
    with engine(**OPTIONS) as (core, _):
        a = request("a", 4096, range(128))
        schedule(core, a, 2048)
        orig = core._radix_match_prefix
        calls = []
        def probe(*args):
            calls.append(1)
            return orig(*args)
        monkeypatch.setattr(core, "_radix_match_prefix", probe)
        step = NS(scheduled_cached_reqs=NS(
            req_ids=["a"], new_block_ids=[list(range(128, 256))], num_computed_tokens=[2048]),
            num_scheduled_tokens={"a": 2048})
        meta = core.build_connector_meta(step)
        assert not calls and meta.requests[0].radix_chunk_ranges[0][:2] == (2048, 4096)
        core._continued_store_plan("a", a.prompt_token_ids[:-1], ["changed"])
        core._continued_store_plan("a", [123]+a.prompt_token_ids[1:-1], ["changed"])
        assert len(calls) == 2
        core._cleanup_request_state("a")
        assert not core._prompt_plans


def prepare(core, n=4096):
    assert core._branch_lookup
    data = torch.arange(2*n, dtype=torch.float32).reshape(2, n//16, 16, 1)
    core.register_kv_caches({LAYER: data})
    meta = schedule(core, request("origin", n, range(n//16)), n)
    core.bind_connector_metadata(meta)
    core.save_kv_layer(LAYER, data, None)
    core.wait_for_save()
    assert not core._pending_store_reqs
    return meta, data


@pytest.mark.parametrize("common", [0, 255, 256, 1809, 2047, 2048, 2322, 3839, 4095, 4096])
def test_forks_exact_kv(engine, common):
    from distributed_kv_manager.engine.v1.v1_engine import _DirectLayer
    with engine(**OPTIONS) as (core, app):
        meta, data = prepare(core)
        x = request("read", 4096, reversed(range(256)))
        x.prompt_token_ids[common] = 8000
        hit = common//256*256
        assert core.get_num_new_matched_tokens(x, 0)[0] == hit
        todo = schedule(core, x, 4096).requests
        writes = [q for q in todo if q.is_store]
        assert [q.radix_chunk_ranges[0][0] for q in writes] == list(range(hit//2048*2048, 4096, 2048))
        if hit == 0:
            return
        load, = [q for q in todo if not q.is_store]
        assert len(load.token_ids) == hit
        ranges = load.radix_chunk_ranges
        paths = [f"{h}/{LAYER}.kvbin" for _,_,h in ranges]
        n = load.donor.record_tokens if load.donor else 0
        dst = torch.full_like(data, -1)
        for rec in [_DirectLayer(paths),core._v1_storage.download_batch(paths)]:
            packed = core._stage_raw_layer(dst,load.slot_mapping,ranges,rec,
                                           slot(data.nbytes,4096),n)
            _,host,idx = packed
            assert torch.equal(host,data.reshape(2,4096,1)[:,:hit])
            assert torch.equal(idx,load.slot_mapping) and (dst == -1).all()
        if n:
            assert core._stage_raw_layer(dst, load.slot_mapping,ranges,
                    _DirectLayer(paths),slot(data.nbytes,4096),n-16) is None
        core._load_and_inject(LAYER,dst,load,None)
        assert torch.equal(dst.view(2,4096,1)[:,idx],data.view(2,4096,1)[:,:hit])
        assert (dst.view(2,4096,1)[:,:4096-hit]==-1).all()


def test_last_short_segment_and_stale_metadata(engine):
    with engine(**OPTIONS) as (core,_):
        meta,_ = prepare(core, 3568)
        x = request("read",4096)
        assert core.get_num_new_matched_tokens(x,0)[0] == 3328
        folder = meta.requests[-1].folder_abs
        state = core._v1_meta.get_frontier_state(folder)
        for change in ({"readiness":"PARTIAL_READY"},{"num_tokens":1},{"branch_key":"stale"}):
            core._v1_meta.put_frontier_state(folder,state|change)
            assert core.get_num_new_matched_tokens(x,0)[0] == 2048
        core._v1_meta.put_frontier_state(folder,state)
        core._v1_meta._manager.delete_metadata(folder)
        assert core.get_num_new_matched_tokens(x,0)[0] == 2048


def test_multiple_branches_and_reopen(engine):
    with engine(**OPTIONS) as (core,_):
        meta, data = prepare(core)
        for i in [3500,2305,3130]:
            x = request(str(i),4096,range(256))
            x.prompt_token_ids[i] += i
            assert core.get_num_new_matched_tokens(x,0)[0] == i//256*256
            todo = schedule(core,x,4096)
            core.bind_connector_metadata(todo)
            core.save_kv_layer(LAYER,data,None)
            core.wait_for_save()
    with engine(**OPTIONS) as (core,_):
        for i in [3500,2305,3130]:
            x = request(str(i),4096)
            x.prompt_token_ids[i] += i
            x.prompt_token_ids[3900] += 1
            assert core.get_num_new_matched_tokens(x,0)[0] == 3840


def test_incomplete_branch_is_not_visible(engine,monkeypatch):
    with engine(**OPTIONS) as (core,_):
        arr = torch.zeros((2,128,16,1))
        core.register_kv_caches({LAYER:arr,"other":arr})
        meta = schedule(core,request("a",2048,range(128)),2048)
        core.bind_connector_metadata(meta)
        core.save_kv_layer(LAYER,arr,None)
        core.wait_for_save()
        q = request("b",2048)
        q.prompt_token_ids[1024] = 111
        assert core.get_num_new_matched_tokens(q,0)[0] == 0
        path = meta.requests[0].branch_path
        assert not core._v1_meta.get_raw(path.key(core._storage_path))


def test_worker_has_no_scheduler_map(engine):
    with engine(**OPTIONS) as (core,_):
        arr = torch.zeros((2,128,16,1))
        core.register_kv_caches({LAYER:arr})
        meta = schedule(core,request("a",2048,range(128)),2048)
        core._pending_store_reqs.clear()
        core.bind_connector_metadata(meta)
        core.save_kv_layer(LAYER,arr,None)
        core.wait_for_save()
        q = request("b",2048)
        q.prompt_token_ids[1024] = 111
        assert core.get_num_new_matched_tokens(q,0)[0] == 1024


def test_expired_branch(engine):
    with engine(**OPTIONS) as (core,_):
        meta,_ = prepare(core)
        folder = meta.requests[-1].folder_abs
        x = request("read", 4096)
        x.prompt_token_ids[3100] += 10
        assert core.get_num_new_matched_tokens(x,0)[0] == 3072
        m = core._v1_meta.get_metadata(folder)
        m.last_access = 1
        m.expire_time = 1
        core._v1_meta.put_metadata(m)
        assert core.get_num_new_matched_tokens(x,0)[0] == 2048


def test_long_namespace_expiry_and_read_failure(engine, tmp_path, monkeypatch):
    # The full etcd key may exceed the 128-byte field in old KVMetadata.
    with engine(**OPTIONS, dkv_storage_path=str(tmp_path/('nested_'*16))) as (core,_):
        prepare(core)
        x=request("lookup", 4096)
        x.prompt_token_ids[3950] += 42
        assert core.get_num_new_matched_tokens(x,0)[0] == 3840
        def failed(*args):
            raise OSError('unreachable')
        monkeypatch.setattr(core._v1_meta, 'get_branch_candidates', failed)
        assert core.get_num_new_matched_tokens(x,0)[0] == 2048


@pytest.mark.parametrize('change', [
    dict(radix_tail_checkpoint=True), dict(radix_store_intermediate=False),
    dict(v1_direct_layer_read=False), dict(v1_batch_publish=False),
    dict(radix_branch_lookup='true'), dict(radix_branch_lookup=False),
])
def test_branch_guard(engine, change):
    with engine(**(OPTIONS | change)) as (core,_):
        assert not core._branch_lookup


def test_prefix_depths_and_partial_record(engine):
    from distributed_kv_manager.engine.v1.branch import Path
    with engine(**OPTIONS) as (core,_):
        db = core._v1_meta._manager
        root=core._storage_path
        ids=tuple(f'{i:032x}' for i in range(8))
        q=Path(0, ids)
        for level in range(1, 9):
            donor=Path(0,ids[:level]+('0'*32,)*(8-level))
            db.put_raw_transaction([(donor.key(root),(2048).to_bytes(4,'big'))])
            got=list(q.candidates(root, db))
            assert len(got)<=8 and max(x[0] for x in got)==level
        assert not list(Path(2048,ids).candidates(root,db))
        assert not list(q.candidates(root+'xx', db))
        with pytest.raises(ValueError):
            Path(0,('z'*32,))
