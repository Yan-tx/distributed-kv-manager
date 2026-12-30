"""CPU checks for the radix1218 starting point, with isolated metadata and append logs."""

import json
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from test_v1_scheduler_fastpath import _install_vllm_stubs


ROOT = Path(__file__).resolve().parents[1]
LAYER = "model.layers.0.self_attn.attn"


@pytest.fixture
def engine(tmp_path, monkeypatch):
    _install_vllm_stubs(monkeypatch)
    from distributed_kv_manager.engine.v1.v1_engine import KVConnectorRole, V1KVEngineImpl
    from distributed_kv_manager.metadata import etcd

    monkeypatch.setattr(etcd, "etcd3", None)
    monkeypatch.setenv("MOCK_ETCD_DB", str(tmp_path / "metadata.sqlite"))
    monkeypatch.setenv("DKV_META_ACCESS_UPDATE_INTERVAL_SEC", "0")

    @contextmanager
    def open_engine(chunk=256, stride=8, **overrides):
        config = json.loads((ROOT / "tests" / "fixture-config.json").read_text())
        kv = config["kv_transfer_config"]
        for key in ("storage_dir", "local_dir", "remote_dir", "dkv_storage_path",
                    "ssd_cache_dir", "crail_dir"):
            kv[key] = str(tmp_path / key)
        kv.update(
            etcd_endpoints=[], radix_meta_prefix=f"/test/{chunk}/{stride}",
            enable_prefetch=False, radix_store_intermediate=True,
            radix_chunked_storage=True, radix_chunk_tokens=chunk,
            radix_chunk_min_tokens=chunk, radix_chunk_max_tokens=chunk,
            radix_store_every_n_chunks=stride,
        )
        kv.update(overrides)
        path = tmp_path / "config.json"
        path.write_text(json.dumps(config))
        cfg = SimpleNamespace(
            cache_config=SimpleNamespace(block_size=16),
            kv_transfer_config=SimpleNamespace(config_path=str(path)),
        )
        if overrides.get("v1_overlap_save") is True:
            cfg.cache_config.enable_prefix_caching = False
            cfg.model_config = SimpleNamespace(enforce_eager=True)
            cfg.parallel_config = SimpleNamespace(world_size=1)
            cfg.scheduler_config = SimpleNamespace(async_scheduling=False)
        core = V1KVEngineImpl(cfg, KVConnectorRole.WORKER)
        layered = core._v1_storage._backend._backend
        try:
            assert core._storage_path == kv["dkv_storage_path"]
            assert core._radix_enable and core._radix_chunked_storage
            assert core._radix_chunk_strategy == "fixed"
            assert (core._radix_chunk_tokens, core._radix_store_every_n) == (chunk, stride)
            assert layered._remote._async_writes and layered._remote._layout == "per_layer"
            assert core._v1_meta is not None
            yield core, layered._remote
        finally:
            core.close()
            assert not any(t.is_alive() for t in layered._remote._writer_threads)
            if core._v1_meta is not None:
                core._v1_meta._access_update_executor.shutdown(wait=True)
                core._v1_meta._manager.thread_pool.shutdown(wait=True)

    return open_engine


def request(name, length, blocks=()):
    # The final prompt token is excluded before alignment.
    return SimpleNamespace(req_id=name, prompt_token_ids=list(range(length + 1)),
                           block_ids=list(blocks))


def schedule(core, req, budget):
    core.update_state_after_alloc(req, None, 0)
    return core.build_connector_meta(SimpleNamespace(
        scheduled_new_reqs=[req], num_scheduled_tokens={req.req_id: budget},
    ))


@pytest.mark.parametrize("chunk,stride,expected", [
    (256, 8, [0, 4096, 4096, 4096, 4096, 6144, 8192]),
    (2048, 1, [0, 4096, 4096, 4096, 4096, 6144, 8192]),
    (256, 1, [0, 4096, 4352, 4608, 5888, 6144, 8192]),
])
def test_forks_and_missing_checkpoint(engine, chunk, stride, expected):
    with engine(chunk, stride) as (core, _):
        source = request("source", 8192, range(512))
        stores = schedule(core, source, 8192).requests
        assert len(stores) == 8192 // (chunk * stride)
        # Only the matcher is under test here. No payloads are written.
        for item in stores:
            _, end, _ = item.radix_chunk_ranges[0]
            core._v1_meta.mark_hash_stored(item.folder_abs, end, file_size=1)
        for shared, target in zip((0, 4096, 4352, 4608, 6143, 6144, 8192), expected):
            query = request(f"query-{shared}", 8192)
            query.prompt_token_ids[shared:] = [9000] * (8193 - shared)
            assert core.get_num_new_matched_tokens(query, 0) == (target, False)
        assert core.get_num_new_matched_tokens(request("local", 8192), 4352)[0] == 3840
        missing = next(r for r in stores if r.radix_chunk_ranges[0][1] == 4096)
        manager = core._v1_meta._manager
        manager.delete_metadata(missing.folder_abs)
        assert manager.get_metadata(missing.folder_abs) is None

    # Reopening also drops the process-local positive lookup cache.
    with engine(chunk, stride) as (reader, _):
        assert reader.get_num_new_matched_tokens(source, 0)[0] == 4096 - chunk * stride


def test_delete_by_original_absolute_path(engine):
    with engine() as (core, _):
        folder = str(Path(core._storage_path) / "checkpoint")
        core._v1_meta.mark_hash_stored(folder, 16, file_size=1)
        manager = core._v1_meta._manager
        assert manager.get_metadata(folder) is not None
        manager.delete_metadata(folder)
        assert manager.get_metadata(folder) is None


def test_cached_step_keeps_global_end_and_physical_slot_order(engine):
    with engine() as (core, _):
        blocks = list(range(0, 516, 2))
        first = request("step", 4128, blocks[:128])
        initial = schedule(core, first, 2048).requests
        assert [r.radix_chunk_ranges[0][:2] for r in initial] == [(0, 2048)]
        step = SimpleNamespace(
            scheduled_cached_reqs=SimpleNamespace(
                req_ids=["step"], new_block_ids=[blocks[128:]], num_computed_tokens=[2048],
            ),
            num_scheduled_tokens={"step": 2080},
        )
        second, tail = core.build_connector_meta(step).requests
        assert tail.radix_chunk_ranges[0][:2] == (4096, 4128)
        assert not core.build_connector_meta(step).requests
        layer = torch.arange(2 * 516 * 16, dtype=torch.float32).view(2, 516, 16, 1)
        plan = core._build_layer_write_plan(LAYER, layer, None, second)
        assert plan.num_tokens == 4096
        expected = [b * 16 + i for b in blocks[128:256] for i in range(16)]
        assert core._plan_slot_mapping(plan).tolist() == expected
        task = core._build_layer_write_task_from_plan(plan)
        assert task.rel_path == f"{second.radix_chunk_ranges[0][2]}/{LAYER}.kvbin"
        actual = core._deserialize_kv_raw(task.data)
        assert torch.equal(actual, layer.view(2, -1, 1)[:, expected])


@pytest.mark.parametrize("budget", [8192, 2048, 1024])
def test_store_cost_across_prefill_steps(engine, budget):
    """Compare a whole request even when each step emits at most one STORE."""
    with engine() as (core, _):
        prompt = request("step", 8192, range(budget // 16))
        records = schedule(core, prompt, budget).requests
        counts = [len(records)]
        for done in range(budget, 8192, budget):
            cached = SimpleNamespace(
                req_ids=["step"], num_computed_tokens=[done],
                new_block_ids=[list(range(done // 16, (done + budget) // 16))],
            )
            step = SimpleNamespace(scheduled_cached_reqs=cached,
                                   num_scheduled_tokens={"step": budget})
            batch = core.build_connector_meta(step).requests
            counts.append(len(batch))
            records.extend(batch)
        assert counts == {8192: [4], 2048: [1] * 4, 1024: [0, 1] * 4}[budget]
        assert [r.radix_chunk_ranges[0][:2] for r in records] == [
            (0, 2048), (2048, 4096), (4096, 6144), (6144, 8192),
        ]
        assert sum(r.token_ids.numel() for r in records) == 20480
        assert sum(r.slot_mapping.numel() for r in records) == 20480


def test_real_block_zero_is_valid(engine):
    with engine() as (core, _):
        assert not schedule(core, request("short", 15, [0]), 15).requests
        store, = schedule(core, request("real", 16, [0]), 16).requests
        assert store.slot_mapping.tolist() == list(range(16))


@pytest.mark.parametrize("blocks,budget", [([], 16), ([9], 1), ([9], 0)])
def test_only_store_allocated_and_computed_blocks(engine, blocks, budget):
    with engine() as (core, _):
        stores = schedule(core, request("early", 16, blocks), budget).requests
        assert not stores
        assert not core._request_store_emitted_tokens.get("early", 0)
        cached = SimpleNamespace(req_ids=["early"], num_computed_tokens=[0],
                                 new_block_ids=[[] if blocks else [9]])
        step = SimpleNamespace(scheduled_cached_reqs=cached, num_scheduled_tokens={"early": 0})
        assert not core.build_connector_meta(step).requests
        cached.num_computed_tokens = [15]
        step.num_scheduled_tokens["early"] = 1
        deferred, = core.build_connector_meta(step).requests
        assert deferred.slot_mapping.tolist() == list(range(144, 160))


@pytest.mark.parametrize("fail_write", [False, True], ids=["success", "append-error"])
def test_publication_requires_readable_payload(engine, monkeypatch, fail_write):
    layer = torch.arange(4096, dtype=torch.float32).view(2, 128, 16, 1)
    with engine() as (core, append):
        meta = schedule(core, request("writer", 2048, range(128)), 2048)
        item, = meta.requests
        path = f"{Path(item.folder_abs).name}/{LAYER}.kvbin"
        if fail_write:
            def reject_record(*args):
                raise OSError("injected append failure")

            monkeypatch.setattr(append, "_append_record_locked", reject_record)
        core.bind_connector_metadata(meta)
        core.save_kv_layer(LAYER, layer, None)
        core.wait_for_save()
        assert (append.download(path) is None) == fail_write

    with engine() as (reader, _):
        query = request("reader", 2048, range(128))
        hit, _ = reader.get_num_new_matched_tokens(query, 0)
        state = reader._v1_meta.get_frontier_state(item.folder_abs) or {}
        ready = state.get("readiness") == "FULL_READY"
        if fail_write:
            assert hit == 0
            assert not ready
            return
        assert hit == 2048 and ready
        reader.update_state_after_alloc(query, None, hit)
        load, = reader.build_connector_meta(SimpleNamespace(
            scheduled_new_reqs=[query], num_scheduled_tokens={"reader": 1},
        )).requests
        assert not load.is_store
        dst = torch.full_like(layer, -1)
        reader._load_and_inject(LAYER, dst, load, None)
        assert torch.equal(dst, layer)


@pytest.mark.parametrize("failure", ["missing", "write", "duplicate"])
@pytest.mark.parametrize("workers", [1, 4])
def test_registered_layers_required_and_retry(engine, monkeypatch, failure, workers):
    layers = [LAYER, LAYER.replace(".0.", ".1.")]
    tensor = torch.arange(4096, dtype=torch.float32).view(2, 128, 16, 1)
    with engine(radix_append_write_workers=workers) as (core, append):
        assert append.write_workers == workers
        core.register_kv_caches(dict.fromkeys(layers, tensor))
        req, = schedule(core, request("retry", 2048, range(128)), 2048).requests
        original = append._append_record_locked

        def fail_layer(state, rec):
            if layers[1] in rec.file_path:
                raise OSError("one layer failed")
            return original(state, rec)

        def tasks():
            return [core._build_layer_write_task(name, tensor, None, req) for name in layers]

        if failure == "write":
            monkeypatch.setattr(append, "_append_record_locked", fail_layer)
            core._commit_layer_write_tasks(tasks())
        else:
            first = core._build_layer_write_task(layers[0], tensor, None, req)
            core._commit_layer_write_tasks([first] * (2 if failure == "duplicate" else 1))
        core._finalize_pending_meta()
        assert not core._v1_meta.hash_exists(req.folder_abs)
        monkeypatch.setattr(append, "_append_record_locked", original)
        core._commit_layer_write_tasks(tasks())
        core._finalize_pending_meta()
        assert core._v1_meta.hash_exists(req.folder_abs)
        assert all(t is None for t in tasks())


@pytest.mark.parametrize("failure", ["short", "flush"])
def test_failed_overwrite_cannot_reuse_old_offset(engine, monkeypatch, failure):
    with engine() as (core, append):
        storage = core._v1_storage
        name = "hash/layer.0.kvbin"
        path = append._get_data_file(name)
        old, = storage.upload_batch_with_info([(name, b"old")])
        assert old is not None
        handle = append._get_state(path, create=False).handle
        with monkeypatch.context() as patch:
            if failure == "short":
                write = handle.write
                patch.setattr(handle, "write", lambda data: write(data[:-1]))
            else:
                def fail_flush():
                    raise OSError("flush failed")

                patch.setattr(handle, "flush", fail_flush)
            assert storage.upload_batch_with_info([(name, b"new")]) == [None]
        assert storage.download(name) == b"old"
        assert append.download(name) == b"old"
        assert storage.upload(name, b"retry")
    with engine() as (_, reader):
        assert reader.download(name) == b"retry"


def test_async_dedupe_returns_payload_offset(engine):
    with engine() as (core, append):
        append._enable_dedupe = True
        records = [("a/layer.0.kvbin", b"same"), ("b/layer.0.kvbin", b"same")]
        info, alias = core._v1_storage.upload_batch_with_info(records)
        assert info is not None and info == alias
        assert append.download_by_offset(records[1][0], *alias) == b"same"


def test_timeout_does_not_publish_even_after_late_write(engine, monkeypatch):
    from threading import Event

    with engine() as (core, append):
        req, = schedule(core, request("late", 2048, range(128)), 2048).requests
        layer = torch.arange(4096, dtype=torch.float32).view(2, 128, 16, 1)
        task = core._build_layer_write_task(LAYER, layer, None, req)
        gate = Event()
        original = append._append_record_locked

        def slow_write(state, record):
            assert gate.wait(3)
            original(state, record)

        monkeypatch.setattr(append, "_append_record_locked", slow_write)
        monkeypatch.setattr(append, "WRITE_TIMEOUT_SECONDS", 0.05)
        try:
            core._commit_layer_write_tasks([task])
            assert not core._write_committed_tokens
        finally:
            gate.set()
        core.wait_for_save()
        assert append.download(task.rel_path) == task.data
        assert not core._v1_meta.hash_exists(req.folder_abs)
