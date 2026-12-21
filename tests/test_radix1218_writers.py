"""Exercise real append logs and the engine's writer configuration without a GPU."""

import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import pytest
import test_dkv_radix_baseline as baseline

from distributed_kv_manager.storage.v1.append_storage import RadixAppendStorage

engine = baseline.engine


@pytest.mark.parametrize("workers", [0, -1, 1.5, True])
def test_invalid_writer_count(tmp_path, workers):
    with pytest.raises(ValueError, match="radix_append_write_workers"):
        RadixAppendStorage(str(tmp_path), async_writes=True, write_workers=workers)


@pytest.mark.parametrize("workers", [1, 2, 3, 4])
def test_order_aliases_and_reopen(tmp_path, workers):
    a, b, c = "h/layer.0.bin", "h/model.layers.1.bin", "k/unknown"
    items = [(a, b"first"), (b, b"second"), (a, b"new"), (c, b"first")]
    with closing(
        RadixAppendStorage(
            str(tmp_path),
            async_writes=True,
            write_workers=workers,
            batch_max_records=2,
            enable_dedupe=True,
        )
    ) as storage:
        info = storage.upload_batch_with_info(items)
        assert info[0] == info[3] and info[0][0] < info[2][0]
        assert storage.get_record_info_batch([a, b, c]) == [info[2], info[1], info[3]]
        assert storage.delete(b)
    assert not any(t.is_alive() for t in storage._writer_threads)
    assert not storage.upload(a, b"rejected")
    with closing(RadixAppendStorage(str(tmp_path), write_workers=workers)) as reader:
        assert reader.write_workers == 0 and not reader._writer_threads
        specs = [(key, *pos) for (key, _), pos in zip(items, info)]
        assert reader.download_by_offset_batch(specs) == [data for _, data in items]
        assert reader.download_batch([a, b, c]) == [b"new", None, b"first"]


def test_distinct_layers_overlap_in_one_backend(engine, monkeypatch):
    with engine(radix_append_write_workers=3) as (core, append):
        assert append.write_workers == 3
        overlap = threading.Barrier(3, timeout=5)
        original = append._append_record_locked

        def simultaneous(state, record):
            overlap.wait()
            return original(state, record)

        monkeypatch.setattr(append, "_append_record_locked", simultaneous)
        items = [(f"h/layer.{i}.bin", bytes([i])) for i in range(3)]
        assert all(core._v1_storage.upload_batch_with_info(items))
        assert append.download_batch([key for key, _ in items]) == [b"\0", b"\1", b"\2"]


@pytest.mark.parametrize("layout", ["per_layer", "per_hash"])
def test_eviction_with_concurrent_producers(tmp_path, layout):
    with closing(
        RadixAppendStorage(
            str(tmp_path),
            async_writes=True,
            write_workers=4,
            layout=layout,
            max_open_files=1,
            batch_max_records=3,
        )
    ) as storage:

        def produce(i):
            items = [(f"h{j}/layer.{j}.{i}.bin", bytes([i, j])) for j in range(10)]
            return items, storage.upload_batch_with_info(items)

        with ThreadPoolExecutor(max_workers=6) as pool:
            batches = list(pool.map(produce, range(12)))
        assert len(storage._states) == 1
        for items, results in batches:
            specs = [(key, *info) for (key, _), info in zip(items, results)]
            assert storage.download_by_offset_batch(specs) == [
                data for _, data in items
            ]
            assert storage.download_batch([key for key, _ in items]) == [
                data for _, data in items
            ]


def test_timeout_and_close_drain_accepted_records(tmp_path, monkeypatch):
    with closing(
        RadixAppendStorage(
            str(tmp_path),
            async_writes=True,
            write_workers=2,
            batch_max_records=1,
        )
    ) as storage:
        entered, release = threading.Event(), threading.Event()
        original = storage._append_record_locked

        def pause(state, record):
            if record.data == b"slow":
                entered.set()
                assert release.wait(timeout=5)
            return original(state, record)

        monkeypatch.setattr(storage, "_append_record_locked", pause)
        a, b = "h/layer.0.bin", "h/layer.1.bin"
        items = [(a, b"slow"), (b, b"done"), (a, b"queued")]
        with ThreadPoolExecutor(max_workers=2) as pool:
            try:
                monkeypatch.setattr(storage, "WRITE_TIMEOUT_SECONDS", 0.2)
                future = pool.submit(storage.upload_batch_with_info, items)
                assert entered.wait(timeout=2)
                first, second, last = future.result(timeout=2)
                assert first is None and second is not None and last is None
                with pytest.raises(TimeoutError):
                    storage.flush()
                shutdown = pool.submit(storage.close)
                with storage._queue_cv:
                    assert storage._ready[0].wait_for(
                        lambda: storage._stop_writer, timeout=2
                    )
                assert not shutdown.done() and not storage.upload(b, b"rejected")
            finally:
                release.set()
            shutdown.result(timeout=2)
    with closing(RadixAppendStorage(str(tmp_path))) as reader:
        assert reader.download_batch([a, b]) == [b"queued", b"done"]


@pytest.mark.parametrize("async_publish", [False, True])
def test_engine_shutdown_drains_producers_and_stops_workers(
    engine, monkeypatch, async_publish
):
    from distributed_kv_manager.engine.v1 import v1_engine

    with engine(v1_async_store_publish=async_publish) as (core, append):
        assert append.write_workers == 4
        monkeypatch.setattr(v1_engine, "_CORE_SINGLETON", core)
        if async_publish:
            core._mark_async_store_pending({"not-started"})
            core._ensure_async_store_finalizer()
            finalizer = core._async_store_finalizer_thread
            assert finalizer.is_alive()
        items = [(f"q/layer.{i}.bin", bytes([i])) for i in range(8)]
        future = core._save_executor.submit(append.upload_batch_with_info, items)
        core._save_futures.append(future)
        v1_engine.destroy_v1_engine()
        v1_engine.destroy_v1_engine()
        assert all(future.result()) and not any(
            t.is_alive() for t in append._writer_threads
        )
        if async_publish:
            assert not finalizer.is_alive()
            assert "not-started" not in core._async_store_finished_req_ids
    with closing(RadixAppendStorage(append.base_dir)) as reader:
        assert reader.download_batch([k for k, _ in items]) == [v for _, v in items]


@pytest.mark.parametrize(("value", "expected"), [(None, 1), ("3", 3), ("x", 1), (0, 1)])
def test_legacy_and_invalid_config_keep_storage_enabled(engine, value, expected):
    with engine(radix_append_write_workers=value) as (_, append):
        assert append.write_workers == expected


def test_failed_group_rolls_back_without_losing_other_layers(tmp_path, monkeypatch):
    a, b = "h/layer.0.bin", "h/layer.1.bin"
    with closing(
        RadixAppendStorage(str(tmp_path), async_writes=True, write_workers=4)
    ) as storage:
        assert storage.upload(a, b"old")
        original = storage._append_record_locked

        def fail_after_append(state, record):
            original(state, record)
            if record.data == b"fail":
                raise OSError("failed before flush")

        monkeypatch.setattr(storage, "_append_record_locked", fail_after_append)
        items = [(a, b"not committed"), (b, b"ok"), (a, b"fail")]
        first, second, last = storage.upload_batch_with_info(items)
        assert first is None and last is None and second is not None
        assert storage.download_batch([a, b]) == [b"old", b"ok"]
        assert storage.upload(a, b"retry")
    with closing(RadixAppendStorage(str(tmp_path))) as reader:
        assert reader.download_batch([a, b]) == [b"retry", b"ok"]


def test_optional_wrappers_forward_shutdown(tmp_path):
    from types import SimpleNamespace

    from distributed_kv_manager.storage.v1.storage import create_v1_storage

    cfg = SimpleNamespace(
        use_v1=True,
        storage_type="v1_layered",
        remote_backend_type="local",
        local_dir=str(tmp_path / "local"),
        remote_dir=str(tmp_path / "remote"),
        ssd_cache_dir=str(tmp_path / "cache"),
        cache_mode="only_mem",
        enable_prefetch=False,
        directory_layout="hash",
        research_frontier_object_storage=True,
        radix_enable=True,
        radix_append_storage=True,
        radix_append_async=True,
        radix_append_layout="per_hash",
        radix_append_write_workers=3,
    )
    with closing(create_v1_storage(cfg)) as storage:
        layered = storage._backend._backend.storage_backend
        append = layered._remote._backend._base
        assert sum(t.is_alive() for t in append._writer_threads) == 3
    assert not any(t.is_alive() for t in append._writer_threads)


@pytest.mark.parametrize("producers", [1, 6])
def test_same_28_layers_roundtrip_with_one_and_four_writers(
    engine, tmp_path, producers
):
    """Compare identical CPU tensors through the engine, including fresh reads."""
    from types import SimpleNamespace

    import torch

    blocks = list(range(256))
    layers = {
        baseline.LAYER.replace(".0.", f".{i}."): (
            torch.arange(2 * 4096, dtype=torch.float32) + i * 10000
        ).reshape(2, 256, 16, 1)
        for i in range(28)
    }
    snapshots, layouts = [], []
    for workers in (1, 4):
        root = tmp_path / str(workers)
        config = {
            "radix_append_write_workers": workers,
            "radix_compact_store_meta": True,
            "v1_async_save_workers": producers,
            "v1_async_load_workers": 1,
            "remote_dir": str(root / "logs"),
            "local_dir": str(root / "local"),
            "dkv_storage_path": str(root / "v1"),
            "radix_meta_prefix": f"/writers/{workers}",
        }
        with engine(**config) as (writer, append):
            writer.register_kv_caches(layers)
            req = baseline.request("source", 4096, blocks)
            meta = baseline.schedule(writer, req, 4096)
            assert len(meta.requests) == 2
            writer.bind_connector_metadata(meta)
            for name, value in layers.items():
                writer.save_kv_layer(name, value, None)
            writer.wait_for_save()
            writer.request_finished(SimpleNamespace(req_id=req.req_id), blocks)
            keys = [
                f"{item.radix_chunk_ranges[0][2]}/{name}.kvbin"
                for item in meta.requests
                for name in layers
            ]
            positions = append.get_record_info_batch(keys)
            assert len(positions) == 56 and all(positions)
        logs = {p.name: p.read_bytes() for p in (root / "logs").glob("*.kvlog")}
        assert len(logs) == 28
        layouts.append((keys, positions, logs))

        with engine(**config) as (reader, reopened):
            # With multiple producers two segments of a layer can arrive in
            # either order. Check every published offset against its own log.
            assert reopened.get_record_info_batch(keys) == positions
            payloads = {}
            for key, (offset, size) in zip(keys, positions):
                digest, name = key.removesuffix(".kvbin").split("/")
                manifest = reader._get_offset_manifest(digest)
                assert len(manifest) == 28
                assert manifest[name] == (key, offset, size, "raw")
                log = logs[f"layer.{name.split('.')[2]}.kvlog"]
                payloads[key] = log[offset : offset + size]
                assert len(payloads[key]) == size
            snapshots.append(payloads)
            req = baseline.request("dest", 4096, blocks[::-1])
            hit, _ = reader.get_num_new_matched_tokens(req, 0)
            assert hit == 4096
            reader.update_state_after_alloc(req, None, hit)
            (load,) = reader.build_connector_meta(
                SimpleNamespace(
                    scheduled_new_reqs=[req], num_scheduled_tokens={"dest": 1}
                )
            ).requests
            for name, src in layers.items():
                dst = torch.full_like(src, -1)
                reader._load_and_inject(name, dst, load, None)
                assert torch.equal(dst, src.flip(1))
    assert snapshots[0] == snapshots[1]
    if producers == 1:
        # Fixed arrival order also gives byte-identical logs and offsets.
        assert layouts[0] == layouts[1]
