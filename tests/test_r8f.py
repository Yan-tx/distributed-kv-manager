"""CPU contract tests for the final prefill hand-off. DMA completion is simulated."""

from contextlib import nullcontext
from types import SimpleNamespace as NS
import threading
import os
import torch
import pytest
from test_r8e import shm, new
from test_dkv_radix_baseline import engine, request, LAYER, schedule
from test_overlap_save import OPTIONS
from test_file_windows import OPTIONS as READ
from test_radix261218_load import slot


def params(root):
    return OPTIONS | dict(
        v1_shared_cache=True,
        v1_shared_root=root,
        layer_split_front=0,
        v1_shared_identity="cpu",
        v1_shared_record_bytes=32768,
        mem_cache_capacity_gb=0.001,
        v1_two_phase_publish=True,
        v1_sync_final_log=True,
        v1_selective_save_wait=True,
        v1_overlap_prefill_only=True,
        v1_shared_windows=True,
    )


def test_staging(engine):
    with engine(**READ, v1_dynamic_staging=True) as (e, app):
        main = slot(1024, 8)
        e._save_staging_pool.extend(slot(1024, 8) for _ in range(5))
        e._pending_store_reqs["x"] = object()
        first = e._borrow_read_ahead(main)
        assert first is not None and e._ahead_mixed == 1
        assert e._borrow_read_ahead(main) is None
        assert len(e._save_staging_pool) == 4
        e._return_shared_slot(first)
        e._release_read_ahead()
        e._load_waiters = 1
        assert e._borrow_read_ahead(main) is None
        e._load_waiters = 0
        e._pending_store_reqs.clear()
        a, b = e._borrow_read_ahead(main), e._borrow_read_ahead(main)
        assert a is not None and b is not None and e._borrow_read_ahead(main) is None
        for item in (a, b):
            e._return_shared_slot(item)
            e._release_read_ahead()
        assert e._ahead_active == 0 and len(e._save_staging_pool) == 5


@pytest.mark.parametrize("bad", ["none", "race", "short", "header"])
def test_window_generation(shm, monkeypatch, bad):
    from distributed_kv_manager.storage.v1.layer_read import LayerRead

    c = new(shm)
    t = LayerRead("p", b"H", memoryview(bytearray(2)), memoryview(bytearray(2)), True)
    assert c.put("p", b"H1234")
    read = os.preadv

    def intercept(*args):
        got = read(*args)
        if bad == "race":
            assert c.put("other", b"HEXIT")
        if bad == "header":
            args[1][0][-1] = 0
        return got - int(bad == "short")

    monkeypatch.setattr(os, "preadv", intercept)
    assert c.read_windows([t]) == ([] if bad == "none" else [t])
    assert c.stats()["hits"] == int(bad == "none")
    if bad == "none":
        assert bytes(t.key) + bytes(t.value) == b"1234"
    c.close()


def simulate_ready_event(e, monkeypatch):
    from distributed_kv_manager.engine.v1.v1_engine import _extract_kv_from_layer

    original = e._collect_layer_write_plans

    def plan(*a, **k):
        result = original(*a, **k)
        for p in result:
            p.ready_event = object()
        return result

    monkeypatch.setattr(e, "_collect_layer_write_plans", plan)
    monkeypatch.setattr(
        e,
        "_stage_layer_for_serialization",
        lambda p, slots: nullcontext(
            _extract_kv_from_layer(p.kv_layer, slots, p.attn_metadata).clone()
        ),
    )


@pytest.mark.parametrize(
    "case", ["ok", "append", "sync", "metadata", "no_dma", "full", "disabled"]
)
def test_final_handoff(engine, shm, monkeypatch, case):
    opts = params(shm)
    if case == "disabled":
        opts["v1_two_phase_publish"] = False
    if case == "full":
        opts["v1_shared_record_bytes"] = 128
    with engine(**opts) as (e, app):
        assert e._two_phase_publish == (case != "disabled")
        layers = [LAYER, LAYER.replace(".0.", ".1.")]
        pages = torch.arange(4096, dtype=torch.float32).view(2, 128, 16, 1)
        e.register_kv_caches(dict.fromkeys(layers, pages))
        meta = schedule(e, request("save", 2048, range(128)), 2048)
        assert len(meta.requests) == 1
        e.bind_connector_metadata(meta)
        if case not in ("no_dma", "disabled"):
            simulate_ready_event(e, monkeypatch)
        entered, go = threading.Event(), threading.Event()
        append = app.upload_batch_with_info
        sync = app.sync_records
        written = e._v1_meta.mark_batch_stored
        trace = []

        def log(items):
            entered.set()
            assert go.wait(5)
            if case == "append":
                return [None] * len(items)
            return append(items)

        def commit(paths):
            if case == "sync":
                raise OSError("sync")
            sync(paths)
            trace.append("sync")

        def publish(*args):
            if case == "metadata":
                raise OSError("metadata")
            trace.append("commit")
            return written(*args)

        monkeypatch.setattr(app, "upload_batch_with_info", log)
        monkeypatch.setattr(app, "sync_records", commit)
        monkeypatch.setattr(e._v1_meta, "mark_batch_stored", publish)
        fallback = case in ("no_dma", "full", "disabled")
        if fallback:
            go.set()
        folder = meta.requests[0].folder_abs
        key = os.path.basename(folder) + "/" + LAYER + ".kvbin"
        try:
            for layer in layers:
                e.save_kv_layer(layer, pages, None)
            e.wait_for_save()
            if fallback:
                assert e._host_batch is None and e._final_detaches == 0
                assert trace == ["commit"]
                return
            assert (
                entered.wait(2)
                and e._host_batch is not None
                and not e._host_batch.done()
            )
            assert not trace and not e._frontier_exists(folder)
            pages.zero_()
            shared = e._local_l1
            with_second = type(shared)(
                shm,
                shared.db.execute("SELECT name FROM cfg")
                .fetchone()[0]
                .split("/", 1)[1],
                shared.capacity,
                shared.stride - 16,
            )
            try:
                assert with_second.stats()["groups"] == 2
                assert with_second.db.execute(
                    "SELECT count(*) FROM handoff"
                ).fetchone() == (1,)
                data = with_second.get(key)
                assert data and any(data[19:])
            finally:
                with_second.close()
        finally:
            go.set()
        if case == "ok":
            e._join_host_batch()
            assert e._frontier_exists(folder)
            assert trace == ["sync", "commit"]
            assert app.download(key) == data
            assert (
                shared.stats()["append_confirmed"] == 1
                and shared.stats()["admitted"] == 2
            )
        else:
            with pytest.raises((OSError, RuntimeError)):
                e._join_host_batch()
            e._host_batch = None  # clear the failed worker only for teardown
            assert not e._frontier_exists(folder)
            assert shared.get(key) is None and shared.stats()["handoff_aborted"] == 1
            assert "commit" not in trace
        assert shared.db.execute("SELECT count(*) FROM handoff").fetchone() == (0,)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_gpu_final_and_shared_prefix(engine, shm, monkeypatch):
    """A real copy event, reusable source pages, then two full-size readers."""
    monkeypatch.setenv("DKV_KV_LAYOUT", "flash026")
    from distributed_kv_manager.engine.v1 import packed_kv, kv_move
    from distributed_kv_manager.engine.v1.v1_engine import _DirectLayer
    from test_radix261222_share import request as peer

    if torch.cuda.get_device_capability() != (8, 0) or kv_move._load() is None:
        if os.getenv("DKV_REQUIRE_MOVE") == "1":
            pytest.fail("SM80 move extension unavailable")
        pytest.skip("requires SM80")
    opts = (
        params(shm)
        | READ
        | dict(
            v1_fused_kv_move=True,
            v1_block_save_wait=True,
            v1_share_prefix_load=True,
            v1_window_shared_prefix=True,
            v1_dynamic_staging=True,
            v1_shared_record_bytes=(4 << 20) + 19,
            mem_cache_capacity_gb=0.75,
            radix_parallel_layer_reads=True,
            radix_layer_read_helpers=4,
        )
    )
    with engine(**opts) as (e, app):
        p = (
            torch.randint(
                -32000, 32000, (128, 16, 4, 256), device="cuda", dtype=torch.int16
            )
            .view(torch.bfloat16)
            .transpose(1, 2)
        )
        e.register_kv_caches({LAYER: p})
        meta = schedule(e, request("save", 2048, range(128)), 2048)
        expected = (
            packed_kv.gather(p, meta.requests[0].slot_mapping).view(torch.int16).cpu()
        )
        e.bind_connector_metadata(meta)
        go = threading.Event()
        append = app.upload_batch_with_info

        def block(items):
            assert go.wait(10)
            return append(items)

        monkeypatch.setattr(app, "upload_batch_with_info", block)
        try:
            e.save_kv_layer(LAYER, p, None)
            e.wait_for_save()
            assert e._final_detaches == 1 and not e._host_batch.done()
            p.zero_()
        finally:
            go.set()
        e._join_host_batch()
        key = os.path.basename(meta.requests[0].folder_abs) + "/" + LAYER + ".kvbin"
        assert app.download(key)[19:] == expected.numpy().tobytes()
    n = 130944
    spans = [(i, min(i + 2048, n), str(i)) for i in range(0, n, 2048)]
    full = torch.randint(-32768, 32768, (2, n, 512), dtype=torch.int16)
    paths = [f"{k}/{LAYER}.kvbin" for _, _, k in spans]
    with engine(**opts) as (e, app):
        for path, (i, j, _) in zip(paths, spans):
            # The asynchronous append backend issues offsets only for a
            # completed batch. Its synchronous single-item API returns None.
            data = e._serialize_kv_raw(full[:, i:j].view(torch.bfloat16))
            (info,) = e._v1_storage.upload_batch_with_info([(path, data)])
            assert info is not None and info[1] == len(data)
    with engine(**opts) as (e, app):
        dst = torch.zeros(
            (2 * 8192, 16, 4, 256), dtype=torch.bfloat16, device="cuda"
        ).transpose(1, 2)
        e.register_kv_caches({LAYER: dst})
        qs = tuple(peer(i, n) for i in range(2))
        for q in qs:
            q.radix_chunk_ranges = spans
        records = _DirectLayer(paths, followers=qs[1:])
        assert e._inject_raw_layer(dst, qs[0], spans, records, None)
        assert records.from_file == 0 and e._local_l1.stats()["hits"] == 64
        for q in qs:
            assert torch.equal(
                packed_kv.gather(dst, q.slot_mapping).view(torch.int16).cpu(), full
            )
