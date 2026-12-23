"""Use a real per-layer append log and the production storage wrappers on CPU."""

import os
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch
from test_dkv_radix_baseline import engine  # noqa: F401
from test_radix261218_load import example, slot


def prepare(core, append, dtype=torch.bfloat16):
    from distributed_kv_manager.engine.v1.v1_engine import _DirectLayer

    src, dst, slots, spans, records, staging = example(core, dtype)
    paths = [f"{h}/model.layers.0.self_attn.attn.kvbin" for _, _, h in spans]
    for path, data in zip(paths, records):
        assert append.upload(path, data)
    return src, dst, slots, spans, records, staging, _DirectLayer(paths)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("hits", [0, 1, 2])
def test_direct_load(engine, dtype, hits):  # noqa: F811
    with engine(
        v1_pinned_layer_load=True,
        v1_direct_layer_read=True,
        layer_split_front=0,
        layer_stage_remote_to_local=False,
    ) as (core, app):
        assert core._direct_layer_read
        app._validate_crc = True
        src, dst, slots, spans, data, staging, direct = prepare(core, app, dtype)
        store = core._v1_storage
        for i in range(hits):
            assert store.download(direct.paths[i]) == data[i]
        view, host, indices = core._stage_raw_layer(dst, slots, spans, direct, staging)
        assert direct.from_file == len(spans) - hits
        assert torch.equal(host, src) and torch.equal(indices, slots)
        assert torch.all(view == -1)
        host.zero_()
        assert store.download_batch(direct.paths) == data


@pytest.mark.parametrize(
    "fault",
    [
        "short",
        "eof",
        "header",
        "payload",
        "missing",
        "shape",
        "stale",
        "gap",
        "small",
        "staging",
        "tier",
        "delay",
        "layout",
        "unsupported",
    ],
)
def test_refuse_partial_staging(engine, monkeypatch, fault):  # noqa: F811
    with engine(
        v1_pinned_layer_load=True,
        v1_direct_layer_read=True,
        layer_split_front=0,
        layer_stage_remote_to_local=False,
    ) as (core, app):
        app._validate_crc = True
        src, dst, slots, spans, data, staging, direct = prepare(core, app)
        layer = core._v1_storage._backend._backend
        path = direct.paths[-1]
        off, size = app.get_record_info(path)
        app.flush()
        if fault in ("header", "payload", "eof"):
            with open(app._get_data_file(path), "r+b", buffering=0) as f:
                if fault == "eof":
                    f.truncate(off + size - 1)
                else:
                    if fault == "header":
                        app._validate_crc = False
                    at = off + (0 if fault == "header" else 30)
                    f.seek(at)
                    byte = f.read(1)
                    f.seek(at)
                    f.write(bytes([byte[0] ^ 1]))
        elif fault == "short":
            monkeypatch.setattr(os, "preadv", lambda *_: 1)
        elif fault == "unsupported":
            monkeypatch.delattr(os, "preadv")
        elif fault == "missing":
            direct.paths[-1] = "missing/model.layers.0.self_attn.attn.kvbin"
        elif fault == "shape":
            dst = dst.float()
        elif fault == "stale":
            direct.paths.reverse()
        elif fault == "gap":
            spans[1] = (33, 48, "b")
        elif fault == "small":
            staging = slot(src.nbytes - 1, 48)
        elif fault == "staging":
            layer._stage_remote_to_local = True
        elif fault == "tier":
            layer._front_n = 1
        elif fault == "delay":
            layer._remote_read_delay_ms = 1
        elif fault == "layout":
            app._layout = "per_hash"
        assert core._stage_raw_layer(dst, slots, spans, direct, staging) is None
        assert torch.all(dst == -1)


def test_concurrent_identical_reads(engine):  # noqa: F811
    with engine(
        v1_pinned_layer_load=True,
        v1_direct_layer_read=True,
        layer_split_front=0,
        layer_stage_remote_to_local=False,
    ) as (core, app):
        src, dst, slots, spans, data, staging, direct = prepare(core, app)
        app.flush()

        def read(i):
            target = slot(src.nbytes, 48)
            vec = type(direct)(direct.paths[:])
            _, host, _ = core._stage_raw_layer(dst, slots, spans, vec, target)
            assert torch.equal(host, src)
            host.fill_(i)

        with ThreadPoolExecutor(4) as pool:
            list(pool.map(read, range(20)))
        assert app.download_batch(direct.paths) == data


def test_requires_explicit_opt_in(engine):  # noqa: F811
    for enabled, value in ((True, "false"), (True, False), (False, True)):
        with engine(v1_pinned_layer_load=enabled, v1_direct_layer_read=value) as (
            core,
            _,
        ):
            assert not core._direct_layer_read


def test_returned_staging_reused_and_deadline(engine):  # noqa: F811
    import threading
    from concurrent.futures import ThreadPoolExecutor

    with engine(v1_pinned_layer_load=True, v1_direct_layer_read=True) as (core, _):
        slot = object()
        start = threading.Event()

        def wait():
            start.set()
            return core._take_shared_slot(load=True)

        with ThreadPoolExecutor(1) as pool:
            r = pool.submit(wait)
            assert start.wait(2.0)
            core._return_shared_slot(slot)
            assert r.result(1.0) is slot
            assert not core._save_staging_pool
            assert core._take_shared_slot(load=False) is None
            assert core._take_shared_slot(load=True) is None
            core._return_shared_slot(slot)
            assert core._take_shared_slot(load=False) is slot


def test_empty_forward_keeps_pending_work(engine, monkeypatch):  # noqa: F811
    with engine(v1_skip_idle_layers=True) as (core, _):
        from distributed_kv_manager.engine.v1.v1_engine import _V1Metadata
        from distributed_kv_manager.vllm_adapter.dkv_offloading_connector_v1 import (
            DKVOffloadingConnector,
        )

        empty = _V1Metadata()
        assert not core._can_skip_layer_io(None)
        assert core._can_skip_layer_io(empty)
        core._pending_store_reqs[("q",)] = object()
        assert core._can_skip_layer_io(empty)
        assert not core._can_skip_layer_save("layer")
        core._pending_store_reqs.clear()
        core._layer_load_futures["layer"] = [object()]
        assert not core._can_skip_layer_io(empty)
        core._layer_load_futures.clear()
        assert not core._can_skip_layer_io(_V1Metadata([object()]))
        adapter = object.__new__(DKVOffloadingConnector)
        adapter._core = core
        calls = []
        for name in (
            "save_kv_layer",
            "wait_for_layer_load",
            "wait_for_save",
            "get_finished",
        ):
            monkeypatch.setattr(core, name, lambda *x, n=name: calls.append(n))
        adapter.bind_connector_metadata(empty)
        adapter.wait_for_layer_load("layer")
        adapter.save_kv_layer("layer", None, None)
        adapter.wait_for_save()
        adapter.get_finished(set())
        assert calls == ["wait_for_save", "get_finished"]
        # A reservation can be invalidated between the bind and the
        # callback. Only layers with a plan for this revision may skip.
        core._pending_store_reqs[("q",)] = object()
        core._planned_store_revisions["layer"] = core._pending_store_revision
        assert core._radix_request_batch_io and core._defer_save_commit
        adapter.save_kv_layer("layer", None, None)
        assert len(calls) == 2
        adapter.save_kv_layer("other", None, None)
        core._pending_store_revision += 1
        adapter.save_kv_layer("layer", None, None)
        assert calls[2:] == ["save_kv_layer", "save_kv_layer"]
        core._planned_store_revisions["layer"] = core._pending_store_revision
        with monkeypatch.context() as m:
            m.setattr(core, "_defer_save_commit", False)
            assert not core._can_skip_layer_save("layer")
        core._pending_store_reqs.clear()
        adapter.clear_connector_metadata()
        adapter.bind_connector_metadata(_V1Metadata([object()]))
        adapter.wait_for_layer_load("layer")
        adapter.save_kv_layer("layer", None, None)
        assert calls[-2:] == ["wait_for_layer_load", "save_kv_layer"]


def test_crc_interop_and_unavailable_library(engine, monkeypatch):  # noqa: F811
    import ctypes
    import zlib

    with engine(radix_fast_crc32=True) as (_, app):
        from distributed_kv_manager.storage.v1.append_storage import (
            _select_payload_crc32,
        )

        for n in [0, 1, 15, 16, 17, 31, 32, 127, 128, 129, 256, 4097, 1 << 20, 4194323]:
            data = bytes(range(256)) * (n // 256) + bytes(range(n % 256))
            for variant in [data, bytearray(data), memoryview(data)]:
                assert app._payload_crc32(variant) == zlib.crc32(data)
        path = "h/model.layers.0.self_attn.attn.kvbin"
        assert app.upload(path, data)
        app.flush()
        app._validate_crc = True
        assert app.download(path) == data

        def missing(_):
            raise OSError("missing")

        monkeypatch.setattr(ctypes, "CDLL", missing)
        assert _select_payload_crc32(True) is zlib.crc32

    with engine(radix_fast_crc32=False) as (_, reader):
        assert reader._payload_crc32 is zlib.crc32
        reader._validate_crc = True
        assert reader.download(path) == data


def test_admit_after_second_touch_without_aliasing_staging(engine):  # noqa: F811
    with engine(
        v1_pinned_layer_load=True,
        v1_direct_layer_read=True,
        v1_admit_repeat_reads=True,
        layer_split_front=0,
        layer_stage_remote_to_local=False,
    ) as (core, app):
        src, dst, slots, spans, records, staging, direct = prepare(core, app)
        for expected in (2, 2, 0, 0):
            _, staged, _ = core._stage_raw_layer(dst, slots, spans, direct, staging)
            assert direct.from_file == expected and torch.equal(staged, src)
            staged.zero_()
        assert core._v1_storage.download_batch(direct.paths) == records


def test_distinct_layers_do_not_count_as_a_second_read():
    from types import SimpleNamespace

    from distributed_kv_manager.storage.v1.hash_cached_storage import _RecentReads

    window = _RecentReads(8)
    mk = lambda i: SimpleNamespace(path=f"same/layer{i}", size=4)  # noqa: E731
    for _ in range(3):
        for i in range(3):
            assert not window.repeated([mk(i)])
    assert window.repeated([mk(1)])
    many = _RecentReads(1 << 30)
    assert not many.repeated([mk(i) for i in range(10000)])
    assert len(many._seen) == 8192
