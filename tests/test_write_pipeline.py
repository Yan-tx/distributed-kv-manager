import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
import torch

from test_dkv_radix_baseline import engine, schedule, request, LAYER


def test_pipeline_bounded_and_ordered():
    from distributed_kv_manager.engine.v1.write_pipeline import WritePipeline
    started, release = threading.Event(), threading.Event()
    done = []

    def commit(tasks):
        if tasks[0].data == b"first":
            started.set()
            assert release.wait(4)
        done.append(tasks[0].data)

    pipe = WritePipeline(2, commit, 5)
    try:
        with ThreadPoolExecutor(2) as pool:
            pipe.submit(0, [SimpleNamespace(data=b"first")])
            assert started.wait(3)
            waiting = pool.submit(pipe.submit, 0, [SimpleNamespace(data=b"s")])
            assert not waiting.done()
            release.set()
            waiting.result(timeout=3)
            pipe.submit(0, [SimpleNamespace(data=b"oversize")])
            pipe.drain()
            assert done == [b"first", b"s", b"oversize"]
            assert pipe._pending == 0
    finally:
        release.set()
        pipe.close()


def test_pipeline_no_silent_errors():
    from distributed_kv_manager.engine.v1.write_pipeline import WritePipeline

    def fail(tasks):
        raise OSError("failure")

    pipeline = WritePipeline(1, fail, 20)
    try:
        pipeline.submit(0, [SimpleNamespace(data=b"example")])
        with pytest.raises(RuntimeError, match="before publication"):
            pipeline.drain()
        assert pipeline._pending == 0
    finally:
        pipeline.close()


@pytest.mark.parametrize("fail", [True, False])
def test_pipeline_waits_for_append(engine, monkeypatch, fail):
    entered, release = threading.Event(), threading.Event()
    with engine(v1_pipeline_writes=True) as (core, append):
        assert core._pipeline_writes
        write = append._append_record_locked

        def blocked(*args, **kwargs):
            entered.set()
            assert release.wait(4)
            if fail:
                raise OSError("injected write error")
            return write(*args, **kwargs)

        monkeypatch.setattr(append, "_append_record_locked", blocked)
        meta = schedule(core, request("source", 2048, range(128)), 2048)
        core.bind_connector_metadata(meta)
        layer = torch.arange(4096, dtype=torch.float32).view(2, 128, 16, 1)
        core.save_kv_layer(LAYER, layer, None)
        with ThreadPoolExecutor(1) as pool:
            future = pool.submit(core.wait_for_save)
            try:
                assert entered.wait(3)
                assert not future.done()
                state = core._v1_meta.get_frontier_state(meta.requests[0].folder_abs) or {}
                assert state.get("readiness") != "FULL_READY"
            finally:
                release.set()
            future.result(timeout=3)
    with engine() as (reader, _):
        hit, _ = reader.get_num_new_matched_tokens(request("r", 2048, range(128)), 0)
        assert hit == (0 if fail else 2048)


@pytest.mark.parametrize("flag", [{"v1_async_store_publish": True}, {"v1_async_save_workers": 0},
                                  {"v1_defer_save_commit": False}, {"radix_request_batch_io": False}])
def test_pipeline_only_for_joined_save(engine, flag):
    with engine(v1_pipeline_writes=True, **flag) as (core, _):
        assert core._write_pipeline is None
