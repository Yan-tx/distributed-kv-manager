"""Real storage and CPU tensors with a delayed CUDA completion witness."""

import os
from contextlib import nullcontext
from types import SimpleNamespace as NS

import pytest
import torch

from test_dkv_radix_baseline import LAYER, engine  # noqa: F401
from test_radix261218_load import slot

OPTIONS = dict(
    v1_pinned_layer_load=True,
    v1_direct_layer_read=True,
    v1_share_layer_buffers=True,
    v1_overlap_file_windows=True,
    v1_async_save_workers=6,
    v1_async_load_workers=4,
    layer_split_front=0,
    layer_stage_remote_to_local=False,
)


class CpuLayer:
    is_cuda = True

    def __init__(self, tensor):
        self.data = tensor

    def __getattr__(self, field):
        return getattr(self.data, field)


class Fence:
    """Fail if staging is overwritten, resubmitted, or returned while in flight."""

    def __init__(self, trace, fault):
        self.trace, self.fault = trace, fault
        self.pending = False
        self.source = None

    def record(self):
        assert not self.pending
        self.trace.append("submit")
        self.pending = True
        self.original = self.source
        self.before = [v.clone() for v in self.original]

    def synchronize(self):
        assert self.pending
        for v, ref in zip(self.original, self.before):
            assert torch.equal(v, ref)
        self.pending = False
        self.trace.append("wait")
        if self.fault == "event":
            raise RuntimeError("simulated event failure")


@pytest.mark.parametrize(
    "case",
    [
        "file",
        "disabled",
        "one",
        "cpu_hit",
        "mixed",
        "short",
        "exception",
        "event",
        "donor",
        "same_target",
    ],
)
def test_file_window_order(engine, monkeypatch, case):  # noqa: F811
    monkeypatch.setenv("DKV_KV_LAYOUT", "flash026")
    monkeypatch.setattr(torch.cuda, "stream", lambda s: nullcontext())
    from distributed_kv_manager.engine.v1.v1_engine import _DirectLayer
    from distributed_kv_manager.engine.v1 import packed_kv

    options = OPTIONS | dict(v1_overlap_file_windows=case != "disabled")
    with engine(**options) as (core, app):
        app._validate_crc = True
        core._save_staging_enabled = True
        trace = []
        fence = Fence(trace, case)
        count = 1 if case == "one" else 2
        for _ in range(count):
            s = slot(16 * 2 * 4 * 4, 16)
            s.stream, s.copied = None, fence
            core._save_staging_pool.append(s)
        layer = CpuLayer(torch.zeros((4, 1, 16, 8)))
        source = torch.arange(2 * 64 * 4, dtype=torch.float32).reshape(2, 64, 4)
        paths = [f"{i}/{LAYER}.kvbin" for i in range(4)]
        spans = [(16 * i, 16 * (i + 1), str(i)) for i in range(4)]
        for i, path in enumerate(paths):
            assert app.upload(
                path, core._serialize_kv_raw(source[:, i * 16 : (i + 1) * 16])
            )
            if case == "cpu_hit" or (case == "mixed" and i < 2):
                assert core._v1_storage.download(path) is not None
        n = 64
        req = NS(donor=None)
        if case == "donor":
            n = 54
            spans[-1] = (48, 54, "3")
            req.donor = NS(start=48, end=54, name="3", record_tokens=16)
        req.slot_mapping = torch.arange(n).flip(0)
        if case == "same_target":
            req.slot_mapping[16] = req.slot_mapping[0]
        direct = _DirectLayer(paths)
        stage = core._stage_raw_layer

        def tracked(*args):
            trace.append("stage")
            if trace.count("stage") == 2:
                if case == "short":
                    return None
                if case == "exception":
                    raise RuntimeError("simulated stage failure")
            outcome = stage(*args)
            if outcome is not None:
                fence.source = outcome[1:]
            return outcome

        monkeypatch.setattr(core, "_stage_raw_layer", tracked)

        def inject():
            return core._inject_raw_layer(layer, req, spans, direct, None)

        if case in ("short", "exception", "event"):
            with pytest.raises(RuntimeError, match="simulated|failed to stage"):
                inject()
            assert trace == ["stage", "submit", "stage", "wait"]
            assert len(core._save_staging_pool) == (0 if case == "event" else count)
        else:
            assert inject()
            assert len(core._save_staging_pool) == count
            want = source[:, :n].clone()
            if case == "same_target":
                want[:, 0] = want[:, 16]
            assert torch.equal(packed_kv.gather(layer.data, req.slot_mapping), want)
            expected = {"disabled": 0, "cpu_hit": 0, "one": 0, "mixed": 1}.get(case, 3)
            assert direct.overlapped == expected
            assert trace.count("wait") == 4
            assert (
                sum(a == "submit" and b == "stage" for a, b in zip(trace, trace[1:]))
                == expected
            )
        assert not fence.pending
        assert core._read_ahead_permits.acquire(False)
        assert core._read_ahead_permits.acquire(False)
        assert not core._read_ahead_permits.acquire(False)


def test_spares_are_bounded_and_yield_to_writes(engine):  # noqa: F811
    with engine(**OPTIONS) as (core, _):
        main = slot(1024, 8)
        core._save_staging_pool.extend(slot(1024, 8) for _ in range(5))
        core._pending_store_reqs["test"] = object()
        assert core._borrow_read_ahead(main) is None
        core._pending_store_reqs.clear()
        assert all(core._borrow_read_ahead(main) is not None for _ in range(2))
        assert core._borrow_read_ahead(main) is None
        assert len(core._save_staging_pool) == 3


def test_no_empty_coalescing_delay(engine, monkeypatch):  # noqa: F811
    with engine(v1_save_coalesce_ms=2) as (core, _):
        from distributed_kv_manager.engine.v1 import v1_engine

        with monkeypatch.context() as patch:
            sleeps, committed = [], []
            patch.setattr(v1_engine, "time", NS(sleep=sleeps.append))
            patch.setattr(
                core, "_build_layer_write_tasks_from_plans", lambda rows: rows
            )
            patch.setattr(core, "_commit_layer_write_tasks", committed.extend)
            core._pending_write_shards[0]["item"] = 1
            core._pending_write_shard_scheduled[0] = True
            core._flush_pending_write_tasks_for_shard(0, True)
            assert committed == [1] and sleeps == [0.002]
            assert not core._pending_write_shard_scheduled[0]
            core._flush_pending_write_tasks_for_shard(0, True)
            assert sleeps == [0.002]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("fused", [False, True])
def test_real_file_to_gpu(engine, monkeypatch, fused):  # noqa: F811
    """Full SM80 windows, last partial record and a nontrivial scatter map."""
    monkeypatch.setenv("DKV_KV_LAYOUT", "flash026")
    from distributed_kv_manager.engine.v1 import kv_move, packed_kv
    from distributed_kv_manager.engine.v1.v1_engine import _DirectLayer

    if fused and (
        torch.cuda.get_device_capability() != (8, 0) or kv_move._load() is None
    ):
        if os.environ.get("DKV_REQUIRE_MOVE") == "1":
            pytest.fail("sm80 move kernel unavailable")
        pytest.skip("requires sm80 move kernel")
    opts = OPTIONS | dict(
        v1_fused_kv_move=fused,
        radix_parallel_layer_reads=True,
        radix_layer_read_helpers=4,
    )
    with engine(**opts) as (core, app):
        n = 130944
        slots = torch.randperm(131072)[:n]
        dst = torch.zeros(
            (8192, 16, 4, 256), dtype=torch.bfloat16, device="cuda"
        ).transpose(1, 2)
        core.register_kv_caches({LAYER: dst})
        expected = torch.randint(-32768, 32768, (2, n, 512), dtype=torch.int16)
        ranges = [(i, min(i + 2048, n), str(i)) for i in range(0, n, 2048)]
        paths = [f"{h}/{LAYER}.kvbin" for _, _, h in ranges]
        for path, (a, b, _) in zip(paths, ranges):
            assert app.upload(
                path, core._serialize_kv_raw(expected[:, a:b].view(torch.bfloat16))
            )
        torch.cuda.synchronize()
        rec = _DirectLayer(paths)
        assert core._inject_raw_layer(dst, NS(slot_mapping=slots), ranges, rec, None)
        assert rec.overlapped == 3 and app.split_reads == 4 and rec.from_file == 64
        assert torch.equal(
            packed_kv.gather(dst, slots).view(torch.int16).cpu(), expected
        )
        assert len(core._save_staging_pool) == 6
