"""Whole-layer load into both physical layouts used by the 0.26 connector."""
from types import SimpleNamespace as NS

import pytest
import torch

from test_dkv_radix_baseline import engine, LAYER  # noqa: F401
from test_radix261218_load import slot


@pytest.mark.parametrize("nhd", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_physical_slots(engine, monkeypatch, nhd, dtype):
    monkeypatch.setenv("DKV_KV_LAYOUT", "flash026")
    from distributed_kv_manager.engine.v1 import packed_kv

    with engine(v1_pinned_layer_load=True) as (core, _):
        dst = torch.full((7, 3, 16, 8), -9, dtype=dtype)
        if nhd:
            dst = dst.transpose(1, 2).contiguous().transpose(1, 2)
        slots = torch.randperm(112)[:48]
        src = torch.randn((2, 48, 12), dtype=dtype)
        spans = [(0, 16, "a"), (16, 48, "b")]
        raw = [core._serialize_kv_raw(src[:, i:j]) for i, j, _ in spans]
        pool = slot(src.nbytes, 48)
        for bad in (spans[::-1], spans[:1], [(0, 16, "a"), (17, 48, "b")]):
            assert core._stage_raw_layer(dst, slots, bad, raw, pool) is None
        for bad in ([raw[0], None], [raw[0], raw[1][:-1]], [b"bad", raw[1]]):
            assert core._stage_raw_layer(dst, slots, spans, bad, pool) is None
        for bad in (-1, 112):
            idx = slots.clone()
            idx[1] = bad
            with pytest.raises(IndexError):
                core._stage_raw_layer(dst, idx, spans, raw, pool)
        assert core._stage_raw_layer(dst, slots, spans, raw, slot(src.nbytes-1, 48)) is None
        assert torch.all(dst == -9)
        view, host, indices = core._stage_raw_layer(dst, slots, spans, raw, pool)
        packed_kv.inject(view, host, indices)
        ref = torch.full_like(dst, -9)
        for i, pos in enumerate(slots.tolist()):
            page, off = divmod(pos, 16)
            ref[page, :, off, :] = torch.cat([v[i].view(3, 4) for v in src], dim=-1)
        assert torch.equal(dst, ref)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA staging")
@pytest.mark.parametrize("nhd", [True, False])
def test_full_scbench_layer(engine, monkeypatch, nhd):
    monkeypatch.setenv("DKV_KV_LAYOUT", "flash026")
    from distributed_kv_manager.engine.v1 import packed_kv

    with engine(v1_pinned_layer_load=True, v1_packed_load_mib=16,
                v1_async_save_workers=1) as (core, _):
        dst = torch.full((2048, 4, 16, 256), -9, dtype=torch.bfloat16, device="cuda")
        if nhd:
            dst = dst.transpose(1, 2).contiguous().transpose(1, 2)
        core.register_kv_caches({LAYER: dst})
        n = 30720
        slots = torch.randperm(32768)[:n]
        spans = [(i, i+2048, str(i)) for i in range(0, n, 2048)]
        req = NS(req_id="probe", is_store=False, radix_chunk_ranges=spans, slot_mapping=slots)
        src = torch.randn(2, n, 512, dtype=torch.bfloat16)
        raw = [core._serialize_kv_raw(src[:, i:j]) for i, j, _ in spans]
        monkeypatch.setattr(core, "_get_kv_load_candidates", lambda h, name: [(h, "raw", None)])
        monkeypatch.setattr(core._v1_storage, "download_batch", lambda paths: raw)
        events = []
        inject = packed_kv.inject

        def capture(layer, buf, idx):
            events.append(buf.nbytes)
            inject(layer, buf, idx)

        monkeypatch.setattr(packed_kv, "inject", capture)
        torch.cuda.synchronize()
        core._load_and_inject(LAYER, dst, req, None)
        assert events == [60 << 20]
        assert torch.equal(packed_kv.gather(dst, slots).cpu(), src)
        unused = torch.ones(32768, dtype=torch.bool)
        unused[slots] = False
        assert (packed_kv.gather(dst, unused.nonzero().flatten()) == -9).all()
        assert len(core._save_staging_pool) == 1
        # Busy pool must use the bounded 16 MiB fallback without waiting.
        assert len(core._load_staging_pool) == max(1, core._async_load_workers)
        busy = list(core._load_staging_pool)
        core._load_staging_pool.clear()
        try:
            dst.fill_(-9)
            core._load_and_inject(LAYER, dst, req, None)
            assert events == [60 << 20]
            assert torch.equal(packed_kv.gather(dst, slots).cpu(), src)
        finally:
            core._load_staging_pool.extend(busy)
