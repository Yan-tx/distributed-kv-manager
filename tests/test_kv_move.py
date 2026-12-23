"""Exact bytes on real streams. Each slot is independent of the load event."""
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
import torch

from test_dkv_radix_baseline import engine  # noqa: F401


@pytest.mark.parametrize("use", [None, "true", 1, False, True])
def test_explicit_switches(engine, use):
    args = {} if use is None else dict(v1_block_save_wait=use, v1_fused_kv_move=use)
    with engine(**args) as (core, _):
        assert core._block_save_wait == core._fused_kv_move == (use is True)


def test_move_falls_back_on_cpu():
    from distributed_kv_manager.engine.v1 import kv_move
    layer = torch.zeros(1, 16, 4, 256, dtype=torch.bfloat16).transpose(1, 2)
    assert kv_move.save(layer, torch.arange(16), None) is None
    assert not kv_move.restore_validated(layer, None, None)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_real_streams(engine, monkeypatch, dtype):
    from distributed_kv_manager.engine.v1 import kv_move, packed_kv
    if torch.cuda.get_device_capability() != (8, 0) or kv_move._load() is None:
        if __import__('os').environ.get('DKV_REQUIRE_MOVE') == '1':
            pytest.fail("compiled transfer helper missing on A100")
        pytest.skip("requires the optional sm80 build")
    monkeypatch.setenv('DKV_KV_LAYOUT', 'flash026')
    with engine(v1_async_save_workers=6, v1_save_flush_shards=6,
                v1_fused_kv_move=True, v1_block_save_wait=True,
                v1_share_layer_buffers=True) as (core, _):
        # Use arbitrary bits, including NaNs, both zeros and infinities.
        shape = (1921,16,4,256)
        src = torch.randint(-32768,32768,shape,dtype=torch.int16,
                            device='cuda').view(dtype).transpose(1,2)
        core.register_kv_caches({'model.layers.0.self_attn.attn':src})
        pool = core._save_staging_pool
        assert len(pool)==6
        assert all(v.save_copied is not None and v.save_copied is not v.copied for v in pool)
        slots = torch.randperm(shape[0]*16)
        ready = torch.cuda.Event()
        ready.record()
        plan = SimpleNamespace(ready_event=ready, kv_layer=src, attn_metadata=None)
        def check(n):
            mapping = slots[:n]
            with torch.cuda.stream(torch.cuda.Stream()):
                torch.cuda.current_stream().wait_event(ready)
                with core._stage_layer_for_serialization(plan, mapping) as raw:
                    captured = raw.clone()
                reference = packed_kv.gather(src, mapping).cpu()
                assert torch.equal(captured.view(torch.int16), reference.view(torch.int16))
                dst = torch.zeros_like(src)
                ref = torch.zeros_like(src)
                data = captured.cuda()
                ordered = mapping.flip(0)
                idx = ordered.cuda()
                assert kv_move.restore_validated(dst, data, idx)
                packed_kv.inject(ref, data, idx)
                assert torch.equal(dst.view(torch.int16), ref.view(torch.int16))
        with ThreadPoolExecutor(max_workers=6) as executor:
            list(executor.map(check, [1,16,1472,4448,16384,30720,31,256]))
        assert len(pool)==6
        slot = pool[0]
        assert not kv_move._supports(src.contiguous())
        assert kv_move.save(src,slots[:0],slot) is None
        assert kv_move.save(src,slots[:2].float(),slot) is None
        for bad in [-1,shape[0]*16]:
            with pytest.raises(IndexError):
                kv_move.save(src,torch.tensor([bad]),slot)
        # First and last slots, duplicate reads and 32-bit CPU mappings.
        ix = torch.tensor([0,shape[0]*16-1,0],dtype=torch.int32)
        out = kv_move.save(src,ix,slot)
        assert torch.equal(out.view(torch.int16),packed_kv.gather(src,ix).view(torch.int16))
