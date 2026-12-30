"""Check producer ordering, fallback, and the bytes of the published record."""
from concurrent.futures import Future
from types import SimpleNamespace as NS

import pytest
import torch

from test_dkv_radix_baseline import engine, LAYER, request, schedule
from test_overlap_save import MIDDLE
from distributed_kv_manager.engine.v1 import attention_entry

PARAMS = MIDDLE | dict(v1_attention_entry_save=True, v1_direct_layer_read=True,
                       v1_pinned_layer_load=True, v1_share_layer_buffers=True,
                       layer_split_front=0, layer_stage_remote_to_local=False,
                       radix_branch_lookup=True, v1_fused_kv_move=True)


def context(backend, pages):
    layer = NS(kv_cache=pages, attn_backend=backend, kv_sharing_target_layer_name=None)
    return NS(no_compile_layers={LAYER: layer}, slot_mapping={LAYER: torch.tensor([0])})


@pytest.mark.parametrize("case", ["cpu", "no_backend", "fused", "no_slot", "unknown_layer"])
def test_guard(case):
    backend = NS(forward_includes_kv_cache_update=case == 'fused')
    ctx = context(backend, torch.empty(1))
    if case == "no_slot":
        ctx.slot_mapping.clear()
    if case == "no_backend":
        backend = None
    expected = {LAYER, 'absent'} if case == 'unknown_layer' else {LAYER}
    assert not attention_entry.sources(ctx, backend, expected)


def test_failed_load_does_not_arm_copy(engine):
    with engine(**PARAMS) as (core, _):
        assert core._entry_backend is None
        core._entry_sources = {LAYER: object()}
        core._entry_ready = ('stale',)
        job = Future()
        job.set_exception(RuntimeError('fault'))
        core._layer_load_futures[LAYER] = [job]
        with pytest.MonkeyPatch.context() as patch:
            patch.setenv('DKV_KV_LAYOUT', 'flash026')
            with pytest.raises(RuntimeError, match="incomplete async load"):
                core.wait_for_layer_load(LAYER)
        assert core._entry_ready is None
        core.wait_for_save()
        assert not core._entry_sources


@pytest.mark.parametrize("case", ["match", "different_tensor", "different_forward", "wrong_layer"])
def test_consume_once(engine, case, monkeypatch):
    with engine(**PARAMS) as (core, _):
        meta = schedule(core, request("a", 2048, range(128)), 2048)
        core.bind_connector_metadata(meta)
        event = object()
        pages = torch.zeros((2, 128, 16, 1))
        core._entry_ready = (object() if case == 'different_forward' else meta,
                             'other' if case == 'wrong_layer' else LAYER,
                             pages.clone() if case == 'different_tensor' else pages, event)
        got = []
        monkeypatch.setattr(core, "_save_layer_batched",
                            lambda *args, ready_event=None: got.append(ready_event))
        core.save_kv_layer(LAYER, pages, None)
        core.save_kv_layer(LAYER, pages, None)
        assert got == [event if case == "match" else None, None]
        assert core._entry_uses == int(case == "match")


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires GPU')
@pytest.mark.parametrize('fallback', [None, 'shared', 'other_backend', 'missing_slots'])
def test_stream_order_and_bytes(engine, monkeypatch, fallback):
    monkeypatch.setenv('DKV_KV_LAYOUT', 'flash026')
    backend = NS(forward_includes_kv_cache_update=False)
    monkeypatch.setattr(attention_entry, 'flash_backend', lambda: backend)
    from distributed_kv_manager.engine.v1 import packed_kv
    with engine(**PARAMS) as (core, store):
        pages = torch.zeros((128,16,4,256),device='cuda',dtype=torch.bfloat16).transpose(1,2)
        core.register_kv_caches({LAYER:pages})
        meta = schedule(core, request('a', 2048, reversed(range(128))), 2048)
        r, = meta.requests
        core.bind_connector_metadata(meta)
        ctx = context(backend, pages)
        if fallback == 'shared':
            ctx.no_compile_layers[LAYER].kv_sharing_target_layer_name = 'other'
        if fallback == 'other_backend':
            ctx.no_compile_layers[LAYER].attn_backend = NS()
        if fallback == 'missing_slots':
            ctx.slot_mapping = None
        core.start_load_kv(ctx)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        src = torch.randint(-29000, 29000, pages.shape, dtype=torch.int16).view(torch.bfloat16)
        with torch.cuda.stream(stream):
            torch.cuda._sleep(4_000_000)
            pages.copy_(src.pin_memory(), non_blocking=True)
            core.wait_for_layer_load(LAYER)
            pages.float().sum()
            core.save_kv_layer(LAYER,pages,None)
            core.wait_for_save()
        stream.synchronize()
        assert core._entry_uses == int(fallback is None)
        assert not core._entry_sources and core._entry_ready is None
        assert core._host_batch is None
        expected = packed_kv.gather(pages,r.slot_mapping).cpu().view(torch.uint8).numpy().tobytes()
        assert torch.equal(pages.view(torch.int16).cpu(), src.view(torch.int16))
        path = r.folder_abs.split('/')[-1]+'/'+LAYER+'.kvbin'
        assert store.download(path)[19:] == expected
