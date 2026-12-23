"""The sharding choice must preserve ownership of every staged layer."""

from collections import Counter
from types import SimpleNamespace

import pytest
from test_dkv_radix_baseline import engine  # noqa: F401


@pytest.mark.parametrize("shards", [1, 2, 3, 4, 6, 7, 32])
def test_balance_save_layers(engine, shards):  # noqa: F811
    with engine(v1_balance_save_layers=True, v1_save_flush_shards=shards) as (core, _):
        counts = Counter()
        for i in range(28):
            layer = f"model.layers.{i}.self_attn.attn"
            for j in range(3):
                item = SimpleNamespace(
                    layer_name=layer, rel_path=f"{j}/{layer}", ready_event=object()
                )
                assert core._stage_shard_id(item) == i % shards
                item.ready_event = None
                assert core._stage_shard_id(item) == core._write_shard_id(item.rel_path)
            counts[i % shards] += 1
        assert max(counts.values()) <= (28 + shards - 1) // shards
        item = SimpleNamespace(
            layer_name="other", rel_path="d/other", ready_event=object()
        )
        assert core._stage_shard_id(item) == core._write_shard_id("other")
        core._balance_save_layers = False
        item.layer_name = "model.layers.0.self_attn.attn"
        assert core._stage_shard_id(item) == core._write_shard_id(item.layer_name)


@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32"])
@pytest.mark.parametrize("nhd", [False, True])
def test_into(dtype, nhd):
    import torch
    from test_radix261218_load import slot
    from distributed_kv_manager.engine.v1 import packed_kv

    v = torch.arange(17 * 3 * 16 * 8).reshape(17, 3, 16, 8).to(getattr(torch, dtype))
    if nhd:
        v = v.transpose(1, 2).contiguous().transpose(1, 2)
    idx = torch.randperm(17 * 16)[:157]
    idx[4] = idx[7]
    expected = packed_kv.gather(v, idx)
    staging = slot(expected.nbytes + 128, len(idx) + 8)
    staging.device.fill_(39)
    for dt in (torch.int32, torch.int64):
        out = packed_kv.gather_into(v, idx.to(dt), staging)
        assert out.is_contiguous() and out.data_ptr() == staging.device.data_ptr()
        assert torch.equal(out.view(torch.uint8), expected.view(torch.uint8))
        assert (staging.device[expected.nbytes :] == 39).all()
    too_small = slot(expected.nbytes - 1, len(idx))
    assert packed_kv.gather_into(v, idx, too_small) is None
    assert packed_kv.gather_into(v, idx[None], staging) is None
    for bad in [-1, 272]:
        idx[0] = bad
        with pytest.raises(IndexError):
            packed_kv.gather_into(v, idx, staging)
