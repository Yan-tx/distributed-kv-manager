"""Exercise both layouts of the 0.26 packed cache across a fresh reader."""
from types import SimpleNamespace
import time

import pytest
import torch

from test_dkv_radix_baseline import engine, LAYER, request, schedule


@pytest.mark.parametrize("asynchronous", [False, True])
def test_flash026_segmented_round_trip(engine, monkeypatch, asynchronous):
    monkeypatch.setenv("DKV_KV_LAYOUT", "flash026")
    from distributed_kv_manager.engine.v1 import packed_kv

    opts = dict(radix_compact_store_meta=True, v1_batch_publish=True,
                v1_async_store_publish=asynchronous, v1_pinned_layer_load=True,
                v1_packed_load_mib=1, v1_async_save_workers=1)
    # 31 full segments as in F05. Smaller head dimension for a CPU test.
    n = 63488
    pages = n // 16
    blocks = list(range(1, pages + 1))
    src = torch.arange((pages + 2)*16*4*8, dtype=torch.float32).view(
        pages + 2, 16, 4, 8).transpose(1, 2)
    layers = {LAYER: src, LAYER.replace(".0.", ".1."): src.contiguous() + 3}
    transactions = []
    with engine(**opts) as (writer, _):
        assert writer._batch_publish and writer._append_write_handoff == asynchronous
        manager = writer._v1_meta._manager
        original = manager.put_raw_transaction

        def record(items):
            original(items)
            transactions.append(len(items))

        monkeypatch.setattr(manager, "put_raw_transaction", record)
        writer.register_kv_caches(layers)
        source = request("source", n, blocks)
        meta = schedule(writer, source, n)
        assert len(meta.requests) == 31
        assert all(x.store_slots_local and x.slot_mapping.numel() == 2048 for x in meta.requests)
        writer.bind_connector_metadata(meta)
        for name, data in layers.items():
            writer.save_kv_layer(name, data, None)
        writer.wait_for_save()
        writer.request_finished(source, blocks)
        deadline = time.monotonic() + 10
        while not transactions and time.monotonic() < deadline:
            time.sleep(.01)
        assert transactions == [31 * 3]

    with engine(**opts) as (reader, _):
        query = request("new", n, blocks[::-1])
        hit, _ = reader.get_num_new_matched_tokens(query, 0)
        assert hit == n
        reader.update_state_after_alloc(query, None, hit)
        load, = reader.build_connector_meta(SimpleNamespace(
            scheduled_new_reqs=[query], num_scheduled_tokens={"new": 1})).requests
        transfers = []
        inject = packed_kv.inject_chunks

        def capture(*args):
            count = inject(*args)
            transfers.append(count)
            return count

        monkeypatch.setattr(packed_kv, "inject_chunks", capture)
        for name, data in layers.items():
            dst = torch.full_like(data, -1)
            reader._load_and_inject(name, dst, load, None)
            assert torch.equal(dst[blocks[::-1]], data[blocks])
            assert torch.all(dst[[0, -1]] == -1)
        assert transfers == [8, 8]
