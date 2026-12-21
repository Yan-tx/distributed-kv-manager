"""Compare global and compact STORE against bytes from revision 9a1a599."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from test_dkv_radix_baseline import LAYER, engine, request, schedule


GOLDEN = json.loads(Path(__file__).with_name("radix1218_payloads.json").read_text())
BLOCKS = [(i * 37) % 523 for i in range(512)]


def layer_data(i):
    return (torch.arange(2 * 523 * 16, dtype=torch.float32) + i * 100000).view(2, 523, 16, 1)


@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("chunk,stride", [(256, 8), (2048, 1), (256, 1)])
@pytest.mark.parametrize("batch,defer,buffered", [
    (True, True, True), (True, False, False), (False, True, True), (False, False, False),
])
def test_written_layers_and_fresh_reader(engine, compact, chunk, stride, batch, defer, buffered):
    options = dict(radix_compact_store_meta=compact, radix_request_batch_io=batch,
                   v1_defer_save_commit=defer, radix_buffered_writes=buffered)
    layers = {LAYER.replace(".0.", f".{i}."): layer_data(i) for i in range(2)}
    with engine(chunk, stride, **options) as (core, append):
        core.register_kv_caches(layers)
        meta = schedule(core, request("src", 8192, BLOCKS), 8192)
        assert len(meta.requests) == 8192 // (chunk * stride)
        core.bind_connector_metadata(meta)
        for name, data in layers.items():
            core.save_kv_layer(name, data, None)
        core.wait_for_save()
        core.request_finished(SimpleNamespace(req_id="src"), BLOCKS)
        actual = []
        for item in meta.requests:
            (start, end, digest), = item.radix_chunk_ranges
            assert item.store_slots_local is compact
            assert item.token_ids.tolist() == list(range(start if compact else 0, end))
            assert core._store_prefix_end(item) == end
            expected = [b * 16 + j for b in BLOCKS[start // 16:end // 16] for j in range(16)]
            assert core._store_slots(item).tolist() == expected
            published = core._v1_meta.get_metadata(item.folder_abs)
            assert published is not None
            for name in layers:
                path = f"{digest}/{name}.kvbin"
                # Storage keys use the platform separator. Keep the frozen
                # payload manifest in its original portable slash notation.
                payload = append.download(str(Path(path)))
                assert payload is not None
                actual.append([start, end, path, int(published.token_idx), len(payload),
                               hashlib.sha256(payload).hexdigest()])
        assert actual == GOLDEN[f"{chunk}x{stride}"]

    # Invert the flag and change the destination block order. All unselected
    # slots, including holes within the physical block table, must stay intact.
    options["radix_compact_store_meta"] = not compact
    target_blocks = BLOCKS[::-1]
    with engine(chunk, stride, **options) as (reader, _):
        query = request("dst", 8192, target_blocks)
        hit, _ = reader.get_num_new_matched_tokens(query, 0)
        assert hit == 8192
        reader.update_state_after_alloc(query, None, hit)
        load, = reader.build_connector_meta(SimpleNamespace(
            scheduled_new_reqs=[query], num_scheduled_tokens={"dst": 1},
        )).requests
        assert not load.is_store and not load.store_slots_local
        assert load.slot_mapping.numel() == 8192
        for name, src in layers.items():
            reference = torch.full_like(src, -1)
            reference[:, target_blocks] = src[:, BLOCKS]
            for _ in range(2):
                dst = torch.full_like(src, -1)
                reader._load_and_inject(name, dst, load, None)
                assert torch.equal(dst, reference)


@pytest.mark.parametrize("compact", [False, True])
def test_cached_tail_and_pending_key(engine, compact):
    with engine(radix_compact_store_meta=compact) as (core, _):
        req = request("step", 4141, BLOCKS[:128])
        first, = schedule(core, req, 2048).requests
        assert first.slot_mapping.numel() == 2048
        step = SimpleNamespace(
            scheduled_cached_reqs=SimpleNamespace(
                req_ids=["step"], new_block_ids=[BLOCKS[128:259]], num_computed_tokens=[2048],
            ), num_scheduled_tokens={"step": 2093},
        )
        second, tail = core.build_connector_meta(step).requests
        assert not core.build_connector_meta(step).requests
        for item, start, end in [(second, 2048, 4096), (tail, 4096, 4128)]:
            plan = core._build_layer_write_plan(LAYER, layer_data(0), None, item)
            assert plan.num_tokens == end
            assert item.slot_mapping.numel() == (end - start if compact else end)
            slots = torch.tensor([b * 16 + i for b in BLOCKS[:end // 16] for i in range(16)])
            assert torch.equal(core._plan_slot_mapping(plan), slots[start:end])
            old = replace(item, store_slots_local=False, token_ids=torch.arange(end),
                          slot_mapping=slots)
            core._remember_pending_store_requests([item, old])
            assert core._store_req_key(old) == core._store_req_key(item)
            assert core._build_layer_write_plan(LAYER, layer_data(0), None, old) is None
        assert sorted(key[-1] for key in core._pending_store_reqs) == [2048, 4096, 4128]


@pytest.mark.parametrize("compact", [False, True])
def test_partial_load_and_next_store(engine, compact):
    with engine(radix_compact_store_meta=compact) as (core, _):
        source = schedule(core, request("src", 8192, BLOCKS), 8192).requests
        for req in source[:2]:
            core._v1_meta.mark_hash_stored(req.folder_abs, core._store_prefix_end(req), 1)
    with engine(radix_compact_store_meta=compact) as (reader, _):
        fork = request("fork", 8192, BLOCKS)
        fork.prompt_token_ids[4608:] = [-1] * (8193 - 4608)
        hit, _ = reader.get_num_new_matched_tokens(fork, 0)
        assert hit == 4096
        fork.num_computed_tokens = hit
        reader.update_state_after_alloc(fork, None, hit)
        load, store = reader.build_connector_meta(SimpleNamespace(
            scheduled_new_reqs=[fork], num_scheduled_tokens={"fork": 2048},
        )).requests
        assert not load.store_slots_local and not load.is_store
        assert load.slot_mapping.numel() == 4096
        assert store.radix_chunk_ranges[0][:2] == (4096, 6144)
        assert store.token_ids.tolist() == fork.prompt_token_ids[4096 if compact else 0:6144]
        assert reader._store_slots(store).tolist() == [
            b * 16 + i for b in BLOCKS[256:384] for i in range(16)
        ]


def test_reject_invalid_local_metadata_before_reservation(engine):
    with engine(radix_compact_store_meta=True) as (core, _):
        _, req = schedule(core, request("invalid", 4096, BLOCKS), 4096).requests
        for change in (dict(is_store=False), dict(folder_abs=None), dict(folder_abs="/wrong"),
                       dict(token_ids=req.token_ids[1:]), dict(slot_mapping=req.slot_mapping[1:]),
                       dict(radix_chunk_ranges=req.radix_chunk_ranges * 2)):
            with pytest.raises(ValueError):
                core._build_layer_write_plan(LAYER, layer_data(0), None, replace(req, **change))
        assert not core._write_reserved_tokens


def test_serialize_fallback_preserves_prefix(engine, monkeypatch):
    with engine(radix_compact_store_meta=True) as (core, _):
        _, req = schedule(core, request("fallback", 4096, BLOCKS), 4096).requests
        serialize = core._serialize_kv
        monkeypatch.setattr(core, "_serialize_kv",
                            lambda kv, fmt: None if fmt == "raw" else serialize(kv, fmt))
        task = core._build_layer_write_task(LAYER, layer_data(0), None, req)
        assert Path(task.rel_path).as_posix() == f"{req.radix_chunk_ranges[0][2]}/{LAYER}.safetensors"
        assert task.num_tokens == 4096
        assert task.folder_abs == req.folder_abs
        assert list(core._write_reserved_tokens) == [task.rel_path]


@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("length,total", [(2048, 2048), (8192, 20480), (32768, 278528),
                                          (131072, 4259840)])
def test_cold_element_counts(engine, compact, length, total):
    with engine(radix_compact_store_meta=compact) as (core, _):
        meta = schedule(core, request("cold", length, range(length // 16)), length)
        assert len(meta.requests) == length // 2048
        for attr in ("slot_mapping", "token_ids"):
            tensors = [getattr(req, attr) for req in meta.requests]
            assert sum(t.numel() for t in tensors) == (length if compact else total)
            if compact:
                assert sum(t.untyped_storage().nbytes() for t in tensors) == 8 * length


def test_switch_is_opt_in(engine):
    for options in ({}, {"radix_compact_store_meta": "false"}):
        with engine(**options) as (core, _):
            _, store = schedule(core, request("opt", 4096, BLOCKS), 4096).requests
            assert not store.store_slots_local and store.slot_mapping.numel() == 4096


@pytest.mark.parametrize("batch", [True, False])
def test_reject_physical_slot_out_of_bounds(engine, batch):
    with engine(radix_compact_store_meta=True, radix_request_batch_io=batch) as (core, _):
        assert not schedule(core, request("negative", 16, [-1]), 16).requests
        req, = schedule(core, request("outside", 16, [523]), 16).requests
        with pytest.raises(ValueError, match="unallocated physical slot"):
            core._save_one_layer(LAYER, layer_data(0), None, req)
        assert not core._write_reserved_tokens
        assert not core._pending_meta


@pytest.mark.parametrize("batch,buffered", [(True, False), (False, True), (False, False)])
def test_retry_compact_second_segment_after_write_error(engine, monkeypatch, batch, buffered):
    with engine(radix_compact_store_meta=True, radix_request_batch_io=batch,
                radix_buffered_writes=buffered) as (core, append):
        _, req = schedule(core, request("retry", 4096, BLOCKS), 4096).requests
        layer = layer_data(0)
        core.register_kv_caches({LAYER: layer})
        path = str(Path(req.radix_chunk_ranges[0][2]) / f"{LAYER}.kvbin")

        def save():
            core._save_one_layer(LAYER, layer, None, req)
            core._flush_buffered_writes(req.req_id)
            core.wait_for_save()

        def fail(*args):
            raise OSError("injected error on second segment")

        def no_lookup(*args):
            pytest.fail("confirmed writes should not query an old offset")

        monkeypatch.setattr(core, "_lookup_write_offsets", no_lookup)
        with monkeypatch.context() as patch:
            patch.setattr(append, "_append_record_locked", fail)
            save()
        assert not core._write_reserved_tokens
        assert path not in core._write_committed_tokens
        assert core._v1_storage.download(path) is None
        assert not core._v1_meta.hash_exists(req.folder_abs)
        save()
        assert int(core._v1_meta.get_metadata(req.folder_abs).token_idx) == 4096
        assert hashlib.sha256(append.download(path)).hexdigest() == GOLDEN["256x8"][2][-1]


@pytest.mark.parametrize("compact", [False, True])
def test_resumed_request_replaces_physical_blocks(engine, compact):
    with engine(radix_compact_store_meta=compact) as (core, _):
        first = request("resume", 4096, range(128))
        assert len(schedule(core, first, 2048).requests) == 1
        cached = SimpleNamespace(
            req_ids=["resume"], resumed_req_ids={"resume"},
            new_block_ids=[(list(range(256, 512)),)], num_computed_tokens=[0],
        )
        step = SimpleNamespace(scheduled_cached_reqs=cached,
                               num_scheduled_tokens={"resume": 4096})
        emitted = core.build_connector_meta(step).requests
        second = emitted[-1]
        assert core._store_slots(second).tolist() == list(range(384 * 16, 512 * 16))
        assert not core.build_connector_meta(step).requests
