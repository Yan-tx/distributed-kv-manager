"""Validate the shared host/GPU buffer layout using the real KV record format."""

from types import SimpleNamespace as NS

import pytest
import torch
from test_dkv_radix_baseline import engine  # noqa: F401


def slot(size, count):
    return NS(
        host=torch.empty(size, dtype=torch.uint8),
        device=torch.empty(size, dtype=torch.uint8),
        host_slots=torch.empty(count, dtype=torch.long),
        slots=torch.empty(count, dtype=torch.long),
    )


def example(core, dtype=torch.bfloat16):
    source = torch.arange(2 * 48 * 4).reshape(2, 48, 4).to(dtype)
    dst = torch.full((2, 5, 16, 2, 2), -1, dtype=dtype)
    slots = torch.tensor([*range(64, 80), *range(16), *range(32, 48)])
    spans = [(0, 32, "a"), (32, 48, "b")]
    records = [core._serialize_kv_raw(source[:, start:end]) for start, end, _ in spans]
    return source, dst, slots, spans, records, slot(source.nbytes, len(slots))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_packed_suffix_and_noncontiguous_blocks(engine, dtype):  # noqa: F811
    with engine(v1_pinned_layer_load=True) as (core, _):
        assert core._pinned_layer_load
        src, dst, slots, spans, records, staging = example(core, dtype)
        view, host, indices = core._stage_raw_layer(dst, slots, spans, records, staging)
        assert torch.equal(host, src)
        assert torch.equal(indices, slots)
        assert torch.all(dst == -1)
        view.index_copy_(1, indices, host)
        expected = torch.full_like(view, -1)
        expected[:, slots] = src
        assert torch.equal(dst.view_as(view), expected)


def test_unsupported_layout_does_not_mutate_cache(engine):  # noqa: F811
    with engine() as (core, _):
        assert not core._pinned_layer_load
        src, dst, slots, spans, records, staging = example(core)
        a, b = records
        for invalid in (
            [a, None],
            [a],
            [a, b[:-1]],
            [a, b + b"extra"],
            [a, b"XXXX" + b[4:]],
            [a, core._serialize_kv_raw(src[:, 32:].to(torch.float16))],
            [a, core._serialize_kv_raw(src[:, 32:].reshape(2, 8, 8))],
        ):
            assert core._stage_raw_layer(dst, slots, spans, invalid, staging) is None
        for invalid in (spans[::-1], spans[:1], [(0, 32, "a"), (31, 47, "b")]):
            assert core._stage_raw_layer(dst, slots, invalid, records, staging) is None
        for small in (slot(src.nbytes - 1, 48), slot(src.nbytes, 47)):
            assert core._stage_raw_layer(dst, slots, spans, records, small) is None
        assert torch.all(dst == -1)


def test_missing_part_falls_back_before_writing(engine, monkeypatch):  # noqa: F811
    with engine(v1_pinned_layer_load=True) as (core, _):
        src, dst, slots, spans, records, _ = example(core)
        request = NS(
            req_id="fallback",
            is_store=False,
            radix_chunk_ranges=spans,
            slot_mapping=slots,
        )
        monkeypatch.setattr(
            core, "_get_kv_load_candidates", lambda h, layer: [(h, "raw", None)]
        )
        monkeypatch.setattr(
            core._v1_storage, "download_batch", lambda paths: [records[0], None]
        )
        calls = []

        def load(layer, target, req, folder_abs_override, expected_tokens):
            assert torch.all(target == -1)
            calls.append((folder_abs_override.rsplit("/", 1)[1], expected_tokens))
            return src[:, 32:]

        monkeypatch.setattr(core, "_load_layer_kv", load)
        core._load_and_inject("layer.0", dst, request, None)
        assert calls == [("b", 16)]
        expected = torch.full_like(dst, -1)
        expected.view(2, -1, 4)[:, slots] = src
        assert torch.equal(dst, expected)


def test_prefetch_unique_uncached_manifests_once(engine, monkeypatch):  # noqa: F811
    with engine(v1_pinned_layer_load=True) as (core, _):
        calls = []

        def fetch(keys):
            calls.append(keys)
            return [
                core._encode_offset_manifest({"layer.0": (key, 4, 64, "raw")})
                for key in keys
            ]

        monkeypatch.setattr(core._v1_meta, "get_raw_batch", fetch)
        core._prefetch_offset_manifests(["a", "a", "b"])
        core._prefetch_offset_manifests(["b", "a", "c"])
        assert calls == [["__manifest__/a", "__manifest__/b"], ["__manifest__/c"]]
        assert core._get_offset_manifest("b")["layer.0"] == (
            "__manifest__/b",
            4,
            64,
            "raw",
        )


@pytest.mark.parametrize("enabled", [False, True])
def test_load_order_by_attention_layer(engine, enabled):  # noqa: F811
    with engine(v1_pinned_layer_load=enabled, v1_async_load_workers=0) as (core, _):
        reqs = [
            NS(is_store=False, req_id=i, radix_chunk_ranges=[(0, 16, "a")])
            for i in range(3)
        ]
        core._get_bound_requests = lambda caller: [*reqs, NS(is_store=True)]
        order = []
        core._load_and_inject = lambda name, tensor, req, *args: order.append(
            (name, req.req_id)
        )
        layers = {key: NS(kv_cache=torch.zeros(1)) for key in ("layer.0", "layer.1")}
        core.start_load_kv(NS(no_compile_layers=layers))
        if enabled:
            assert order == [(k, i) for k in layers for i in range(3)]
        else:
            assert order == [(k, i) for i in range(3) for k in layers]


def test_bounded_etcd_reads_and_fallback():
    from concurrent.futures import ThreadPoolExecutor

    from distributed_kv_manager.metadata.etcd import KVMetadataManager

    batches = []

    def transaction(compare, success, failure):
        assert compare == failure == []
        batches.append(len(success))
        return True, [
            [] if key.endswith("/absent") else [(key.encode(), NS(key=key.encode()))]
            for key in success
        ]

    client = NS(
        transactions=NS(get=str),
        transaction=transaction,
        get=lambda key: (key.encode(), None),
    )
    m = object.__new__(KVMetadataManager)
    m.connection_pool = NS(get_connection=lambda: client)
    m.endpoints = ["single"]
    m.prefix = "/test"
    m.batch_reads = True
    with ThreadPoolExecutor(2) as pool:
        m.thread_pool = pool
        keys = ["a", "absent", "b", "a"] * 17
        assert m.get_raw_batch(keys) == [b"/test/a", None, b"/test/b", b"/test/a"] * 17
        assert batches == [32, 32, 4]
        client.transaction = lambda **kw: (True, [[(b"bad", NS(key=b"x"))]] * 2)
        assert m.get_raw_batch(["a", "b"]) == [b"/test/a", b"/test/b"]
        client.transaction = transaction
        m.endpoints.append("other")
        assert m.get_raw_batch(["a", "b"]) == [b"/test/a", b"/test/b"]
        assert batches == [32, 32, 4]
