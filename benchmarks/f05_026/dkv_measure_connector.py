"""Collect aggregate DKV measurements around the unmodified vLLM connector."""

import hashlib
import inspect
import json
import os
import time
from pathlib import Path

from distributed_kv_manager.metadata.mock_etcd import MockEtcd3Client
from distributed_kv_manager.vllm_adapter.dkv_offloading_connector_v1 import (
    DKVEngineConnectorV1,
)


def record(**row):
    with open(os.environ["DKV_MEASUREMENT_FILE"], "a") as f:
        f.write(json.dumps(dict(t=time.time(), **row), separators=(",", ":")) + "\n")


def compare_with_other_setting(core):
    """Build the other representation from the exact same input in the diagnostic only."""
    from distributed_kv_manager.engine.v1.v1_engine import V1KVEngineImpl, _V1Metadata

    original = core._add_radix_stores

    def compare(meta, req_id, tokens, block_ids, mm_hashes, match, available):
        # Isolate all state used by the comparison, especially the emitted endpoint.
        other = object.__new__(V1KVEngineImpl)
        for attr in (
            "_block_size",
            "_radix_enable",
            "_radix_chunked_storage",
            "_radix_store_intermediate",
            "_radix_store_every_n",
            "_storage_path",
        ):
            setattr(other, attr, getattr(core, attr))
        other._v1_meta = True if core._v1_meta is not None else None
        other._radix_compact_store_meta = not core._radix_compact_store_meta
        other._request_store_emitted_tokens = {
            req_id: core._request_store_emitted_tokens.get(req_id, 0)
        }
        args = (req_id, tokens, block_ids, mm_hashes, match, available)
        count = len(meta.requests)
        original(meta, *args)
        expected = _V1Metadata()
        other._add_radix_stores(expected, *args)
        actual = meta.requests[count:]
        assert len(actual) == len(expected.requests)
        for a, b in zip(actual, expected.requests):
            assert (
                a.folder_abs == b.folder_abs
                and a.radix_chunk_ranges == b.radix_chunk_ranges
            )
            assert a.store_slots_local != b.store_slots_local
            full, local = (b, a) if a.store_slots_local else (a, b)
            start, end, _ = local.radix_chunk_ranges[0]
            assert full.token_ids[start:end].equal(local.token_ids)
            assert core._store_slots(a).equal(other._store_slots(b))
        if actual:
            record(event="compared", req=req_id, segments=len(actual))

    core._add_radix_stores = compare


def trace_load_times(core):
    """Capture per-layer wall times separately from the scheduler log."""
    module = inspect.getmodule(type(core))
    log = Path(os.environ["DKV_MEASUREMENT_FILE"]).with_name("loads.jsonl")
    original = module._ttft_log

    def emit(event, **fields):
        if event == "load_and_inject" or (
            event == "wait_for_layer_load" and fields.get("futures")
        ):
            with log.open("a") as f:
                f.write(json.dumps({"t": time.time(), "event": event, **fields}) + "\n")
        original(event, **fields)

    module._ttft_log = emit


def verify_loaded_slots(core):
    """Diagnostic only. Read back physical slots and compare with the stored bytes."""
    import torch

    original = core._inject_raw_layer

    def checked(layer, req, ranges, records, attn):
        if not original(layer, req, ranges, records, attn):
            return False
        with torch.inference_mode():
            if os.getenv("DKV_KV_LAYOUT") == "flash026":
                from distributed_kv_manager.engine.v1 import packed_kv
                actual = packed_kv.gather(layer, req.slot_mapping).cpu()
            else:
                view = layer.view(2, layer.shape[1] * layer.shape[2], -1)
                positions = req.slot_mapping.to(device=layer.device, dtype=torch.long)
                actual = view.index_select(1, positions).cpu()
            for (start, end, _), data in zip(ranges, records, strict=True):
                payload = actual[:, start:end].contiguous().view(torch.uint8)
                if payload.numpy().tobytes() != data[19:]:
                    raise ValueError(f"Incorrect loaded bytes at {req.req_id} {start}")
        record(event="verified_load", req=req.req_id, segments=len(ranges))
        return True

    core._inject_raw_layer = checked


class MeasuredConnector(DKVEngineConnectorV1):
    def __init__(self, vllm_config, role, kv_cache_config=None):
        super().__init__(vllm_config, role, kv_cache_config)
        core = self._core
        if role.name == "WORKER" and os.getenv("DKV_BENCH_LOAD_TIMES") == "1":
            trace_load_times(core)
        client = core._v1_meta._manager.connection_pool.get_connection()
        if isinstance(client, MockEtcd3Client):
            raise TypeError("Expected isolated etcd")
        fixed = os.getenv("VLLM_BATCH_INVARIANT") == "1"
        if os.getenv("DKV_BENCH_VERIFY_LOADS") == "1":
            if role.name == "WORKER" and getattr(core, "_pinned_layer_load", False):
                verify_loaded_slots(core)
        elif fixed and role.name == "SCHEDULER":
            compare_with_other_setting(core)
        self._whole_layers = []
        if (role.name == "WORKER" and os.getenv("DKV_KV_LAYOUT") == "flash026"
                and getattr(core, "_pinned_layer_load", False)):
            original = core._inject_raw_layer
            counts = self._whole_layers

            def counted(layer, req, ranges, records, attn):
                ok = original(layer, req, ranges, records, attn)
                if ok:
                    counts.append(req.slot_mapping.numel())
                return ok

            core._inject_raw_layer = counted
        if Path(os.environ["DKV_MEASUREMENT_FILE"]).parent.name in (
            "base",
            "opt",
        ):
            path = Path(inspect.getfile(type(core))).resolve()
            append = core._v1_storage._backend._backend._remote
            record(
                event="version",
                role=role.name,
                path=str(path),
                source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                save=core._async_save_workers,
                load=core._async_load_workers,
                writers=getattr(append, "write_workers", 1),
                batch_publish=getattr(core, "_batch_publish", False),
                cpus=sorted(os.sched_getaffinity(0)),
            )
        record(
            event="init",
            batch_invariant=fixed,
            role=role.name,
            path=core._storage_path,
            compact=getattr(core, "_radix_compact_store_meta", False),
            block=core._block_size,
            chunk=core._radix_chunk_tokens,
            stride=core._radix_store_every_n,
            backend=type(client).__name__,
            module=type(core).__module__,
        )

    def register_kv_caches(self, kv_caches):
        super().register_kv_caches(kv_caches)
        first = next(iter(kv_caches.values()))
        record(
            event="registered",
            layers=len(kv_caches),
            shape=list(first.shape),
            stride=list(first.stride()),
            staging=self._core._save_staging_enabled,
            load_slots=[s.host.nbytes for s in getattr(self._core,"_load_staging_pool",())],
        )

    def wait_for_save(self):
        super().wait_for_save()
        if Path(os.environ["DKV_MEASUREMENT_FILE"]).parent.name in (
            "base",
            "opt",
        ):
            record(event="cache", stats=self._core._v1_storage._backend.cache_stats(),
                   whole_layers=len(self._whole_layers),
                   whole_tokens=sum(self._whole_layers))

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        start = time.perf_counter_ns()
        hit, ready = super().get_num_new_matched_tokens(request, num_computed_tokens)
        record(
            event="match",
            ms=(time.perf_counter_ns() - start) / 1e6,
            req=request.request_id,
            local=num_computed_tokens,
            hit=hit,
        )
        return hit, ready

    def build_connector_meta(self, scheduler_output):
        start = time.perf_counter_ns()
        meta = super().build_connector_meta(scheduler_output)
        ms = (time.perf_counter_ns() - start) / 1e6
        if meta.requests:
            items = [
                [
                    r.req_id,
                    r.is_store,
                    getattr(r, "store_slots_local", False),
                    r.token_ids.numel(),
                    r.slot_mapping.numel(),
                    r.radix_chunk_ranges,
                ]
                for r in meta.requests
            ]
            record(event="meta", ms=ms, items=items)
        return meta
