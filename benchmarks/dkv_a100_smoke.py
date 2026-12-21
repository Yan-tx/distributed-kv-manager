"""Small CUDA checks for the vLLM 0.21 connector. No model, service or persistent cache."""

import argparse
import gc
import hashlib
import json
import logging
import os
import sys
import tempfile
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["DKV_AUTO_INJECT"] = "0"
os.environ["DKV_META_ACCESS_UPDATE_INTERVAL_SEC"] = "0"

from vllm.v1.core.sched.output import CachedRequestData, NewRequestData, SchedulerOutput
from distributed_kv_manager.engine.v1.v1_engine import V1KVEngineImpl
from distributed_kv_manager.metadata import etcd
from distributed_kv_manager.vllm_adapter.dkv_offloading_connector_v1 import (
    DKVOffloadingConnector, KVConnectorRole,
)

MIB = 1 << 20
LIMIT = 512 * MIB
BLOCK = 16
NAMES = [f"model.layers.{i}.self_attn.attn" for i in range(2)]


def check_free():
    free, total = torch.cuda.mem_get_info()
    if free < 8 * 1024 * MIB:
        raise RuntimeError("Less than 8 GiB free, stopping before the next test")
    return free, total


@contextmanager
def engine(root, compact, role):
    cfg = json.loads((ROOT / "config.json").read_text())
    kv = cfg["kv_transfer_config"]
    for key in ("storage_dir", "local_dir", "remote_dir", "dkv_storage_path",
                "ssd_cache_dir", "crail_dir"):
        kv[key] = str(root / key)
    kv.update(etcd_endpoints=[], enable_prefetch=False, radix_meta_prefix="/smoke",
              radix_compact_store_meta=compact, mem_cache_capacity_gb=1)
    path = root / "config.json"
    path.write_text(json.dumps(cfg))
    config = NS(cache_config=NS(block_size=BLOCK),
                kv_transfer_config=NS(config_path=str(path)))
    with (patch.object(etcd, "etcd3", None),
          patch.dict(os.environ, MOCK_ETCD_DB=str(root / "metadata.sqlite"))):
        # The adapter uses a worker singleton. Construct the scheduler separately.
        if role == KVConnectorRole.SCHEDULER:
            api = core = V1KVEngineImpl(config, role)
        else:
            api = DKVOffloadingConnector(config, role)
            core = api._core
        layered = core._v1_storage._backend._backend
        try:
            assert core._storage_path == kv["dkv_storage_path"]
            assert layered._remote.base_dir == kv["remote_dir"]
            assert core._radix_compact_store_meta == compact
            assert core._radix_enable and core._radix_chunked_storage
            assert (core._radix_chunk_tokens, core._radix_store_every_n) == (256, 8)
            assert core._defer_save_commit and core._pinned_cpu_save
            assert core._radix_request_batch_io and not core._async_store_publish
            assert layered._remote._async_writes and layered._remote._layout == "per_layer"
            yield api
        finally:
            for pool in (core._save_executor, core._load_executor, core._stage_executor,
                         layered._async_stage_executor, core._v1_meta._access_update_executor,
                         core._v1_meta._manager.thread_pool):
                if pool is not None:
                    pool.shutdown(wait=True)
            layered._remote.close()
            layered._local.close()
            if api is not core:
                api.shutdown()


def request(name, length, ids, computed=0):
    return NewRequestData(req_id=name, prompt_token_ids=list(range(length + 1)),
                          mm_features=[], sampling_params=None, pooling_params=None,
                          block_ids=(ids,), num_computed_tokens=computed, lora_request=None)


def step(scheduler, req, budget, cached=None):
    output = SchedulerOutput(
        scheduled_new_reqs=[] if cached else [req],
        scheduled_cached_reqs=cached or CachedRequestData.make_empty(),
        num_scheduled_tokens={req.req_id: budget}, total_num_scheduled_tokens=budget,
        scheduled_spec_decode_tokens={}, scheduled_encoder_inputs={},
        num_common_prefix_blocks=[0], finished_req_ids=set(), free_encoder_mm_hashes=[],
    )
    return scheduler.build_connector_meta(output)


def plan_write(scheduler, length, blocks, split):
    initial = 2048 if split else length
    req = request("writer", length, blocks[:initial // BLOCK])
    scheduler.update_state_after_alloc(req, None, 0)
    yield step(scheduler, req, initial)
    if split:
        cached = CachedRequestData(
            req_ids=["writer"], resumed_req_ids=set(), new_token_ids=[], all_token_ids={},
            new_block_ids=[(blocks[initial // BLOCK:],)], num_computed_tokens=[initial],
            num_output_tokens=[0],
        )
        yield step(scheduler, req, length - initial, cached)
        assert not step(scheduler, req, length - initial, cached).requests


def tensors(golden):
    if golden:
        return {name: (torch.arange(2 * 523 * BLOCK, dtype=torch.float32) + i * 100000)
                .view(2, 523, BLOCK, 1) for i, name in enumerate(NAMES)}
    rng = torch.Generator().manual_seed(1218)
    return {name: torch.randint(0, 256, (2, 269, BLOCK, 8, 128),
                                generator=rng, dtype=torch.bfloat16) for name in NAMES}


def attention(layer, blocks):
    # One synthetic query attending to all restored positions of one layer.
    keys, values = layer[:, blocks].reshape(2, -1, 8, 128).transpose(1, 2).unbind()
    query = torch.full((8, 1, 128), 0.125, device=layer.device, dtype=layer.dtype)
    return torch.nn.functional.scaled_dot_product_attention(query, keys, values)


def verify_load(root, compact, layers, blocks, length, expected):
    target = blocks[::-1]
    with engine(root, compact, KVConnectorRole.SCHEDULER) as scheduler:
        req = request("reader", length, target)
        hit, _ = scheduler.get_num_new_matched_tokens(req, 0)
        assert hit == expected, (hit, expected)
        req.num_computed_tokens = hit
        scheduler.update_state_after_alloc(req, None, hit)
        meta = step(scheduler, req, 1)
        load, = meta.requests
        assert not load.is_store and not load.store_slots_local
        assert load.slot_mapping.numel() == hit

    with engine(root, compact, KVConnectorRole.WORKER) as reader:
        dst = {name: torch.full_like(data, -1, device="cuda") for name, data in layers.items()}
        reader.register_kv_caches(dst)
        reader.bind_connector_metadata(meta)
        context = NS(attn_metadata=None, virtual_engine=0,
                     no_compile_layers={k: NS(kv_cache=v) for k, v in dst.items()})
        torch.cuda.synchronize()
        reader.start_load_kv(context)
        for name in dst:
            reader.wait_for_layer_load(name)
        torch.cuda.synchronize()
        for name, src in layers.items():
            reference = torch.full_like(src, -1)
            n = hit // BLOCK
            reference[:, target[:n]] = src[:, blocks[:n]]
            torch.testing.assert_close(dst[name].cpu(), reference, rtol=0, atol=0)
            if src.dtype == torch.bfloat16:
                before = attention(src.cuda(), blocks[:n])
                after = attention(dst[name], target[:n])
                assert torch.isfinite(after).all() and torch.equal(before, after)
        reader.clear_connector_metadata()
    return hit


def save(writer, source, meta):
    writer.bind_connector_metadata(meta)
    for name, data in source.items():
        writer.save_kv_layer(name, data, None)
    writer.wait_for_save()
    writer.clear_connector_metadata()
    torch.cuda.synchronize()


def run_case(root, compact, golden):
    layers = tensors(golden)
    length = 8192 if golden else 4128
    pages = layers[NAMES[0]].shape[1]
    blocks = [(i * 37) % pages for i in range(length // BLOCK)]
    records = []
    stores = []
    elements = 0
    with (engine(root, compact, KVConnectorRole.SCHEDULER) as scheduler,
          engine(root, compact, KVConnectorRole.WORKER) as writer):
        core = writer._core
        append = core._v1_storage._backend._backend._remote
        source = {name: tensor.cuda() for name, tensor in layers.items()}
        writer.register_kv_caches(source)
        assert core._save_staging_enabled and all(s.host.is_pinned() for s in core._save_staging_pool)
        with patch.object(core, "_gather_layer_into_staging",
                          wraps=core._gather_layer_into_staging) as gather:
            for meta in plan_write(scheduler, length, blocks, split=not golden):
                stores.append(len(meta.requests))
                save(writer, source, meta)
                for item in meta.requests:
                    (start, end, digest), = item.radix_chunk_ranges
                    assert item.is_store and item.store_slots_local == compact
                    assert item.token_ids.numel() == item.slot_mapping.numel()
                    assert item.token_ids.numel() == (end - start if compact else end)
                    elements += item.token_ids.numel()
                    state = core._v1_meta.get_frontier_state(item.folder_abs)
                    assert state and state["readiness"] == "FULL_READY"
                    assert state["num_tokens"] == end
                    for name, layer in layers.items():
                        path = f"{digest}/{name}.kvbin"
                        data = append.download(path)
                        assert data is not None
                        picked = layer[:, blocks[start // BLOCK:end // BLOCK]].reshape(2, end-start, -1)
                        assert data == core._serialize_kv_raw(picked)
                        records.append([start, end, path, end, len(data), hashlib.sha256(data).hexdigest()])
            sizes = sorted(call.args[1].numel() for call in gather.call_args_list)
            assert sizes == ([8192, 8192] if golden else [2048, 2048, 2080, 2080]), sizes
        assert not core._write_reserved_tokens
    if golden:
        baseline = json.loads((ROOT / "tests/radix1218_payloads.json").read_text())
        assert records == baseline["256x8"]
    hit = verify_load(root, not compact, layers, blocks, length, length)
    return dict(compact=compact, dtype=str(layers[NAMES[0]].dtype), length=length,
                stores=stores, elements_per_array=elements, gathered_tokens=sizes,
                attention_layers_checked=0 if golden else len(layers),
                matched=hit, payload_bytes=sum(row[4] for row in records),
                records=len(records), sha256=hashlib.sha256(json.dumps(records).encode()).hexdigest())


def resumed_retry(root):
    length = 4096
    layers = tensors(golden=True)
    old, replacement = list(range(128)), list(range(256, 512))
    with (engine(root, True, KVConnectorRole.SCHEDULER) as scheduler,
          engine(root, True, KVConnectorRole.WORKER) as writer):
        req = request("resume", length, old)
        scheduler.update_state_after_alloc(req, None, 0)
        first = step(scheduler, req, 2048)
        assert len(first.requests) == 1
        source = {name: tensor.cuda() for name, tensor in layers.items()}
        writer.register_kv_caches(source)
        save(writer, source, first)

        cached = CachedRequestData(
            req_ids=[req.req_id], resumed_req_ids={req.req_id}, new_token_ids=[],
            all_token_ids={req.req_id: req.prompt_token_ids}, new_block_ids=[(replacement,)],
            num_computed_tokens=[0], num_output_tokens=[0],
        )
        second = step(scheduler, req, length, cached)
        item, = second.requests
        assert item.slot_mapping.tolist() == list(range(384 * BLOCK, 512 * BLOCK))
        append = writer._core._v1_storage._backend._backend._remote
        original = append._append_record_locked
        errors = []

        def fail_one_layer(state, record):
            if NAMES[1] in record.file_path:
                errors.append(record.file_path)
                raise OSError("intentional smoke-test failure on layer 1")
            original(state, record)

        with patch.object(append, "_append_record_locked", fail_one_layer):
            save(writer, source, second)
        assert len(errors) == 1 and append.download(errors[0]) is None
        assert not writer._core._write_reserved_tokens
        assert not writer._core._v1_meta.hash_exists(item.folder_abs)
        with engine(root, False, KVConnectorRole.SCHEDULER) as check:
            after_failure, _ = check.get_num_new_matched_tokens(
                request("check", length, replacement), 0
            )
            assert after_failure == 2048
        # Explicitly resubmit the same metadata. The first segment stays committed.
        save(writer, source, second)
        assert not writer._core._write_reserved_tokens
        assert writer._core._v1_meta.hash_exists(item.folder_abs)
    hit = verify_load(root, False, layers, old + replacement[128:], length, length)
    return dict(case="resumed_retry", injected_errors=len(errors), after_failure=after_failure,
                after_retry=hit, first_slot_after_resume=item.slot_mapping[0].item())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--golden-only", action="store_true")
    args = parser.parse_args()
    logging.disable(logging.INFO)
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    if not torch.cuda.is_available() or "A100" not in torch.cuda.get_device_name():
        raise RuntimeError("Requires an A100")
    free, total = check_free()
    torch.cuda.set_per_process_memory_fraction(LIMIT / total, 0)
    print(json.dumps(dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                          vllm=version("vllm"), free_mib=free // MIB, limit_mib=LIMIT // MIB)),
          flush=True)
    for golden in ([True] if args.golden_only else [True, False]):
        digests = []
        for compact in (False, True):
            gc.collect()
            torch.cuda.empty_cache()
            check_free()
            torch.cuda.reset_peak_memory_stats()
            with tempfile.TemporaryDirectory(prefix="dkv-smoke-") as tmp:
                result = run_case(Path(tmp), compact, golden)
            result.update(peak_allocated_mib=round(torch.cuda.max_memory_allocated() / MIB, 2),
                          peak_reserved_mib=round(torch.cuda.max_memory_reserved() / MIB, 2))
            digests.append(result["sha256"])
            print(json.dumps(result), flush=True)
        assert digests[0] == digests[1]
    if not args.golden_only:
        gc.collect()
        torch.cuda.empty_cache()
        check_free()
        torch.cuda.reset_peak_memory_stats()
        with tempfile.TemporaryDirectory(prefix="dkv-retry-") as tmp:
            retry = resumed_retry(Path(tmp))
        retry.update(peak_allocated_mib=round(torch.cuda.max_memory_allocated() / MIB, 2),
                     peak_reserved_mib=round(torch.cuda.max_memory_reserved() / MIB, 2))
        print(json.dumps(retry), flush=True)
    print(json.dumps({"passed": True}))


if __name__ == "__main__":
    main()
