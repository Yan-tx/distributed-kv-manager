"""Isolated CPU measurements of V1 build_connector_meta. No vLLM service required."""

import argparse
import json
import logging
import os
import pickle
import statistics
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [os.getenv("DKV_BENCH_SOURCE", str(ROOT)), str(ROOT / "tests")]
os.environ["DKV_AUTO_INJECT"] = "0"
os.environ["DKV_META_ACCESS_UPDATE_INTERVAL_SEC"] = "0"

from test_v1_scheduler_fastpath import _install_vllm_stubs


class Stubs:
    setitem = staticmethod(dict.__setitem__)


if "vllm.v1.core.sched.output" not in sys.modules:
    _install_vllm_stubs(Stubs())
from distributed_kv_manager.engine.v1 import v1_engine
from distributed_kv_manager.metadata import etcd
from distributed_kv_manager.metadata.mock_etcd import MockEtcd3Client


@contextmanager
def isolated(block, chunk, stride, compact):
    with tempfile.TemporaryDirectory(prefix="dkv-store-") as tmp:
        config = json.loads((ROOT / "config.json").read_text())
        kv = config["kv_transfer_config"]
        for key in ("storage_dir", "local_dir", "remote_dir", "dkv_storage_path",
                    "ssd_cache_dir", "crail_dir"):
            kv[key] = str(Path(tmp) / key)
        kv.update(etcd_endpoints=[], enable_prefetch=False, radix_chunk_strategy="fixed",
                  radix_store_intermediate=True, radix_chunked_storage=True,
                  radix_chunk_tokens=chunk, radix_chunk_min_tokens=chunk,
                  radix_chunk_max_tokens=chunk, radix_store_every_n_chunks=stride,
                  radix_meta_prefix="/benchmark", radix_compact_store_meta=compact)
        path = Path(tmp) / "config.json"
        path.write_text(json.dumps(config))
        cfg = NS(cache_config=NS(block_size=block),
                 kv_transfer_config=NS(config_path=str(path)))
        client = MockEtcd3Client(store={})
        with patch.object(etcd, "etcd3", None), patch.object(etcd, "MockEtcd3Client", lambda: client):
            core = v1_engine.V1KVEngineImpl(cfg, v1_engine.KVConnectorRole.SCHEDULER)
            try:
                assert core._v1_meta is not None
                assert core._block_size == block
                assert core._radix_chunk_tokens == chunk and core._radix_store_every_n == stride
                assert getattr(core, "_radix_compact_store_meta", False) == compact
                yield core
            finally:
                layered = core._v1_storage._backend._backend
                for pool in (core._save_executor, core._load_executor, core._stage_executor,
                             layered._async_stage_executor, core._v1_meta._access_update_executor,
                             core._v1_meta._manager.thread_pool):
                    if pool is not None:
                        pool.shutdown(wait=True)
                layered._remote.close()
                layered._local.close()


def footprint(requests, attr):
    tensors = [getattr(item, attr) for item in requests]
    allocations = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes() for t in tensors}
    return sum(t.numel() for t in tensors), sum(allocations.values())


def measure(core, length, step, scenario, trace):
    block = core._block_size
    tokens = list(range(length + 1))
    if scenario == "fork":
        tokens[4608:] = [900000] * (len(tokens) - 4608)
    blocks = list(range(0, 2 * (length // block), 2))
    req = NS(req_id="sample", prompt_token_ids=tokens, block_ids=blocks[:step // block])
    # Simulate the allocation callback. The build call still runs its own
    # matcher, so these timings include matching and LOAD construction.
    core.update_state_after_alloc(req, None, 0)
    if scenario != "cold":
        core._requests_need_load[req.req_id] = req
    rows = []
    for done in range(0, length, step):
        end = min(length, done + step)
        if done == 0:
            output = NS(scheduled_new_reqs=[req])
        else:
            cached = NS(req_ids=["sample"], num_computed_tokens=[done],
                        new_block_ids=[blocks[done // block:end // block]])
            output = NS(scheduled_cached_reqs=cached)
        output.num_scheduled_tokens = {"sample": end - done}
        start = time.perf_counter_ns()
        meta = core.build_connector_meta(output)
        elapsed = (time.perf_counter_ns() - start) / 1e6
        stores = [item for item in meta.requests if item.is_store]
        count, token_bytes = footprint(stores, "token_ids")
        slots, slot_bytes = footprint(stores, "slot_mapping")
        row = dict(step_end=end, stores=len(stores), loads=len(meta.requests) - len(stores),
                   token_elements=count, slot_elements=slots,
                   token_bytes=token_bytes, slot_bytes=slot_bytes, build_ms=elapsed)
        if trace:
            row["pickle_bytes"] = len(pickle.dumps(meta, protocol=5))
            row["ranges"] = [item.radix_chunk_ranges[0][:2] for item in stores]
        rows.append(row)
    core.request_finished(req, blocks)
    return rows


def probes(core, length, scenario):
    """Instrument a separate invocation so wraps do not alter the timed path."""
    client = core._v1_meta._manager.connection_pool.get_connection()
    manager = core._v1_meta._manager
    tokens = list(range(length))
    if scenario == "fork":
        tokens[4608:] = [900000] * (length - 4608)
    with (patch.object(client, "get", wraps=client.get) as get,
          patch.object(manager, "get_metadata_batch", wraps=manager.get_metadata_batch) as mb,
          patch.object(manager, "get_raw_batch", wraps=manager.get_raw_batch) as rb,
          patch.object(manager, "get_metadata", wraps=manager.get_metadata) as m,
          patch.object(manager, "get_raw", wraps=manager.get_raw) as r):
        match = core._radix_match_prefix(tokens, [])
        rounds = sum(bool(call.args[0]) for fn in (mb, rb) for call in fn.call_args_list)
        return dict(matched=match.matched_tokens,
                    logical_checkpoints=len(core._radix_checkpoint_indices(len(match.chunk_ends))),
                    mock_gets=get.call_count, manager_rounds=rounds + m.call_count + r.call_count)


def run(args, length, compact):
    step = args.step or length
    with isolated(args.block_size, args.chunk, args.stride, compact) as core:
        if args.scenario != "cold":
            ends, hashes = core._radix_build_chain(list(range(length)), [])
            for i in core._radix_checkpoint_indices(len(ends)):
                core._v1_meta.mark_hash_stored(os.path.join(core._storage_path, hashes[i]), ends[i], 1)
        # Publishing also warms the writer's hash cache. Reset only the
        # isolated in-memory test client to simulate a newly started reader.
        core._v1_meta._hash_exists_cache.clear()
        probe = probes(core, length, args.scenario)
        probe["warm"] = probes(core, length, args.scenario)
        samples = [measure(core, length, step, args.scenario, False) for _ in range(args.repeat)]
        rows = measure(core, length, step, args.scenario, True)
        for i, row in enumerate(rows):
            row["build_ms"] = round(statistics.median(s[i]["build_ms"] for s in samples), 4)
            expected = sum(right - (left if compact else 0) for left, right in row["ranges"])
            assert row["token_elements"] == row["slot_elements"] == expected
        return dict(scenario=args.scenario, effective_tokens=length, block_size=args.block_size,
                    chunk=args.chunk, stride=args.stride, compact=compact, repeat=args.repeat,
                    match_probe=probe, steps=rows,
                    median_total_build_ms=round(statistics.median(
                        sum(row["build_ms"] for row in sample) for sample in samples), 4))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lengths", type=int, nargs="+", default=[8192, 32768, 131072])
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--chunk", type=int, default=256)
    parser.add_argument("--stride", type=int, default=8)
    parser.add_argument("--step", type=int)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--scenario", choices=["cold", "full", "fork"], default="cold")
    parser.add_argument("--compare", action="store_true")
    args = parser.parse_args()
    if (min(args.block_size, args.stride, args.chunk, args.repeat) <= 0
            or args.chunk % args.block_size
            or any(n <= 0 or n % args.block_size for n in args.lengths)
            or (args.step is not None and (args.step <= 0 or args.step % args.block_size))):
        parser.error("positive sizes required, lengths, step and chunk must be block aligned")
    if args.scenario != "cold" and args.step:
        parser.error("multi-step simulation supports cold requests only")
    if args.scenario == "fork" and any(n <= 4608 for n in args.lengths):
        parser.error("fork requires more than 4608 effective tokens")
    logging.disable(logging.WARNING)
    print(f"V1 engine {v1_engine.__file__}", file=sys.stderr)
    for length in args.lengths:
        for compact in ([False, True] if args.compare else [False]):
            print(json.dumps(run(args, length, compact)), flush=True)


if __name__ == "__main__":
    main()
