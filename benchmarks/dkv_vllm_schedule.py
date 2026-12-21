"""Exercise vLLM 0.21 Scheduler.schedule on CPU without a model or worker."""

import json
import logging
import statistics
import time
from importlib.metadata import version
from types import SimpleNamespace as NS

import torch
from vllm import SamplingParams
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec
from vllm.v1.request import Request

from dkv_store_meta import isolated, v1_engine


def make_scheduler(core, budget, concurrency=1):
    # Text only, one KV group. The block pool handles IDs only.
    cfg = NS(
        scheduler_config=NS(
            max_num_seqs=concurrency, max_num_scheduled_tokens=budget,
            max_num_batched_tokens=budget, policy="fcfs", enable_chunked_prefill=True,
            long_prefill_token_threshold=0, scheduler_reserve_full_isl=False,
        ),
        cache_config=NS(num_gpu_blocks=9000, block_size=16, enable_prefix_caching=False),
        lora_config=None, kv_events_config=None, kv_transfer_config=None,
        ec_transfer_config=None, speculative_config=None,
        parallel_config=NS(data_parallel_index=0, pipeline_parallel_size=1,
                           decode_context_parallel_size=1, prefill_context_parallel_size=1),
        observability_config=NS(kv_cache_metrics=False),
        model_config=NS(is_encoder_decoder=False, max_model_len=140000, is_multimodal_model=False),
    )
    spec = FullAttentionSpec(block_size=16, num_kv_heads=8, head_size=128, dtype=torch.bfloat16)
    kv = KVCacheConfig(9000, [], [KVCacheGroupSpec(["model.layers.0.self_attn.attn"], spec)])
    scheduler = Scheduler(cfg, kv, None, 16, mm_registry=NS(supports_multimodal_inputs=lambda *_: False))
    scheduler.connector = core
    return scheduler


def schedule(core, budget, length):
    scheduler = make_scheduler(core, budget)
    req = Request("s", list(range(length + 1)), SamplingParams(max_tokens=1), None)
    scheduler.add_request(req)
    counts, endpoints, scheduled = [], [], []
    elements = 0
    start = time.perf_counter_ns()
    while req.num_computed_tokens < length + 1:
        output = scheduler.schedule()
        assert output.num_scheduled_tokens["s"] > 0
        scheduled.append(output.num_scheduled_tokens["s"])
        items = output.kv_connector_metadata.requests
        counts.append(len(items))
        elements += sum(x.token_ids.numel() for x in items)
        endpoints.extend(core._store_prefix_end(item) for item in items)
    elapsed = (time.perf_counter_ns() - start) / 1e6
    assert endpoints == list(range(2048, length + 1, 2048))
    assert elements == (length if core._radix_compact_store_meta else sum(endpoints))
    core.request_finished(req, [])
    return dict(length=length, budget=budget, compact=core._radix_compact_store_meta,
                scheduled=scheduled, stores=counts, elements=elements), elapsed


def main():
    logging.disable(logging.WARNING)
    assert Scheduler.__module__ == "vllm.v1.core.sched.scheduler"
    assert v1_engine.__file__.endswith("/distributed_kv_manager/engine/v1/v1_engine.py")
    for budget in [1024, 2048, 8192]:
        for compact in [False, True]:
            with isolated(16, 256, 8, compact) as core:
                schedule(core, budget, 8192)
                times = []
                for _ in range(7):
                    result, elapsed = schedule(core, budget, 8192)
                    times.append(elapsed)
                print(json.dumps(dict(result, vllm=version("vllm"),
                                      median_loop_ms=round(statistics.median(times), 4),
                                      samples_ms=[round(t, 4) for t in times])))


if __name__ == "__main__":
    main()
