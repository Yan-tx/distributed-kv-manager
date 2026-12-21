"""Time real vLLM CPU prefill scheduling on the GPU suite's cold inputs, without workers."""

import hashlib
import json
import logging
import os
import sys
import time
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path

source = Path(sys.argv[1]).resolve()
compact = bool(int(sys.argv[2]))
os.environ["DKV_BENCH_SOURCE"] = str(source)
sys.path.insert(1, str(Path(__file__).resolve().parents[1]))
# Import real vLLM before the CPU fixture can install its lightweight stubs.
# isort: off
import dkv_vllm_schedule as bench
import dkv_store_meta as meta
# isort: on

logging.disable(logging.WARNING)
meta.ROOT = source
engine = Path(meta.v1_engine.__file__).resolve()
assert engine.is_relative_to(source)
digest = hashlib.sha256(engine.read_bytes()).hexdigest()
inputs = json.loads(Path(sys.argv[3]).read_text())
budget = 16384


def schedule(core, batch):
    scheduler = bench.make_scheduler(core, budget, concurrency=16)
    requests = []
    stores = defaultdict(list)
    for row in batch:
        assert len(row["source"]) == 8193
        req = bench.Request(
            str(row["idx"]), row["source"], bench.SamplingParams(max_tokens=8), None
        )
        scheduler.add_request(req)
        requests.append(req)
    start = time.perf_counter_ns()
    outputs = []
    while any(r.num_computed_tokens < 8193 for r in requests):
        out = scheduler.schedule()
        assert 0 < sum(out.num_scheduled_tokens.values()) <= budget
        outputs.append(out)
    ms = (time.perf_counter_ns() - start) / 1e6
    for out in outputs:
        for item in out.kv_connector_metadata.requests:
            assert item.is_store
            ((begin, end, token_hash),) = item.radix_chunk_ranges
            assert item.token_ids.numel() == (2048 if compact else end)
            assert item.slot_mapping.numel() == item.token_ids.numel()
            stores[item.req_id].append((begin, end, token_hash))
    for req in requests:
        assert req.num_computed_tokens == 8193
        assert [(a, b) for a, b, _ in stores[req.request_id]] == [
            (i, i + 2048) for i in range(0, 8192, 2048)
        ]
        core.request_finished(req, [])
    return {
        "ms": round(ms, 5),
        "steps": [sum(o.num_scheduled_tokens.values()) for o in outputs],
        "ranges_sha256": hashlib.sha256(
            json.dumps(stores, sort_keys=True).encode()
        ).hexdigest(),
    }


with bench.isolated(16, 256, 8, compact) as core:
    for seed in [-1, 0, 1, 2]:
        order = [16, 8, 4] if seed == 1 else [4, 8, 16]
        for c in order:
            batch = [
                x for x in inputs if x["label"] == f"c{c}" and x["r"] == max(0, seed)
            ]
            assert len(batch) == c
            result = schedule(core, batch)
            if seed >= 0:
                print(
                    json.dumps(
                        {
                            "c": c,
                            "round": seed,
                            "compact": compact,
                            "vllm": version("vllm"),
                            "engine_sha256": digest,
                            **result,
                        }
                    ),
                    flush=True,
                )
