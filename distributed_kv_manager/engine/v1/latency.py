"""Local scheduling hints. No effect on cache eligibility or page ownership."""
from __future__ import annotations

import math
import time

from . import live_prefix


def deadline_ns(request, target_ms):
    """vLLM's arrival_time uses epoch seconds. Convert once on this host."""
    now = time.monotonic_ns()
    arrival = getattr(request, "arrival_time", None)
    age = 0
    if isinstance(arrival, (int, float)) and math.isfinite(arrival):
        delta = time.time() - arrival
        if 0 < delta < 86400:
            age = round(delta * 1e9)
    return now - age + target_ms * 1_000_000


def pure_decode(output, complete):
    """Positive proof of a decode-only batch. Unknown layouts must join."""
    cached = getattr(output, "scheduled_cached_reqs", None)
    scheduled = getattr(output, "num_scheduled_tokens", None)
    ids = getattr(cached, "req_ids", None)
    generated = getattr(cached, "num_output_tokens", None)
    if (not scheduled or not ids or generated is None or len(ids) != len(generated)
            or getattr(output, "scheduled_new_reqs", None)
            or getattr(output, "scheduled_spec_decode_tokens", None)
            or getattr(output, "preempted_req_ids", None)
            or getattr(cached, "resumed_req_ids", None)
            or any(getattr(cached, "resumed_from_preemption", None) or ())
            or set(scheduled) != set(ids)):
        return False
    return all(scheduled[k] == 1 and n > 0 and complete(k)
               for k, n in zip(ids, generated))


def order(jobs, deadlines, sample_hits, layers, token_bytes, block):
    """Least slack within one attention layer. Never reorder overlapping pages.

    A shared job is charged one transfer and inherits its earliest deadline.
    Bandwidth estimates model CPU and PCIe as a pipeline. Cache samples are
    advisory and never substitute for the real generation-checked reads.
    """
    if not deadlines or len(jobs) < 2:
        return jobs
    owned = set()
    ranked = []
    for job in jobs:
        req, preload = job
        group = req if isinstance(req, tuple) else (req,)
        if preload is not None or not group or not group[0].radix_chunk_ranges:
            return jobs
        for r in group:
            if r.req_id not in deadlines:
                return jobs
            pages = live_prefix.pages(r, block)
            if not pages or not owned.isdisjoint(pages):
                return jobs
            owned.update(pages)
        due = min(deadlines[r.req_id] for r in group)
        hit = sample_hits(group[0])
        size = group[0].slot_mapping.numel() * layers * token_bytes
        # Conservative estimates in bytes/ns. These only affect queue order.
        service_ns = size * max(1 / 22, hit / 18 + (1 - hit) / 4)
        ranked.append((due - service_ns, job))
    return [j for _, j in sorted(ranked, key=lambda x: x[0])]
