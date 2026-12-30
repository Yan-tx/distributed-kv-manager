"""Reuse full immutable prefix pages from an immediately preceding forward.

A page number is never an ownership token. The scheduler authorizes only a
resident request still scheduled for decode in the *current* step. The worker
independently compares the previous load and the actual physical mapping.
"""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Source:
    req_id: str
    pages: tuple[int, ...]


def supported(config, *, direct=False, context_draft=False):
    from .continuation import supported as can_verify
    sched = getattr(config, "scheduler_config", None)
    cache = getattr(config, "cache_config", None)
    parallel = getattr(config, "parallel_config", None)
    model = getattr(config, "model_config", None)
    get_window = getattr(model, "get_sliding_window", None)
    return (
        (not callable(get_window) or get_window() is None)
        and getattr(sched, "async_scheduling", None) is False
        and getattr(cache, "enable_prefix_caching", None) is direct
        and getattr(parallel, "world_size", None) == 1
        and getattr(model, "sliding_window", None) is None
        and not getattr(getattr(model, "hf_config", None), "use_sliding_window", False)
        and not getattr(model, "is_encoder_decoder", False)
        and not getattr(config, "lora_config", None)
        and (not getattr(config, "speculative_config", None)
             or (context_draft and direct and can_verify(config.speculative_config)))
    )


def key(req, block):
    spans = req.radix_chunk_ranges
    if (
        req.is_store
        or not spans
        or req.mm_hashes
        or not req.folder_abs
        or req.token_ids.device.type != "cpu"
        or req.token_ids.ndim != 1
    ):
        return None
    end = 0
    for lo, hi, name in spans:
        if lo != end or hi <= lo or hi % block or not name:
            return None
        end = hi
    if end != req.token_ids.numel() or end != req.slot_mapping.numel():
        return None
    return req.folder_abs, tuple(map(tuple, spans))


def pages(req, block):
    mapping = req.slot_mapping
    if (
        not mapping.numel()
        or mapping.ndim != 1
        or mapping.numel() % block
        or mapping.device.type != "cpu"
        or mapping.dtype not in (torch.long, torch.int)
    ):
        return ()
    matrix = mapping.reshape(-1, block)
    starts = matrix[:, 0].long()
    if (
        int(starts.min()) < 0
        or starts.remainder(block).any()
        or not torch.equal(matrix, starts[:, None] + torch.arange(block))
    ):
        return ()
    ids = tuple((starts // block).tolist())
    return ids if len(ids) == len(set(ids)) else ()


def authorize(previous, loads, scheduled, block_ids, block):
    """Attach a source only when both scheduler steps agree about ownership."""
    if not previous or not loads:
        return
    # The last prefix folder must agree for complete matches. Avoid walking
    # page tables and segment descriptors when documents are unrelated.
    prior_folders = {r.folder_abs for r in previous.values() if r.folder_abs}
    if not any(r.folder_abs in prior_folders for r in loads):
        return
    cached = getattr(scheduled, "scheduled_cached_reqs", None)
    ids = getattr(cached, "req_ids", ())
    computed = getattr(cached, "num_computed_tokens", ())
    outputs = getattr(cached, "num_output_tokens", ())
    if not ids or len(ids) != len(computed) or len(ids) != len(outputs):
        return
    blocked = set(getattr(cached, "resumed_req_ids", ()) or ())
    resumed = getattr(cached, "resumed_from_preemption", ()) or ()
    blocked.update(rid for rid, flag in zip(ids, resumed) if flag)
    blocked.update(getattr(scheduled, "finished_req_ids", ()) or ())
    blocked.update(getattr(scheduled, "preempted_req_ids", ()) or ())
    blocked.update(getattr(scheduled, "scheduled_spec_decode_tokens", ()) or ())
    blocked.update(req.req_id for req in loads)
    zeroed = set(getattr(scheduled, "new_block_ids_to_zero", ()) or ())
    budget = getattr(scheduled, "num_scheduled_tokens", {})
    candidates = {}
    for rid, done, generated in zip(ids, computed, outputs, strict=True):
        prior = previous.get(rid)
        if (
            prior is None
            or rid in blocked
            or budget.get(rid) != 1
            or generated < 1
            or done < prior.token_ids.numel()
        ):
            continue
        signature = key(prior, block)
        if signature is not None:
            candidates[signature] = prior
    if not candidates:
        return
    for req in loads:
        src = candidates.get(key(req, block))
        if src is None or not torch.equal(src.token_ids, req.token_ids):
            continue
        src_pages = pages(src, block)
        table = block_ids.get(src.req_id, ())
        if (
            not src_pages
            or tuple(table[: len(src_pages)]) != src_pages
            or not zeroed.isdisjoint(src_pages)
        ):
            continue
        req.live_source = Source(src.req_id, src_pages)


def plan(previous, requests, block, limit):
    """Build one source and disjoint destinations. Reject an entire unsafe plan."""
    if not previous or not any(r.live_source for r in requests):
        return []
    taken = set()
    grouped = {}
    for r in requests:
        dst = pages(r, block)
        if not dst or max(dst) >= limit or not taken.isdisjoint(dst):
            return []
        taken.update(dst)
        source = r.live_source
        if source is None:
            continue
        src = previous.get(source.req_id)
        if (
            src is None
            or source.req_id == r.req_id
            or not source.pages
            or max(source.pages) >= limit
            or key(src, block) is None
            or key(src, block) != key(r, block)
            or not torch.equal(src.token_ids, r.token_ids)
            or pages(src, block) != source.pages
        ):
            return []
        grouped.setdefault(source, []).append((r, dst))
    if any(not taken.isdisjoint(s.pages) for s in grouped):
        return []
    return [(src, tuple(rows)) for src, rows in grouped.items()]


def physical_view(layer, block):
    """Each 0.26 NHD/HND page is dense, even if its logical axes are transposed."""
    if layer.ndim != 4 or layer.shape[2] != block:
        return None
    for view in (layer, layer.transpose(1, 2)):
        if view.is_contiguous():
            return view.view(view.shape[0], -1)
    return None


def copy_pages(flat, page_ids, scratch):
    # Work only on complete blocks. scratch is exclusively owned until the
    # stream event recorded by the caller completes.
    torch.index_select(flat, 0, page_ids[0], out=scratch)
    for dst in page_ids[1:]:
        flat.index_copy_(0, dst, scratch)
