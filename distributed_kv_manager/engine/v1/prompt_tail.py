"""One volatile partial KV page and inputs of the last Qwen2 decoder layer.

The key belongs to a single immutable model, in a single synchronous worker.
Only normal token IDs and requests with a native complete-page prefix qualify.
No sampled token, logit, candidate, text or request ID is part of the payload.
"""
from dataclasses import dataclass
from functools import wraps

import torch


@dataclass(frozen=True)
class Target:
    rid: str
    length: int
    count: int
    slot: int
    key: tuple
    native: bool


def plain(request):
    return (request.num_prompt_tokens >= 4096 and request.num_prompt_tokens % 16 != 0
            and not request.num_output_tokens and not request.num_preemptions
            and not request.skip_reading_prefix_cache and request.cache_salt is None
            and request.lora_request is None and not request.mm_features
            and request.prompt_embeds is None and type(request.prompt_token_ids) is list
            and getattr(request, "prompt_is_token_ids", None) is None
            and not getattr(request, "resumable", False)
            and request.num_tokens == request.num_prompt_tokens == len(request.prompt_token_ids)
            and request.sampling_params is not None
            and request.sampling_params.prompt_logprobs is None)


def budget(scheduler):
    # Split only an already-running, solitary last prefill chunk at the
    # full-page boundary. The tiny suffix must run at the same shape as a
    # future native cache hit, including BF16 GEMMs and attention backend.
    cap = scheduler.max_num_scheduled_tokens
    if len(scheduler.running) != 1 or scheduler.waiting or scheduler.skipped_waiting:
        return cap
    request = scheduler.running[0]
    if request.num_output_tokens or not plain(request):
        return cap
    done = request.num_computed_tokens
    left = request.num_prompt_tokens - done
    rows = request.num_prompt_tokens % 16
    if done and done % 16 == 0 and rows < left <= cap:
        return left - rows
    return cap


def plan(request, scheduled, groups, step):
    """Run after the stock scheduler has advanced its computed-token count."""
    n = request.num_prompt_tokens
    start, tail = divmod(n, 16)
    if (not plain(request) or scheduled != tail or request.num_computed_tokens != n
            or len(request.block_hashes) < start or len(groups) != 1
            or len(groups[0]) <= start or step.loads or step.decode):
        return None
    parent = request.block_hashes[start - 1]
    if not isinstance(parent, bytes) or len(parent) != 32:
        return None
    block = groups[0][start]
    # A writable partial page must be private. Only restore into a fresh page.
    if block.is_null or block.ref_cnt != 1 or block.block_hash is not None:
        return None
    key = (n, bytes(parent), tuple(request.prompt_token_ids[-tail:]))
    return Target(request.request_id, n, scheduled, block.block_id, key,
                  block.block_id in step.recycled)


def target(scheduler, output):
    if (len(output.num_scheduled_tokens) != 1 or output.scheduled_spec_decode_tokens
            or output.scheduled_encoder_inputs or output.preempted_req_ids):
        return None
    rid, count = next(iter(output.num_scheduled_tokens.items()))
    r = scheduler.requests.get(rid)
    if (r is None or r.num_output_tokens or r.num_computed_tokens != r.num_prompt_tokens
            or count != r.num_prompt_tokens % 16 or not plain(r)):
        return None
    blocks = scheduler.kv_cache_manager.get_blocks(rid).blocks
    return plan(r, count, blocks, output.kv_connector_metadata)


def valid_batch(batch, job):
    n = job.length
    if (batch.num_reqs != 1 or batch.req_ids[0] != job.rid
            or int(batch.num_computed_tokens_cpu[0]) != n-job.count
            or int(batch.num_tokens_no_spec[0]) != n):
        return False
    table = batch.block_table[0]
    return (table.block_size == 16 and table.num_blocks_per_row[0] > n//16
            and int(table.get_numpy_array()[0, n//16]) == job.slot
            and batch.token_ids_cpu[0, n-n%16:n].tolist() == list(job.key[-1]))


class Tail:
    def __init__(self, runner, lease):
        self.runner, self.lease = runner, lease
        self.rows = None
        self.pending = self.capture = self.saved = self.pair = None
        self.stats = dict(saved=0, hits=0, resets=0, rejected=0, reused_rows=0, bytes=0)
        model = runner.get_model().model
        self.last = model.layers[-1]
        self.norm = model.norm
        inner = self.last.forward

        @wraps(inner)
        def layer(positions, hidden_states, residual):
            if self.capture is not None and residual is not None:
                r = self.capture.length % 16
                # Fused RMSNorm updates the residual in place.
                self.pair = (hidden_states[-r:].clone(), residual[-r:].clone())
            return inner(positions, hidden_states, residual)
        self.last.forward = layer
        model.forward = self.bind(model.forward)

    def clear(self):
        self.pending = self.capture = self.saved = self.pair = None
        if self.rows is not None:
            self.rows.clear()
        self.stats['resets'] += 1
        self.stats['bytes'] = 0

    def bind(self, forward):
        @wraps(forward)
        def run(input_ids, positions, intermediate_tensors=None, inputs_embeds=None, **kwargs):
            job, self.pending = self.pending, None
            if (job is None or kwargs or inputs_embeds is not None or intermediate_tensors is not None
                    or input_ids is None or positions is None or input_ids.shape != (job.count,)
                    or positions.shape != input_ids.shape or self.runner.num_prompt_logprobs
                    or torch.cuda.is_current_stream_capturing()
                    or not valid_batch(self.runner.input_batch, job)):
                if job is not None:
                    self.stats['rejected'] += 1
                return forward(input_ids, positions, intermediate_tensors, inputs_embeds, **kwargs)

            rows = job.length % 16
            pages = self.lease.tiers.device.pages
            # Strided 28-layer view of *only* the valid token rows. Never copy
            # padding, generated continuations, or write into a shared page.
            dest = pages[job.slot, :, :rows*2048]
            if job.native and self.saved is not None and self.saved[0] == job.key:
                _, kv, x, residual = self.saved
                dest.copy_(kv)
                h, res = self.last(positions, x.clone(), residual.clone())
                y, _ = self.norm(h, res)
                self.stats['hits'] += 1
                self.stats['reused_rows'] += rows
                return y

            self.capture = job
            try:
                result = forward(input_ids, positions, intermediate_tensors, inputs_embeds)
                if self.pair is not None:
                    states = (dest.clone(memory_format=torch.contiguous_format), *self.pair)
                    self.saved = (job.key, *states)
                    self.stats['saved'] += 1
                    self.stats['bytes'] = sum(t.nbytes for t in states)
                return result
            finally:
                self.capture = self.pair = None
        return run


def install(runner, lease):
    from vllm.model_executor.models.qwen2 import Qwen2ForCausalLM, Qwen2Model, Qwen2DecoderLayer
    model = runner.get_model()
    cfg = runner.vllm_config
    if (type(model) is not Qwen2ForCausalLM or type(model.model) is not Qwen2Model
            or len(model.model.layers) != 28 or type(model.model.layers[-1]) is not Qwen2DecoderLayer
            or cfg.model_config.runner_type != 'generate' or cfg.parallel_config.world_size != 1
            or not cfg.model_config.enforce_eager or cfg.model_config.quantization is not None
            or cfg.lora_config or runner.enable_prompt_embeds or runner.uses_mrope
            or runner.uses_xdrope_dim or runner.use_async_scheduling or runner.is_pooling_model
            or runner.use_aux_hidden_state_outputs or getattr(model.model, 'aux_hidden_state_layers', ())):
        raise ValueError("unsupported prompt-tail configuration")
    lease.tail = Tail(runner, lease)
    import os
    if os.getenv('DKV_PROMPT_PACK') == '1':
        from .prompt_rows import PromptRows
        lease.tail.rows = PromptRows(runner.input_batch)
