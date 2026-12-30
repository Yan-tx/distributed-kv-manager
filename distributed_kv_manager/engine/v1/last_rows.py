"""Compute just the requested final-layer outputs, after the full KV update.

Only for the synchronous vLLM 0.26 Qwen2 generation path. All earlier layers
and the final QKV projection, RoPE, cache write and connector calls are intact.
The rest of this decoder layer and the final RMSNorm operate independently
per row. The runner sees full-size tensors and consumes the sampled row only.
"""
import torch


def trim_for(runner, step, indices, spec):
    """Require the normal one-row sampler, without any other hidden-state users."""
    t = step.total_num_scheduled_tokens
    if (t < 2048 or spec is not None or indices.ndim != 1 or indices.numel() != 1
            or indices.dtype not in (torch.int32, torch.int64)
            or runner.input_batch.num_reqs != 1 or runner.num_prompt_logprobs
            or runner.use_aux_hidden_state_outputs or runner.is_pooling_model
            or runner.use_async_scheduling or step.scheduled_spec_decode_tokens):
        return None
    return t, indices


def selected_rows(candidate, tokens):
    if candidate is None or candidate[0] != tokens or tokens < 2048:
        return 0
    # Check the real sampler index. Round to whole 128-row tiles to preserve
    # FlashInfer's packed GQA query alignment and a dense GEMM tail.
    if candidate[1].item() != tokens - 1:
        return 0
    return ((tokens - 128) // 128) * 128


class LastRows:
    def __init__(self, runner, layer, *, overlap=False):
        self.candidate = self.pending = None
        self.pending_event = self.event = None
        self.impl = layer.self_attn.attn.impl
        self.cut = 0
        prepare = runner._prepare_inputs

        def prepare_step(step, *args, **kwargs):
            self.pending = self.pending_event = None
            indices, spec = prepare(step, *args, **kwargs)
            self.pending = trim_for(runner, step, indices, spec)
            if (overlap and self.pending is not None and indices.is_cuda
                    and not torch.cuda.is_current_stream_capturing()):
                # Read the real index after its producer on the same stream.
                # It need only be ready when the last attention layer starts.
                dst = torch.empty_like(indices, device="cpu", pin_memory=True)
                dst.copy_(indices, non_blocking=True)
                event = torch.cuda.Event()
                event.record(torch.cuda.current_stream(indices.device))
                self.pending = self.pending[0], dst
                self.pending_event = event
            return indices, spec

        runner._prepare_inputs = prepare_step
        proj = layer.self_attn.o_proj
        proj.forward = self._project(proj.forward, True)
        layer.mlp.forward = self._project(layer.mlp.forward, False)

    def begin(self):
        self.candidate, self.pending = self.pending, None
        self.event, self.pending_event = self.pending_event, None
        self.cut = 0

    def select(self, tokens, stats):
        if self.event is not None:
            stats['index_copies'] += 1
            if not self.event.query():
                stats['index_waits'] += 1
                self.event.synchronize()
        return selected_rows(self.candidate, tokens)

    def end(self):
        self.candidate = self.event = None
        self.cut = 0

    def _project(self, original, with_bias):
        def apply(x, *a, **kw):
            if not self.cut:
                return original(x, *a, **kw)
            if x.ndim != 2 or x.shape[0] != self.candidate[0]:
                raise RuntimeError("inconsistent final layer extent")
            value = original(x[self.cut:], *a, **kw)
            rows, bias = value if with_bias else (value, None)
            out = torch.empty_like(x)
            out[:self.cut].zero_()
            out[self.cut:].copy_(rows)
            return (out, bias) if with_bias else out
        return apply


def install(runner, cfg, layers, *, overlap=False):
    from vllm.model_executor.models.qwen2 import Qwen2ForCausalLM, Qwen2DecoderLayer
    model = runner.get_model()
    if (type(model) is not Qwen2ForCausalLM or cfg.model_config.runner_type != "generate"
            or cfg.parallel_config.world_size != 1 or not cfg.model_config.enforce_eager
            or cfg.lora_config or cfg.model_config.quantization is not None
            or getattr(runner, 'use_aux_hidden_state_outputs', True)
            or getattr(model.model, 'aux_hidden_state_layers', ())):
        return None
    stack = model.model.layers
    if (len(stack) != 28 or type(stack[-1]) is not Qwen2DecoderLayer
            or stack[-1].self_attn.attn.impl not in layers):
        return None
    return LastRows(runner, stack[-1], overlap=overlap)
