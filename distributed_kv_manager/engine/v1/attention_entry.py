"""A CUDA event can precede attention only when the KV update is a separate op."""
import torch


def flash_backend():
    try:
        import vllm
        if vllm.__version__ == '0.26.0':
            from vllm.v1.attention.backends.flash_attn import FlashAttentionBackend
            return FlashAttentionBackend
    except ImportError:
        pass
    return None


def sources(context, backend, expected):
    # vLLM 0.26.0 (eager) calls wait_for_layer_load after unified_kv_cache_update
    # but before the read-only FlashAttention op. Reject other dispatch paths.
    layers = getattr(context, 'no_compile_layers', None)
    slots = getattr(context, 'slot_mapping', None)
    if (backend is None or not expected or not isinstance(layers, dict)
            or not isinstance(slots, dict)
            or getattr(backend, 'forward_includes_kv_cache_update', None) is not False):
        return {}
    result = {}
    for name in expected:
        layer = layers.get(name)
        kv = getattr(layer, 'kv_cache', None)
        if (getattr(layer, 'attn_backend', None) is not backend
                or getattr(layer, 'kv_sharing_target_layer_name', False) is not None
                or slots.get(name) is None or not isinstance(kv, torch.Tensor)
                or not kv.is_cuda):
            return {}
        result[name] = kv
    return result
