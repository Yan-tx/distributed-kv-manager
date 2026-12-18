"""vLLM 0.26 FlashAttention, logical [block, head, slot, K|V].

Use the logical dimensions even for a strided NHD allocation. The persistent
DKV representation remains [2, tokens, heads * head_size].
"""
import os
import torch

def enabled():
    return os.getenv("DKV_KV_LAYOUT") == "flash026"

def geometry(layer):
    if layer.ndim != 4 or layer.shape[-1] % 2 or min(layer.shape) <= 0:
        raise ValueError(f"expected packed FlashAttention cache, got {tuple(layer.shape)}")
    pages, heads, size, pair = layer.shape
    return pages, size, heads, pair // 2

def positions(layer, mapping):
    pages, size, _, _ = geometry(layer)
    slots = mapping.flatten().long()
    if slots.device.type == "cpu" and slots.numel():
        if slots.min().item() < 0 or slots.max().item() >= pages * size:
            raise IndexError("KV slot outside page pool")
    slots = slots.to(layer.device, non_blocking=True)
    # Out of range is an error. Do not wrap negative sentinel slots.
    pages_idx = torch.div(slots, size, rounding_mode="floor")
    if slots.is_cuda and mapping.is_cuda:
        torch._assert_async(((slots >= 0) & (slots < pages * size)).all(), "invalid DKV slot")
    return pages_idx, slots.remainder(size)

def gather(layer, mapping):
    _, _, heads, dim = geometry(layer)
    p, s = positions(layer, mapping)
    data = layer[p, :, s, :]
    return data.reshape(p.numel(), heads, 2, dim).permute(2, 0, 1, 3).reshape(2, p.numel(), heads * dim).contiguous()

def inject(layer, data, mapping):
    _, _, heads, dim = geometry(layer)
    n = mapping.numel()
    if data.shape != (2, n, heads * dim) or layer.dtype != data.dtype or layer.device != data.device:
        raise ValueError(f"wrong DKV payload {tuple(data.shape)} for {tuple(layer.shape)}, n={n}")
    p, s = positions(layer, mapping)
    # Write directly into the original view. reshape(layer) could copy NHD.
    layer[p, :, s, :] = data.reshape(2, n, heads, dim).permute(1, 2, 0, 3).reshape(n, heads, 2 * dim)
