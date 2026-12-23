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
    # Split only the last axis. Keep the original physical strides and avoid
    # allocating another full layer to interleave K/V in the staging buffer.
    target = layer.unflatten(-1, (2, dim))
    target[p, :, s, :, :] = data.view(2, n, heads, dim).permute(1, 2, 0, 3)


def inject_chunks(layer, chunks, mapping, max_bytes):
    """Coalesce adjacent CPU ranges, keeping the persistent format unchanged.

    The byte budget limits each transfer per worker. Keep the blocking copy
    semantics of the single-range path so staging memory can be reused safely.
    """
    _, _, heads, dim = geometry(layer)
    width = heads * dim
    limit = max_bytes // (2 * width * layer.element_size())
    if limit < 1:
        raise ValueError("transfer budget smaller than one KV token")
    cursor = 0
    for lo, hi, src in chunks:
        if lo != cursor or hi <= lo or src.shape != (2, hi - lo, width):
            raise ValueError("invalid DKV range or payload")
        if src.device.type != "cpu" or src.dtype != layer.dtype:
            raise ValueError("expected same-dtype host KV")
        cursor = hi
    if cursor != mapping.numel():
        raise ValueError("incomplete DKV slot coverage")
    if not cursor:
        return 0

    p, s = positions(layer, mapping)
    capacity = min(limit, cursor)
    buf = torch.empty((2, capacity, width), dtype=layer.dtype, device="cpu",
                      pin_memory=layer.is_cuda)
    base = used = count = 0
    for lo, hi, src in chunks:
        offset = 0
        while offset < hi - lo:
            take = min(capacity - used, hi - lo - offset)
            buf[:, used:used + take].copy_(src[:, offset:offset + take])
            offset += take
            used += take
            if used == capacity or base + used == cursor:
                end = base + used
                data = buf[:, :used].to(layer.device)
                # Index the original view, including non-contiguous NHD.
                kv = data.reshape(2, used, heads, dim).permute(1, 2, 0, 3)
                layer[p[base:end], :, s[base:end], :] = kv.reshape(used, heads, 2 * dim)
                del data, kv
                count += 1
                base, used = end, 0
    return count



def gather_into(layer, mapping, staging):
    """Write directly to a private, preallocated [2, tokens, heads*dim] slot.

    The caller owns this slot through the completion of its output transfer.
    Index the NHD view in logical order, so no intermediate layer allocation
    or contiguous reordering of K and V is needed.
    """
    pages, size, heads, dim = geometry(layer)
    n = mapping.numel()
    nbytes = 2 * n * heads * dim * layer.element_size()
    if (
        not 0 < n <= min(staging.host_slots.numel(), staging.slots.numel())
        or mapping.device.type != "cpu"
        or mapping.ndim != 1
        or mapping.dtype not in (torch.int32, torch.int64)
        or staging.slots.device != layer.device
        or staging.device.device != layer.device
        or nbytes > min(staging.device.nbytes, staging.host.nbytes)
        or not hasattr(torch.ops.aten.index, "Tensor_out")
    ):
        return None
    low, high = torch.aminmax(mapping)
    if int(low) < 0 or int(high) >= pages * size:
        raise IndexError("KV slot outside page pool")
    cpu = staging.host_slots[:n]
    indices = staging.slots[:n]
    cpu.copy_(mapping)
    indices.copy_(cpu, non_blocking=True)
    p = torch.div(indices, size, rounding_mode="floor")
    s = indices.remainder(size)
    out = staging.device[:nbytes].view(layer.dtype).view(2, n, heads, dim)
    target = out.permute(1, 2, 0, 3)
    torch.ops.aten.index.Tensor_out(
        layer.unflatten(-1, (2, dim)), [p, None, s], out=target
    )
    return out.view(2, n, heads * dim)
