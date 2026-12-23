"""Optional bitwise NHD <-> DKV transfer, using the slot's existing storage.

The allocator, producer stream and completion event belong to v1_engine.
Never launch an unverified slot address or substitute a different layout.
"""
import ctypes
from functools import lru_cache
from pathlib import Path

import torch


@lru_cache(None)
def _load():
    try:
        f = ctypes.CDLL(str(Path(__file__).with_name("_kv_move.so"))).dkv_move
    except (OSError, AttributeError):
        return None
    ptr = ctypes.c_void_p
    f.argtypes = (ptr, ptr, ptr, ctypes.c_int, ctypes.c_int64, ptr, ctypes.c_int)
    f.restype = ctypes.c_int
    return f


def _supports(layer):
    return (layer.is_cuda and layer.dtype in (torch.bfloat16, torch.float16)
            and layer.ndim == 4 and layer.shape[0] > 0
            and layer.shape[1:] == (4, 16, 256)
            and layer.stride() == (16384, 256, 1024, 1)
            and not layer.data_ptr() % 16
            and torch.cuda.get_device_capability(layer.device) == (8, 0)
            and _load() is not None)


def _move(layer, data, slots, restore):
    # Internal only. Bounds were checked on the CPU map before copying it.
    n = slots.numel()
    if (not 0 < n <= (1 << 17) or slots.ndim != 1 or slots.dtype != torch.int64
            or data.shape != (2, n, 512) or data.dtype != layer.dtype
            or not data.is_contiguous() or not slots.is_contiguous()
            or data.device != layer.device or slots.device != layer.device
            or data.data_ptr() % 16 or slots.data_ptr() % 8):
        return False
    with torch.cuda.device(layer.device):
        stream = torch.cuda.current_stream(layer.device)
        err = _load()(layer.data_ptr(), data.data_ptr(), slots.data_ptr(),
                      n, layer.shape[0]*16, stream.cuda_stream, int(restore))
    if err:
        # Never fall back after a launch. A failure may be asynchronous.
        raise RuntimeError(f"DKV KV transfer launch failed with CUDA status {err}")
    return True


def save(layer, mapping, staging):
    if not _supports(layer):
        return None
    n = mapping.numel()
    if (mapping.device.type != 'cpu' or mapping.ndim != 1
            or mapping.dtype not in (torch.int32, torch.int64)
            or not 0 < n <= min(staging.host_slots.numel(), staging.slots.numel())
            or staging.slots.device != layer.device or staging.device.device != layer.device
            or staging.device.dtype != torch.uint8 or not staging.device.is_contiguous()
            or n*2048 > min(staging.host.nbytes, staging.device.nbytes)):
        return None
    cpu = staging.host_slots[:n]
    cpu.copy_(mapping)
    low, high = torch.aminmax(cpu)
    if int(low) < 0 or int(high) >= 16*layer.shape[0]:
        raise IndexError("KV slot outside page pool")
    idx = staging.slots[:n]
    idx.copy_(cpu, non_blocking=True)
    out = staging.device[:n*2048].view(layer.dtype).view(2, n, 512)
    return out if _move(layer, out, idx, False) else None


def restore_validated(layer, data, indices):
    # _stage_raw_layer and _shared_indices check all CPU indices before
    # the caller issues its one H2D copy on the slot's private stream.
    return _supports(layer) and _move(layer, data, indices, True)
