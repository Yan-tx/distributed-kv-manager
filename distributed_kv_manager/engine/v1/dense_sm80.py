"""A100 D128, 7:1 GQA, full BF16 causal attention on this worker's stream."""
import ctypes as ct
import logging
import json
import time
import subprocess
from . import sm80_artifact

import torch


def compatible(q, kv, out):
    """The native routine handles only NHD pages from the checked dense path."""
    if (q.dtype != torch.bfloat16 or not q.is_cuda or not q.device == kv.device == out.device
            or kv.dtype != q.dtype or out.dtype != q.dtype or not out.is_contiguous()
            or q.ndim != 3 or q.shape[1:] != (28, 128) or out.shape != q.shape
            or kv.ndim != 3 or kv.shape[1:] != (4, 256) or not kv.is_contiguous()
            or not 128 <= q.shape[0] <= kv.shape[0] <= 262144
            or q.stride()[1:] != (128, 1) or q.stride(0) not in (3584, 4608)):
        return False
    return (q.data_ptr() | kv.data_ptr() | out.data_ptr()) % 16 == 0


def build(pending=None):
    """Resolve the CPU artifact and bind it only in the owning CUDA process."""
    import flashinfer
    if flashinfer.__version__ != sm80_artifact.VERSION or torch.cuda.get_device_capability() != (8, 0):
        raise RuntimeError('requires FlashInfer 0.6.14 on SM80')
    begin = time.monotonic()
    item = sm80_artifact.prepare() if pending is None else pending.result()
    try:
        lib = ct.CDLL(str(item.path))
        op = lib.prefill
        op.aligned = lib.prefill_aligned
        op.pages = lib.prefill_pages
        op.argtypes = [ct.c_void_p]*3 + [ct.c_uint]*3 + [ct.c_float,ct.c_void_p]
        op.aligned.argtypes = op.argtypes
        op.pages.argtypes = op.argtypes + [ct.c_void_p]
        op.restype = op.aligned.restype = op.pages.restype = ct.c_int
    finally:
        if item.temporary is not None:
            item.temporary.cleanup()
    print('DKV SM80 artifact', json.dumps(dict(status=item.status, key=item.key,
          work_s=item.elapsed, compile_s=item.compile_s, async_start=pending is not None,
          wait_and_load_s=time.monotonic()-begin)), flush=True)
    return op


def initialize(mode, pending=None):
    if mode == 'off':
        return None
    if mode not in ('auto', 'require'):
        raise ValueError('invalid DKV_DENSE_SM80')
    try:
        return build() if pending is None else build(pending)
    except (RuntimeError, OSError, ImportError, subprocess.SubprocessError) as err:
        if mode == 'require':
            raise
        logging.getLogger(__name__).warning('Using FlashInfer batch prefill. %s', err)
        return None


def execute(op, q, kv, out, scale, *, aligned=False):
    if op is None or not compatible(q, kv, out):
        return False
    if aligned and len(kv) % 64 == 0:
        op = op.aligned
    stream = torch.cuda.current_stream(q.device)
    status = op(q.data_ptr(), kv.data_ptr(), out.data_ptr(), len(q), len(kv),
                q.stride(0), scale, stream.cuda_stream)
    # Don't retry or mask an error once a kernel has been submitted.
    if status:
        raise RuntimeError(f'dense_sm80 CUDA error {status}')
    return True

def _execute_checked_pages(op, q, kv, ids, n, out, scale):
    """Use only with the current Prefill.plan mapping, validated for this arena."""
    if (op is None or n % 64 or ids.ndim != 1 or ids.dtype != torch.int32
            or ids.numel() * 16 != n or ids.device != kv.device or not ids.is_contiguous()
            or kv.ndim != 4 or kv.shape[1:] != (16, 4, 256) or not kv.is_contiguous()
            or len(kv) < len(ids) or not compatible(q, kv.view(-1, 4, 256)[:n], out)):
        return False
    status = op.pages(q.data_ptr(), kv.data_ptr(), out.data_ptr(), len(q), n, q.stride(0),
                      scale, torch.cuda.current_stream(q.device).cuda_stream, ids.data_ptr())
    if status:
        raise RuntimeError(f'prefill_pages CUDA error {status}')
    return True
