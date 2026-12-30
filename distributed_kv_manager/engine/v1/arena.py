"""An exclusive, backend-lifetime GPU KV allocation for sequential vLLM engines.

The backing allocation replaces all vLLM KV tensors. Only the serving process
maps it. A separate owner holds no model and never writes after initialisation.
The private directory is discarded along with the backend on every restart.
"""
import contextlib
import ctypes as C
import fcntl
import json
import os
from pathlib import Path
import select
import subprocess
import sys
import tempfile
import time


def atomic(path, data):
    tmp = path.with_suffix('.part')
    tmp.write_text(json.dumps(data, separators=(',', ':')))
    tmp.replace(path)


def runtime():
    for name in ('libcudart.so.13', 'libcudart.so.12', 'libcudart.so'):
        try:
            dll = C.CDLL(name)
            break
        except OSError:
            pass
    else:
        raise RuntimeError('CUDA runtime not found')
    def call(name, *args):
        error = getattr(dll, name)(*args)
        if error:
            raise RuntimeError(f'{name} failed, CUDA status {error}')
    return call


class Handle(C.Structure):
    _fields_ = [('opaque', C.c_ubyte * 64)]


def serve(root, limit):
    # No import of torch or vLLM in the owner. No network endpoint.
    plan = root/'layout'
    while not plan.exists():
        if select.select([sys.stdin], [], [], .02)[0]:
            return
    layout = json.loads(plan.read_bytes())
    size = layout['size']
    if type(size) is not int or not 0 < size <= limit:
        raise ValueError('KV pool exceeds the requested capacity')
    call = runtime()
    call('cudaSetDevice', 0)
    base = C.c_void_p()
    call('cudaMalloc', C.byref(base), C.c_size_t(size))
    try:
        call('cudaMemset', base, 0, C.c_size_t(size))
        call('cudaDeviceSynchronize')
        handle = Handle()
        call('cudaIpcGetMemHandle', C.byref(handle), base)
        atomic(root/'ready', dict(ipc=bytes(handle).hex(), pid=os.getpid()))
        print('KV owner allocated', size, flush=True)
        sys.stdin.buffer.read(1)
    finally:
        call('cudaFree', base)


@contextlib.contextmanager
def owner(limit, output):
    with tempfile.TemporaryDirectory(prefix='dkv-gpu-', dir='/dev/shm') as d:
        with open(output, 'xb') as log:
            child = subprocess.Popen([sys.executable, '-B', __file__, d, str(limit)],
                                     stdin=subprocess.PIPE, stdout=log, stderr=log)
            try:
                yield d
            finally:
                child.stdin.close()
                try:
                    status = child.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    child.terminate()
                    child.wait()
                    raise
                if status:
                    raise RuntimeError('GPU arena owner failed, see ' + str(output))


class CudaView:
    def __init__(self, addr, size):
        self.__cuda_array_interface__ = {
            'data': (addr, False), 'shape': (size,), 'typestr': '|i1',
            'strides': None, 'version': 3, 'stream': None
        }


class Lease:
    """One exclusive writer. Never consume a snapshot twice after a crash."""
    def __init__(self, directory):
        self.root = Path(directory)
        st = self.root.stat()
        if st.st_uid != os.getuid() or st.st_mode & 0o077:
            raise ValueError('private backend session required')
        self.lock = (self.root/'writer').open('a')
        fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.snapshot = self.root/'resident'
        self.previous = {}
        self.base = C.c_void_p()
        self.ptrs = {}
        self.saved = False
        self.decode = False
        self.eligible = self.captures = self.replays = self.checked = 0

    def allocate(self, config, identity):
        import torch
        if self.base.value or torch.cuda.current_device() != 0:
            raise ValueError('one CUDA device and a single allocation required')
        sizes = {}
        for t in config.kv_cache_tensors:
            if t.block_stride or len(t.shared_by) != 1 or t.size != config.num_blocks * 32768:
                raise ValueError('unsupported layered KV layout')
            sizes[t.shared_by[0]] = int(t.size)
        if len(sizes) != 28 or len(config.kv_cache_tensors) != 28:
            raise ValueError('expected 28 independent NHD layers')
        layout = dict(size=sum(sizes.values()), layers=sizes, identity=identity)
        path = self.root/'layout'
        if not path.exists():
            atomic(path, layout)
        if json.loads(path.read_bytes()) != layout:
            raise ValueError('backend model identity or geometry changed')
        ready = self.root/'ready'
        until = time.monotonic() + 40
        while not ready.exists():
            if time.monotonic() > until:
                raise TimeoutError('CUDA owner not ready')
            time.sleep(.02)
        state = json.loads(ready.read_bytes())
        os.kill(state['pid'], 0)
        if self.snapshot.exists():
            self.previous = json.loads(self.snapshot.read_bytes())
            self.snapshot.unlink()
        ipc = Handle.from_buffer_copy(bytes.fromhex(state['ipc']))
        runtime()('cudaIpcOpenMemHandle', C.byref(self.base), ipc, 1)
        addr = self.base.value
        result = {}
        for name, size in sorted(sizes.items()):
            self.ptrs[name] = addr
            tensor = torch.as_tensor(CudaView(addr, size), device='cuda:0')
            if tensor.data_ptr() != addr or tensor.nbytes != size or tensor.dtype != torch.int8:
                raise ValueError('CUDA import copied or converted KV')
            result[name] = tensor
            addr += size
        print('DKV GPU pool', layout['size'], 'inherited records', len(self.previous.get('pages', self.previous)), flush=True)
        return result

    def commit(self, index):
        import torch
        torch.cuda.synchronize()
        atomic(self.snapshot, index)
        self.saved = True
        print('DKV clean GPU handoff', len(index.get('pages', index)), flush=True)

    def release(self):
        if self.base.value:
            runtime()('cudaIpcCloseMemHandle', self.base)
            self.base.value = None
        self.lock.close()


if __name__ == '__main__':
    serve(Path(sys.argv[1]), int(sys.argv[2]))
