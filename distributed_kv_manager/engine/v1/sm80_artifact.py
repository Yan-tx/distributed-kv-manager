"""Build and reuse an SM80 prefill library. This module never imports CUDA or torch.

Only executable code is cached. Keys, prompts, requests and GPU state do not
cross process boundaries. Concurrent workers wait for one atomic publication.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import platform
import stat
import subprocess
import tempfile
import time

VERSION = "0.6.14"
FLAGS = ("-std=c++17", "-O3", "-arch=sm_80", "--use_fast_math",
         "--expt-relaxed-constexpr", "--shared", "--cudart=shared", "-Xcompiler=-fPIC")
SOURCE = Path(__file__).with_name("dense_sm80.cu")


def cache_root():
    explicit = os.getenv('DKV_SM80_CACHE_DIR')
    if explicit:
        return Path(explicit).expanduser()
    base = os.getenv('FLASHINFER_WORKSPACE_BASE')
    cache = Path(base) / '.cache' if base else Path(os.getenv('XDG_CACHE_HOME', Path.home()/'.cache'))
    return cache / 'dkv-sm80'


def _private(root):
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    st = root.lstat()
    if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid() or st.st_mode & 0o022:
        raise PermissionError(f'expected an owner-controlled build directory: {root}')


def _digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fingerprint(root, compiler, source=SOURCE, flags=FLAGS):
    # Include the exact local template headers, even for locally patched wheels.
    h = hashlib.sha256(json.dumps(
        ['dkv-sm80-abi1', VERSION, platform.machine(), compiler, flags, _digest(source),
         os.getenv('NVCC_PREPEND_FLAGS'), os.getenv('NVCC_APPEND_FLAGS')],
        separators=(',', ':')).encode())
    for subtree in ('include/flashinfer', 'cccl/libcudacxx/include'):
        base = root/subtree
        if not base.is_dir():
            raise RuntimeError(f'missing FlashInfer headers under {base}')
        for path in sorted(base.rglob('*')):
            if path.is_file():
                h.update(str(path.relative_to(root)).encode()+b'\0'+bytes.fromhex(_digest(path)))
    return h.hexdigest()


def _compile(root, output):
    cmd = ['nvcc', *FLAGS, '-I'+str(root/'cccl/libcudacxx/include'), '-I'+str(root/'include'),
           str(SOURCE), '-o', str(output)]
    result = subprocess.run(cmd, text=True, capture_output=True, timeout=150)
    if result.returncode:
        raise RuntimeError('dense_sm80 build failed: '+result.stderr[-1200:])


def _valid(lib, stamp):
    try:
        for p in (lib, stamp):
            st = p.lstat()
            if not stat.S_ISREG(st.st_mode) or st.st_uid != os.getuid() or st.st_mode & 0o022:
                return False
        return stamp.read_bytes() == _digest(lib).encode('ascii')
    except FileNotFoundError:
        return False


@contextmanager
def _exclusive(path):
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def materialize(directory, key, builder):
    """Reuse only complete, verified binaries. A failed build leaves no ready marker."""
    _private(directory)
    lib = directory/(key+'.so')
    stamp = directory/(key+'.sha256')
    if _valid(lib, stamp):
        return lib, 'hit'
    with _exclusive(directory/(key+'.lock')):
        if _valid(lib, stamp):
            return lib, 'shared'
        with tempfile.TemporaryDirectory(dir=directory, prefix='.build-') as tmp:
            fresh = Path(tmp)/'kernel.so'
            builder(fresh)
            fresh.chmod(0o500)
            mark = Path(tmp)/'checked'
            mark.write_bytes(_digest(fresh).encode('ascii'))
            mark.chmod(0o400)
            os.replace(fresh, lib)
            os.replace(mark, stamp)
        return lib, 'built'


@dataclass
class Artifact:
    path: Path
    status: str
    key: str
    elapsed: float
    compile_s: float
    temporary: object = None


def prepare():
    tic = time.monotonic()
    spec = importlib.util.find_spec('flashinfer')
    if not spec or not spec.origin or importlib.metadata.version('flashinfer-python') != VERSION:
        raise RuntimeError('requires FlashInfer '+VERSION)
    root = Path(spec.origin).parent / 'data'
    compiler = subprocess.check_output(['nvcc','--version'], text=True, timeout=10)
    key = fingerprint(root, compiler)
    compile_s = 0.0

    def build(path):
        nonlocal compile_s
        begin = time.monotonic()
        _compile(root, path)
        compile_s = time.monotonic() - begin

    temporary = None
    try:
        path, status = materialize(cache_root(), key, build)
    except OSError:
        # E.g. an inaccessible or untrusted shared cache. Never load code from it.
        temporary = tempfile.TemporaryDirectory(prefix='dkv-sm80-')
        path = Path(temporary.name)/'causal.so'
        build(path)
        status = 'private'
    return Artifact(path, status, key, time.monotonic()-tic, compile_s, temporary)


def start():
    """Overlap CPU-only compilation with device setup and weight loading."""
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='dkv-prefill')
    try:
        return pool.submit(prepare)
    finally:
        pool.shutdown(wait=False)


if __name__ == '__main__':
    item = prepare()
    if item.status == 'private':
        raise SystemExit('No persistent build directory available')
    print(item.status, item.key, item.path, item.elapsed)
