"""Select persistent code and model-class metadata directories before vLLM import.

No weights, KV pages, request tokens or prompt hashes are inputs to this helper.
Separate writable directories per installation or trusted account are expected.
"""
from pathlib import Path
import os
import stat


def configure(env=None, root=None):
    target = os.environ if env is None else env
    location = root or target.get('DKV_BOOT_DIR')
    if not location:
        return
    directory = Path(location).expanduser()
    if not directory.is_absolute():
        raise ValueError('DKV_BOOT_DIR must be absolute')
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    st = directory.lstat()
    if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid() or st.st_mode & 0o022:
        raise PermissionError('DKV_BOOT_DIR must be an owner-controlled directory')
    target.setdefault('DKV_SM80_CACHE_DIR', str(directory/'sm80'))
    target.setdefault('VLLM_CACHE_ROOT', str(directory/'vllm-0.26'))
    target.setdefault('TRITON_CACHE_DIR', str(directory/'triton'))
