"""Optional local CPython helpers for one API or synchronous engine process."""
import logging
import os

_module = None
_tried = False


def initialize():
    global _module, _tried
    if _tried:
        return _module
    _tried = True
    if os.getenv('DKV_TOKEN_SCAN', '1') != '1':
        return None
    import importlib.util
    from pathlib import Path
    import subprocess
    import sys
    import sysconfig
    import tempfile
    if (sys.implementation.name != 'cpython' or sys.platform != 'linux'
            or sysconfig.get_config_var('Py_GIL_DISABLED')):
        return None
    try:
        # The source tree stays read-only. Do not load a shared library
        # from another process, installation, ABI, or temporary directory.
        with tempfile.TemporaryDirectory(prefix='dkv-token-scan-') as d:
            so = str(Path(d)/'_dkv_token_scan.so')
            src = Path(__file__).with_suffix('.c')
            subprocess.run(['gcc', '-std=c11', '-O3', '-shared', '-fPIC',
                            '-I'+sysconfig.get_path('include'), str(src), '-o', so],
                           check=True, capture_output=True, timeout=15)
            spec = importlib.util.spec_from_file_location('_dkv_token_scan', so)
            impl = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(impl)
            if (impl.valid_ids([0, 2**31-1]) and not impl.valid_ids([True])
                    and impl.max_id([2**31-1, 1]) == 2**31-1 and impl.max_id([-1]) is None
                    and impl.prefix([0, 1], [0, 2], 1)
                    and not impl.prefix([0, 1], [0, 2], 2)):
                _module = impl
    except (OSError, subprocess.SubprocessError, ImportError, ValueError) as exc:
        logging.getLogger(__name__).warning('DKV token scan unavailable: %s', exc)
    return _module


def prefix(a, b, count):
    if _module is not None:
        return _module.prefix(a, b, count)
    return None


def valid_ids(ids):
    if _module is not None:
        return _module.valid_ids(ids)
    return all(type(t) is int and 0 <= t < 2**31 for t in ids)
