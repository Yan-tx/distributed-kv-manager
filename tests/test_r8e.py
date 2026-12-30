"""Independent PID lifecycle and fail-closed reads over real tmpfs."""

import os
import subprocess
import sys
import tempfile
from contextlib import ExitStack

import pytest
from test_dkv_radix_baseline import LAYER, engine  # noqa: F401
from test_file_windows import OPTIONS


@pytest.fixture
def shm():
    with tempfile.TemporaryDirectory(dir="/dev/shm") as root:
        yield root


def new(root, count=1):
    from distributed_kv_manager.storage.v1.shared_cache import SharedCache

    return SharedCache(root, "test", count * 80, 64)


def child(root, code):
    src = (
        """import os,sys,contextlib
from distributed_kv_manager.storage.v1.shared_cache import SharedCache
c=SharedCache(sys.argv[1],'test',80,64)
"""
        + code
    )
    return subprocess.run(
        [sys.executable, "-B", "-c", src, root], timeout=35, check=True
    )


def test_restart_and_recycle(shm):
    child(shm, "assert c.put('k',b'original',source='write')\nos._exit(0)")
    with ExitStack() as stack:
        c = new(shm)
        stack.callback(c.close)
        entry = c._lookup(["k"])["k"]
        assert c.get("k") == b"original"
        assert not c.put("cold", b"cold", source="write")
        assert c.put("other", b"next", source="reuse")
        assert c._transfer(entry, None) is None
        assert c.get("k") is None
        assert c.get("other") == b"next"
        assert c.stats()["size_bytes"] <= 80 and c.stats()["slots"] == 1
        with pytest.raises(ValueError):
            new(shm, 2)
        with pytest.raises(ValueError):
            type(c)(shm, "wrong-model", 80, 64)


def test_concurrent_pin_and_killed_reader(shm):
    c = new(shm)
    assert c.put("k", b"first")
    with c._pin(0, False):
        child(shm, "assert not c.put('b',b'busy')")
        assert c.get("k") == b"first"
        assert not c.put("k", b"next", source="write")
        assert c.get("k") is None
    child(shm, "with c._pin(0,False): os._exit(0)")
    assert c.put("b", b"other")
    assert c.get("b") == b"other"
    c.close()


def test_killed_writer_and_partial_write(shm, monkeypatch):
    c = new(shm)
    assert c.put("k", b"abc")
    child(
        shm,
        "with contextlib.ExitStack() as stack:\n i,g=c._reserve('b',True,stack)\n os.pwrite(c.fd,g+b'part',0)\n os._exit(0)",
    )
    assert c.get("k") is None and c.get("b") is None
    with monkeypatch.context() as m:
        m.setattr(os, "pwritev", lambda *args: 1)
        assert not c.put("short", b"data") and c.get("short") is None
    assert c.put("alive", b"good")
    assert not c.put("alive", b"x" * 65, source="write")
    assert c.get("alive") is None
    c.close()


def test_warm_and_cold_engine(shm, engine):  # noqa: F811
    from distributed_kv_manager.storage.v1.layer_read import LayerRead

    path = f"abc/{LAYER}"

    def row():
        return LayerRead(path, b"h", memoryview(bytearray(4)), memoryview(bytearray(4)))

    opts = dict(
        **OPTIONS,
        v1_shared_cache=True,
        v1_shared_root=shm,
        v1_shared_identity="demo",
        v1_shared_record_bytes=1024,
        mem_cache_capacity_gb=0.001,
        v1_admit_repeat_reads=True,
        v1_admit_per_record=True,
    )
    with engine(**opts) as (e, app):
        assert e._v1_storage.upload_batch_with_info([(path, b"h12345678")])[0]
        assert e._v1_storage._backend.cache_stats()["shared"]
    with engine(**opts) as (e, app):
        test = row()
        assert e._v1_storage.read_layer_into([test]) == 0
        assert bytes(test.key) + bytes(test.value) == b"12345678"
        test.key[:] = b"0000"
        assert e._v1_storage.download(path) == b"h12345678"
    with tempfile.TemporaryDirectory(dir="/dev/shm") as cold:
        opts["v1_shared_root"] = cold
        with engine(**opts) as (e, app):
            test = row()
            assert e._v1_storage.read_layer_into([test]) == 1
            assert bytes(test.key) + bytes(test.value) == b"12345678"
            assert e._v1_storage._backend.cache_stats()["hits"] == 0
