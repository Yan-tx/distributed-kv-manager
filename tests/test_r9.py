"""Protection must survive a scan and let an entirely different workload replace it."""

from types import SimpleNamespace as NS
import os, sys, subprocess
import pytest
from test_r8e import shm
from test_dkv_radix_baseline import engine
from test_r8f import params


def test_hot_scan_and_change(shm):
    from distributed_kv_manager.storage.v1.shared_cache import SharedCache

    c = SharedCache(shm, "scan", 160, 64, protect_hot=True)
    assert c.put("a", b"one", source="write")
    assert c.put("b", b"two", source="write")
    assert c.get("a") and c.get("b")
    for _ in range(4):
        assert not c.put("x", b"new", source="reuse")
        assert c.get("a") and c.get("b")
    for j in range(5):
        assert c.get(str(j)) is None
    assert c.put("x", b"new", source="reuse")
    assert c.get("x") == b"new"
    c.close()
    with pytest.raises(ValueError):
        SharedCache(shm, "scan", 160, 64, protect_hot=False)


def test_vectors_own_bytes(shm):
    from distributed_kv_manager.storage.v1.shared_cache import SharedCache
    from distributed_kv_manager.storage.v1.layer_read import LayerRead

    c = SharedCache(shm, "scan", 160, 64, protect_hot=True)
    row = LayerRead(
        "p", b"H", memoryview(bytearray(b"12")), memoryview(bytearray(b"34")), True
    )
    assert c.promote(row)
    row.key[:] = b"xx"
    assert c.get("p") == b"H1234"
    assert c.read_windows([row]) == []
    assert bytes(row.key) == b"12"
    c.close()


def test_orphan_recovery(shm):
    code = """import os,sys
from types import SimpleNamespace as NS
from distributed_kv_manager.storage.v1.shared_cache import SharedCache
from distributed_kv_manager.engine.v1.publish_state import FinalBatch
c=SharedCache(sys.argv[1],'restart',240,64,protect_hot=True)
assert c.put('old',b'committed',source='write')
b=FinalBatch(c)
t=NS(rel_path='new/layer',folder_abs='new',layer_name='layer',data=b'unconfirmed',fmt='raw')
assert b.stage([t]) and b.activate(['new'],['layer'])
assert c.get('new/layer')==b'unconfirmed'
os._exit(0)
"""
    subprocess.run([sys.executable, "-B", "-c", code, shm], check=True, timeout=30)
    from distributed_kv_manager.storage.v1.shared_cache import SharedCache

    c = SharedCache(shm, "restart", 240, 64, protect_hot=True)
    assert c.stats()["recovered_records"] == 1 and c.get("new/layer") is None
    assert c.get("old") == b"committed"
    c.close()


def test_flags(engine, shm):
    with engine(**params(shm), v1_protect_hot=True) as (e, _):
        assert e._local_l1.protect_hot
        assert e._two_phase_publish
        assert e._v1_storage._backend._shared_windows
