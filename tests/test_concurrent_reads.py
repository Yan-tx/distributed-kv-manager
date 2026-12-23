"""Overlap on one layer with different destinations, and reader lifetime."""
import os
import threading
from concurrent.futures import ThreadPoolExecutor
import pytest
from test_dkv_radix_baseline import engine  # noqa: F401


def target(name):
    from distributed_kv_manager.storage.v1.layer_read import LayerRead
    return LayerRead(f"{name}/model.layers.1.attn", b'h',
                     memoryview(bytearray(4)),memoryview(bytearray(4)))


def data(record):
    return bytes(record.key)+bytes(record.value)


def test_parallel_read_snapshot(engine, monkeypatch):
    with engine(radix_parallel_layer_reads=True) as (_, app):
        assert app._parallel_layer_reads
        app._validate_crc=True
        a,b=target("a"),target("b")
        for i,v in enumerate([a,b]):
            assert app.upload(v.path,b'h'+bytes([i+1])*8)
        read=os.preadv
        both=threading.Barrier(3)
        release=threading.Event()
        def pause(fd,bufs,at):
            both.wait(8)
            assert release.wait(8)
            return read(fd,bufs,at)
        monkeypatch.setattr(os,'preadv',pause)
        with ThreadPoolExecutor(max_workers=4) as pool:
            jobs=[pool.submit(app.read_layer_into,[r]) for r in [a,b]]
            try:
                both.wait(8)
                # Replacing and deleting during a read must not alter the old data.
                assert pool.submit(app.upload,a.path,b'hnew!new!').result(6)
                assert pool.submit(app.delete,b.path).result(6)
            finally:
                release.set()
            assert [j.result(8) for j in jobs]==[1,1]
            assert data(a)==bytes([1])*8 and data(b)==bytes([2])*8
        monkeypatch.setattr(os,'preadv',read)
        assert app.read_layer_into([b]) is None
        assert app.read_layer_into([a])==1 and data(a)==b'new!new!'


def test_close_waits_for_pinned_reader(engine,monkeypatch):
    with engine(radix_parallel_layer_reads=True) as (_,app):
        t=target("a")
        assert app.upload(t.path,b'h12345678')
        read=os.preadv
        started,release=threading.Event(),threading.Event()
        def pause(fd,bufs,at):
            started.set()
            assert release.wait(6)
            return read(fd,bufs,at)
        monkeypatch.setattr(os,'preadv',pause)
        with ThreadPoolExecutor(max_workers=2) as pool:
            job=pool.submit(app.read_layer_into,[t])
            try:
                assert started.wait(6)
                closing=pool.submit(app.close)
                with app._states_cv:
                    assert app._states_cv.wait_for(lambda:app._closed,timeout=3)
                assert not closing.done()
            finally:
                release.set()
            assert job.result(6)==1 and data(t)==b'12345678'
            closing.result(6)


@pytest.mark.parametrize('fault',['short','header','payload','exception'])
def test_failed_read_releases_pin(engine,monkeypatch,fault):
    with engine(radix_parallel_layer_reads=True) as (_,app):
        t=target("a")
        assert app.upload(t.path,b'h12345678')
        app._validate_crc=True
        read=os.preadv
        def broken(fd,bufs,at):
            if fault=='exception':
                raise OSError("short read")
            n=read(fd,bufs,at)
            if fault=='short':
                return n-1
            bufs[0 if fault=='header' else 2][0]^=1
            return n
        monkeypatch.setattr(os,'preadv',broken)
        if fault=='exception':
            with pytest.raises(OSError):
                app.read_layer_into([t])
        else:
            assert app.read_layer_into([t]) is None
        assert not any(s.users for s in app._states.values())
        monkeypatch.setattr(os,'preadv',read)
        assert app.read_layer_into([t])==1 and data(t)==b'12345678'
