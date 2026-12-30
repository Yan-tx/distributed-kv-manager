"""R10.9 batch-level durability, overlap and exchange invariants."""
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event
import hashlib
import os
import pytest
from distributed_kv_manager.engine.v1.tier_cache import Page, Shelf, TierCache


def key(n):
    return hashlib.sha256(str(n).encode()).digest()


class Memory:
    capacity = 128
    def __init__(self):
        self.data = {i:key(i+100) for i in range(self.capacity)}

    def freeze(self, ids):
        from types import SimpleNamespace
        captured = [self.data[i] for i in ids]
        return SimpleNamespace(result=lambda: captured, fence=object())

    def wait(self, fences):
        pass

    def restore(self, gpu, host):
        self.data.update(dict(host))


def cache(tmp_path, host=8, disk=64, threads=4):
    root=tmp_path/'ssd'
    root.mkdir(exist_ok=True)
    return TierCache(Shelf(tmp_path/'host', root, key(0).hex(), 32,
                           host*32, disk*32, io_threads=threads), Memory(), batch=8, depth=2)


def put(c, a, b):
    c.publish([(n,Page(key(n),n*16)) for n in range(a,b+1)])
    c.retire(list(range(a,b+1)))
    c.drain()


def test_parallel_read_is_outside_index_lock(tmp_path, monkeypatch):
    c=cache(tmp_path)
    put(c,1,4)
    original=c.shelf._digest
    ready=Barrier(5)
    go=Event()
    def block(k,data):
        ready.wait(5)
        assert go.wait(5)
        return original(k,data)
    monkeypatch.setattr(c.shelf,'_digest',block)
    with ThreadPoolExecutor(1) as p:
        job=p.submit(c.exchange, list(range(5,9)), [(n+4,key(n)) for n in range(1,5)])
        try:
            ready.wait(5)
            assert c.lock.acquire(timeout=1)
            c.lock.release()
        finally:
            go.set()
        job.result(timeout=5)
    assert c.status()['ram_pages']==0
    assert [c.device.data[i] for i in range(5,9)]==[key(i) for i in range(101,105)]
    c.close()


@pytest.mark.parametrize('threads',[1,4])
@pytest.mark.parametrize('host',[0,1,3,8,16])
def test_full_batches_fit_each_budget(tmp_path, threads, host):
    c=cache(tmp_path,host,threads=threads)
    put(c,1,16)
    assert c.status()['ram_pages']==host
    assert c.status()['ssd_pages']==16-host
    assert c.checkpoint_async().result(5)==host
    c.close()
    c=cache(tmp_path,host,threads=threads)
    for n in range(1,17):
        f=c.shelf.ssd/(key(n).hex()+'.kv')
        assert f.read_bytes()==hashlib.sha256(key(0)+key(n)+key(100+n)).digest()+key(100+n)
    c.restore([(n+16,key(n)) for n in range(1,17)])
    assert all(c.device.data[n+16]==key(n+100) for n in range(1,17))
    c.close()


def test_failed_batch_no_ack_or_early_reuse(tmp_path, monkeypatch):
    c=cache(tmp_path)
    put(c,1,8)
    def fail(fd):
        raise OSError('sync failed')
    monkeypatch.setattr(os,'fdatasync',fail)
    with pytest.raises(OSError):
        c.checkpoint_async().result(5)
    assert c.status()['failed'] and not c.status()['checkpoints_acked']
    assert not c.shelf.disk and len(c.shelf.host)==8
    assert not list(c.shelf.ssd.glob('*.part'))
    with pytest.raises((RuntimeError,OSError)):
        c.close()


def test_corrupt_read_preserves_all_source_pages(tmp_path):
    c=cache(tmp_path)
    put(c,1,8)
    f=c.shelf.ram/(key(4).hex()+'.kv')
    f.write_bytes(f.read_bytes()[:-1])
    with pytest.raises(IOError, match='corrupt'):
        c.exchange(list(range(1,9)), [(i,key(i)) for i in range(1,9)])
    assert len(c.shelf.host)==8 and not c.shelf.disk
    c.close()


def test_migration_can_finish_while_target_reads(tmp_path,monkeypatch):
    c=cache(tmp_path,4)
    put(c,1,4)
    original=c.shelf.read_many
    def migrate(keys):
        data=original(keys)
        if keys:
            put(c,5,8)
        return data
    monkeypatch.setattr(c.shelf,'read_many',migrate)
    c.exchange([9,10,11,12],[(i+8,key(i)) for i in range(1,5)])
    assert c.shelf.disk=={key(i) for i in range(1,5)}
    assert len(c.shelf.host)==4
    assert all(c.device.data[i+8]==key(i+100) for i in range(1,5))
    c.close()


@pytest.mark.parametrize('host',[0,8])
@pytest.mark.parametrize('fault',['short','long','header','body','none'])
def test_read_directly_into_staging(tmp_path,host,fault):
    c=cache(tmp_path,host)
    put(c,1,8)
    path=(c.shelf.ram if host else c.shelf.ssd)/(key(3).hex()+'.kv')
    data=path.read_bytes()
    buf=bytearray(8*32)
    rows=[memoryview(buf)[i:i+32] for i in range(0,len(buf),32)]
    c.device.staging=lambda n:(buf,rows)
    uploaded=[]
    def restore(gpu,host,*,staged):
        assert not gpu and staged is buf
        assert all(item.obj is buf for _,item in host)
        uploaded.append(bytes(staged))
    c.device.restore=restore
    def load():
        c.exchange(list(range(1,9)),[(i,key(i)) for i in range(1,9)])
    if fault!='none':
        damage={'short':data[:-1],'long':data+b'x','header':bytes(32)+data[32:],
                'body':data[:-1]+bytes([data[-1]^1])}
        path.write_bytes(damage[fault])
        with pytest.raises(IOError,match="corrupt"):
            load()
        assert not uploaded and len(c.shelf.host)==host
        path.write_bytes(data)
    load()
    assert uploaded==[b''.join(key(i) for i in range(101,109))]
    assert c.status()['pinned_reads']==8
    c.close()


@pytest.mark.parametrize('host',[0,1,7,8,9,13,16])
def test_admit_to_host_before_spilling_overflow(tmp_path,host):
    c=cache(tmp_path,host)
    c.shelf.admission="overflow"
    put(c,1,16)
    assert list(c.shelf.host)==[key(i) for i in range(1,host+1)]
    assert c.shelf.disk=={key(i) for i in range(host+1,17)}
    assert c.status().get('migration_reads',0)==0
    assert c.status().get('pressure_ssd_writes',0)==16-host
    for n in range(1,17):
        assert c.shelf.read(key(n))==key(100+n)
    assert c.checkpoint_async().result(5)==host
    c.close()
    c=cache(tmp_path,host)
    assert len(c.shelf.disk)==16
    c.exchange(list(range(17,34)),[(n+16,key(n)) for n in range(1,17)])
    assert all(c.device.data[n+16]==key(n+100) for n in range(1,17))
    c.close()


def test_disk_reads_before_all_spill_credits_are_returned(tmp_path,monkeypatch):
    c=cache(tmp_path,0)
    c.shelf.admission="overflow"
    put(c,1,24)
    c.publish([(i,Page(key(i),16*i)) for i in range(25,50)])
    seen=Event()
    original=c.shelf.read_many
    def read(*args):
        if args[0]:
            seen.set()
        return original(*args)
    store=c.shelf.persist_many
    def write(*args,**kwargs):
        assert seen.wait(5)
        return store(*args,**kwargs)
    monkeypatch.setattr(c.shelf,'read_many',read)
    monkeypatch.setattr(c.shelf,'persist_many',write)
    c.exchange(list(range(25,50)),[(i+24,key(i)) for i in range(1,25)])
    c.drain()
    assert c.shelf.disk=={key(i) for i in range(1,50)}
    assert all(c.device.data[i+24]==key(i+100) for i in range(1,25))
    assert not c.live and not c.slots
    c.close()


def test_overflow_capacity_and_bad_policy(tmp_path):
    with pytest.raises(ValueError,match='admission'):
        Shelf(tmp_path/'t',tmp_path/'s',key(0).hex(),32,32,64,admission='bad')
    c=cache(tmp_path,3,2)
    c.shelf.admission="overflow"
    put(c,1,5)
    with pytest.raises(RuntimeError,match="background"):
        put(c,6,8)
    assert len(c.shelf.host)==3 and len(c.shelf.disk)==2
    assert not c.committed
    with pytest.raises(RuntimeError):
        c.close()
