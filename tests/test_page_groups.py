"""Pressure, mixed format upgrades and fail-closed publication of grouped pages."""
import hashlib
import os
import pytest
from types import SimpleNamespace

from distributed_kv_manager.engine.v1 import page_groups as pg, tier_cache
from distributed_kv_manager.engine.v1.tier_cache import Shelf, TierCache, Page

pytest.importorskip("blake3")


def key(i):
    return hashlib.sha256(str(i).encode()).digest()


def make(tmp, ram=8, disk=128, layout="packed", namespace=0):
    root = tmp / 'ssd'
    root.mkdir(exist_ok=True)
    return Shelf(tmp/'ram', root, key(namespace).hex(), 32, 32*ram,
                 32*disk, layout=layout, admission='overflow', io_threads=4)


def rows(n, offset=0):
    return [(key(i), key(i+500)) for i in range(offset, n+offset)]


@pytest.mark.parametrize('ram',[0,1,16,64,100])
def test_capacity_all_tiers(tmp_path, ram):
    s = make(tmp_path, ram)
    items = rows(100)
    s.spill_many(items, {}, set())
    assert len(s.host) == ram
    assert len(s.disk) == 100-ram
    assert s.stats['pressure_ssd_writes'] == 100-ram
    assert s.stats['ram_writes'] == ram
    assert not s.ssd.exists() if ram == 100 else s.ssd.is_dir()
    assert all(s.read(k)==data for k, data in items)
    s.close()
    s = make(tmp_path, ram)
    s.persist_many([(k,None) for k,d in items], reason="checkpoint")
    s.persist_many(items, reason="checkpoint")
    assert len(s.disk)==100 and s.stats["checkpoint_ssd_writes"]==ram
    files = list(s.ssd.glob('*.kvp'))
    assert len(files) == (100-ram+1)//2+(ram+1)//2
    # No singleton fragmentation when the RAM capacity is a single page.
    assert sum(x.stat().st_size - pg.BLOCK for x in files)==100*32
    assert s.stats['migration_reads']==ram
    for k in list(s.host):
        s._drop(k)
    s.close()
    s = make(tmp_path, ram)
    assert not s.host
    out = [bytearray(32) for _ in items]
    assert s.read_many([k for k,d in items], out)==[d for k,d in items]
    assert s.stats["ssd_reads"]==100
    s.close()


def test_old_host_old_disk_new_groups(tmp_path):
    s = make(tmp_path, 4, layout='legacy')
    s.spill_many(rows(8), {}, set())
    s.close()
    s = make(tmp_path, 8)
    s.spill_many(rows(8,8), {}, set())
    assert all(s.read(k)==v for k,v in rows(16))
    s.persist_many([(k,None) for k in s.host],reason='checkpoint')
    assert len(s.groups)==12
    for k in list(s.host):
        s._drop(k)
    s.close()
    with pytest.raises(ValueError,match='packed'):
        make(tmp_path,layout='legacy')
    s = make(tmp_path)
    assert all(s.read(k)==v for k,v in rows(16))
    s.close()


@pytest.mark.parametrize('part', ['directory','payload','short','long','ram','name','domain'])
def test_corrupt_pages_do_not_upload(tmp_path, part):
    s = make(tmp_path, 1)
    s.spill_many(rows(4),{},set())
    slot = s.groups[key(2)]
    p = slot.path if part!='ram' else s.ram/(key(0).hex()+'.kvb')
    s.close()
    data = bytearray(p.read_bytes())
    if part == 'short':data.pop()
    if part == 'long':data.append(0)
    if part in ('directory','payload','ram'):
        data[{'directory':26,'payload':slot.offset,'ram':32}[part]] ^= 1
    p.write_bytes(data)
    if part=='name':p.rename(p.with_name(key(7).hex()+'.kvp'))
    if part=='domain':
        new = p.parent.with_name(key(7).hex())
        new.mkdir()
        p.rename(new/p.name)
    if part not in ('payload','ram'):
        with pytest.raises(IOError):
            make(tmp_path,1,namespace=7 if part=='domain' else 0)
        return
    c = TierCache(make(tmp_path,1),SimpleNamespace(capacity=8,restore=lambda *args:pytest.fail("upload")))
    with pytest.raises(IOError,match='corrupt'):
        c.restore([(i+1,k) for i,(k,d) in enumerate(rows(4))])
    c.close()


@pytest.mark.parametrize('operation', ['fdatasync','fsync','replace','writev'])
def test_failure_before_ack(tmp_path,monkeypatch,operation):
    s = make(tmp_path)
    s._open_disk()
    s.spill_many(rows(8),{},set())
    c = TierCache(s, SimpleNamespace())
    def fail(*args):
        raise OSError('device failure')
    monkeypatch.setattr(os,operation,fail)
    with pytest.raises(OSError,match='device failure'):
        c.checkpoint_async().result(timeout=10)
    assert not c.status()['checkpoints_acked'] and not s.disk and len(s.host)==8
    assert not list(s.ssd.glob('*.part'))
    with pytest.raises((OSError, RuntimeError)):
        c.close()


def test_short_writes_and_budget(tmp_path, monkeypatch):
    orig = os.writev
    monkeypatch.setattr(os,'writev',lambda fd, parts:orig(fd,[parts[0][:23]]))
    s = make(tmp_path,ram=0,disk=4)
    s.spill_many(rows(4),{},set())
    with pytest.raises(OSError,match="exhausted"):
        s.persist_many(rows(1,4),reason="checkpoint")
    assert all(s.read(k)==d for k,d in rows(4))
    s.close()
    with pytest.raises(ValueError,match='capacity'):
        make(tmp_path,disk=3)


def test_upper_only_no_checkpoint_or_writes(tmp_path):
    c = TierCache(make(tmp_path),SimpleNamespace(capacity=9))
    c.publish([(i+1,Page(k,16*(i+1))) for i,(k,d) in enumerate(rows(8))])
    assert c.prefix([k for k,d in rows(8)])==[k for k,d in rows(8)]
    assert not c.shelf.ssd.exists() and not c.shelf.ram.exists()
    c.close()


def test_unknown_layout():
    with pytest.raises(ValueError):
        pg.choose('bad')


class SimDevice:
    capacity = 128
    def __init__(self):
        self.data = {}

    def freeze(self, ids):
        saved = [self.data[i] for i in ids]
        return SimpleNamespace(fence=object(), result=lambda: saved)

    def wait(self, fences):
        pass

    def move(self, pairs, batch):
        self.restore(pairs, [])

    def restore(self, gpu, host):
        self.data.update({dst:self.data[src] for dst,src in gpu})
        self.data.update(dict(host))


@pytest.mark.parametrize("live", [False, True])
def test_shared_lower_prefix_fanout(tmp_path, live):
    s = make(tmp_path,4)
    dev = SimDevice()
    c = TierCache(s,dev,batch=3)
    s.spill_many(rows(8),{},set())
    if live:
        dev.data[10] = key(508)
        c.publish([(10,Page(key(8),16))])
    count = 8 + int(live)
    targets = [((i+1),key(i%count)) for i in range(count*4)]
    c.exchange([d for d,k in targets],targets)
    assert all(dev.data[d] == key(500+i%count) for i,(d,k) in enumerate(targets))
    assert s.stats['fanout_pages']==count*3
    assert s.stats['ssd_reads']==4 and s.stats['ram_reads']==4
    assert not s.host and not c.slots
    c.close()


def test_pipeline_hbm_checkpoint_and_recycle(tmp_path):
    from threading import Event
    s = make(tmp_path)
    dev = SimDevice()
    c = TierCache(s,dev,batch=3,depth=1)
    dev.data.update(dict(enumerate((v for _,v in rows(12)),1)))
    c.publish([(i+1,Page(k,16*(i+1))) for i,(k,d) in enumerate(rows(12))])
    blocked, ready = Event(), Event()
    real = s.persist_many
    def sync(*a,**kw):
        blocked.set()
        assert ready.wait(5)
        real(*a,**kw)
    s.persist_many = sync
    future = c.checkpoint_async()
    try:
        assert blocked.wait(5)
        # Copy the immutable bytes before permitting model reuse.
        c.retire([12])
        dev.data[12]=key(999)
        assert not future.done()
    finally:
        ready.set()
    assert future.result(timeout=6)==12
    assert all(s.read(k)==v for k,v in rows(12))
    assert c.checkpoint_async().result(timeout=6)==0
    assert c.status()['checkpoints_acked']==2
    c.close()


def test_cold_miss_and_untouched_slots(tmp_path):
    class Cold:
        def __getitem__(self, idx):
            raise AssertionError("empty tier should not copy a long key list")
    c = TierCache(make(tmp_path), SimDevice())
    assert not c.prefix(Cold(),start=0,stop=16384)
    c.exchange(list(range(1,100)),[])
    assert c.status()['untouched_slots']==99
    c.device.data[9] = key(500)
    c.publish([(9,Page(key(0),16))])
    assert c.prefix([key(9),key(0),key(1)],start=1,stop=2)==[key(0)]
    c.exchange([10,9],[])
    c.drain()
    assert c.shelf.read(key(0)) == key(500)
    assert c.status()['untouched_slots']==99
    c.close()


@pytest.mark.parametrize("damage", ["none","bad_hint","absent","changed","header","payload","lost","extra","torn"])
def test_catalog_is_advisory(tmp_path,damage):
    s=make(tmp_path,ram=8)
    data=rows(6)
    s.spill_many(data,{},set())
    c=TierCache(s,SimpleNamespace(),batch=2)
    assert c.checkpoint_async().result()==6
    hint=s.ssd/pg.CATALOG
    assert c.status()["catalog_bytes"]==hint.stat().st_size
    page=s.groups[key(0)].path
    for k,v in data:s._drop(k)
    c.close()
    if damage=="bad_hint":hint.write_bytes(bytes(hint.stat().st_size))
    if damage=="absent":hint.unlink()
    if damage=="changed":os.utime(page,None)
    if damage=="torn":hint.write_bytes(hint.read_bytes()[:-1])
    if damage=="extra":
        s=make(tmp_path)
        s.persist_many(rows(2,6),reason="pressure")
        s.close()
    if damage in ("header","payload"):
        buf=bytearray(page.read_bytes())
        buf[0 if damage=="header" else pg.BLOCK] ^= 1
        page.write_bytes(buf)
        if damage=="header":
            with pytest.raises(IOError):make(tmp_path)
            return
    if damage=="lost":page.unlink()
    s=make(tmp_path)
    expected=0 if damage in ("bad_hint","absent","torn") else 4 if damage in ("changed","payload","lost") else 6
    assert s.stats["catalog_hits"]==expected
    if damage=="lost":
        assert key(0) not in s.disk and len(s.disk)==4
    elif damage=="payload":
        with pytest.raises(IOError):s.read(key(0))
    else:
        if damage=="extra":data+=rows(2,6)
        assert s.read_many([k for k,v in data])==[v for k,v in data]
    s.close()


def test_catalog_write_failure_does_not_lose_committed_pages(tmp_path,monkeypatch):
    s=make(tmp_path)
    s.spill_many(rows(5),{},set())
    c=TierCache(s,SimpleNamespace(),batch=2)
    def fail(*a):raise OSError("no space for optional hint")
    monkeypatch.setattr(pg,"save_catalog",fail)
    assert c.checkpoint_async().result()==5
    assert c.status()["catalog_errors"]==1 and c.status()["ssd_pages"]==5
    for k,v in rows(5):s._drop(k)
    c.close()
    s=make(tmp_path)
    assert all(s.read(k)==v for k,v in rows(5))
    s.close()


def test_ambiguous_catalog_timestamp_requires_header_read(tmp_path):
    s=make(tmp_path)
    data=rows(2)
    s.persist_many(data,reason="pressure")
    s.save_hint()
    where=s.groups[key(0)]
    hint=s.ssd/pg.CATALOG
    assert pg.hints(s.ssd,s.domain,s.size,128)
    # Model a same-tick pre-barrier catalog on any filesystem.
    os.utime(hint,ns=(where.stamp[2],where.stamp[2]))
    assert not pg.hints(s.ssd,s.domain,s.size,128)
    s.close()
    s=make(tmp_path)
    assert s.stats["catalog_hits"]==0
    assert s.read_many([k for k,v in data])==[v for k,v in data]
    s.close()
