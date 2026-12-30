"""Pressure triggers and durability barriers, with a controllable DMA fence."""
import hashlib
from threading import Event
from types import SimpleNamespace
import pytest
from distributed_kv_manager.engine.v1.tier_cache import Page, Shelf, TierCache


def key(n):
    return hashlib.sha256(str(n).encode()).digest()


class Device:
    capacity = 32

    def __init__(self):
        self.data = {}
        self.ready = Event()
        self.ready.set()
        self.started = Event()

    def freeze(self, slots):
        frozen = [self.data[slot] for slot in slots]
        def result():
            self.started.set()
            assert self.ready.wait(5)
            return frozen
        return SimpleNamespace(result=result, fence=object())

    def restore(self, gpu, host):
        for dst, src in gpu:
            self.data[dst] = self.data[src]
        for dst, data in host:
            self.data[dst] = data


def make(tmp_path, ram=2, disk=20, ns=0, batch=2, device=None):
    root = tmp_path / "ssd"
    root.mkdir(exist_ok=True)
    shelf = Shelf(tmp_path/"ram", root, key(ns).hex(), 32, ram*32, disk*32)
    return TierCache(shelf, device or Device(), batch=batch, depth=2)


def write(cache, slot, n):
    cache.device.data[slot] = key(100+n)
    cache.publish([(slot, Page(key(n), 16*n))])


def test_no_implicit_write(tmp_path):
    c = make(tmp_path)
    write(c, 1, 1)
    write(c, 2, 1)
    assert not c.retire([3, 4])
    assert not c.retire([1])  # GPU alias still valid
    assert c.prefix([key(1), key(3), key(1)]) == [key(1)]
    c.restore([(3, key(1))])
    assert c.device.data[3] == key(101)
    c.close()
    assert not (tmp_path/"ram").exists()
    assert not list((tmp_path/"ssd").iterdir())


def test_immutable_cow_and_pressure(tmp_path):
    c = make(tmp_path)
    for i in range(1, 4):
        write(c, i, i)
    c.device.ready.clear()
    assert len(c.retire([1, 2])) == 2
    assert c.device.started.wait(5)
    write(c, 1, 5)
    write(c, 2, 6)
    assert c.status()["pending"] == 2
    assert c.prefix([key(1), key(2), key(3)]) == [key(i) for i in range(1,4)]
    c.device.ready.set()
    c.drain()
    assert c.status()["ssd_pages"] == 0 and c.status()["ram_pages"] == 2
    c.restore([(7, key(1))])  # touch, so the next LRU victim must be 2
    c.retire([3])
    c.drain()
    assert c.shelf.disk == {key(2)}
    assert c.shelf.read(key(2)) == key(102)
    assert c.device.data[7] == key(101)
    c.close()


def test_redundant_host_is_reclaimed_first(tmp_path):
    c = make(tmp_path, ram=1)
    write(c, 1, 1)
    c.retire([1])
    c.drain()
    write(c, 2, 1)
    write(c, 3, 2)
    c.retire([3])
    c.drain()
    assert c.status()["ssd_pages"] == 0 and list(c.shelf.host) == [key(2)]
    c.close()


def test_checkpoint_races_with_recycle(tmp_path):
    c = make(tmp_path, batch=1)
    write(c, 1, 1)
    write(c, 2, 2)
    c.device.ready.clear()
    job = c.checkpoint_async()
    assert c.device.started.wait(5) and not job.done()
    with pytest.raises(RuntimeError, match="already running"):
        c.checkpoint_async()
    # One page is in flight. Recycle both before allowing persistence.
    assert len(c.retire([1,2])) == 2
    write(c, 1, 3)
    write(c, 2, 4)
    c.device.ready.set()
    assert job.result(timeout=5) == 2
    assert c.shelf.disk == {key(1), key(2)}
    assert c.status()["cow_copies"] + c.status()["checkpoint_copies"] == 2
    assert c.shelf.read(key(1)) == key(101)
    assert c.shelf.read(key(2)) == key(102)
    c.close()
    d = make(tmp_path)
    assert d.checkpoint_async().result() == 0
    assert d.prefix([key(1),key(2),key(3)]) == [key(1),key(2)]
    d.close()
    e = make(tmp_path, ns=1)
    assert not e.prefix([key(1)])
    e.close()


def test_checkpoint_includes_pending_and_ram(tmp_path):
    c = make(tmp_path)
    write(c, 1, 1)
    write(c, 2, 2)
    c.retire([1])
    c.drain()
    c.device.started.clear()
    c.device.ready.clear()
    c.retire([2])
    assert c.device.started.wait(5)
    job = c.checkpoint_async()
    c.device.ready.set()
    assert job.result(timeout=5) == 2
    assert c.shelf.disk == {key(1), key(2)}
    assert c.checkpoint_async().result() == 0
    c.close()


def test_integrity_exclusion_and_failed_commit(tmp_path, monkeypatch):
    c = make(tmp_path, ram=0)
    write(c, 1, 1)
    c.retire([1])
    c.drain()
    with pytest.raises(BlockingIOError):
        make(tmp_path)
    target = c.shelf._path(c.shelf.ssd, key(1))
    target.write_bytes(target.read_bytes()[:-1] + b"\0\0")
    with pytest.raises(IOError, match="corrupt"):
        c.restore([(1, key(1))])
    write(c, 2, 2)
    def fail(_):
        raise OSError("injected fsync error")
    monkeypatch.setattr("os.fdatasync", fail)
    with pytest.raises((OSError, RuntimeError)):
        c.checkpoint_async().result(timeout=5)
    assert key(2) not in c.shelf.disk
    assert not list(c.shelf.ssd.glob("*.part"))
    with pytest.raises((OSError, RuntimeError)):
        c.close()


def test_capacity_and_ownership(tmp_path):
    c = make(tmp_path, disk=0)
    for slot in [0, 32]:
        with pytest.raises(ValueError):
            write(c, slot, 3)
    write(c, 1, 1)
    with pytest.raises(ValueError):
        c.restore([(1, key(1))])
    with pytest.raises(RuntimeError):
        c.publish([(1, Page(key(2),32))])
    with pytest.raises(OSError, match="budget"):
        c.checkpoint_async()
    assert c.status()["pending"] == 0
    c.close()
    with pytest.raises(ValueError):
        Page(key(1), 17)


def test_a100_28_layer_cow_byte_exact(tmp_path):
    import torch
    from distributed_kv_manager.engine.v1.cuda_pages import CudaPages, PAGE_BYTES
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    # A single arena matching the exact packed Qwen geometry. Every byte of
    # every layer must survive immediate re-use on a separate model stream.
    raw = torch.empty((28, 10, 16, 4, 256), device="cuda", dtype=torch.bfloat16)
    layers = {f"{i:02}": layer.transpose(1,2) for i, layer in enumerate(raw.unbind())}
    lease = SimpleNamespace(base=SimpleNamespace(value=raw.data_ptr()),
                            ptrs={k:v.data_ptr() for k,v in layers.items()})
    device = CudaPages(lease, layers)
    ssd = tmp_path / "ssd"
    ssd.mkdir()
    shelf = Shelf(tmp_path/"ram", ssd, key(0).hex(), PAGE_BYTES, 2*PAGE_BYTES, 16*PAGE_BYTES)
    cache = TierCache(shelf, device, batch=2, depth=3)
    model = torch.cuda.Stream()
    model.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(model):
        device.pages.random_(-128, 128)
        saved = device.pages.clone()
        device.produced_on_current_stream()
        cache.publish([(i, Page(key(i),16*i)) for i in range(1,7)])
        fences = cache.retire([6, 1, 4, 3, 2])
        assert len(set(fences)) == 3
        for fence in set(fences):
            model.wait_event(fence)
        device.pages[1:5].fill_(0)
        device.pages[6].fill_(0)
        cache.drain()
        assert cache.status()["pressure_ssd_writes"] == 3
        assert cache.status()["ram_pages"] == 2
        cache.restore([(i,key(i)) for i in (1,2,3,4,6)] + [(7, key(5))])
        assert torch.equal(device.pages[:7], saved[:7])
        assert torch.equal(device.pages[7], saved[5])
        checkpoint = cache.checkpoint_async()
        for fence in set(cache.retire([5])):
            model.wait_event(fence)
        device.pages[5].fill_(0)
        checkpoint.result(timeout=15)
        cache.restore([(5,key(5))])
        assert cache.status()["pinned_reads"] == 6
        assert torch.equal(device.pages[5], saved[5])
        assert len(shelf.disk) == 6
        device.move([(2,1),(3,2),(1,3),(8,1),(4,5)], 2)
        for d,s in [(2,1),(3,2),(1,3),(8,1),(4,5)]:
            assert torch.equal(device.pages[d], saved[s])
    cache.close()


def test_tier_exchange_no_transient_spill(tmp_path):
    class SwapDevice(Device):
        def wait(self, fences):
            pass

        def move(self, pairs, batch):
            staged = {d:self.data[s] for d,s in pairs}
            self.data.update(staged)
    c = make(tmp_path, ram=2, disk=0, device=SwapDevice())
    for i in range(1,5):
        write(c, i, i)
    c.retire([1,2])
    c.drain()
    for offset in range(12):
        requested, other = ([1,2],[3,4]) if offset%2==0 else ([3,4],[1,2])
        c.exchange([3,4], [(3,key(requested[0])), (4,key(requested[1]))])
        c.drain()
        for slot, n in zip([3,4], requested):
            assert c.device.data[slot] == key(n+100)
            c.publish([(slot, Page(key(n), 16*n))])
        assert set(c.shelf.host) == {key(n) for n in other}
    assert c.status()["ram_promotions"] == 24
    assert c.status()["ssd_pages"] == 0
    c.exchange([3,4], [(4,key(3)), (3,key(4))])
    assert c.device.data[3] == key(104) and c.device.data[4] == key(103)
    with pytest.raises(ValueError):
        c.exchange([3], [(4,key(3))])
    c.close()


def test_promotion_racing_ssd_migration(tmp_path, monkeypatch):
    c = make(tmp_path, ram=1)
    write(c, 1, 1)
    c.retire([1])
    c.drain()
    write(c, 2, 2)
    entered, release = Event(), Event()
    write_page = c.shelf._write
    def hold(root, k, data):
        if root == c.shelf.ssd:
            entered.set()
            assert release.wait(5)
        write_page(root, k, data)
    monkeypatch.setattr(c.shelf, "_write", hold)
    monkeypatch.setattr(c.device, "wait", lambda events: None, raising=False)
    c.retire([2])
    assert entered.wait(5)
    try:
        assert c.shelf.migrating == key(1)
        c.exchange([3], [(3,key(1))])
        assert c.device.data[3] == key(101)
        assert key(1) in c.shelf.host
        c.publish([(3,Page(key(1),16))])
    finally:
        release.set()
    c.drain()
    assert c.shelf.migrating is None
    assert c.shelf.disk == {key(1)} and set(c.shelf.host) == {key(2)}
    c.close()
