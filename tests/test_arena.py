"""Equal-pool residency and safe fallback tests."""
import ctypes
import errno
import random
from dataclasses import replace
from types import SimpleNamespace as NS

import pytest
import torch

from distributed_kv_manager.engine.v1 import resident, branch
from distributed_kv_manager.engine.v1.arena import Lease
from distributed_kv_manager.engine.v1.v1_engine import _ReqMeta
from distributed_kv_manager.storage.v1.append_storage import RadixAppendStorage as AppendStorage


def simulate(capacity, rounds):
    arr = list(range(capacity))
    for pairs in rounds:
        touched = [p for pair in pairs for p in pair]
        assert len(set(touched)) == len(touched)
        for a,b in pairs:
            arr[a],arr[b] = arr[b],arr[a]
    return arr


@pytest.mark.parametrize("n",[1,2,3,16,31,1024,9362,17554])
def test_permutations(n):
    rng = random.Random(n)
    for count in {0,1,n-1,n,n//2}:
        src = rng.sample(range(n), count)
        dst = rng.sample(range(n), count)
        result = simulate(n, resident.swaps(src, dst, n))
        assert [result[p] for p in dst] == src


@pytest.mark.parametrize("src,dst",[([0],[2]),([1],[0,1]),([1,1],[0,1]),([0,1],[1,1]),([-1],[0])])
def test_bad_maps(src,dst):
    with pytest.raises(ValueError):
        resident.swaps(src,dst,2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires GPU')
def test_gpu_bitwise():
    n = 96
    rng = random.Random(91)
    pool = torch.randint(256, (28,n,32768), dtype=torch.uint8, device='cuda')
    for count in [0,1,16,79,96]:
        before = pool.clone()
        src = rng.sample(range(n), count)
        dst = rng.sample(range(n), count)
        rounds = resident.swaps(src,dst,n)
        resident.move(pool.data_ptr(),rounds,n)
        assert torch.equal(pool, before[:,simulate(n,rounds)])
        assert torch.equal(pool[:,dst], before[:,src])


def request():
    return _ReqMeta.make_meta('req',list(range(48)),[4,5,6],16,False,[],
                               radix_chunk_ranges=[(0,16,'a'),(16,32,'b'),(32,48,'c')])


def tracker():
    r = resident.Resident.__new__(resident.Resident)
    r.capacity, r.index, r.pending, r.layers = 32, {}, None, {'l':object()}
    r.verify, r.audit = None,[]
    r.lease = NS(base=NS(value=1))
    return r


def ctx(*ids):
    return NS(slot_mapping={'l':torch.tensor(ids, dtype=torch.long)})


def test_donor_and_gaps():
    req = request()
    req.donor = branch.Slice(32,48,'c',64)
    missing = resident.partial(req, ['b'])
    assert missing.radix_chunk_ranges == [(0,16,'a'),(16,32,'c')]
    assert resident.pages(missing,7)==[4,6]
    assert missing.donor==branch.Slice(16,32,'c',48)
    assert resident.partial(req, ['c']).donor is None
    assert resident.partial(req, ['a','b','c']) is None
    assert resident.partial(req, []) is req


def test_invalidate_and_restore(monkeypatch):
    r = tracker()
    req = request()
    r.index = resident.signatures(req,32)
    r.begin(ctx(86),[])
    r.complete(NS())
    assert set(r.index)=={'a','c'}
    moves = []
    monkeypatch.setattr(resident,'move', lambda base,rounds,n:moves.append(apply_plan(n,rounds)))
    req.slot_mapping += 16
    miss, = r.begin(ctx(199),[req])
    assert resident.pages(miss,32)==[6]
    assert moves[0][5]==4 and moves[0][7]==6
    assert r.audit[0]['segments']==[0,2]
    assert set(r.index)=={"a"}
    r.complete(NS())
    assert set(r.index)=={'a','b','c'}
    req.token_ids[20]=999
    miss,=r.begin(ctx(199),[req])
    assert resident.pages(miss,32)==[6]
    with pytest.raises(RuntimeError):
        r.begin(ctx(1),[])


def test_bypass_untracked_and_duplicate():
    r = tracker()
    req = request()
    r.index = resident.signatures(req,32)
    assert r.begin(NS(),[req])==[req] and not r.index
    r.complete(NS())
    r.index = resident.signatures(req,32)
    assert r.begin(ctx(70),[req])==[req] and not r.index
    r.complete(NS())
    bad = resident.signatures(req,32)
    bad['a'][3][0] = 5
    with pytest.raises(ValueError):
        resident.validate(bad,32)
    req.slot_mapping[1] += 1
    with pytest.raises(ValueError):
        resident.pages(req,32)


@pytest.mark.parametrize('count',[0,15,16])
def test_promote_only_complete_raw_stores(count):
    r = tracker()
    q = _ReqMeta.make_meta('r', list(range(16)),[5],16,True,[],
                            radix_chunk_ranges=[(96,112,'a')],store_slots_local=True)
    assert r.begin(ctx(*range(80,80+count)), [q])==[q]
    assert not r.index
    r.complete(NS())
    assert bool(r.index) == (count==16)


def test_private_exclusive_lease(tmp_path):
    first=Lease(tmp_path)
    with pytest.raises(BlockingIOError):
        Lease(tmp_path)
    first.release()
    Lease(tmp_path).release()
    tmp_path.chmod(0o755)
    with pytest.raises(ValueError):
        Lease(tmp_path)


def test_async_writeback_range(tmp_path):
    obj = AppendStorage.__new__(AppendStorage)
    seen=[]
    obj._writeback=lambda *args:seen.append(args) or 0
    with (tmp_path/'kv').open('wb') as f:
        f.write(bytes(540))
        obj._start_writeback(f,31)
        assert seen==[(f.fileno(),31,509,2)]
        obj._writeback=lambda *args:-1
        ctypes.set_errno(errno.ENOSYS)
        obj._start_writeback(f,0)
        assert obj._stream_writeback is False
        ctypes.set_errno(errno.EIO)
        with pytest.raises(OSError):
            obj._start_writeback(f,0)


def apply_plan(capacity, rounds):
    result = simulate(capacity, rounds[:2])
    for chunk in rounds[2:]:
        assert len(set(b for a,b in chunk))==len(chunk)
        assert set(a for a,b in chunk).isdisjoint(b for a,b in chunk)
        for a,b in chunk:
            result[b]=result[a]
    return result


@pytest.mark.parametrize('n',[1,2,3,4,5,16,128,9362,17554])
def test_multi_plan(n):
    rng = random.Random(n)
    for i in range(9):
        count = rng.randint(0,n)
        src = rng.choices(range(max(1,n//(i+1))),k=count)
        dst = rng.sample(range(n),count)
        rounds = resident.plan(src,dst,n)
        expected = list(range(n))
        for a,b in zip(src,dst): expected[b]=a
        assert apply_plan(n,rounds)==expected


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires GPU')
def test_gpu_multi_bitwise():
    n = 100
    rng = random.Random(783)
    pool = torch.randint(256, (28,n,32768), dtype=torch.uint8, device='cuda')
    for count in [0,1,20,79,100]:
        before = pool.clone()
        src = rng.choices(range(30),k=count)
        dst = rng.sample(range(n), count)
        rounds = resident.plan(src,dst,n)
        resident.move(pool.data_ptr(),rounds,n)
        expected=list(range(n))
        for a,b in zip(src,dst): expected[b]=a
        assert torch.equal(pool, before[:,expected])


def test_shared_reads_never_mutate_other_slots(monkeypatch):
    r=tracker()
    q=request()
    r.index=resident.signatures(q,32)
    a=replace(q,req_id='a',slot_mapping=q.slot_mapping+16)
    b=replace(q,req_id='b',slot_mapping=q.slot_mapping+96)
    moves=[]
    monkeypatch.setattr(resident,'move',lambda base,rounds,n:moves.append(apply_plan(n,rounds)))
    assert r.begin(ctx(230),[a,b])==[]
    assert moves[0][4:8]==[4,4,5,6] and moves[0][10:13]==[4,5,6]
    assert {x['req']:x['pages'] for x in r.audit}=={'a':3,'b':3}
    r.complete(NS())
    assert r.index==resident.signatures(b,32)


def test_no_forward_without_wait_is_not_a_write():
    r=tracker()
    r.index=resident.signatures(request(),32)
    for i in range(3):
        r.begin(NS(slot_mapping={},attn_metadata=None),[])
    assert r.pending is None and len(r.index)==3
