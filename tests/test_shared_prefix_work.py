from collections import Counter
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from distributed_kv_manager.engine.v1.shared_decode import (
    SharedDecode, prefix_chunk, query_hint)


def test_paged_plan_budget_and_occupancy():
    for pages in (6144, 8176, 16368):
        for n in range(1,2049):
            size = prefix_chunk(n,pages)
            if size is None:
                continue
            tiles = (n*7+127)//128
            parts = (pages+size-1)//size
            assert tiles*parts <= 135
            orig = max(1,54//tiles)
            assert ((tiles*parts+26)//27)*orig < ((tiles*orig+26)//27)*parts
    assert prefix_chunk(578,8176) == 2044
    assert prefix_chunk(578,6143) is None
    assert prefix_chunk(32,16368) is None


def test_new_query_hint_ragged_reordered_positions():
    ids = np.zeros((6,90), np.int32)
    ids[1,44] = 7
    q = [0,40,74,75,102,126]
    keep,expand = query_hint(q,[80,74,62,67,65],ids)
    # Rows 0 and 1 agree at four positions. Row 2 is a decode. Row 3
    # shares all its positions with 0. Row 4 starts a position later.
    assert keep == list(range(40))+list(range(44,75))+list(range(102,126))
    assert [keep[i] for i in expand] == (list(range(40))+list(range(4))
            +list(range(44,75))+list(range(27))+list(range(102,126)))
    assert query_hint(q,[80,74,62,67,65],ids[:2]) is None
    assert query_hint(q,[80,74,62,67,65],ids[:,:79]) is None
    assert query_hint(q,[80,74,62,67,65],None) is None
    assert query_hint([0,40,80],[80,80],ids[:2]) is None


def test_snapshot_refresh_does_not_validate_recycled_blocks():
    from distributed_kv_manager.engine.v1.batch_scheduler import PageSnapshot
    from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id as key
    hashes = [i.to_bytes(32,'big') for i in range(8192)]
    pages = [NS(block_hash=key(k,0)) for k in hashes]
    miss = ([],),0,0
    snap = PageSnapshot(lambda *args:miss, partial=True)
    snap.observe(hashes,pages,len(hashes))
    hashes[-1] = b'h'*32
    pages[-1] = NS(block_hash=key(hashes[-1],0))
    snap.observe(hashes,pages,len(hashes))
    assert snap(hashes,131072)[1] == 131072
    for idx in (256,8191):
        pages[idx].block_hash = None
        snap.observe(hashes,pages,len(hashes))
        assert snap(hashes,131072) == miss
        pages[idx].block_hash = key(hashes[idx],0)
        snap.observe(hashes,pages,len(hashes))
        assert snap(hashes,131072)[1] == 131072


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_common_only_exact_compaction_and_mismatch():
    torch.manual_seed(7021)
    stats = Counter()
    ws = torch.empty(256<<20,dtype=torch.uint8,device='cuda')
    kernel = SharedDecode(ws,128**-.5,stats,waves=True)
    baseline = SharedDecode(ws,128**-.5,Counter())
    n = 8
    pages = 6144
    seq = pages*16
    data = torch.randn(pages+2*n,16,4,256,device='cuda',dtype=torch.bfloat16)
    table = torch.randperm(pages,device='cuda',dtype=torch.int32).repeat(n,1)
    table = torch.cat([table,torch.arange(pages,pages+2*n,device='cuda',dtype=torch.int32).view(n,2)],1)
    hints = np.zeros((n,seq+32),np.int32)
    hints[:,seq+10] = np.arange(n)
    query = torch.randn(n,32,36,128,device='cuda',dtype=data.dtype)
    query[1:,:10].copy_(query[0:1,:10].clone())
    q = query.view(n*32,36,128)[:,:28]
    out,ref = torch.empty_like(q),torch.empty_like(q)
    plan = ([32*i for i in range(n+1)],[(pages+2)*i for i in range(n+1)],[16]*n)
    assert baseline.plan(table,plan)
    assert kernel.plan(table,plan,tokens=hints,audit=True)
    baseline.run(q,data,ref)
    kernel.run(q,data,out)
    assert stats['compact_checks'] == 1 and stats['compact_saved'] == 70
    assert (out.float()-ref.float()).norm() < 0.02*ref.float().norm()
    assert not torch.equal(out[0],out[32])  # private KV remains causal and distinct
    query[0,0,0,0] = 0.0
    query[1:,0,0,0] = -0.0
    kernel.run(q,data,out)
    assert stats['compact_declined'] == 1 and kernel.mapping is None
    assert kernel.plan(table,plan)
    assert kernel.mapping is None and kernel.reused
    kernel.run(q,data,ref)
    assert torch.equal(ref,out)


def test_rolling_token_check_preserves_validation(monkeypatch):
    from distributed_kv_manager.engine.v1 import completion_input as inp, token_scan
    from vllm.v1.engine.input_processor import InputProcessor
    native = InputProcessor._validate_model_input
    mod = token_scan.initialize()
    if mod is None:
        pytest.skip('native extension unavailable')
    for v in ([], [0], [3,9,1], [2**31-1,0]):
        assert mod.max_id(v) == max(v,default=0)
    for v in ([True], [-1], [0,None], [2**31], [2**140], (17,), [b'9']):
        assert mod.max_id(v) is None
    monkeypatch.setattr(InputProcessor,'_validate_model_input',native)
    inp.install_maximum()
    validate = InputProcessor._validate_model_input
    assert validate is not native
    # No process-level override, no second patch.
    inp.install_maximum()
    assert InputProcessor._validate_model_input is validate
    assert 'max' not in native.__globals__
    calls = []
    self = NS(model_config=NS(get_vocab_size=lambda:600),
              tokenizer=NS(max_token_id=550),
              _validate_prompt_len=lambda *a:calls.append(a))
    prompt = dict(type='token',prompt_token_ids=[2]*131072)
    key = inp.active.set(True)
    try:
        for pos in (0,65535,131071):
            prompt['prompt_token_ids'][pos] = 599
            assert validate(self,prompt,'decoder') is None
            prompt['prompt_token_ids'][pos] = 600
            for f in (validate,native):
                with pytest.raises(ValueError, match='Token id 600 is out of vocabulary'):
                    f(self,prompt,'decoder')
            prompt['prompt_token_ids'][pos] = 8
        assert calls==[(131072,'decoder')]*9
    finally:
        inp.active.reset(key)


def test_cached_count_handles_missing_partial_and_multiple_groups():
    from distributed_kv_manager.engine.v1.pressure import cached_count
    def page(n):
        return NS(block_hash_num_tokens=n,block_hash=None if n is None else b'x')
    groups = [[page(i*16) for i in range(1,8193)]]
    req = NS(request_id='A')
    hits = []
    def native(request):
        hits.append(request)
        return min(max((p.block_hash_num_tokens or 0 for p in g),default=0) for g in groups)
    mgr = NS(get_blocks=lambda rid:NS(blocks=groups), estimate_cached_tokens=native)
    fast = cached_count(mgr)
    for i in range(8):
        assert fast(req)==131072 and not hits
        groups[0].append(page(None))
    assert fast(req)==131072 and len(hits)==1
    groups[0] = groups[0][:8192]+[page(131081)]
    assert fast(req)==131081 and len(hits)==2
    groups.append([page(16)])
    assert fast(req)==16 and len(hits)==3
    groups.pop()
    groups[0].pop()
    assert cached_count(mgr,audit=True)(req)==131072 and len(hits)==4
    mgr.estimate_cached_tokens = lambda r:0
    with pytest.raises(RuntimeError,match='cached token count'):
        cached_count(mgr,audit=True)(req)


def test_checked_native_slots_never_accept_equal_replacements(monkeypatch):
    from distributed_kv_manager.engine.v1 import token_scan
    from distributed_kv_manager.engine.v1.batch_scheduler import PageSnapshot
    from vllm.v1.core.kv_cache_utils import KVCacheBlock, make_block_hash_with_group_id
    mod = token_scan.initialize()
    if mod is None:
        pytest.skip('CPython fast path not available')
    blocks = [KVCacheBlock(i+1) for i in range(8192)]
    keys = []
    for i,p in enumerate(blocks):
        key = make_block_hash_with_group_id(i.to_bytes(32,'big'),0)
        keys.append(key)
        p.set_block_hash(key,(i+1)*16)
    snap = PageSnapshot(None,partial=True,pool=NS(blocks=blocks))
    assert snap.slot is KVCacheBlock._block_hash
    assert mod.live_keys(snap.slot,blocks,keys,len(keys)) is True
    assert mod.live_keys(snap.slot,blocks,keys,len(keys)+1) is False
    assert mod.live_keys(snap.slot,blocks,keys,-1) is False
    assert mod.live_keys(snap.slot,[NS()],keys,1) is None
    assert mod.live_keys(KVCacheBlock.block_hash,blocks,keys,1) is None
    for i in (0,4200,8191):
        block=blocks[i]
        block.reset_hash()
        assert not snap.live(blocks,keys,len(keys))
        block.set_block_hash(bytes(bytearray(keys[i])),(i+1)*16)
        assert block.block_hash == keys[i] and not snap.live(blocks,keys,len(keys))
        block.reset_hash()
        block.set_block_hash(keys[i],(i+1)*16)
    monkeypatch.setattr(token_scan,'_module',None)
    assert snap.live(blocks,keys,len(keys))
    blocks[415].reset_hash()
    assert not snap.live(blocks,keys,len(keys))
