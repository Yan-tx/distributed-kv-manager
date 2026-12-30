"""Admission bounds and the actual 0.26 block-accounting interfaces."""
import pytest
from types import SimpleNamespace as NS
from distributed_kv_manager.engine.v1.cohort import quota, earned_slots
from distributed_kv_manager.engine.v1.batch_scheduler import evictable_reader
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager


@pytest.mark.parametrize("rule",["auto","even","legacy","large","refill","steps","back"])
def test_same_physical_limits(rule):
    for cap in (8,16,24,32):
        for active in range(cap+1):
            for wait in (1,4,8,9,10,16,32,40):
                for size in (65000,98304,131072,131073,262023):
                    for front in (True,False):
                        for freed in (0,1,8,10,12,16):
                            legacy=min(cap,active+8 if active else 4)
                            new=quota(rule,waiting=wait,running=active,capacity=cap,
                                      opening=front,earned=freed,length=size,legacy=legacy)
                            assert active<=new<=cap
                            if active+wait<=16 or size<98304 or wait<4 or not active or rule=='legacy':
                                assert new==legacy
                            if new!=legacy and not front:
                                assert 8<new-active<=min(freed,(16 if rule=="back" else 12),wait)
                                assert size<=131072 or rule=="back"
                            if new!=legacy and front:
                                assert 0<new-active<=min(16,wait)
                                assert rule in ("steps","back") or (size>131072 and new-active<=10)


def test_earned_resets_and_debits():
    assert earned_slots(11,0,20)==0
    assert earned_slots(3,20,15)==16
    assert earned_slots(2,18,8)==10


def test_full_attention_evictable_changes_and_fallback():
    native=FullAttentionManager._get_num_evictable_blocks
    fast=evictable_reader(native, audit=True)
    pages=[KVCacheBlock(i) for i in range(800)]
    assert fast(pages)==800
    for j,b in enumerate(pages):
        b.ref_cnt=j%3
        b.is_null=j%5==0
    vals=[(b.ref_cnt,b.is_null) for b in pages]
    for a in [pages,pages[::-1],pages[:250],tuple(pages),pages+pages[1:6]]:
        assert fast(a)==native(a)
    assert vals==[(b.ref_cnt,b.is_null) for b in pages]
    pages[-2]=NS(ref_cnt=0,is_null=False)
    assert fast(pages)==native(pages)
    pages[-3].ref_cnt=False
    assert fast(pages)==native(pages)
    if hasattr(fast,'calls'):assert fast.calls==4


@pytest.mark.parametrize('start',[1,2,3,4])
@pytest.mark.parametrize('size',[130870,261920])
def test_drain_backlog(start,size):
    active=start
    for _ in range(2):
        before=active
        active=quota('steps',waiting=32-active,running=active,
                     capacity=32,opening=True,earned=0,length=size,
                     legacy=min(32,active+8))
        assert 0 < active-before <= 16
    assert active==32
