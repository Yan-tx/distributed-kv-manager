"""Verify per-engine, opt-in hints for published generation pages only."""
import threading
from types import SimpleNamespace as Row

import pytest

from distributed_kv_manager.engine.v1.page_draft import PageDraft, PAGE


def req(generated=32, prefix=33, salt="a"):
    p=Row(temperature=0,min_p=0,logit_bias=None,prompt_logprobs=None,logprobs=None,frequency_penalty=0,
          presence_penalty=0,repetition_penalty=1,bad_words=[],allowed_token_ids=None,structured_outputs=None)
    count=prefix+generated
    return Row(sampling_params=p,skip_reading_prefix_cache=False,cache_salt=salt,
               prompt_token_ids=list(range(prefix)),num_prompt_tokens=prefix,
               num_output_tokens=generated,num_tokens=count,max_tokens=32,
               all_token_ids=list(range(count)),block_hashes=[bytes([i])*32 for i in range(1,count//16+1)],
               status=Row(name='FINISHED_LENGTH_CAPPED'))


def cache():
    return Row(live={bytes([i])*32:{i} for i in range(1,20)},lock=threading.Lock())


def test_successor_hint_respects_prefix_and_crosses_only_live_pages():
    pages=cache()
    h=PageDraft(12)
    original=req()
    h.learn(original,pages)
    assert h.stats['learned']==2 and len(h.edges)==2
    assert all(len(e[1])==PAGE.size==64 for e in h.edges.values())
    assert h.propose(req(1),pages)==list(range(34,46))
    assert h.propose(req(12),pages)==list(range(45,57))
    assert h.propose(req(30),pages)==[63]
    assert h.propose(req(31),pages)==[]
    # Confirmed position has a different next token. That branch must miss.
    other=req(3)
    other.all_token_ids[-1]=999
    assert h.propose(other,pages)==[] and h.stats['mismatches']==1
    h.clear()
    assert h.propose(req(1),pages)==[] and not h.edges


def test_no_unconfirmed_or_evicted_page_hints():
    pages=cache()
    h=PageDraft(16)
    commit=req(31)
    h.learn(commit,pages)
    # Position 63 is the final output, not a KV token computed by a forward.
    assert len(h.edges)==1
    assert h.propose(req(12),pages)==[45,46,47]
    h.learn(req(),pages)
    assert h.propose(req(12),pages)==list(range(45,61))
    del pages.live[bytes([4])*32]
    assert h.propose(req(12),pages)==[45,46,47]
    pages.live[bytes([4])*32]={123}
    assert h.propose(req(12),pages)==[45,46,47]
    del pages.live[bytes([2])*32]
    assert h.propose(req(1),pages)==[]
    assert h.stats['stale']==2
    assert not h.edges

@pytest.mark.parametrize('end',['RUNNING','FINISHED_ERROR','FINISHED_ABORTED','PREEMPTED','FINISHED_IGNORED'])
def test_discard_unfinished_hints(end):
    h=PageDraft(12)
    src=req()
    src.status.name=end
    h.learn(src,cache())
    assert not h.edges

def test_domains_and_eligibility():
    h=PageDraft(12)
    c=cache()
    h.learn(req(),c)
    for salt in [None,'','b']:
        assert h.propose(req(1,salt=salt),c)==[]
    for key,v in [('skip_reading_prefix_cache',True),('lora_request',object()),('mm_features',[object()]),('prompt_token_ids',None),('prompt_embeds',object())]:
        x=req(1)
        setattr(x,key,v)
        assert h.propose(x,c)==[]
    x=req(1)
    x.sampling_params.temperature=.4
    assert h.propose(x,c)==[]
    assert h.propose(req(0),c)==[]
    assert h.propose(req(1,prefix=15),c)==[]
    assert PageDraft(12).propose(req(1),c)==[]
    x=req()
    x.skip_reading_prefix_cache=True
    fresh=PageDraft(12)
    fresh.learn(x,c)
    assert not fresh.edges

def test_bounded_hint_index_and_prompt_only():
    c=cache()
    h=PageDraft(12,capacity=2)
    h.learn(req(1,prefix=127),c)
    assert not h.edges
    h.learn(req(),c)
    h.learn(req(salt='other'),c)
    assert len(h.edges)==2 and h.stats['evictions']==2
    assert not h.propose(req(1),c)
    assert h.propose(req(1,salt='other'),c)==list(range(34,46))
    assert len(h.edges)==2
    for depth,capacity in [(0,3),(4,0),(17,5)]:
        with pytest.raises(ValueError):
            PageDraft(depth,capacity)
