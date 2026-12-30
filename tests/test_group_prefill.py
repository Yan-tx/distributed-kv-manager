from types import SimpleNamespace as NS
import pytest
from distributed_kv_manager.engine.v1.pressure import PressureScheduler
from distributed_kv_manager.engine.v1.batch_scheduler import PauseState


class Queue(list):
    def peek_request(self):return self[0]


def gate(size=128):
    x=object.__new__(PressureScheduler)
    x.set_pause_state(PauseState.UNPAUSED)
    x.running=[]
    x.skipped_waiting=[]
    x.max_num_running_reqs=4
    x.block_size=16
    x.kv_cache_config=NS(num_blocks=size*72)
    x._group_inputs=True
    x._incoming=('a',11)
    x._arrivals=None
    n=size*1024-211
    prior=[b'p']*(n//16)
    x._snapshot=NS(saved=(prior,None,None))
    x.waiting=Queue([NS(request_id='a',num_prompt_tokens=n,num_tokens=n,
        num_computed_tokens=0,num_preemptions=0,num_output_tokens=0,skip_reading_prefix_cache=False,
        lora_request=None,mm_features=None,prompt_embeds=None,cache_salt=None,
        sampling_params=NS(prompt_logprobs=None),prompt_token_ids=[1]*n,
        block_hashes=prior[:-1]+[b'new'])])
    return x


def test_no_unbounded_wait_for_a_single_new_query():
    x=gate()
    assert x._hold(15)
    assert not x._hold(2_000_015)
    x._incoming=('b',2_000_016)
    assert not x._hold(2_000_016)


@pytest.mark.parametrize('size,deadline',[(128,35_000_000),(256,68_000_000)])
def test_coalescing_does_not_slide_and_known_batches_run(size,deadline):
    x=gate(size)
    x._incoming=('b',13)
    assert x._hold(15) and x._hold(15+deadline-1)
    x.waiting.append(x.waiting[0])
    assert not x._hold(15+deadline)
    y=gate(size)
    assert y._hold(15)
    y.waiting*=4
    assert not y._hold(17)


@pytest.mark.parametrize('reason',['running','salt','disabled','exact','other','first','one','paused'])
def test_no_delay_when_ineligible(reason):
    x=gate()
    q=x.waiting[0]
    if reason=='running':x.running.append(q)
    if reason=='salt':q.cache_salt='private'
    if reason=='disabled':x._group_inputs=False
    if reason=='exact':q.block_hashes[-1]=b'p'
    if reason=='other':q.block_hashes[-64]=b'other'
    if reason=='first':x._snapshot.saved=([],[],[])
    if reason=='one':x.max_num_running_reqs=1
    if reason=='paused':x.set_pause_state(PauseState.PAUSED_NEW)
    assert not x._hold(15)


@pytest.mark.parametrize("case", ("partial","complete","none","hint","different","lagging","short"))
def test_aligned_four_reject_only_uneven_weak_proposals(case):
    from distributed_kv_manager.engine.v1.continuation import preserve_four
    reqs=[NS(num_prompt_tokens=130842,block_hashes=[b'p']*8178,max_tokens=32,
             num_output_tokens=1,spec_token_ids=[2,3] if i<2 else []) for i in range(4)]
    if case=='complete':
        for x in reqs:x.spec_token_ids=[4]
    if case=='none':
        for x in reqs:x.spec_token_ids=[]
    if case=='different':reqs[2].block_hashes[8113]=b'd'
    if case=='lagging':reqs[-1].num_output_tokens=2
    if case=='short':reqs[0].num_prompt_tokens=12000
    original=[x.spec_token_ids[:] for x in reqs]
    assert preserve_four(reqs,[reqs[0]] if case=='hint' else [])==(case=='partial')
    assert [x.spec_token_ids for x in reqs]==([[]]*4 if case=='partial' else original)


@pytest.mark.parametrize('size,hard',[(128,300),(256,480)])
def test_wide_burst_quiet_and_absolute_deadlines(size,hard):
    x=gate(size)
    x.max_num_running_reqs=32
    x._wide_admission=True
    first=x.waiting[0]
    assert x._hold(0)
    assert not x._hold(13_000_000)
    x._arrivals=None
    x.waiting.append(first)
    assert x._hold(0)
    for t in range(20,hard,20):
        x.waiting.append(first)
        assert x._hold(t*1_000_000)
    assert not x._hold(hard*1_000_000)
    assert not x._hold(hard*1_000_000+1)
    x._arrivals=None
    assert x._hold(1)
    x.running.append(first)
    assert not x._hold(2)
    x.running.clear()
    x.waiting.extend([first]*(32-len(x.waiting)))
    assert not x._hold(3)


@pytest.mark.parametrize('size,gap,cap',[(128,9,42),(256,16,76)])
def test_early_group_requires_two_ready_then_stops(size,gap,cap):
    x=gate(size)
    x.max_num_running_reqs=32
    x._wide_admission=x._short_admission=True
    q=x.waiting[0]
    x._incoming=('b',0)
    ms=1_000_000
    assert x._hold(0) and x._hold(gap*ms)
    x.waiting.append(q)
    t=(gap+1)*ms
    assert x._hold(t) and x._hold(t+gap*ms-1)
    assert not x._hold(t+gap*ms)
    x.waiting.append(q)
    assert not x._hold(t+gap*ms+1)
    x._arrivals=None
    assert x._hold(0)
    for elapsed in range(gap-1,cap,gap-1):
        x.waiting.append(q)
        assert x._hold(elapsed*ms)
    x.waiting.append(q)
    assert not x._hold(cap*ms)


@pytest.mark.parametrize('condition',['running','full','paused','repeat','legacy','disabled'])
def test_short_admission_respects_safety_and_opt_out(condition):
    x=gate(128)
    x.max_num_running_reqs=32
    x._wide_admission=x._short_admission=True
    q=x.waiting[0]
    x.waiting.append(q)
    if condition=='running':x.running.append(q)
    if condition=='full':x.waiting*=16
    if condition=='paused':x.set_pause_state(PauseState.PAUSED_NEW)
    if condition=='repeat':q.block_hashes[-1]=b'p'
    if condition=='disabled':x._group_inputs=False
    if condition=='legacy':
        x._short_admission=False
        assert x._hold(0) and x._hold(27_999_999)
        assert not x._hold(28_000_000)
    else:
        assert not x._hold(0)


def test_short_group_stops_at_deadline_or_four_without_delaying_a_decode(monkeypatch):
    monkeypatch.setattr("time.sleep",lambda n:None)
    x=gate()
    x.max_num_running_reqs=32
    x._wide_admission=x._short_batch=True
    r=x.waiting[0]
    r.num_prompt_tokens=128
    assert x._hold(0)
    x.waiting.append(NS())
    assert x._hold(7_900_000)
    assert not x._hold(8_000_000)
    assert not x._hold(8_000_001)
    x._arrivals=None
    x.waiting.extend([NS(),NS()])
    assert not x._hold(3_000_000)
    x.waiting=Queue([r])
    x.running=[NS()]
    assert not x._hold(4_000_000)
    x.running=[]
    x._short_batch=False
    assert not x._hold(5_000_000)


def test_short_aligned_groups_preserve_unanimous_and_page_hints():
    from distributed_kv_manager.engine.v1.continuation import preserve_four
    reqs=[NS(num_prompt_tokens=100+i,max_tokens=20,num_output_tokens=4,
             spec_token_ids=[1,2]) for i in range(4)]
    assert not preserve_four(reqs,[],short=True)
    reqs[2].spec_token_ids=[]
    assert not preserve_four(reqs,[reqs[0]],short=True)
    reqs[1].max_tokens=21
    assert not preserve_four(reqs,[],short=True)
    reqs[1].max_tokens=20
    assert preserve_four(reqs,[],short=True)
    assert not any(r.spec_token_ids for r in reqs)


@pytest.mark.parametrize("width,active,expected",[(4,0,4),(32,0,4),(32,1,9),(32,12,20),(32,30,32)])
def test_new_join_only_limits_likely_changed_long_prompts(width,active,expected):
    x=gate()
    x.max_num_running_reqs=width
    x._wide_admission=x._limit_new=True
    x.waiting=Queue([x.waiting[0]]*25)
    x.running=[NS() for _ in range(active)]
    assert x._step_capacity()==expected
    x.skipped_waiting=[NS()]
    assert x._step_capacity()==width
    x.skipped_waiting=[]
    r=x.waiting[0]
    r.cache_salt='other'
    assert x._step_capacity()==width
    r.cache_salt=None
    r.block_hashes[-1]=b'p'
    assert x._step_capacity()==width
    r.block_hashes[-1]=b'new'
    r.block_hashes[-64]=b'x'
    assert x._step_capacity()==width


def test_cap_restored_when_native_schedule_raises(monkeypatch):
    from distributed_kv_manager.engine.v1 import arena_worker
    from distributed_kv_manager.engine.v1.batch_scheduler import RestoreScheduler
    x=gate()
    x.max_num_running_reqs=32
    x.max_num_scheduled_tokens=16384
    x._wide_admission=x._limit_new=True
    x.waiting=Queue([x.waiting[0]]*12)
    monkeypatch.setattr(arena_worker,"active",NS(tail=NS()))
    def failed(s,*args,**kw):
        assert s.max_num_running_reqs==4
        raise ValueError("test failure")
    monkeypatch.setattr(RestoreScheduler,"schedule",failed)
    with pytest.raises(ValueError,match="test failure"):
        x.schedule()
    assert x.max_num_running_reqs==32 and x.max_num_scheduled_tokens==16384


def test_replenishment_after_first_completion(monkeypatch):
    from distributed_kv_manager.engine.v1 import arena_worker
    from distributed_kv_manager.engine.v1.batch_scheduler import RestoreScheduler
    x=gate(128)
    x.max_num_running_reqs=32
    x.max_num_scheduled_tokens=16384
    x._wide_admission=x._limit_new=x._age_admission=True
    req=x.waiting[0]
    req._dkv_ready=0
    x.waiting=Queue([req]*22)
    x.finished_req_ids=set()
    monkeypatch.setattr(arena_worker,"active",NS(tail=NS(rows=None)))
    caps=[]
    def step(s,*args,**kw):
        caps.append(s.max_num_running_reqs)
        return NS(kv_connector_metadata=None)
    monkeypatch.setattr(RestoreScheduler,"schedule",step)
    x.schedule()
    assert x._opening and caps[-1]==4
    x.running=[NS()]*9
    x.schedule()
    assert x._opening and caps[-1]==20
    x.finished_req_ids={'finished'}
    x.schedule()
    assert not x._opening and caps[-1]==17
    x.finished_req_ids.clear()
    x.schedule()
    assert not x._opening and caps[-1]==17
    x.running=[]
    x.schedule()
    assert x._opening and caps[-1]==4
    assert x.max_num_running_reqs==32 and x.max_num_scheduled_tokens==16384


@pytest.mark.parametrize('size,count,expected', [(128,28,14),(256,28,12),(128,12,12),(128,9,12)])
def test_auto_retains_standard_limit_for_longer_or_smaller_groups(size,count,expected):
    x=gate(size)
    x.max_num_running_reqs=32
    x._wide_admission=x._limit_new=x._age_admission=x._age_auto=True
    x._opening=True
    x.running=[NS()]*4
    first=x.waiting.peek_request()
    first._dkv_ready=0
    x.waiting=Queue([first]*count)
    assert x._step_capacity()==expected
    x._opening=False
    assert x._step_capacity()==12


@pytest.mark.parametrize("size",[128,256])
def test_opening_and_replenishment_are_debited_once(monkeypatch,size):
    from distributed_kv_manager.engine.v1 import arena_worker
    from distributed_kv_manager.engine.v1.batch_scheduler import RestoreScheduler
    x=gate(size)
    x.max_num_running_reqs=32
    x.max_num_scheduled_tokens=16384
    x._wide_admission=x._limit_new=x._age_admission=x._age_auto=True
    x._policy="back"
    x._earned=x._changed=0
    x.finished_req_ids=set()
    item=x.waiting[0]
    item._dkv_ready=0
    x.waiting=Queue([item]*32)
    monkeypatch.setattr(arena_worker,"active",NS(tail=NS(rows=None)))
    observed=[]
    max_new=32
    def step(s,*args,**kw):
        cap=s.max_num_running_reqs
        observed.append(cap)
        assert len(s.running)<=cap<=32
        added=min(len(s.waiting),cap-len(s.running),max_new)
        del s.waiting[:added]
        s.running.extend([NS()]*added)
        s.finished_req_ids.clear()
        return NS(kv_connector_metadata=None,scheduled_new_reqs=[NS()]*added)
    monkeypatch.setattr(RestoreScheduler,"schedule",step)
    for _ in range(3):
        x.schedule()
    assert observed==[4,18,32] and not x.waiting and x._opening
    x.running=x.running[:17]
    x.waiting.extend([item]*20)
    x.finished_req_ids=set(range(15))
    max_new=5
    x.schedule()
    assert observed[-1]==32 and not x._opening and x._earned==10
    max_new=32
    x.schedule()
    assert observed[-1]==32 and x._earned==0
    x.running=[]
    x.waiting.extend([item]*22)
    x.finished_req_ids=set(range(28))
    x.schedule()
    assert x._opening and observed[-1]==4 and x._earned==0
    assert x.max_num_running_reqs==32 and x.max_num_scheduled_tokens==16384
