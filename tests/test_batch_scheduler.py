from types import SimpleNamespace as NS
import pytest
from distributed_kv_manager.engine.v1.batch_scheduler import RestoreScheduler, Scheduler, PauseState

class Queue(list):
    def peek_request(self): return self[0]


def req(n=32000):
    return NS(num_prompt_tokens=n, num_computed_tokens=0)


def idle():
    x = object.__new__(RestoreScheduler)
    x.set_pause_state(PauseState.UNPAUSED)
    x.waiting = Queue([req()])
    x.running = []
    x.skipped_waiting = []
    x.max_num_running_reqs = 4
    x.block_size = 16
    x.kv_cache_config = NS(num_blocks=16385)
    return x


def test_no_sliding_or_rearm():
    x=idle()
    assert x._hold(15)
    x.waiting.append(req())
    assert x._hold(15+x.window_ns-1)
    assert not x._hold(15+x.window_ns)
    assert not x._hold(16+x.window_ns)
    x.waiting.pop(0)
    assert x._hold(17+x.window_ns)
    x.waiting.extend([req(),req(),req()])
    assert not x._hold(18+x.window_ns)


@pytest.mark.parametrize("reason",["running","preempted","swapped","single","large","short","paused","empty"])
def test_no_delay(reason):
    x=idle()
    if reason=="running": x.running.append(req())
    if reason=="preempted": x.waiting[0].num_computed_tokens=20
    if reason=="swapped": x.skipped_waiting.append(req())
    if reason=="single": x.max_num_running_reqs=1
    if reason=="large": x.waiting[0]=req(180000)
    if reason=="short": x.waiting[0]=req(17)
    if reason=="paused": x.set_pause_state(PauseState.PAUSED_ALL)
    if reason=="empty": x.waiting.clear()
    assert not x._hold(7)


def test_exception_is_not_a_permanent_pause(monkeypatch):
    def fail(self, throttle):
        assert self.pause_state==PauseState.PAUSED_NEW
        assert throttle is True
        raise RuntimeError("example")
    x=idle()
    monkeypatch.setattr(Scheduler, "schedule", fail)
    with pytest.raises(RuntimeError,match="example"):
        x.schedule(True)
    assert x.pause_state==PauseState.UNPAUSED
