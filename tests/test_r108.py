"""Single-step mirror guards and SM80 page loads for R10.8."""
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from distributed_kv_manager.engine.v1 import dense_sm80, last_rows, prefill


def mirror_fixture():
    q = torch.tensor([0, 2048], dtype=torch.int32)
    lens = torch.tensor([4096], dtype=torch.int32)
    gpu = torch.arange(272, dtype=torch.int32)[None]
    pages = gpu.numpy().copy()
    table = NS(block_table=NS(gpu=gpu), get_numpy_array=lambda: pages,
               block_size=16, blocks_per_kv_block=1, pcp_world_size=1,
               dcp_world_size=1, num_blocks_per_row=[272])

    class Group(list):
        @property
        def block_tables(self):
            return self

    runner = NS(use_async_scheduling=False, query_start_loc=NS(gpu=q, np=q.numpy()),
                seq_lens=lens, optimistic_seq_lens_cpu=lens.clone(),
                input_batch=NS(num_reqs=1, block_table=Group([table])))
    md = NS(query_start_loc=q, seq_lens=lens, block_table=gpu,
            max_query_len=2048, max_seq_len=4096)
    return runner, md, table


def test_prefix_mirror_and_interior_holes():
    r, md, tab = mirror_fixture()
    ids = prefill.host_table(md, r, (2048, None))
    assert prefill.page_span(ids, 256, 256) == (0, 256)
    tab.get_numpy_array()[0, [62, 75]] = ids[[75, 62]]
    assert prefill.page_span(ids, 256, 256) == (None, 256)
    with pytest.raises(ValueError):
        prefill.page_span(ids, 255, 256)
    for bad in (-1, 256):
        ids[70] = bad
        with pytest.raises(ValueError):
            prefill.page_span(ids, 256, 256)


@pytest.mark.parametrize('case', ['absent', 'async', 'query', 'length', 'order', 'extent',
                                  'groups', 'row', 'blocks', 'table', 'cp', 'tokens'])
def test_no_mirror_for_untrusted_step(case):
    r, md, b = mirror_fixture()
    c = (2048, None)
    if case == 'absent':
        c = None
    if case == 'async':
        r.use_async_scheduling = True
    if case == 'query':
        md.query_start_loc = md.query_start_loc.clone()
    if case == 'length':
        md.seq_lens = md.seq_lens.clone()
    if case == 'order':
        r.optimistic_seq_lens_cpu[0] -= 16
    if case == 'extent':
        b.num_blocks_per_row[0] = 255
    if case == 'groups':
        r.input_batch.block_table.append(b)
    if case == 'row':
        r.input_batch.num_reqs = 2
    if case == 'blocks':
        b.blocks_per_kv_block = 2
    if case == 'table':
        md.block_table = md.block_table.clone()
    if case == 'cp':
        b.pcp_world_size = 2
    if case == 'tokens':
        md.max_query_len = 2050
    assert prefill.host_table(md, r, c) is None


def make_prefill(kernel):
    p = prefill.Prefill.__new__(prefill.Prefill)
    p.scale = 128 ** -.5
    p.heads = 28
    p.kernel, p.last = kernel, None
    p.overlap = p.direct = p.aligned = True
    p.audit = False
    p.stats = dict.fromkeys(('views', 'aligned', 'table_copies', 'host_tables',
                             'audited_tables', 'dense_plans', 'sm80', 'peak_bytes',
                             'direct_pages', 'avoided_gather_bytes'), 0)
    return p


def test_lazy_fallback_and_audit():
    p = make_prefill(object())
    q = torch.zeros((17, 28, 128), dtype=torch.bfloat16)
    kv = torch.ones((6, 16, 4, 256), dtype=q.dtype)
    calls = []
    p.dense = NS(plan=lambda *a, **kw: calls.append(kw),
                 run=lambda *a, **kw: None)
    ids = torch.tensor([1, 4, 3], dtype=torch.int32)
    p.audit = True
    with pytest.raises(RuntimeError, match='mirror mismatch'):
        p.plan('dense', 17, 44, ids, len(kv), np.arange(3))
    p.plan('dense', 17, 44, ids, len(kv), ids.numpy())
    assert not calls
    for _ in range(2):
        p.run('dense', q, kv, torch.empty_like(q))
    assert len(calls) == 1 and p.stats['peak_bytes'] == 3 * 32768
    with pytest.raises(ValueError):
        p.run('dense', q, kv[:4], torch.empty_like(q))
    p.plan('dense', 17, 44, ids, len(kv))
    p.run('dense', q, kv, torch.empty_like(q))
    assert len(calls) == 2 and p.stats['table_copies'] == 1


def test_event_guard():
    seen = []
    last = last_rows.LastRows.__new__(last_rows.LastRows)
    last.candidate = (2048, torch.tensor([2047]))
    last.event = NS(query=lambda: False, synchronize=lambda: seen.append(True))
    stats = dict(index_copies=0, index_waits=0)
    assert last.select(2048, stats) == 1920 and seen == [True]
    assert stats['index_waits'] == 1
    last.end()
    assert last.select(2048, stats) == 0 and seen == [True]


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA attention')
def test_physical_permutation_and_unaligned_query():
    if torch.cuda.get_device_capability() != (8, 0):
        pytest.skip('SM80')
    torch.manual_seed(2775)
    op = dense_sm80.initialize('require')
    p = make_prefill(op)
    p.audit = True
    with torch.cuda.stream(torch.cuda.Stream()):
        for t, n, h in ((128, 192, 28), (1024, 1024, 36),
                        (2053, 4096, 28), (3967, 16384, 36)):
            q = torch.randn(t, h, 128, dtype=torch.bfloat16, device='cuda')[:, :28]
            kv = torch.randn(n//16 + 13, 16, 4, 256, dtype=q.dtype, device=q.device)
            ids = torch.randperm(len(kv), dtype=torch.int32, device=q.device)[:n//16]
            before = kv.clone()
            dense = kv.index_select(0, ids).view(n, 4, 256)
            out = torch.empty((t, 28, 128), device=q.device, dtype=q.dtype)
            ref = torch.empty_like(out)
            assert dense_sm80.execute(op, q, dense, ref, p.scale, aligned=False)
            assert dense_sm80.execute(op, q, dense, out, p.scale, aligned=True)
            assert torch.equal(ref, out)
            out.fill_(float('nan'))
            p.plan('dense', t, n, ids, len(kv), ids.cpu().numpy())
            p.run('dense', q, kv, out)
            assert torch.equal(ref, out)
            assert torch.equal(kv, before)
            assert not dense_sm80._execute_checked_pages(op, q, kv, ids, n-1, out, p.scale)
            assert not dense_sm80._execute_checked_pages(op, q, kv, ids.long(), n, out, p.scale)
    assert p.stats['peak_bytes'] == 0 and p.stats['direct_pages'] == 4
    assert p.stats['avoided_gather_bytes'] == (192 + 1024 + 4096 + 16384)*2048


def test_gather_budget_is_one_complete_layer():
    keep = 4096 << 20
    for n in (130944, 262016):
        amount = n * 2048
        assert prefill.prefer_direct(keep + amount - 1, keep, n)
        assert not prefill.prefer_direct(keep + amount, keep, n)
        assert not prefill.prefer_direct(keep + amount, keep, n - 1)


def test_only_retry_scratch_allocation(monkeypatch):
    p = make_prefill(object())
    p.direct = None
    p.stats['allocation_retries'] = 0
    q = torch.empty((128, 28, 128), dtype=torch.bfloat16)
    kv = torch.empty((9, 16, 4, 256), dtype=q.dtype)
    ids = torch.tensor([5, 2, 7, 1, 0, 4, 6, 3], dtype=torch.int32)
    p.plan('dense', 128, 128, ids, len(kv))
    p.read_pages = False
    calls = []

    def direct(*a):
        calls.append(1)
        return True

    def oom(*a, **kw):
        raise torch.cuda.OutOfMemoryError('allocation')

    p.direct_layer = direct
    with monkeypatch.context() as mp:
        mp.setattr(torch, 'empty', oom)
        p.run('dense', q, kv, q)
        p.run('dense', q, kv, q)
        assert p.stats['allocation_retries'] == 1 and len(calls) == 2
        p.direct = p.read_pages = False
        with pytest.raises(torch.cuda.OutOfMemoryError):
            p.run('dense', q, kv, q)
    p.direct = None
    monkeypatch.setattr(torch, 'index_select', oom)
    with pytest.raises(torch.cuda.OutOfMemoryError):
        p.run('dense', q, kv, q)
    assert len(calls) == 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA page planner')
def test_auto_queries_only_fragmented_steps(monkeypatch):
    p = make_prefill(object())
    p.direct = None
    p.keep = 4 << 30
    p.stats.update(auto_gather=0, auto_direct=0)
    ids = torch.arange(256, dtype=torch.int32, device='cuda')
    calls = []

    def info(device):
        calls.append(device)
        return (p.keep + 4096 * 2048 - len(calls) + 1, 80 << 30)

    monkeypatch.setattr(torch.cuda, 'mem_get_info', info)
    p.plan('dense', 1024, 4096, ids, 256)
    assert not calls
    shuffled = ids.flip(0)
    p.plan('dense', 1024, 4096, shuffled, 256)
    assert p.read_pages is False
    p.plan('dense', 1024, 4096, shuffled, 256)
    assert p.read_pages is True
    p.plan('dense', 1024, 4095, shuffled, 256)
    assert not p.read_pages and len(calls) == 2
    assert p.stats['auto_direct'] == p.stats['auto_gather'] == 1
