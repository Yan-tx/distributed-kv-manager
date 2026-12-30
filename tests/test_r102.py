"""Safety boundaries of native page sharing and the ByteLevel output path."""
from types import SimpleNamespace as Obj
import pytest
import torch

from distributed_kv_manager.engine.v1.batch_scheduler import memoized_hashes, only_complete
from distributed_kv_manager.engine.v1.prefill import route
from distributed_kv_manager.engine.v1.stream_context import priming_suffix


def req(ids, **override):
    x = dict(prompt_token_ids=ids, block_hashes=[], num_tokens=len(ids),
             cache_salt=None, lora_request=None, mm_features=[], prompt_embeds=None)
    x.update(override)
    return Obj(**x)


def test_exact_hash_memo():
    seen = []
    def hashes(request):
        seen.append(1)
        return request.prompt_token_ids[15::16]
    run = memoized_hashes(hashes, 16)
    a = list(range(8207))
    b = a[:]
    first = run(req(a))
    first[0] = -1
    a[40] = -1
    assert run(req(b)) == b[15::16]
    assert run(req(b[:4097])) == b[15:4097:16]
    assert len(seen) == 1
    assert run(req(a)) == a[15::16]
    assert len(seen) == 2


@pytest.mark.parametrize('extra', [
    dict(cache_salt='salt'), dict(lora_request='adapter'), dict(mm_features=[1]),
    dict(prompt_embeds=True), dict(block_hashes=[1]), dict(num_tokens=8193)])
def test_memo_bypass(extra):
    calls = []
    def compute(r):
        calls.append(1)
        return [1] * 512
    run = memoized_hashes(compute, 16)
    ids = [15] * 8192
    run(req(ids))
    run(req(ids, **extra))
    assert len(calls) == 2


def test_no_mixed_ownership():
    fn = only_complete(lambda h, n: (([1, 2],), 32, 0), 16)
    assert fn([], 38) == (([1, 2],), 32, 0)
    assert fn([], 48) == (([],), 0, 0)
    assert fn([], 31) == (([],), 0, 0)
    for value in [(([1],), 32, 0), (([1, 2],), 32, 16), (([1], [2]), 32, 0)]:
        with pytest.raises(RuntimeError):
            only_complete(lambda h, n: value, 16)([], 32)


def test_routes():
    md = Obj(max_query_len=7, causal=True, num_actual_tokens=7, use_cascade=False,
             sliding_window=None, query_start_loc=torch.tensor([0, 7]),
             seq_lens=torch.tensor([130951]), max_seq_len=130951,
             mm_prefix_range_tensor=None, rswa_prefix_lens=None, dcp_context_kv_lens=None,
             block_table=torch.ones((1, 8192), dtype=torch.int32))
    assert route(md) == 'paged'
    md.max_query_len = md.num_actual_tokens = 16384
    assert route(md) == 'dense'
    for k, val in [('num_actual_tokens', 32768), ('max_query_len', 1), ('causal', False),
                   ('sliding_window', (32, 0)), ('mm_prefix_range_tensor', torch.empty(0)),
                   ('use_cascade', True), ('seq_lens', torch.tensor([123, 456]))]:
        assert route(Obj(**{**vars(md), k: val})) is None


def test_skip_ambiguous_tail():
    from tokenizers import decoders
    backend = Obj(decoder=decoders.ByteLevel(), decode=lambda *a, **kw: 'OK')
    ids = [0] * 4100
    assert priming_suffix(backend, ids, True) == ids[-32:]
    assert priming_suffix(backend, ids, False) is None
    assert priming_suffix(backend, ids[:32], True) is None
    backend.decode = lambda *a, **kw: '\ufffd'
    assert priming_suffix(backend, ids, True) is None
    backend.decoder = decoders.WordPiece()
    assert priming_suffix(backend, ids, True) is None


def test_snapshot_reuses_only_unchanged_pages():
    from distributed_kv_manager.engine.v1.batch_scheduler import PageSnapshot
    from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id
    def miss(h, n):
        return ([],), 0, 0
    saved = PageSnapshot(miss)
    hashes = [i.to_bytes(32, 'big') for i in range(2048)]
    pages = [Obj(block_hash=make_block_hash_with_group_id(k, 0)) for k in hashes]
    saved.observe(hashes, pages, len(pages))
    assert saved(hashes, 4098)[0][0] == pages[:256]
    different = hashes[:]
    different[109] = b'changed'
    assert saved(different, 4098)[1] == 0
    pages[100].block_hash = None
    assert saved(hashes, 4098)[1] == 0
    assert saved(hashes, 8192)[1] == 0


def test_slot_copy_completed_before_close():
    from distributed_kv_manager.engine.v1.resident import Resident
    obj = object.__new__(Resident)
    calls=[]
    obj.index = {'x':[0,16,'a'*64,[2]], 'y':[16,32,'b'*64,[1]]}
    obj.capacity = 4
    obj.lease = Obj(commit=lambda arg: calls.append(set(arg)))
    obj.pending = None
    obj._slot_copy = torch.tensor([33, -1])
    obj._slot_done = Obj(synchronize=lambda: calls.append('fence'))
    obj.close()
    assert calls == ['fence', {'y'}]
    assert obj._slot_copy is None
    with pytest.raises(ValueError):
        obj._written_pages(torch.tensor([64]).numpy())


def test_decode_requires_direct_hit_or_finished_store():
    from distributed_kv_manager.engine.v1 import latency
    from distributed_kv_manager.engine.v1.v1_engine import V1KVEngineImpl
    e = object.__new__(V1KVEngineImpl)
    e._direct_hits = {'a': 8192}
    e._request_store_target_tokens = {'b': 16}
    e._request_store_emitted_tokens = {}
    out = Obj(num_scheduled_tokens={'a': 1, 'b': 1},
              scheduled_cached_reqs=Obj(req_ids=['a', 'b'], num_output_tokens=[2, 1]))
    assert not latency.pure_decode(out, e._ready_for_decode)
    e._request_store_emitted_tokens['b'] = 16
    assert latency.pure_decode(out, e._ready_for_decode)
    assert not e._request_store_is_complete('a')
    out.scheduled_new_reqs = ['x']
    assert not latency.pure_decode(out, e._ready_for_decode)
    out.scheduled_new_reqs = []
    out.scheduled_cached_reqs.resumed_req_ids = {'a'}
    assert not latency.pure_decode(out, e._ready_for_decode)
    e._direct_hits.clear()
    assert not e._ready_for_decode('a')
