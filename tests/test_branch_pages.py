"""The branch value refines its donor; it never authorizes pages by itself."""
import pytest
import torch

from test_branch import OPTIONS, prepare
from test_dkv_radix_baseline import engine, LAYER, request, schedule
from distributed_kv_manager.engine.v1 import branch

PAGES = OPTIONS | dict(radix_branch_pages=True)


@pytest.mark.parametrize("common", [
    0, 255, 256, 271, 272, 511, 512, 2047, 2048, 2303, 2304, 2320, 3567, 4095, 4096])
def test_page_match_and_both_halves(engine, common):
    with engine(**PAGES) as (core, _):
        _, original = prepare(core)
        x = request('read', 4096, reversed(range(256)))
        x.prompt_token_ids[common] += 17
        lo = common // 2048 * 2048
        hit = common // 16 * 16 if common - lo >= 256 else lo
        assert core.get_num_new_matched_tokens(x, 0) == (hit, False)
        meta = schedule(core, x, 4096)
        assert [r.radix_chunk_ranges[0][0] for r in meta.requests if r.is_store] == list(range(lo,4096,2048))
        if hit:
            load, = [r for r in meta.requests if not r.is_store]
            dst = torch.full_like(original, -1)
            core._load_and_inject(LAYER, dst, load, None)
            assert torch.equal(dst.view(2,4096,1)[:,load.slot_mapping], original.view(2,4096,1)[:,:hit])
            assert (dst == -1).sum().item() == (4096 - hit) * 2


@pytest.mark.parametrize("shorter", ['query', 'store'])
def test_short_tail_no_overread(engine, shorter):
    a,b = (4096,3568) if shorter == "query" else (3568,4096)
    with engine(**PAGES) as (core, _):
        prepare(core,a)
    with engine(**PAGES) as (core, _):
        assert core.get_num_new_matched_tokens(request('query',b), 0) == (3568, False)
        assert core._radix_match_prefix(list(range(b)), ["new-image"]).matched_tokens == 0


@pytest.mark.parametrize("fault", ['changed', 'truncated', 'swapped', 'deleted'])
def test_bad_hint_never_authorizes_pages(engine, fault):
    with engine(**PAGES) as (core, _):
        meta, _ = prepare(core)
        req = request('read', 4096)
        req.prompt_token_ids[3001] += 1
        assert core.get_num_new_matched_tokens(req,0)[0] == 2992
        tail = meta.requests[-1].branch_path
        assert len(tail.tags) == 1792
        damage = {'changed':tail.tags[:-1]+bytes([tail.tags[-1]^1]), 'truncated':tail.tags[:-1],
                  'swapped':meta.requests[0].branch_path.tags, 'deleted':b''}[fault]
        if fault == 'deleted':
            folder = meta.requests[-1].folder_abs
            state = core._v1_meta.get_frontier_state(folder)
            del state['page_key_sha256']
            core._v1_meta.put_frontier_state(folder,state)
        else:
            core._v1_meta._manager.put_raw_transaction(
                [(tail.key(core._storage_path),(4096).to_bytes(4, 'big') + damage)])
        assert core.get_num_new_matched_tokens(req,0)[0] == 2048


def test_compatibility_without_page_tags(engine):
    with engine(**OPTIONS) as (core, _):
        prepare(core)
    with engine(**PAGES) as (core, _):
        req = request('read',4096)
        req.prompt_token_ids[3001] += 1
        assert core.get_num_new_matched_tokens(req,0)[0] == 2816


def test_input_checks():
    with pytest.raises(ValueError):
        branch.page_tags(bytes(65), ('0'*32,))
    with pytest.raises(ValueError):
        branch.page_tags(bytes(4096), ('0'*32,))


@pytest.mark.parametrize('unit', [1, 2, 4, 7])
def test_deepest_live_page_with_sibling_routes(engine, unit, monkeypatch):
    with engine(**PAGES) as (core, _):
        _, x = prepare(core,2048)
        # All 12 siblings fork in the same 256-token block. All later
        # blocks are identical in token space. Reuse must stop at the fork.
        for i in range(12):
            a = request('donor-'+str(i),2048,range(128))
            a.prompt_token_ids[unit*256] = 91000+i
            todo = schedule(core,a,2048)
            core.bind_connector_metadata(todo)
            core.save_kv_layer(LAYER,x,None)
            core.wait_for_save()
        calls = []
        original = core._v1_meta.get_branch_candidates
        def observe(starts,limit=1):
            calls.append((len(starts),limit))
            return original(starts,limit)
        monkeypatch.setattr(core._v1_meta,'get_branch_candidates',observe)
        for i in range(12):
            calls.clear()
            b = request('query-'+str(i),2048)
            b.prompt_token_ids[unit*256] = 91000+i
            fork = unit*256 + (i+1)*16 + i
            b.prompt_token_ids[fork] += 33
            match = core._radix_match_prefix(b.prompt_token_ids[:-1], [])
            assert match.matched_tokens == fork // 16 * 16
            assert 1 <= len(calls) <= 2
            assert all(n*k<=16 for n,k in calls)


def test_query_ends_on_route(engine):
    with engine(**PAGES) as (core, _):
        prepare(core,2048)
        assert core.get_num_new_matched_tokens(request('q',256),0) == (256,False)
