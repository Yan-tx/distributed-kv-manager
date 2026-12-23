"""Exact-page reuse must fail closed on any uncertainty about the source."""

from types import SimpleNamespace as NS
from dataclasses import replace
import pytest
import torch

from test_dkv_radix_baseline import engine  # noqa: F401
from test_radix261222_share import request


def schedule():
    return NS(
        scheduled_cached_reqs=NS(
            req_ids=["0"],
            num_output_tokens=[1],
            num_computed_tokens=[49],
            resumed_req_ids=set(),
        ),
        num_scheduled_tokens={"0": 1},
        finished_req_ids=set(),
        preempted_req_ids=set(),
        new_block_ids_to_zero=[],
    )


@pytest.mark.parametrize(
    "reason",
    [
        "ok",
        "resumed",
        "resumed_legacy",
        "finished",
        "preempted",
        "multi",
        "stale",
        "unscheduled",
        "swapped",
        "zeroed",
        "short",
        "not_generating",
        "different_tokens",
        "short_span",
        "multimodal",
        "partial",
    ],
)
def test_source_authorization(engine, reason):
    with engine() as (e, _):
        from distributed_kv_manager.engine.v1 import live_prefix as live

        src, dst = request(0), request(1)
        prev = {"0": src}
        sched = schedule()
        cached = sched.scheduled_cached_reqs
        tables = {"0": [0, 1, 2, 3]}
        if reason == "resumed":
            cached.resumed_req_ids.add("0")
        if reason == "resumed_legacy":
            cached.resumed_from_preemption = [True]
        if reason == "finished":
            sched.finished_req_ids.add("0")
        if reason == "preempted":
            sched.preempted_req_ids.add("0")
        if reason == "multi":
            sched.num_scheduled_tokens["0"] = 2
        if reason == "stale":
            prev = {}
        if reason == "unscheduled":
            sched.num_scheduled_tokens = {}
        if reason == "swapped":
            tables["0"][1] = 22
        if reason == "zeroed":
            sched.new_block_ids_to_zero = [2]
        if reason == "short":
            cached.num_computed_tokens = [47]
        if reason == "not_generating":
            cached.num_output_tokens = [0]
        if reason == "different_tokens":
            src.token_ids[19] += 1
        if reason == "short_span":
            src.radix_chunk_ranges[1] = (32, 47, "b")
        if reason == "multimodal":
            dst.mm_hashes = ["q"]
        if reason == "partial":
            dst.slot_mapping = dst.slot_mapping[:-1]
        live.authorize(prev, [dst], sched, tables, 16)
        assert bool(dst.live_source) == (reason == "ok")
        assert bool(live.plan(prev, [dst], 16, 12)) == (reason == "ok")


def test_recheck_at_worker(engine):
    with engine() as (e, _):
        from distributed_kv_manager.engine.v1 import live_prefix as live

        a, b, c, d = map(request, range(4))
        prev = {"0": a}
        live.authorize(prev, [b, c, d], schedule(), {"0": [0, 1, 2]}, 16)
        assert len(live.plan(prev, [b, c, d], 16, 12)[0][1]) == 3
        assert not live.plan(prev, [b, c, d], 16, 11)
        assert not live.plan({}, [b, c, d], 16, 12)
        assert not live.plan(
            prev, [b, c, replace(d, slot_mapping=b.slot_mapping)], 16, 12
        )
        assert not live.plan(
            prev, [b, c, replace(d, slot_mapping=a.slot_mapping)], 16, 12
        )
        assert not live.plan(
            prev, [b, c, replace(d, token_ids=d.token_ids + 1)], 16, 12
        )
        assert not live.plan(prev, [b, c, replace(d, folder_abs="elsewhere")], 16, 12)
        assert not live.plan(
            {"0": replace(a, slot_mapping=a.slot_mapping.roll(16))}, [b, c, d], 16, 12
        )
        assert not live.plan(
            {"0": replace(a, slot_mapping=a.slot_mapping.roll(1))}, [b, c, d], 16, 12
        )
        a.slot_mapping[:16] = -1
        assert not live.plan(prev, [b, c, d], 16, 12)


@pytest.mark.parametrize("nhd", [False, True])
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA"),
        ),
    ],
)
def test_paged_copy(engine, nhd, device):
    with engine() as (e, _):
        from distributed_kv_manager.engine.v1 import live_prefix as live

        a = torch.randint(
            -15000, 15000, (18, 4, 16, 256), dtype=torch.int16, device=device
        ).view(torch.bfloat16)
        if nhd:
            a = a.transpose(1, 2).contiguous().transpose(1, 2)
        orig = a.clone()
        flat = live.physical_view(a, 16)
        assert flat is not None
        table = torch.tensor(
            [[8, 1, 13], [17, 2, 4], [7, 6, 0], [16, 14, 12]], device=device
        )
        scratch = torch.empty((3, flat.size(1)), device=device, dtype=a.dtype)
        live.copy_pages(flat, table, scratch)
        for dest in table[1:]:
            orig[dest] = orig[table[0]]
        assert torch.equal(a.view(torch.int16), orig.view(torch.int16))
        assert live.physical_view(a[::2], 16) is None


def test_disable_unsupported_modes(engine):
    with engine() as (e, _):
        from distributed_kv_manager.engine.v1 import live_prefix as live

        assert not live.supported(NS())
        opt = NS(
            scheduler_config=NS(async_scheduling=False),
            parallel_config=NS(world_size=1),
            cache_config=NS(enable_prefix_caching=False),
            model_config=NS(),
        )
        assert live.supported(opt)
        for k, v in [
            ("cache_config", NS(enable_prefix_caching=True)),
            ("scheduler_config", NS(async_scheduling=True)),
            ("parallel_config", NS(world_size=2)),
            ("model_config", NS(sliding_window=256)),
            ("model_config", NS(get_sliding_window=lambda: 4096)),
            ("lora_config", NS()),
            ("speculative_config", NS()),
        ]:
            assert not live.supported(NS(**{**vars(opt), k: v}))


@pytest.mark.parametrize("step_gap", [False, True])
def test_manyshot_scheduler_integration(engine, step_gap):
    """Real connector metadata for 1 then 3 questions with a shared 26,624-token prefix."""
    from test_dkv_radix_baseline import request as build, schedule as seed
    from distributed_kv_manager.engine.v1 import live_prefix
    n = 26624
    with engine(radix_compact_store_meta=True) as (writer, _):
        writes = seed(writer, build("seed",n,range(n//16)),n).requests
        assert len(writes)==13
        for item in writes:
            writer._v1_meta.mark_hash_stored(item.folder_abs,item.radix_chunk_ranges[0][1],file_size=1)
    with engine(radix_compact_store_meta=True) as (core, _):
        core._reuse_live_prefix = True

        def step(group, cached=False):
            new = []
            budgets = {}
            for i in group:
                req=build(str(i),n+255,range(i*1700,(i+1)*1700))
                req.prompt_token_ids[n:]=[100+i]*256
                req.num_computed_tokens=n
                hit,_=core.get_num_new_matched_tokens(req,0)
                assert hit==n
                core.update_state_after_alloc(req,None,hit)
                new.append(req)
                budgets[str(i)]=256
            cached_reqs=None
            if cached:
                budgets["0"]=1
                cached_reqs=NS(req_ids=["0"],num_output_tokens=[1],num_computed_tokens=[n+256],
                               new_block_ids=[None],resumed_req_ids=set())
            meta=core.build_connector_meta(NS(scheduled_new_reqs=new,scheduled_cached_reqs=cached_reqs,
                                             num_scheduled_tokens=budgets))
            return [r for r in meta.requests if not r.is_store]
        src,=step([0])
        if step_gap:
            assert not step([],True)
        rows=step([1,2,3],True)
        assert len(rows)==3
        result=live_prefix.plan({"0":src},rows,16,6800)
        if step_gap:
            assert not result
        else:
            assert len(result)==1 and len(result[0][1])==3


@pytest.mark.skipif(not torch.cuda.is_available(),reason="CUDA")
def test_live_worker_complete_copy(engine,monkeypatch):
    monkeypatch.setenv("DKV_KV_LAYOUT","flash026")
    from distributed_kv_manager.engine.v1 import live_prefix
    from test_dkv_radix_baseline import LAYER
    with engine(v1_share_layer_buffers=True) as (core,_):
        reqs=[request(i) for i in range(4)]
        previous={"0":reqs[0]}
        live_prefix.authorize(previous,reqs[1:],schedule(),{"0":[0,1,2]},16)
        layers={LAYER.replace(".0.",f".{i}."):torch.randint(
            -25000,25000,(14,4,16,256),dtype=torch.int16,device="cuda").view(torch.bfloat16)
            for i in range(28)}
        core.register_kv_caches(layers)
        jobs=[(k,v,None,None) for k,v in layers.items()]
        before=[t.clone() for t in layers.values()]
        slots=len(core._save_staging_pool)
        assert core._copy_live_prefix(previous,reqs[1:],jobs)=={"1","2","3"}
        assert len(core._save_staging_pool)==slots
        for t,ref in zip(layers.values(),before,strict=True):
            for pos in (3,6,9):
                ref[pos:pos+3].copy_(ref[:3])
            assert torch.equal(t.view(torch.int16),ref.view(torch.int16))
