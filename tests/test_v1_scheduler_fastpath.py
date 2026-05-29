import logging
import sys
from types import ModuleType, SimpleNamespace


def _install_vllm_stubs(monkeypatch):
    logger_mod = ModuleType("vllm.logger")
    logger_mod.init_logger = lambda _name: logging.getLogger(_name)

    output_mod = ModuleType("vllm.v1.core.sched.output")
    output_mod.SchedulerOutput = object

    monkeypatch.setitem(sys.modules, "vllm", ModuleType("vllm"))
    monkeypatch.setitem(sys.modules, "vllm.logger", logger_mod)
    monkeypatch.setitem(sys.modules, "vllm.v1", ModuleType("vllm.v1"))
    monkeypatch.setitem(sys.modules, "vllm.v1.core", ModuleType("vllm.v1.core"))
    monkeypatch.setitem(
        sys.modules, "vllm.v1.core.sched", ModuleType("vllm.v1.core.sched")
    )
    monkeypatch.setitem(sys.modules, "vllm.v1.core.sched.output", output_mod)


def test_cached_decode_skips_completed_store_without_radix_probe(monkeypatch):
    _install_vllm_stubs(monkeypatch)

    from distributed_kv_manager.engine.v1.v1_engine import V1KVEngineImpl

    core = V1KVEngineImpl.__new__(V1KVEngineImpl)
    core._block_size = 4
    core._radix_enable = True
    core._requests_need_load = {}
    core._request_block_ids = {"req": [0, 1]}
    core._request_store_target_tokens = {"req": 8}
    core._request_store_emitted_tokens = {"req": 8}
    core._requests = {
        "req": SimpleNamespace(request_id="req", prompt_token_ids=list(range(64)))
    }

    def _unexpected_probe(*_args, **_kwargs):
        raise AssertionError("decode step should not rebuild radix metadata")

    core._radix_match_prefix = _unexpected_probe

    scheduler_output = SimpleNamespace(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=SimpleNamespace(
            req_ids=["req"],
            resumed_from_preemption=[False],
            new_block_ids=[[]],
            num_computed_tokens=[8],
        ),
        num_scheduled_tokens={"req": 1},
    )

    meta = core.build_connector_meta(scheduler_output)

    assert meta.requests == []


def test_full_radix_hit_marks_store_complete(monkeypatch):
    _install_vllm_stubs(monkeypatch)

    from distributed_kv_manager.engine.v1.v1_engine import V1KVEngineImpl, _RadixMatch

    core = V1KVEngineImpl.__new__(V1KVEngineImpl)
    core._block_size = 4
    core._radix_enable = True
    core._radix_chunked_storage = False
    core._radix_store_intermediate = True
    core._radix_store_every_n = 1
    core._v1_meta = object()
    core._v1_meta_batch_probe = False
    core._requests_need_load = {}
    core._request_block_ids = {}
    core._request_store_target_tokens = {}
    core._request_store_emitted_tokens = {}
    core._radix_matches = {
        "req": _RadixMatch(
            matched_tokens=8,
            matched_index=1,
            matched_hash="h1",
            chunk_ends=[4, 8],
            chunk_hashes=["h0", "h1"],
        )
    }

    new_req = SimpleNamespace(
        request_id="req",
        req_id="req",
        prompt_token_ids=list(range(9)),
        block_ids=[0, 1],
    )
    scheduler_output = SimpleNamespace(
        scheduled_new_reqs=[new_req],
        scheduled_cached_reqs=SimpleNamespace(req_ids=[]),
        num_scheduled_tokens={"req": 8},
    )

    meta = core.build_connector_meta(scheduler_output)

    assert meta.requests == []
    assert core._request_store_is_complete("req")
