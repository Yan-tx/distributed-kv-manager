import threading
import sys
import types
from concurrent.futures import ThreadPoolExecutor

if "vllm.logger" not in sys.modules:
    vllm_mod = types.ModuleType("vllm")
    logger_mod = types.ModuleType("vllm.logger")
    logger_mod.init_logger = lambda name: __import__("logging").getLogger(name)
    sched_output_mod = types.ModuleType("vllm.v1.core.sched.output")
    sched_output_mod.SchedulerOutput = object
    sys.modules.setdefault("vllm", vllm_mod)
    sys.modules.setdefault("vllm.logger", logger_mod)
    sys.modules.setdefault("vllm.v1", types.ModuleType("vllm.v1"))
    sys.modules.setdefault("vllm.v1.core", types.ModuleType("vllm.v1.core"))
    sys.modules.setdefault("vllm.v1.core.sched", types.ModuleType("vllm.v1.core.sched"))
    sys.modules.setdefault("vllm.v1.core.sched.output", sched_output_mod)

from distributed_kv_manager.engine.v1.v1_engine import (
    V1KVEngineImpl,
    _LayerWritePlan,
)


def _make_engine(shards: int = 4) -> V1KVEngineImpl:
    engine = V1KVEngineImpl.__new__(V1KVEngineImpl)
    engine._save_flush_shards = shards
    engine._save_coalesce_ms = 0
    engine._pending_write_shards = [{} for _ in range(shards)]
    engine._pending_write_shard_locks = [threading.Lock() for _ in range(shards)]
    engine._pending_write_shard_scheduled = [False for _ in range(shards)]
    engine._pending_write_lock = threading.Lock()
    engine._write_reserved_tokens = {}
    engine._write_committed_tokens = {}
    engine._save_executor = ThreadPoolExecutor(max_workers=shards)
    engine._futures_lock = threading.Lock()
    engine._save_futures = []
    engine._finalize_pending_meta = lambda: None
    return engine


def _plan(path: str, tokens: int) -> _LayerWritePlan:
    return _LayerWritePlan(
        rel_path=path,
        folder_abs="/tmp/hash",
        num_tokens=tokens,
        layer_name="model.layers.0.self_attn.attn",
        fmt="safetensors",
        kv_layer=None,
        attn_metadata=None,
        req=None,
    )


def test_deferred_write_flushes_multiple_shards_independently():
    engine = _make_engine(shards=4)
    committed: list[tuple[int, list[str]]] = []
    commit_lock = threading.Lock()

    def _build(plans):
        return plans

    def _commit(tasks):
        with commit_lock:
            committed.append(
                (
                    threading.get_ident(),
                    [task.rel_path for task in tasks],
                )
            )

    engine._build_layer_write_tasks_from_plans = _build
    engine._commit_layer_write_tasks = _commit

    paths = [f"h{i}/model.layers.{i}.self_attn.attn.safetensors" for i in range(24)]
    expected_shards = {engine._write_shard_id(path) for path in paths}
    assert len(expected_shards) > 1

    engine._enqueue_write_tasks([_plan(path, i + 1) for i, path in enumerate(paths)])
    engine.wait_for_save()
    engine._save_executor.shutdown(wait=True)

    committed_paths = {path for _thread_id, batch in committed for path in batch}
    assert committed_paths == set(paths)
    assert len(committed) >= len(expected_shards)


def test_deferred_write_keeps_largest_plan_per_path():
    engine = _make_engine(shards=2)
    committed_tokens: list[int] = []

    engine._build_layer_write_tasks_from_plans = lambda plans: plans
    engine._commit_layer_write_tasks = lambda tasks: committed_tokens.extend(
        task.num_tokens for task in tasks
    )

    engine._enqueue_write_tasks(
        [
            _plan("same/model.layers.0.self_attn.attn.safetensors", 4),
            _plan("same/model.layers.0.self_attn.attn.safetensors", 8),
            _plan("same/model.layers.0.self_attn.attn.safetensors", 6),
        ]
    )
    engine.wait_for_save()
    engine._save_executor.shutdown(wait=True)

    assert committed_tokens == [8]
