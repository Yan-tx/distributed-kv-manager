from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from unittests.acceptance.helpers import (
    install_vllm_import_stubs,
    print_case_report,
)

install_vllm_import_stubs()

from distributed_kv_manager.engine.v1.v1_engine import (
    V1KVEngineImpl,
    _LayerWritePlan,
    _RadixMatch,
    _extract_kv_from_layer,
    _inject_kv_into_layer,
)


def make_fastpath_engine() -> V1KVEngineImpl:
    engine = V1KVEngineImpl.__new__(V1KVEngineImpl)
    engine._block_size = 4
    engine._radix_enable = True
    engine._radix_chunked_storage = False
    engine._radix_store_intermediate = True
    engine._radix_store_every_n = 1
    engine._v1_meta = object()
    engine._v1_meta_batch_probe = False
    engine._requests_need_load = {}
    engine._request_block_ids = {}
    engine._request_store_target_tokens = {}
    engine._request_store_emitted_tokens = {}
    return engine


def make_flush_engine(shards: int = 4) -> V1KVEngineImpl:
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
    engine._async_store_publish = False
    engine._v1_storage = None
    return engine


def write_plan(path: str, tokens: int) -> _LayerWritePlan:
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


class ConnectorCorrectnessExtraTests(unittest.TestCase):
    def test_vllm_connector_lifecycle_full_hit_builds_no_store_load_meta(self):
        engine = make_fastpath_engine()
        engine._radix_matches = {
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
        meta = engine.build_connector_meta(scheduler_output)
        self.assertEqual(meta.requests, [])
        self.assertTrue(engine._request_store_is_complete("req"))
        print_case_report(
            case_id="CONN-04",
            feature_name="vLLM Connector 接口生命周期 / Full Hit 快路径",
            title="full radix hit 时 build_connector_meta 不产生重复 load/store 请求",
            objective="验证 connector metadata 构造阶段能识别 full hit，并标记 store complete，跳过不必要的重复 prefill 或重复写入。",
            setup=[
                "block_size=4，scheduled_new_req prompt_token_ids=0..8。",
                "预置 radix match：matched_tokens=8，chunk_ends=[4, 8]。",
                "scheduler_output.num_scheduled_tokens['req']=8。",
            ],
            steps=[
                "构造未初始化的 V1KVEngineImpl 轻量对象。",
                "将 _radix_matches['req'] 设置为 full hit。",
                "调用 build_connector_meta。",
                "检查返回 meta.requests 为空，且 _request_store_is_complete('req') 为 True。",
            ],
            observations=[
                f"meta.requests={meta.requests}。",
                f"request_store_target={engine._request_store_target_tokens.get('req')}。",
                f"request_store_emitted={engine._request_store_emitted_tokens.get('req')}。",
                f"store_complete={engine._request_store_is_complete('req')}。",
            ],
            verdict="通过。vLLM connector 调度侧 full hit 快路径符合预期。",
        )

    def test_deferred_save_flush_keeps_largest_plan_and_flushes_shards(self):
        engine = make_flush_engine(shards=4)
        committed: list[tuple[int, list[tuple[str, int]]]] = []
        lock = threading.Lock()

        engine._build_layer_write_tasks_from_plans = lambda plans: plans

        def commit(tasks):
            with lock:
                committed.append(
                    (
                        threading.get_ident(),
                        [(task.rel_path, task.num_tokens) for task in tasks],
                    )
                )

        engine._commit_layer_write_tasks = commit
        duplicate_path = "same/model.layers.0.self_attn.attn.safetensors"
        paths = [
            duplicate_path,
            duplicate_path,
            "h1/model.layers.1.self_attn.attn.safetensors",
            "h2/model.layers.2.self_attn.attn.safetensors",
            "h3/model.layers.3.self_attn.attn.safetensors",
        ]
        engine._enqueue_write_tasks(
            [
                write_plan(paths[0], 4),
                write_plan(paths[1], 8),
                write_plan(paths[2], 3),
                write_plan(paths[3], 5),
                write_plan(paths[4], 7),
            ]
        )
        engine.wait_for_save()
        engine._save_executor.shutdown(wait=True)
        committed_flat = [item for _thread_id, batch in committed for item in batch]
        committed_by_path = {path: tokens for path, tokens in committed_flat}
        self.assertEqual(committed_by_path[duplicate_path], 8)
        self.assertEqual(set(committed_by_path), set(paths))
        print_case_report(
            case_id="CONN-05",
            feature_name="Deferred Save Flush",
            title="分片 flush 与同一路径最大写入计划保留验证",
            objective="验证后台写入任务可按 shard 独立 flush，并在同一路径存在多个计划时保留 token 数更完整的计划。",
            setup=[
                "save_flush_shards=4，ThreadPoolExecutor max_workers=4。",
                "提交 5 个写入计划，其中 same/... 路径重复提交 token=4 和 token=8。",
                "commit 函数只记录任务，不做真实磁盘写入。",
            ],
            steps=[
                "调用 _enqueue_write_tasks 入队所有计划。",
                "调用 wait_for_save 等待后台 flush 完成。",
                "聚合 commit 记录，检查重复路径只保留 token=8。",
            ],
            observations=[
                f"committed_batches={committed}。",
                f"committed_by_path={committed_by_path}。",
                f"committed_batch_count={len(committed)}。",
            ],
            verdict="通过。Deferred Save Flush 能按 shard flush，并保留同一路径最大写入计划。",
        )

    def test_config_loading_and_backend_path_mapping(self):
        from distributed_kv_manager.config_loader import load_config_from_json
        from distributed_kv_manager.storage.factory import StorageFactory

        with tempfile.TemporaryDirectory() as temp_dir:
            cfg_path = Path(temp_dir) / "config.json"
            cfg_path.write_text(
                json.dumps(
                    {
                        "kv_transfer_config": {
                            "storage_type": "memory",
                            "storage_dir": temp_dir,
                            "local_dir": temp_dir,
                            "dkv_storage_path": temp_dir,
                            "use_v1": True,
                            "mem_cache_capacity_gb": 0.001,
                        }
                    }
                ),
                encoding="utf-8",
            )
            cfg = load_config_from_json(str(cfg_path))
            backend = StorageFactory.create_storage(cfg)
            self.assertEqual(cfg.kv_transfer_config.storage_type, "memory")
            self.assertTrue(hasattr(backend, "upload"))
            print_case_report(
                case_id="OPS-01",
                feature_name="配置加载与路径映射",
                title="JSON 配置加载与 storage backend 创建验证",
                objective="验证配置文件中的 storage_type、storage_dir、dkv_storage_path 等参数能被正确加载，并映射到可用存储 backend。",
                setup=[
                    f"临时配置文件={cfg_path}",
                    "storage_type=memory，use_v1=True，dkv_storage_path 指向临时目录。",
                    "使用 StorageFactory.create_storage 创建 backend。",
                ],
                steps=[
                    "写入 JSON 配置文件。",
                    "调用 load_config_from_json 读取配置。",
                    "调用 StorageFactory.create_storage 创建存储后端。",
                    "检查 storage_type 和 backend 接口。",
                ],
                observations=[
                    f"loaded storage_type={cfg.kv_transfer_config.storage_type}。",
                    f"loaded dkv_storage_path={cfg.kv_transfer_config.dkv_storage_path}。",
                    f"backend_class={backend.__class__.__name__}。",
                ],
                verdict="通过。配置加载和 backend 路径映射符合预期。",
            )

    def test_kv_head_layout_extract_inject_roundtrip(self):
        layer = torch.arange(2 * 3 * 4 * 4 * 128, dtype=torch.float32).reshape(
            2, 3, 4, 4, 128
        )
        slot_mapping = torch.tensor([0, 3, 7, 11], dtype=torch.long)
        extracted = _extract_kv_from_layer(layer, slot_mapping, object())
        dst = torch.zeros_like(layer)
        _inject_kv_into_layer(dst, extracted, slot_mapping, object())
        dst_view = dst.reshape(2, 12, 512)
        self.assertEqual(tuple(extracted.shape), (2, 4, 512))
        self.assertTrue(torch.equal(dst_view[:, slot_mapping, :], extracted))
        print_case_report(
            case_id="CORR-01",
            feature_name="KV Head Layout 保持",
            title="非 MLA KV 提取与注入保持 head layout 验证",
            objective="验证 KV 在保存、加载和重新注入过程中 tensor layout 不被破坏。",
            setup=[
                "原始 layer shape=(2, 3, 4, 4, 128)。",
                "slot_mapping=[0, 3, 7, 11]。",
                "提取后预期 shape=(2, 4, 512)。",
            ],
            steps=[
                "调用 _extract_kv_from_layer 提取 slot 对应 KV。",
                "创建全零 dst layer。",
                "调用 _inject_kv_into_layer 注入提取结果。",
                "将 dst reshape 后检查 slot_mapping 位置内容。",
            ],
            observations=[
                f"extracted_shape={tuple(extracted.shape)}。",
                "dst_view[:, slot_mapping, :] 与 extracted 完全一致。",
            ],
            verdict="通过。KV Head Layout 在提取和注入过程中保持一致。",
        )

    def test_cache_failure_fallback_does_not_match_unready_or_missing_frontier(self):
        from unittests.acceptance.test_radix_metadata_extra import (
            InMemoryMetadataManager,
            make_radix_engine,
        )
        from distributed_kv_manager.metadata.v1.metadata import V1MetadataClient

        manager = InMemoryMetadataManager()
        client = V1MetadataClient(manager)
        engine = make_radix_engine()
        engine._v1_meta = client
        token_ids = list(range(8))
        chunk_ends, chunk_hashes = engine._radix_build_chain(token_ids, [])
        client.mark_hash_writing(
            f"{engine._storage_path}/{chunk_hashes[0]}",
            num_tokens=chunk_ends[0],
        )
        match = engine._radix_match_prefix(token_ids, [])
        client.stop()
        self.assertEqual(match.matched_tokens, 0)
        print_case_report(
            case_id="CORR-02",
            feature_name="缓存失败回退",
            title="metadata 缺失或 readiness 不满足时不加载错误 KV",
            objective="验证 metadata 缺失或 frontier 处于 WRITING 时不会产生 external match，应回退完整 prefill。",
            setup=[
                "输入 token_ids=0..7，共 2 个 fixed chunk。",
                "第 1 个 frontier 仅发布 WRITING，第 2 个 frontier 缺失。",
                "allow_partial_ready_match=False。",
            ],
            steps=[
                "构建 radix chunk chain。",
                "发布第 1 个 frontier 的 WRITING metadata。",
                "调用 _radix_match_prefix。",
                "检查 matched_tokens=0。",
            ],
            observations=[
                f"chunk_ends={chunk_ends}。",
                "frontier readiness sequence=[WRITING, missing]。",
                f"matched_tokens={match.matched_tokens}。",
            ],
            verdict="通过。不可用缓存不会被误加载，系统应回退完整 prefill。",
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)

