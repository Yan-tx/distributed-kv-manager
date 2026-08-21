from __future__ import annotations

import os
import sys
import time
import types
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
VLLM_ROOT = REPO_ROOT / "vllm"
if str(VLLM_ROOT) not in sys.path:
    sys.path.insert(0, str(VLLM_ROOT))

from distributed_kv_manager.identity.prefix_capsule import PrefixCapsule
from distributed_kv_manager.metadata.etcd import KVMetadata
from distributed_kv_manager.metadata.v1.metadata import V1MetadataClient
from unittests.acceptance.helpers import print_case_report


def _install_vllm_import_stubs() -> None:
    import logging

    modules = {
        "vllm": types.ModuleType("vllm"),
        "vllm.logger": types.ModuleType("vllm.logger"),
        "vllm.v1": types.ModuleType("vllm.v1"),
        "vllm.v1.core": types.ModuleType("vllm.v1.core"),
        "vllm.v1.core.sched": types.ModuleType("vllm.v1.core.sched"),
        "vllm.v1.core.sched.output": types.ModuleType("vllm.v1.core.sched.output"),
    }
    modules["vllm.logger"].init_logger = lambda name: logging.getLogger(name)
    modules["vllm.v1.core.sched.output"].SchedulerOutput = type(
        "SchedulerOutput", (), {}
    )
    for name, module in modules.items():
        sys.modules.setdefault(name, module)


_install_vllm_import_stubs()

try:
    from distributed_kv_manager.engine.v1.v1_engine import V1KVEngineImpl
except Exception:  # pragma: no cover
    V1KVEngineImpl = None


class InMemoryMetadataManager:
    def __init__(self) -> None:
        self.metadata: dict[str, KVMetadata] = {}
        self.raw: dict[str, bytes] = {}
        self.batch_get_calls: list[list[str]] = []

    def put_metadata(self, file_path: str, meta: KVMetadata, replicate: bool = True):
        self.metadata[str(file_path)] = meta

    def get_metadata(self, key: str):
        return self.metadata.get(str(key))

    def get_metadata_batch(self, keys: list[str]):
        self.batch_get_calls.append(list(keys))
        return [self.get_metadata(key) for key in keys]

    def put_raw(self, key: str, value: bytes, replicate: bool = True):
        self.raw[str(key)] = bytes(value)

    def get_raw(self, key: str):
        return self.raw.get(str(key))

    def get_raw_batch(self, keys: list[str]):
        return [self.get_raw(key) for key in keys]


@unittest.skipIf(V1KVEngineImpl is None, "V1 engine dependencies unavailable")
class MetadataFrontierAcceptanceTests(unittest.TestCase):
    def setUp(self) -> None:
        os.environ["DKV_META_ACCESS_UPDATE_INTERVAL_SEC"] = "0"
        os.environ["DKV_META_HASH_EXISTS_TTL_HIT_SEC"] = "0"
        os.environ["DKV_META_HASH_EXISTS_TTL_MISS_SEC"] = "0"
        self.manager = InMemoryMetadataManager()
        self.client = V1MetadataClient(self.manager)
        self.engine = V1KVEngineImpl.__new__(V1KVEngineImpl)
        self.engine._v1_meta = self.client
        self.engine._allow_partial_ready_match = False

    def tearDown(self) -> None:
        self.client.stop()

    def test_capsule_sideband_and_readiness_gate_matchability(self):
        base = PrefixCapsule(
            model_id="Qwen2.5-7B-Instruct-128K",
            tokenizer_id="qwen-tokenizer-v1",
            kv_schema_version="vllm-0.21-kv",
            prompt_template_version="chat-template-v1",
            retrieval_corpus_version="wiki-2026-06",
        )
        adapter_variant = PrefixCapsule(
            model_id=base.model_id,
            tokenizer_id=base.tokenizer_id,
            kv_schema_version=base.kv_schema_version,
            prompt_template_version=base.prompt_template_version,
            retrieval_corpus_version=base.retrieval_corpus_version,
            adapter_id="adapter-a",
        )
        tokenizer_variant = PrefixCapsule(
            model_id=base.model_id,
            tokenizer_id="qwen-tokenizer-v2",
            kv_schema_version=base.kv_schema_version,
            prompt_template_version=base.prompt_template_version,
            retrieval_corpus_version=base.retrieval_corpus_version,
        )
        ids = {base.capsule_id(), adapter_variant.capsule_id(), tokenizer_variant.capsule_id()}
        self.assertEqual(len(ids), 3)

        self.client.put_prefix_capsule(base.capsule_id(), base.snapshot().to_metadata_dict())
        stored_capsule = self.client.get_prefix_capsule(base.capsule_id())
        self.assertEqual(stored_capsule["model_id"], base.model_id)

        frontier = "/frontier/qwen/hash-1024"
        self.client.mark_hash_writing(
            frontier,
            num_tokens=1024,
            capsule_id=base.capsule_id(),
            frontier_version=7,
        )
        self.assertTrue(self.client.hash_exists(frontier))
        self.assertFalse(self.engine._frontier_exists(frontier))

        self.client.mark_hash_stored(
            frontier,
            num_tokens=1024,
            file_size=4096,
            readiness="FULL_READY",
            capsule_id=base.capsule_id(),
            frontier_version=8,
        )
        self.assertTrue(self.engine._frontier_exists(frontier, min_tokens=1024))
        self.assertFalse(self.engine._frontier_exists(frontier, min_tokens=2048))
        print_case_report(
            case_id="META-01",
            feature_name="Prefix Capsule 命名空间隔离",
            title="Prefix Capsule 命名空间隔离与 Frontier Readiness 可见性验证",
            objective=(
                "验证相同 token 前缀在不同运行时身份下不会错误共用 KV；"
                "同时验证 WRITING 状态不可复用，FULL_READY 且 token 数满足要求后才可复用。"
            ),
            setup=[
                "构造 base capsule：model=Qwen2.5-7B-Instruct-128K，tokenizer=qwen-tokenizer-v1，kv_schema=vllm-0.21-kv。",
                "构造 adapter variant 和 tokenizer variant，分别改变 adapter_id 与 tokenizer_id。",
                f"测试 frontier={frontier}，num_tokens=1024，frontier_version 从 7 更新到 8。",
            ],
            steps=[
                "计算 base、adapter variant、tokenizer variant 的 capsule_id。",
                "将 base capsule snapshot 写入 prefix_capsule sideband 并读回校验。",
                "先调用 mark_hash_writing 发布 WRITING 状态，再调用 engine._frontier_exists 检查是否可复用。",
                "再调用 mark_hash_stored 发布 FULL_READY 状态，分别以 min_tokens=1024 和 2048 检查可复用性。",
            ],
            observations=[
                f"不同身份配置生成 capsule_id 数量={len(ids)}，期望值=3。",
                f"prefix_capsule sideband 读回 model_id={stored_capsule['model_id']}。",
                "WRITING 阶段：hash_exists=True，但 engine._frontier_exists=False，reader 不可复用半成品 KV。",
                "FULL_READY 阶段：min_tokens=1024 时可复用；min_tokens=2048 时不可复用。",
            ],
            verdict="通过。命名空间隔离、sideband 存取、readiness gate 和 token 数门控均符合预期。",
        )

    def test_batch_probe_filters_writing_partial_and_missing_frontiers(self):
        full = "/frontier/full"
        writing = "/frontier/writing"
        partial = "/frontier/partial"
        missing = "/frontier/missing"
        self.client.mark_hash_stored(full, num_tokens=512, file_size=100)
        self.client.mark_hash_writing(writing, num_tokens=512, file_size=50)
        self.client.mark_hash_stored(
            partial,
            num_tokens=512,
            file_size=75,
            readiness="PARTIAL_READY",
        )

        result = self.engine._frontier_exists_batch([full, writing, partial, missing])
        self.assertEqual(result, [True, False, False, False])
        self.assertEqual(len(self.manager.batch_get_calls), 1)
        print_case_report(
            case_id="META-02",
            feature_name="Metadata Batch Probe",
            title="Metadata Batch Probe 与不可见 Frontier 过滤验证",
            objective=(
                "验证批量元数据探测能够一次性检查多个 frontier，"
                "并正确过滤 WRITING、PARTIAL_READY 和缺失 metadata 的条目。"
            ),
            setup=[
                "准备 4 个 frontier：FULL_READY、WRITING、PARTIAL_READY、missing。",
                "engine._allow_partial_ready_match=False，PARTIAL_READY 不允许被 reader 复用。",
                "使用 InMemoryMetadataManager 统计 get_metadata_batch 调用次数。",
            ],
            steps=[
                "写入 FULL_READY frontier。",
                "写入 WRITING frontier。",
                "写入 PARTIAL_READY frontier。",
                "调用 engine._frontier_exists_batch 一次性检查 4 个 frontier。",
            ],
            observations=[
                f"批量检查结果={result}，期望=[True, False, False, False]。",
                f"matchable frontier 数量={sum(result)}。",
                f"底层 get_metadata_batch 调用次数={len(self.manager.batch_get_calls)}，说明使用了批量探测路径。",
            ],
            verdict="通过。batch probe 只允许 FULL_READY 命中，控制面批量查询路径生效。",
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)

