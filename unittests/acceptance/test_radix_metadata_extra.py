from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from distributed_kv_manager.metadata.etcd import KVMetadata
from distributed_kv_manager.metadata.v1.metadata import V1MetadataClient
from unittests.acceptance.helpers import (
    install_vllm_import_stubs,
    print_case_report,
)

install_vllm_import_stubs()

from distributed_kv_manager.engine.v1.v1_engine import V1KVEngineImpl


class InMemoryMetadataManager:
    def __init__(self) -> None:
        self.metadata: dict[str, KVMetadata] = {}
        self.raw: dict[str, bytes] = {}

    def put_metadata(self, file_path: str, meta: KVMetadata, replicate: bool = True):
        self.metadata[str(file_path)] = meta

    def get_metadata(self, key: str):
        return self.metadata.get(str(key))

    def get_metadata_batch(self, keys: list[str]):
        return [self.get_metadata(key) for key in keys]

    def put_raw(self, key: str, value: bytes, replicate: bool = True):
        self.raw[str(key)] = bytes(value)

    def get_raw(self, key: str):
        return self.raw.get(str(key))

    def get_raw_batch(self, keys: list[str]):
        return [self.get_raw(key) for key in keys]


def make_radix_engine(storage_path: str = "/tmp/dkv-extra") -> V1KVEngineImpl:
    engine = V1KVEngineImpl.__new__(V1KVEngineImpl)
    engine._block_size = 4
    engine._storage_path = storage_path
    engine._radix_chunk_strategy = "fixed"
    engine._radix_chunk_tokens = 4
    engine._radix_chunk_min_tokens = 1
    engine._radix_chunk_max_tokens = 4
    engine._radix_store_intermediate = True
    engine._radix_store_every_n = 1
    engine._radix_chunked_storage = False
    engine._v1_meta_batch_probe = True
    engine._allow_partial_ready_match = False
    engine._radix_boundary_detect = "none"
    engine._radix_boundary_mode = "default"
    engine._radix_boundary_pick = "first"
    engine._radix_punct_token_ids = {}
    engine._radix_punct_texts = {}
    engine._radix_paragraph_breaks = []
    engine._radix_single_newline_as_sentence_end = False
    return engine


class RadixMetadataExtraTests(unittest.TestCase):
    def setUp(self) -> None:
        os.environ["DKV_META_ACCESS_UPDATE_INTERVAL_SEC"] = "0"
        os.environ["DKV_META_HASH_EXISTS_TTL_HIT_SEC"] = "0"
        os.environ["DKV_META_HASH_EXISTS_TTL_MISS_SEC"] = "0"
        self.manager = InMemoryMetadataManager()
        self.client = V1MetadataClient(self.manager)
        self.engine = make_radix_engine()
        self.engine._v1_meta = self.client

    def tearDown(self) -> None:
        self.client.stop()

    def test_radix_frontier_chain_builds_and_matches_longest_ready_prefix(self):
        token_ids = list(range(16))
        chunk_ends, chunk_hashes = self.engine._radix_build_chain(token_ids, [])
        self.assertEqual(chunk_ends, [4, 8, 12, 16])
        self.assertEqual(len(set(chunk_hashes)), 4)

        for end, hash_hex in zip(chunk_ends[:3], chunk_hashes[:3]):
            self.client.mark_hash_stored(
                os.path.join(self.engine._storage_path, hash_hex),
                num_tokens=end,
                file_size=100 + end,
            )

        match = self.engine._radix_match_prefix(token_ids, [])
        self.assertEqual(match.matched_tokens, 12)
        self.assertEqual(match.matched_index, 2)
        print_case_report(
            case_id="RADIX-01",
            feature_name="Radix Frontier 前缀索引构建",
            title="按 chunk 构建 chained frontier hash 并查找最长 FULL_READY 前缀",
            objective="验证请求前缀能被切成连续 frontier，并从最长可见 frontier 向前得到可复用 KV Cache。",
            setup=[
                "block_size=4，radix_chunk_strategy=fixed，radix_chunk_tokens=4。",
                "输入 token_ids=0..15，共 16 tokens，预期 4 个 chunk frontier。",
                "只将前 3 个 frontier 标记为 FULL_READY，第 4 个保持 missing。",
            ],
            steps=[
                "调用 _radix_build_chain 生成 chunk_ends 与 chunk_hashes。",
                "把前 3 个 frontier 写入 V1MetadataClient，并发布 FULL_READY。",
                "调用 _radix_match_prefix 搜索最长可复用前缀。",
            ],
            observations=[
                f"chunk_ends={chunk_ends}。",
                f"frontier_hash_count={len(chunk_hashes)}，unique_hash_count={len(set(chunk_hashes))}。",
                f"matched_tokens={match.matched_tokens}，matched_index={match.matched_index}。",
            ],
            verdict="通过。系统能构建连续 radix frontier，并匹配到最长 FULL_READY 前缀。",
        )

    def test_sparse_checkpoint_requires_contiguous_matchable_frontiers(self):
        token_ids = list(range(16))
        chunk_ends, chunk_hashes = self.engine._radix_build_chain(token_ids, [])
        self.client.mark_hash_stored(
            os.path.join(self.engine._storage_path, chunk_hashes[0]),
            num_tokens=chunk_ends[0],
            file_size=100,
        )
        self.client.mark_hash_writing(
            os.path.join(self.engine._storage_path, chunk_hashes[1]),
            num_tokens=chunk_ends[1],
            file_size=100,
        )
        self.client.mark_hash_stored(
            os.path.join(self.engine._storage_path, chunk_hashes[2]),
            num_tokens=chunk_ends[2],
            file_size=100,
        )
        match = self.engine._radix_match_prefix(token_ids, [])
        self.assertEqual(match.matched_tokens, 4)
        self.assertEqual(match.matched_index, 0)
        print_case_report(
            case_id="RADIX-02",
            feature_name="Sparse Checkpoint 连续命中",
            title="中间 checkpoint 不可见时禁止跳跃式命中后续 frontier",
            objective="验证只有中间 checkpoint 连续存在且状态可见时，系统才允许复用该段 KV Cache。",
            setup=[
                "输入仍为 4 个 fixed chunk frontier。",
                "第 1 个 frontier=FULL_READY，第 2 个 frontier=WRITING，第 3 个 frontier=FULL_READY。",
                "allow_partial_ready_match=False。",
            ],
            steps=[
                "写入第 1 个 FULL_READY frontier。",
                "写入第 2 个 WRITING frontier，模拟中间 checkpoint 不可见。",
                "写入第 3 个 FULL_READY frontier。",
                "调用 _radix_match_prefix 搜索最长连续可复用前缀。",
            ],
            observations=[
                f"frontier readiness sequence=[FULL_READY, WRITING, FULL_READY, missing]。",
                f"matched_tokens={match.matched_tokens}，期望只命中第 1 个 chunk 的 4 tokens。",
                "第 3 个 frontier 虽然 FULL_READY，但由于中间 checkpoint 不可见，没有被跳跃式复用。",
            ],
            verdict="通过。Sparse checkpoint 连续性约束生效。",
        )

    def test_frontier_readiness_and_sideband_fields_roundtrip(self):
        frontier = "/tmp/dkv-extra/frontier-sideband"
        stats_payload = {
            "stats": [
                {
                    "interval_start": 0,
                    "interval_end": 4,
                    "hit_count": 3,
                    "miss_count": 1,
                }
            ]
        }
        capsule_payload = {"capsule_id": "capsule-extra", "model_id": "qwen"}
        self.client.put_prefix_capsule("capsule-extra", capsule_payload)
        self.client.put_frontier_stats("capsule-extra", stats_payload)
        self.client.mark_hash_writing(frontier, num_tokens=8, capsule_id="capsule-extra")
        self.assertFalse(self.engine._frontier_exists(frontier))
        self.client.mark_hash_stored(
            frontier,
            num_tokens=8,
            file_size=2048,
            readiness="FULL_READY",
            capsule_id="capsule-extra",
            frontier_version=2,
        )
        state = self.client.get_frontier_state(frontier)
        self.assertTrue(self.engine._frontier_exists(frontier, min_tokens=8))
        self.assertEqual(self.client.get_prefix_capsule("capsule-extra"), capsule_payload)
        self.assertEqual(self.client.get_frontier_stats("capsule-extra"), stats_payload)
        print_case_report(
            case_id="META-03",
            feature_name="Frontier Readiness 可见性控制 / Metadata Sideband 扩展字段",
            title="WRITING 到 FULL_READY 的可见性门控与 sideband 字段读写",
            objective="验证写入中的 frontier 不会被 reader 复用，FULL_READY 后可见；同时验证 frontier_state、prefix_capsule、frontier_stats 可序列化读写。",
            setup=[
                f"frontier={frontier}",
                "capsule_id=capsule-extra，frontier_version=2，num_tokens=8。",
                "sideband 包含 prefix_capsule 与 frontier_stats 两类扩展字段。",
            ],
            steps=[
                "写入 prefix_capsule sideband。",
                "写入 frontier_stats sideband。",
                "调用 mark_hash_writing 发布 WRITING 状态，并检查不可复用。",
                "调用 mark_hash_stored 发布 FULL_READY 状态，并读回 frontier_state。",
            ],
            observations=[
                "WRITING 阶段 engine._frontier_exists=False。",
                f"FULL_READY 阶段 frontier_state={state}。",
                f"prefix_capsule={self.client.get_prefix_capsule('capsule-extra')}。",
                f"frontier_stats={self.client.get_frontier_stats('capsule-extra')}。",
            ],
            verdict="通过。readiness gate 与 metadata sideband 扩展字段均符合预期。",
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)

