from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from distributed_kv_manager.storage.memory_storage import MemoryStorage
from distributed_kv_manager.storage.v1.append_storage import RadixAppendStorage
from distributed_kv_manager.storage.v1.frontier_manifest import (
    FrontierObjectManifest,
    FrontierStripeRecord,
)
from distributed_kv_manager.storage.v1.hash_cached_storage import V1HashCachedStorage
from unittests.acceptance.helpers import print_case_report


class CountingMemoryStorage(MemoryStorage):
    def __init__(self) -> None:
        super().__init__()
        self.download_calls: list[str] = []
        self.download_batch_calls: list[list[str]] = []

    def download(self, file_path: str):
        self.download_calls.append(str(file_path))
        return super().download(file_path)

    def download_batch(self, file_paths: list[str]):
        self.download_batch_calls.append(list(file_paths))
        return super().download_batch(file_paths)


class AppendLogAndCacheAcceptanceTests(unittest.TestCase):
    def test_append_log_offset_batch_and_manifest_roundtrip(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            storage = RadixAppendStorage(
                base_dir=temp_dir,
                layout="per_layer",
                validate_crc=True,
                flush_writes=True,
            )
            records = [
                ("hash-a/model.layers.0.self_attn.kv", b"A" * 17),
                ("hash-b/model.layers.0.self_attn.kv", b"B" * 23),
                ("hash-a/model.layers.1.self_attn.kv", b"C" * 11),
            ]
            infos = [storage.upload_with_info(path, data) for path, data in records]
            self.assertTrue(all(info is not None for info in infos))

            offset_specs = [
                (path, int(info[0]), int(info[1]))
                for (path, _data), info in zip(records, infos)
                if info is not None
            ]
            restored = storage.download_by_offset_batch(offset_specs)
            self.assertEqual(restored, [data for _path, data in records])

            manifest = FrontierObjectManifest(
                capsule_id="capsule-demo",
                frontier_hash="frontier-demo",
                frontier_version=3,
                stripe_count=len(records),
                records=[
                    FrontierStripeRecord(
                        stripe_id=idx,
                        layer_name=path.split("/")[1],
                        rel_path=path,
                        byte_offset=int(info[0]),
                        byte_size=int(info[1]),
                    )
                    for idx, ((path, _data), info) in enumerate(zip(records, infos))
                    if info is not None
                ],
            )
            decoded = FrontierObjectManifest.from_json_bytes(manifest.to_json_bytes())
            self.assertEqual(decoded.capsule_id, "capsule-demo")
            self.assertEqual(len(decoded.records), len(records))
            self.assertTrue((Path(temp_dir) / "layer.0.kvlog").exists())
            self.assertTrue((Path(temp_dir) / "layer.1.kvlog").exists())
            storage.close()
            layer0 = Path(temp_dir) / "layer.0.kvlog"
            layer1 = Path(temp_dir) / "layer.1.kvlog"
            print_case_report(
                case_id="DATA-01",
                feature_name="Append-log 存储格式 / Frontier Manifest 编解码",
                title="Append-log Offset Range Read 与 Frontier Manifest 编解码验证",
                objective=(
                    "验证 KV payload 按 layer 追加到 append-log 后，可以通过 offset/size "
                    "进行批量范围读取，并能通过 manifest 记录与恢复元信息。"
                ),
                setup=[
                    f"临时 append-log 目录={temp_dir}",
                    "layout=per_layer，validate_crc=True，flush_writes=True。",
                    "写入 3 条记录：2 条 layer.0，1 条 layer.1，payload 总字节数=51。",
                ],
                steps=[
                    "分别调用 upload_with_info 写入 3 条 KV payload，并记录 offset/size。",
                    "构造 download_by_offset_batch specs，批量按 offset/size 读取 payload。",
                    "构造 FrontierObjectManifest，写入 capsule_id、frontier_hash、frontier_version、stripe records。",
                    "执行 manifest JSON encode/decode roundtrip，并检查 layer.0/layer.1 kvlog 文件存在。",
                ],
                observations=[
                    f"upload_with_info 返回 offset/size={infos}。",
                    f"批量 range read 恢复 payload 数量={len([x for x in restored if x is not None])}，恢复总字节数={sum(len(x or b'') for x in restored)}。",
                    f"manifest records={len(decoded.records)}，capsule_id={decoded.capsule_id}。",
                    f"layer.0.kvlog exists={layer0.exists()} size={layer0.stat().st_size if layer0.exists() else 0} bytes。",
                    f"layer.1.kvlog exists={layer1.exists()} size={layer1.stat().st_size if layer1.exists() else 0} bytes。",
                ],
                verdict="通过。append-log、offset range read、batch read 和 manifest 编解码均符合预期。",
            )

    def test_hash_cache_read_only_admission_caches_reads_not_writes(self):
        backend = CountingMemoryStorage()
        storage = V1HashCachedStorage(
            backend,
            capacity_bytes=1024,
            admission_policy="read_only",
        )

        self.assertTrue(storage.upload("hash-a/layer.0.kv", b"payload-a"))
        stats_after_upload = storage.cache_stats()
        self.assertEqual(stats_after_upload["write_bypass"], 1)

        self.assertEqual(storage.download("hash-a/layer.0.kv"), b"payload-a")
        self.assertEqual(storage.download("hash-a/layer.0.kv"), b"payload-a")
        self.assertEqual(backend.download_calls, ["hash-a/layer.0.kv"])
        stats = storage.cache_stats()
        self.assertGreaterEqual(int(stats["hits"]), 1)
        print_case_report(
            case_id="DATA-02",
            feature_name="Hash/LRU 本地缓存",
            title="Hash/LRU 本地缓存 Read-only Admission 验证",
            objective=(
                "验证 read_only admission 策略下，upload 不直接进入 DRAM cache，"
                "首次 download 从后端读取并进入 cache，第二次 download 命中本地 cache。"
            ),
            setup=[
                "后端存储=CountingMemoryStorage，可统计 download 调用次数。",
                "缓存封装=V1HashCachedStorage，capacity_bytes=1024，admission_policy=read_only。",
                "测试对象路径=hash-a/layer.0.kv，payload=b'payload-a'。",
            ],
            steps=[
                "调用 storage.upload 写入后端；检查 write_bypass 计数。",
                "第一次调用 storage.download，预期访问后端并将结果放入 cache。",
                "第二次调用 storage.download，预期直接命中 cache，不再访问后端。",
                "读取 cache_stats，检查 hits、write_bypass 和后端 download 次数。",
            ],
            observations=[
                f"upload 后 write_bypass={stats_after_upload['write_bypass']}，说明写入未直接 admission。",
                f"backend download 调用列表={backend.download_calls}。",
                f"backend_downloads={len(backend.download_calls)}，期望=1。",
                f"cache hits={stats['hits']}，misses={stats['misses']}，admitted={stats['admitted']}。",
            ],
            verdict="通过。read-only admission 能避免写入污染缓存，并在读取后形成本地命中。",
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)

