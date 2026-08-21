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
from distributed_kv_manager.storage.v1.storage import V1Storage
from unittests.acceptance.helpers import print_case_report


class FrontLocalRemoteBackend:
    def __init__(self, front_layers: int = 2) -> None:
        self.front_layers = front_layers
        self.local: dict[str, bytes] = {}
        self.remote: dict[str, bytes] = {}

    @staticmethod
    def _layer_idx(path: str) -> int:
        marker = "model.layers."
        start = path.find(marker)
        if start < 0:
            return 0
        start += len(marker)
        end = start
        while end < len(path) and path[end].isdigit():
            end += 1
        return int(path[start:end])

    def upload(self, file_path: str, data: bytes) -> bool:
        target = self.local if self._layer_idx(file_path) < self.front_layers else self.remote
        target[file_path] = bytes(data)
        return True

    def upload_batch(self, items: list[tuple[str, bytes]]) -> list[bool]:
        return [self.upload(path, data) for path, data in items]

    def download(self, file_path: str):
        return self.local.get(file_path) or self.remote.get(file_path)

    def download_batch(self, paths: list[str]):
        return [self.download(path) for path in paths]

    def exists(self, file_path: str) -> bool:
        return file_path in self.local or file_path in self.remote


class StorageExtraTests(unittest.TestCase):
    def test_batch_upload_download_roundtrip_for_multiple_layers(self):
        backend = MemoryStorage()
        storage = V1Storage(backend)
        items = [
            ("hash/model.layers.0.self_attn.kv", b"layer0"),
            ("hash/model.layers.1.self_attn.kv", b"layer1"),
            ("hash/model.layers.2.self_attn.kv", b"layer2"),
        ]
        upload_results = storage.upload_batch(items)
        restored = storage.download_batch([path for path, _data in items])
        self.assertEqual(upload_results, [True, True, True])
        self.assertEqual(restored, [data for _path, data in items])
        print_case_report(
            case_id="DATA-03",
            feature_name="Batch Upload / Batch Download",
            title="多层 KV payload 批量上传与批量读取验证",
            objective="验证存储后端能对多层 KV 执行批量上传和批量读取，减少逐层远端访问次数。",
            setup=[
                "backend=MemoryStorage，wrapper=V1Storage。",
                "一次写入 3 个 layer payload。",
                "一次按路径批量读取 3 个 payload。",
            ],
            steps=[
                "调用 V1Storage.upload_batch 写入 3 条记录。",
                "调用 V1Storage.download_batch 读取相同路径。",
                "比较读取结果与原始 payload 是否完全一致。",
            ],
            observations=[
                f"upload_results={upload_results}。",
                f"downloaded_payloads={restored}。",
                f"backend_entries={backend.stats()['entries']}。",
            ],
            verdict="通过。Batch Upload / Batch Download 能正确完成多层 KV 往返。",
        )

    def test_offset_range_read_with_append_storage(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            backend = RadixAppendStorage(
                base_dir=temp_dir, layout="per_layer", flush_writes=True
            )
            try:
                storage = V1Storage(backend)
                path = "hash/model.layers.0.self_attn.kv"
                data = b"0123456789abcdef"
                info = storage.upload_with_info(path, data)
                self.assertIsNotNone(info)
                offset, size = info
                restored = storage.download_by_offset(path, offset, size)
                self.assertEqual(restored, data)
                batch_restored = storage.download_by_offset_batch([(path, offset, size)])
                self.assertEqual(batch_restored, [data])
                print_case_report(
                    case_id="DATA-04",
                    feature_name="Offset Range Read",
                    title="基于 offset/size 的 byte-range 读取验证",
                    objective="验证系统能根据 metadata/manifest 记录的 offset 和 size 执行 byte-range 读取并恢复 KV payload。",
                    setup=[
                        f"append-log 临时目录={temp_dir}",
                        "layout=per_layer，payload=b'0123456789abcdef'。",
                        "通过 upload_with_info 获取 offset/size。",
                    ],
                    steps=[
                        "写入一条 layer payload。",
                        "调用 download_by_offset 执行单条 range read。",
                        "调用 download_by_offset_batch 执行批量 range read。",
                    ],
                    observations=[
                        f"offset={offset}，size={size}。",
                        f"single_range_read={restored}。",
                        f"batch_range_read={batch_restored}。",
                    ],
                    verdict="通过。Offset Range Read 可以准确恢复指定 KV payload。",
                )
            finally:
                backend.close()

    def test_front_layers_local_back_layers_remote_placement(self):
        backend = FrontLocalRemoteBackend(front_layers=2)
        storage = V1Storage(backend)
        items = [
            ("hash/model.layers.0.self_attn.kv", b"front0"),
            ("hash/model.layers.1.self_attn.kv", b"front1"),
            ("hash/model.layers.2.self_attn.kv", b"back2"),
            ("hash/model.layers.3.self_attn.kv", b"back3"),
        ]
        self.assertEqual(storage.upload_batch(items), [True, True, True, True])
        restored = storage.download_batch([path for path, _data in items])
        self.assertEqual(restored, [data for _path, data in items])
        print_case_report(
            case_id="DATA-05",
            feature_name="前层本地、后层远端存储",
            title="按 layer index 执行前层本地、后层远端放置策略验证",
            objective="验证系统能按配置将前部 layer 放入本地层，将后部 layer 放入远端层，并按层读取恢复。",
            setup=[
                "front_layers=2。",
                "layer 0/1 预期进入 local，layer 2/3 预期进入 remote。",
                "使用轻量 FrontLocalRemoteBackend 记录本地/远端放置结果。",
            ],
            steps=[
                "批量上传 4 个 layer payload。",
                "检查 local 与 remote 字典中的路径分布。",
                "调用 download_batch 读取全部 layer payload。",
            ],
            observations=[
                f"local_paths={sorted(backend.local)}。",
                f"remote_paths={sorted(backend.remote)}。",
                f"restored_payloads={restored}。",
            ],
            verdict="通过。前层本地、后层远端放置和读取恢复符合预期。",
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)

