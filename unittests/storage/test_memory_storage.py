import unittest
from types import SimpleNamespace

try:
    import torch
except ImportError:  # pragma: no cover
    from typing import Any, cast

    torch = cast(Any, None)

from distributed_kv_manager.storage.factory import StorageFactory
from distributed_kv_manager.storage.memory_storage import MemoryStorage
from distributed_kv_manager.storage.v1.storage import create_v1_storage


class MemoryStorageTests(unittest.TestCase):
    def test_upload_download_exists_delete(self):
        storage = MemoryStorage()

        self.assertTrue(storage.upload("hash/layer.safetensors", b"abc"))
        self.assertTrue(storage.exists("hash/layer.safetensors"))
        self.assertEqual(storage.download("hash/layer.safetensors"), b"abc")
        self.assertEqual(storage.list_files("hash/"), ["hash/layer.safetensors"])

        self.assertTrue(storage.delete("hash/layer.safetensors"))
        self.assertFalse(storage.exists("hash/layer.safetensors"))
        self.assertIsNone(storage.download("hash/layer.safetensors"))

    def test_upload_batch_download_batch(self):
        storage = MemoryStorage()

        self.assertEqual(
            storage.upload_batch([("a", b"1"), ("b", b"22")]),
            [True, True],
        )
        self.assertEqual(storage.download_batch(["a", "missing", "b"]), [b"1", None, b"22"])
        self.assertEqual(storage.stats()["total_bytes"], 3)

    def test_capacity_limit_evicts_lru_entries(self):
        storage = MemoryStorage(capacity_bytes=3)

        self.assertTrue(storage.upload("a", b"1"))
        self.assertTrue(storage.upload("b", b"2"))
        self.assertEqual(storage.download("a"), b"1")
        self.assertTrue(storage.upload("c", b"33"))

        self.assertTrue(storage.exists("a"))
        self.assertFalse(storage.exists("b"))
        self.assertTrue(storage.exists("c"))
        self.assertEqual(storage.stats()["total_bytes"], 3)

    def test_capacity_limit_refuses_single_object_larger_than_capacity(self):
        storage = MemoryStorage(capacity_bytes=3)

        self.assertFalse(storage.upload("oversized", b"1234"))
        self.assertFalse(storage.exists("oversized"))
        self.assertTrue(storage.upload("a", b"123"))
        self.assertEqual(storage.download("a"), b"123")

    @unittest.skipIf(torch is None, "torch 未安装，跳过张量读写测试")
    def test_pack_unpack_roundtrip(self):
        storage = MemoryStorage()
        k = torch.randn(2, 3, 4)
        v = torch.randn(2, 3, 4)
        input_tokens = torch.randint(0, 100, (3,))
        roi = torch.ones_like(input_tokens, dtype=torch.bool)

        payload = storage.pack_kv_data(k, v, input_tokens, roi)
        k2, v2 = storage.unpack_kv_data(payload)

        self.assertTrue(torch.allclose(k, k2))
        self.assertTrue(torch.allclose(v, v2))

    def test_factory_creates_memory_storage(self):
        cfg = SimpleNamespace(
            kv_transfer_config=SimpleNamespace(
                storage_type="memory",
                memory_storage_capacity_bytes=8,
                cache_mode="none",
            )
        )

        storage = StorageFactory.create_storage(cfg)

        self.assertIsInstance(storage, MemoryStorage)
        self.assertTrue(storage.upload("x", b"12345678"))
        self.assertTrue(storage.upload("y", b"1"))
        self.assertFalse(storage.exists("x"))
        self.assertTrue(storage.exists("y"))

    def test_create_v1_storage_wraps_memory_storage_and_batches(self):
        cfg = SimpleNamespace(
            kv_transfer_config=SimpleNamespace(
                use_v1=True,
                storage_type="memory",
                cache_mode="none",
            )
        )
        storage = create_v1_storage(cfg)

        self.assertIsInstance(storage._backend, MemoryStorage)
        self.assertEqual(storage.upload_batch([("h/a", b"a"), ("h/b", b"bb")]), [True, True])
        self.assertEqual(storage.download_batch(["h/a", "missing", "h/b"]), [b"a", None, b"bb"])
        self.assertTrue(storage.exists("h/a"))


if __name__ == "__main__":
    unittest.main()
