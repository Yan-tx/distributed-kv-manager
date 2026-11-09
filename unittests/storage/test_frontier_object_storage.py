import unittest

from distributed_kv_manager.storage.v1.frontier_manifest import (
    FrontierObjectManifest,
    FrontierStripeRecord,
)
from distributed_kv_manager.storage.v1.frontier_object_storage import (
    FrontierObjectStorage,
)


class _FakeBackend:
    def __init__(self):
        self._data = {}

    def upload(self, file_path, data):
        self._data[str(file_path)] = bytes(data)
        return True

    def download(self, file_path):
        return self._data.get(str(file_path))

    def exists(self, file_path):
        return str(file_path) in self._data

    def upload_batch(self, items):
        return [self.upload(file_path, data) for file_path, data in items]

    def download_batch(self, file_paths):
        return [self.download(file_path) for file_path in file_paths]

    def pack_kv_data(self, *args, **kwargs):
        return b""

    def unpack_kv_data(self, data):
        return None, None


class FrontierObjectStorageTests(unittest.TestCase):
    def test_manifest_roundtrip(self):
        backend = _FakeBackend()
        storage = FrontierObjectStorage(backend, stripe_count=3)
        manifest = FrontierObjectManifest(
            capsule_id="capsule-a",
            frontier_hash="hash-a",
            frontier_version=2,
            stripe_count=3,
            records=[
                FrontierStripeRecord(
                    stripe_id=1,
                    layer_name="model.layers.1",
                    rel_path="hash-a/stripe-1.bin",
                    byte_offset=256,
                    byte_size=512,
                    fmt="raw",
                    readiness="FULL_READY",
                )
            ],
        )

        self.assertTrue(storage.upload_frontier_manifest("hash-a", manifest))
        restored = storage.download_frontier_manifest("hash-a")

        self.assertIsNotNone(restored)
        assert restored is not None
        self.assertEqual(restored.capsule_id, "capsule-a")
        self.assertEqual(restored.frontier_hash, "hash-a")
        self.assertEqual(restored.records[0].rel_path, "hash-a/stripe-1.bin")

    def test_payload_operations_delegate_to_backend(self):
        backend = _FakeBackend()
        storage = FrontierObjectStorage(backend, stripe_count=2)

        self.assertTrue(storage.upload("hash/layer.bin", b"abc"))
        self.assertTrue(storage.exists("hash/layer.bin"))
        self.assertEqual(storage.download("hash/layer.bin"), b"abc")
        self.assertEqual(
            storage.upload_batch([("a", b"1"), ("b", b"2")]),
            [True, True],
        )
        self.assertEqual(storage.download_batch(["a", "b"]), [b"1", b"2"])
        self.assertEqual(storage.download_by_offset("hash/layer.bin", 1, 2), b"bc")


if __name__ == "__main__":
    unittest.main()
