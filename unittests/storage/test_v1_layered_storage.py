import os
import unittest

from distributed_kv_manager.storage.base import AbstractStorage
from distributed_kv_manager.storage.v1.layered_storage import V1LayeredStorage


class _DummyStorage(AbstractStorage):
    def __init__(self, ok: bool = True):
        self.ok = ok
        self.upload_calls: list[tuple[str, bytes]] = []

    def upload(self, file_path: str, data: bytes) -> bool:
        self.upload_calls.append((file_path, data))
        return self.ok

    def download(self, file_path: str):
        return None

    def exists(self, file_path: str) -> bool:
        return False

    def pack_kv_data(self, *args, **kwargs) -> bytes:
        return b""

    def unpack_kv_data(self, data: bytes):
        return None, None


class _BatchStorage(_DummyStorage):
    def __init__(self, ok: bool = True):
        super().__init__(ok=ok)
        self.upload_batch_calls: list[list[tuple[str, bytes]]] = []

    def upload_batch(self, items: list[tuple[str, bytes]]) -> list[bool]:
        self.upload_batch_calls.append(list(items))
        self.upload_calls.extend(items)
        return [self.ok] * len(items)


class V1LayeredStorageTests(unittest.TestCase):
    def setUp(self):
        self._old_env = os.environ.get("DKV_REMOTE_WRITE_METRICS")
        os.environ.pop("DKV_REMOTE_WRITE_METRICS", None)

    def tearDown(self):
        if self._old_env is None:
            os.environ.pop("DKV_REMOTE_WRITE_METRICS", None)
        else:
            os.environ["DKV_REMOTE_WRITE_METRICS"] = self._old_env

    def test_remote_write_metrics_log_disabled_by_default(self):
        local = _DummyStorage()
        remote = _DummyStorage()
        storage = V1LayeredStorage(
            local,
            remote,
            layer_split_front=1,
            remote_write_metrics_log=False,
        )

        with self.assertNoLogs("V1LayeredStorage", level="INFO"):
            ok = storage.upload("hash/model.layers.3.self_attn.attn.safetensors", b"abc")

        self.assertTrue(ok)
        self.assertEqual(len(remote.upload_calls), 1)

    def test_remote_write_metrics_log_emits_size_and_timing(self):
        local = _DummyStorage()
        remote = _DummyStorage()
        storage = V1LayeredStorage(
            local,
            remote,
            layer_split_front=2,
            remote_write_metrics_log=True,
        )

        with self.assertLogs("V1LayeredStorage", level="INFO") as logs:
            ok = storage.upload("hash/model.layers.0.self_attn.attn.safetensors", b"abcdef")

        self.assertTrue(ok)
        joined = "\n".join(logs.output)
        self.assertIn("[v1.remote_write]", joined)
        self.assertIn("bytes=6", joined)
        self.assertIn("remote_ok=True", joined)
        self.assertIn("use_local=True", joined)

    def test_upload_batch_writes_remote_batch_and_front_layers_local(self):
        local = _BatchStorage()
        remote = _BatchStorage()
        storage = V1LayeredStorage(
            local,
            remote,
            layer_split_front=2,
            remote_write_metrics_log=False,
            async_local_write=False,
        )

        items = [
            ("h/model.layers.0.self_attn.attn.safetensors", b"0"),
            ("h/model.layers.3.self_attn.attn.safetensors", b"3"),
            ("h/model.layers.1.self_attn.attn.safetensors", b"1"),
        ]

        self.assertEqual(storage.upload_batch(items), [True, True, True])
        self.assertEqual(remote.upload_batch_calls, [items])
        self.assertEqual(
            local.upload_batch_calls,
            [[items[0], items[2]]],
        )


if __name__ == "__main__":
    unittest.main()
