import tempfile
from types import SimpleNamespace
from unittest.mock import patch

from distributed_kv_manager.storage.composite_storage import CompositeStorage
from distributed_kv_manager.storage.factory import StorageFactory
from distributed_kv_manager.storage.idfs_storage import IdfsStorage
from distributed_kv_manager.storage.v1.layered_storage import V1LayeredStorage


class _FakeIdfsClient:
    instances = []

    def __init__(self, *args, **kwargs):
        self.files = {}
        self.closed = False
        self.kwargs = kwargs
        _FakeIdfsClient.instances.append(self)

    def write_file(self, path: str, data: bytes) -> bool:
        self.files[path] = bytes(data)
        return True

    def read_file(self, path: str):
        return self.files.get(path)

    def exists(self, path: str) -> bool:
        return path in self.files

    def delete(self, path: str) -> bool:
        return self.files.pop(path, None) is not None

    def close(self) -> None:
        self.closed = True


class _DummyIdfsStorage:
    def __init__(self, root_dir: str, **kwargs):
        self.root_dir = root_dir
        self.kwargs = kwargs

    def upload(self, file_path: str, data: bytes) -> bool:
        return True

    def download(self, file_path: str):
        return None

    def exists(self, file_path: str) -> bool:
        return False

    def pack_kv_data(self, *args, **kwargs) -> bytes:
        return b""

    def unpack_kv_data(self, data: bytes):
        return None, None


def test_idfs_storage_path_resolution_and_roundtrip():
    client = _FakeIdfsClient()
    storage = IdfsStorage("/kvcache", client=client)

    assert storage.upload(r"nested\kv.bin", b"payload")
    assert client.files["/kvcache/nested/kv.bin"] == b"payload"
    assert storage.exists("nested/kv.bin") is True
    assert storage.download("nested/kv.bin") == b"payload"
    assert storage.delete("nested/kv.bin") is True
    assert storage.exists("nested/kv.bin") is False

    storage.close()
    assert client.closed is True


def test_idfs_storage_upload_batch_uses_client_pool():
    _FakeIdfsClient.instances = []
    with patch(
        "distributed_kv_manager.storage.idfs_storage._IdfsLibClient",
        _FakeIdfsClient,
    ):
        storage = IdfsStorage(
            "/kvcache",
            parallel_clients=4,
            upload_workers=4,
            io_chunk_size=1024 * 1024,
            fsync_mode="batch",
        )

    try:
        items = [(f"h{i}/kv.bin", f"payload-{i}".encode()) for i in range(32)]
        assert storage.upload_batch(items) == [True] * len(items)
        writers = [client for client in _FakeIdfsClient.instances if client.files]
        assert len(writers) > 1
        for path, data in items:
            target = f"/kvcache/{path}"
            assert any(client.files.get(target) == data for client in writers)
    finally:
        storage.close()


def test_storage_factory_supports_idfs_backend():
    config = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(
            storage_type="idfs",
            storage_dir="/logical/kvcache",
            idfs_config_path="/etc/idfs/client.conf",
            idfs_mount_root="/",
            idfs_client_id="dkv-test",
            idfs_library_path="/usr/lib64/libidfsfs.so",
            idfs_options={"tenant": "llm"},
            enable_ssd_caching=False,
        )
    )

    with patch("distributed_kv_manager.storage.factory.IdfsStorage", _DummyIdfsStorage):
        storage = StorageFactory.create_storage(config)

    assert isinstance(storage, _DummyIdfsStorage)
    assert storage.root_dir == "/logical/kvcache"
    assert storage.kwargs["config_path"] == "/etc/idfs/client.conf"
    assert storage.kwargs["mount_root"] == "/"
    assert storage.kwargs["client_id"] == "dkv-test"
    assert storage.kwargs["library_path"] == "/usr/lib64/libidfsfs.so"
    assert storage.kwargs["options"] == {"tenant": "llm"}


def test_storage_factory_passes_idfs_parallel_options():
    config = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(
            storage_type="as13000",
            storage_dir="/logical/kvcache",
            idfs_parallel_clients=8,
            idfs_upload_workers=6,
            idfs_io_chunk_size=8 * 1024 * 1024,
            idfs_fsync_mode="batch",
            enable_ssd_caching=False,
        )
    )

    with patch("distributed_kv_manager.storage.factory.IdfsStorage", _DummyIdfsStorage):
        storage = StorageFactory.create_storage(config)

    assert isinstance(storage, _DummyIdfsStorage)
    assert storage.kwargs["parallel_clients"] == 8
    assert storage.kwargs["upload_workers"] == 6
    assert storage.kwargs["io_chunk_size"] == 8 * 1024 * 1024
    assert storage.kwargs["fsync_mode"] == "batch"


def test_storage_factory_supports_idfs_remote_aliases():
    with tempfile.TemporaryDirectory() as local_dir:
        composite_cfg = SimpleNamespace(
            kv_transfer_config=SimpleNamespace(
                storage_type="composite",
                local_dir=local_dir,
                remote_dir="/remote/kvcache",
                remote_backend_type="as13000",
                enable_ssd_caching=False,
            )
        )
        layered_cfg = SimpleNamespace(
            kv_transfer_config=SimpleNamespace(
                storage_type="v1_layered",
                local_dir=local_dir,
                remote_dir="/remote/kvcache",
                remote_backend_type="idfsfs",
                layer_split_front=0,
                enable_ssd_caching=False,
            )
        )

        with patch("distributed_kv_manager.storage.factory.IdfsStorage", _DummyIdfsStorage):
            composite = StorageFactory.create_storage(composite_cfg)
            layered = StorageFactory.create_storage(layered_cfg)

    assert isinstance(composite, CompositeStorage)
    assert isinstance(composite.remote_tier, _DummyIdfsStorage)
    assert composite.remote_tier.root_dir == "/remote/kvcache"

    assert isinstance(layered, V1LayeredStorage)
    assert isinstance(layered._remote, _DummyIdfsStorage)
    assert layered._remote.root_dir == "/remote/kvcache"
