from pathlib import Path
from types import SimpleNamespace
import json
import sys
import tempfile

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
VLLM_ROOT = REPO_ROOT / "vllm"
if str(VLLM_ROOT) not in sys.path:
    sys.path.insert(0, str(VLLM_ROOT))


def _make_config(storage_dir: str):
    config_path = Path(storage_dir) / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "kv_transfer_config": {
                    "storage_type": "local",
                    "storage_dir": storage_dir,
                    "local_dir": storage_dir,
                    "dkv_storage_path": storage_dir,
                    "etcd_endpoints": ["127.0.0.1:2379"],
                    "enable_ssd_caching": False,
                    "enable_prefetch": False,
                    "radix_enable": False,
                    "v1_async_save_workers": 0,
                    "v1_defer_save_commit": False,
                }
            }
        ),
        encoding="utf-8",
    )
    return SimpleNamespace(
        cache_config=SimpleNamespace(block_size=4),
        kv_transfer_config=SimpleNamespace(
            storage_type="local",
            storage_dir=storage_dir,
            local_dir=storage_dir,
            dkv_storage_path=storage_dir,
            etcd_endpoints=["127.0.0.1:2379"],
            enable_ssd_caching=False,
            enable_prefetch=False,
            config_path=str(config_path),
            radix_enable=False,
            v1_async_save_workers=0,
            v1_defer_save_commit=False,
        ),
        model_config=SimpleNamespace(),
        parallel_config=SimpleNamespace(),
    )


def test_save_kv_layer_accepts_duck_typed_metadata():
    from distributed_kv_manager.engine.v1.base import KVConnectorRole
    from distributed_kv_manager.engine.v1.v1_engine import V1KVEngineImpl, _V1Metadata

    with tempfile.TemporaryDirectory() as temp_dir:
        core = V1KVEngineImpl(_make_config(temp_dir), KVConnectorRole.WORKER)
        meta = _V1Metadata()
        meta.add_request(
            req_id="req1",
            token_ids=list(range(8)),
            block_ids=[0, 1],
            block_size=4,
            is_store=True,
            mm_hashes=[],
        )

        core.bind_connector_metadata(SimpleNamespace(requests=list(meta.requests)))
        kv_layer = torch.arange(2 * 2 * 4 * 3, dtype=torch.float32).reshape(
            2, 2, 4, 3
        )
        core.save_kv_layer("layer_0", kv_layer, None)
        core.wait_for_save()

        saved = list(Path(temp_dir).rglob("layer_0.safetensors"))
        assert saved, "duck-typed metadata should still trigger layer storage"


def test_core_take_events_is_empty_list():
    from distributed_kv_manager.engine.v1.base import KVConnectorRole
    from distributed_kv_manager.engine.v1.v1_engine import V1KVEngineImpl

    with tempfile.TemporaryDirectory() as temp_dir:
        core = V1KVEngineImpl(_make_config(temp_dir), KVConnectorRole.WORKER)
        assert core.take_events() == []


def test_non_mla_kv_extract_and_inject_preserve_head_layout():
    from distributed_kv_manager.engine.v1.v1_engine import (
        _extract_kv_from_layer,
        _inject_kv_into_layer,
    )

    layer = torch.arange(2 * 3 * 4 * 4 * 128, dtype=torch.float32).reshape(
        2, 3, 4, 4, 128
    )
    slot_mapping = torch.tensor([0, 3, 7, 11], dtype=torch.long)

    extracted = _extract_kv_from_layer(layer, slot_mapping, object())

    assert tuple(extracted.shape) == (2, 4, 512)

    dst = torch.zeros_like(layer)
    _inject_kv_into_layer(dst, extracted, slot_mapping, object())

    dst_view = dst.reshape(2, 12, 512)
    assert torch.equal(dst_view[:, slot_mapping, :], extracted)


def test_frontier_exists_requires_enough_tokens():
    from distributed_kv_manager.engine.v1.v1_engine import V1KVEngineImpl

    class _Meta:
        def hash_exists(self, folder_abs: str) -> bool:
            return True

        def get_frontier_state(self, folder_abs: str):
            return {"readiness": "FULL_READY", "num_tokens": 8}

    core = V1KVEngineImpl.__new__(V1KVEngineImpl)
    core._v1_meta = _Meta()

    assert core._frontier_exists("/tmp/hash")
    assert core._frontier_exists("/tmp/hash", min_tokens=8)
    assert not core._frontier_exists("/tmp/hash", min_tokens=16)


def test_finalize_loaded_kv_uses_suffix_for_partial_external_load():
    from distributed_kv_manager.engine.v1.v1_engine import V1KVEngineImpl

    core = V1KVEngineImpl.__new__(V1KVEngineImpl)
    loaded = torch.arange(2 * 10 * 3, dtype=torch.float32).reshape(2, 10, 3)
    dst = torch.empty(2, 4, 3, dtype=torch.float32)

    out = core._finalize_loaded_kv(loaded, dst, expected_tokens=4)

    assert torch.equal(out, loaded[:, -4:, :])


def test_hash_cached_storage_download_batch_uses_cached_entries():
    from distributed_kv_manager.storage.v1.hash_cached_storage import (
        V1HashCachedStorage,
    )

    class _Backend:
        def __init__(self):
            self.calls = []

        def upload(self, file_path: str, data: bytes) -> bool:
            return True

        def download_batch(self, file_paths: list[str]):
            self.calls.append(list(file_paths))
            return [f"backend:{path}".encode() for path in file_paths]

    backend = _Backend()
    storage = V1HashCachedStorage(backend, capacity_bytes=1024)
    assert storage.upload("hash/a.kvbin", b"cached-a")

    out = storage.download_batch(["hash/a.kvbin", "hash/b.kvbin"])

    assert out == [b"cached-a", b"backend:hash/b.kvbin"]
    assert backend.calls == [["hash/b.kvbin"]]


def test_append_storage_offset_batch_coalesces_adjacent_records():
    from distributed_kv_manager.storage.v1.append_storage import RadixAppendStorage

    class _CountingHandle:
        def __init__(self, handle):
            self._handle = handle
            self.read_calls = 0

        def read(self, size=-1):
            self.read_calls += 1
            return self._handle.read(size)

        def __getattr__(self, name):
            return getattr(self._handle, name)

    with tempfile.TemporaryDirectory() as temp_dir:
        storage = RadixAppendStorage(
            temp_dir,
            layout="per_layer",
            flush_writes=True,
            async_writes=False,
        )
        paths = [
            f"hash-a/model.layers.0.self_attn.attn/chunk-{idx}.kvbin"
            for idx in range(4)
        ]
        payloads = [f"payload-{idx}".encode() for idx in range(4)]
        infos = [
            storage.upload_with_info(path, payload)
            for path, payload in zip(paths, payloads)
        ]
        assert all(info is not None for info in infos)

        data_file = storage._get_data_file(paths[0])
        state = storage._get_state(data_file, create=False)
        assert state is not None
        wrapped = _CountingHandle(state.handle)
        state.handle = wrapped

        specs = [
            (path, int(info[0]), int(info[1]))
            for path, info in zip(paths, infos)
            if info is not None
        ]
        out = storage.download_by_offset_batch(specs)

        assert out == payloads
        assert wrapped.read_calls == 1
        storage.close()
