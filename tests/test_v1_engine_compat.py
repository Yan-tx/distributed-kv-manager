from pathlib import Path
from types import SimpleNamespace
import json
import threading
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


def test_async_store_planned_request_does_not_finish_before_write_started():
    from distributed_kv_manager.engine.v1.v1_engine import V1KVEngineImpl

    core = V1KVEngineImpl.__new__(V1KVEngineImpl)
    core._async_store_publish = True
    core._async_store_lock = threading.Lock()
    core._async_store_pending_req_ids = set()
    core._async_store_started_req_ids = set()
    core._async_store_finished_req_ids = set()
    core._async_store_cleanup_req_ids = set()
    core._mark_async_store_pending({"req1"})

    assert core._poll_async_store_completion(block=False) is False
    assert core._async_store_pending_req_ids == {"req1"}
    assert core._async_store_finished_req_ids == set()


def test_async_store_started_request_can_publish_ready():
    from distributed_kv_manager.engine.v1.v1_engine import V1KVEngineImpl

    core = V1KVEngineImpl.__new__(V1KVEngineImpl)
    core._async_store_publish = True
    core._async_store_lock = threading.Lock()
    core._futures_lock = threading.Lock()
    core._save_futures = []
    core._async_store_pending_req_ids = set()
    core._async_store_started_req_ids = set()
    core._async_store_finished_req_ids = set()
    core._async_store_cleanup_req_ids = set()
    core._flush_pending_write_tasks = lambda: None
    core._flush_storage_writes = lambda: None
    core._finalize_pending_meta = lambda: None
    core._mark_async_store_pending({"req1"})
    core._mark_async_store_started({"req1"})

    assert core._poll_async_store_completion(block=False) is True
    assert core._async_store_pending_req_ids == set()
    assert core._async_store_started_req_ids == set()
    assert core._async_store_finished_req_ids == {"req1"}


def test_deferred_store_replans_after_failed_reservation():
    from distributed_kv_manager.engine.v1.v1_engine import V1KVEngineImpl

    core = V1KVEngineImpl.__new__(V1KVEngineImpl)
    core._probe_trace = False
    core._radix_request_batch_io = core._defer_save_commit = True
    core._pending_store_lock = threading.Lock()
    core._pending_write_lock = threading.Lock()
    core._pending_store_revision = 0
    core._pending_store_reqs = {}
    core._planned_store_revisions = {}
    core._write_committed_tokens = {}
    core._write_reserved_tokens = {}
    core._get_bound_requests = lambda _caller: []
    request = SimpleNamespace(
        req_id="pending", is_store=True, token_ids=torch.arange(4),
        folder_abs="/cache/hash", radix_chunk_ranges=None,
    )
    written_layers = []

    def save(layer, _kv, _attn, requests):
        assert requests == [request]
        assert not core._reserve_write_progress(layer, 4)
        written_layers.append(layer)

    core._save_layer_batched = save
    core._remember_pending_store_requests([request])
    for _ in range(2):
        core.save_kv_layer("layer0", None, None)
        core.save_kv_layer("layer1", None, None)
    assert written_layers == ["layer0", "layer1"]

    core._mark_write_progress_committed("layer1", 4)
    core._release_write_progress("layer0", 4)
    core.save_kv_layer("layer0", None, None)
    assert written_layers == ["layer0", "layer1", "layer0"]


def test_raw_kv_serialization_keeps_wire_format():
    import struct

    from distributed_kv_manager.engine.v1.v1_engine import V1KVEngineImpl

    core = V1KVEngineImpl.__new__(V1KVEngineImpl)
    kv = torch.arange(12, dtype=torch.bfloat16).reshape(2, 2, 3).transpose(1, 2)
    payload = core._serialize_kv_raw(kv)
    expected = struct.pack("<4sBBBIII", b"KVBN", 1, 2, 3, 2, 3, 2)
    expected += kv.contiguous().view(torch.uint8).numpy().tobytes()
    assert payload == expected
    assert torch.equal(core._deserialize_kv_raw(payload), kv)


def test_append_write_handoff_releases_source_blocks_before_publishing():
    from distributed_kv_manager.engine.v1.v1_engine import V1KVEngineImpl, _PendingMeta

    core = V1KVEngineImpl.__new__(V1KVEngineImpl)
    core._store_submission_lock = threading.Lock()
    core._futures_lock = threading.Lock()
    core._pending_meta_lock = threading.Lock()
    core._offset_manifest_lock = threading.Lock()
    core._async_store_lock = threading.Lock()
    core._save_futures = []
    core._storage_path = "/cache"
    core._store_forward_in_progress = True
    core._pending_meta = {"/cache/hash": _PendingMeta(4, 32, False)}
    core._offset_manifest_pending = {
        "hash": {"layer": ("hash/layer.kvbin", None, 32, "raw")}
    }
    core._async_store_pending_req_ids = {"req"}
    core._async_store_started_req_ids = {"req"}
    core._async_store_finished_req_ids = set()
    calls = []

    def flush():
        assert core._async_store_finished_req_ids == {"req"}
        assert not core._pending_meta
        calls.append("flush")

    def publish_manifest(manifests):
        assert calls == ["flush"]
        assert manifests["hash"]["layer"] == ("hash/layer.kvbin", 256, 32, "raw")
        calls.append("manifest")

    def publish_hashes(pending):
        assert calls == ["flush", "manifest"]
        assert not pending["/cache/hash"].failed
        calls.append("ready")

    core._flush_storage_writes = flush
    core._lookup_write_offsets = lambda paths: {paths[0]: (256, 32)}
    core._cache_offset_meta_info = lambda *_args: None
    core._flush_offset_manifests = publish_manifest
    core._publish_pending_hashes = publish_hashes
    assert not core._publish_staged_append_writes()
    assert not calls and not core._async_store_finished_req_ids
    core._store_forward_in_progress = False
    assert core._publish_staged_append_writes()
    assert calls == ["flush", "manifest", "ready"]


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
