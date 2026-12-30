from __future__ import annotations

from contextlib import nullcontext
from typing import Optional, Tuple

import torch

from distributed_kv_manager.storage.base import AbstractStorage
from distributed_kv_manager.storage.v1.layer_read import LayerRead
from distributed_kv_manager.storage.memory_storage import MemoryStorage
from distributed_kv_manager.storage.v1.frontier_manifest import FrontierObjectManifest
from distributed_kv_manager.storage.v1.hash_cached_storage import V1HashCachedStorage


class V1Storage:
    """Thin wrapper on top of an AbstractStorage implementation.

    workflow: upload/download and pack/unpack helper utilities.
    """

    def __init__(self, backend: AbstractStorage) -> None:
        self._backend = backend

    def close(self) -> None:
        self._backend.close()

    # Basic IO
    def upload(self, file_path: str, data: bytes) -> bool:
        return self._backend.upload(file_path, data)

    def request_trace(self, reqs: object):
        fn = getattr(self._backend, "request_trace", None)
        if callable(fn):
            return fn(reqs)
        return nullcontext()

    def upload_batch(self, items: list[tuple[str, bytes]]) -> Optional[list[bool]]:
        fn = getattr(self._backend, "upload_batch", None)
        if callable(fn):
            return fn(items)
        return None

    def download(self, file_path: str) -> Optional[bytes]:
        return self._backend.download(file_path)

    def read_layer_into(self, targets: list[LayerRead]) -> Optional[int]:
        read = getattr(self._backend, "read_layer_into", None)
        return read(targets) if callable(read) else None

    def download_batch(self, file_paths: list[str]) -> Optional[list[Optional[bytes]]]:
        fn = getattr(self._backend, "download_batch", None)
        if callable(fn):
            return fn(file_paths)
        return None

    def stage_remote_to_local(self, file_path: str) -> bool:
        fn = getattr(self._backend, "stage_remote_to_local", None)
        if callable(fn):
            try:
                return bool(fn(file_path))
            except Exception:
                return False
        return False

    def stage_remote_to_local_batch(self, file_paths: list[str]) -> Optional[list[bool]]:
        fn = getattr(self._backend, "stage_remote_to_local_batch", None)
        if callable(fn):
            try:
                return fn(file_paths)
            except Exception:
                return None
        return None

    def exists(self, file_path: str) -> bool:
        return self._backend.exists(file_path)

    def upload_with_info(self, file_path: str, data: bytes) -> Optional[tuple[int, int]]:
        upload_fn = getattr(self._backend, "upload_with_info", None)
        if callable(upload_fn):
            return upload_fn(file_path, data)
        return None

    def upload_batch_with_info(
        self, items: list[tuple[str, bytes]]
    ) -> Optional[list[Optional[tuple[int, int]]]]:
        upload_fn = getattr(self._backend, "upload_batch_with_info", None)
        if callable(upload_fn):
            return upload_fn(items)
        return None

    def get_record_info(self, file_path: str) -> Optional[tuple[int, int]]:
        info_fn = getattr(self._backend, "get_record_info", None)
        if callable(info_fn):
            return info_fn(file_path)
        return None

    def get_record_info_batch(
        self, file_paths: list[str]
    ) -> Optional[list[Optional[tuple[int, int]]]]:
        info_fn = getattr(self._backend, "get_record_info_batch", None)
        return info_fn(file_paths) if callable(info_fn) else None

    @property
    def asynchronous_append(self) -> bool:
        return bool(getattr(self._backend, "asynchronous_append", False))

    def download_by_offset(
        self, file_path: str, offset: int, size: int
    ) -> Optional[bytes]:
        download_fn = getattr(self._backend, "download_by_offset", None)
        if callable(download_fn):
            return download_fn(file_path, offset, size)
        return None

    def download_by_offset_batch(
        self, specs: list[tuple[str, int, int]]
    ) -> Optional[list[Optional[bytes]]]:
        download_fn = getattr(self._backend, "download_by_offset_batch", None)
        if callable(download_fn):
            return download_fn(specs)
        return None

    def upload_frontier_manifest(
        self, frontier_prefix: str, manifest: FrontierObjectManifest
    ) -> bool:
        fn = getattr(self._backend, "upload_frontier_manifest", None)
        if callable(fn):
            return bool(fn(frontier_prefix, manifest))
        return False

    def download_frontier_manifest(
        self, frontier_prefix: str
    ) -> Optional[FrontierObjectManifest]:
        fn = getattr(self._backend, "download_frontier_manifest", None)
        if callable(fn):
            return fn(frontier_prefix)
        return None

    def delete(self, file_path: str) -> bool:
        del_fn = getattr(self._backend, "delete", None)
        if callable(del_fn):
            return bool(del_fn(file_path))
        return False

    def flush_for_publication(self) -> None:
        flush = getattr(self._backend, "flush_for_publication", None)
        if callable(flush):
            flush()
        else:
            self._backend.flush()

    def flush(self) -> None:
        flush_fn = getattr(self._backend, "flush", None)
        if callable(flush_fn):
            flush_fn()

    # ----- Full-payload helpers (v0 layout; v1 engine 不直接使用) -----
    def pack_full_payload(
        self,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        input_tokens: torch.Tensor,
        roi: torch.Tensor,
        slot_mapping: Optional[torch.Tensor] = None,
        payload_meta: Optional[dict] = None,
    ) -> bytes:
        return self._backend.pack_full_payload(
            k_cache, v_cache, input_tokens, roi, slot_mapping, payload_meta
        )

    def unpack_kv_data(self, data: bytes) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        return self._backend.unpack_kv_data(data)

    def extract_payload_info(self, data: bytes) -> dict:
        return self._backend.extract_payload_info(data)


def create_v1_storage(config) -> V1Storage:
    """Create a V1Storage by delegating to the project's StorageFactory.

    The `config` is expected to have `kv_transfer_config` fields compatible
    with the existing StorageFactory.
    """
    # 延迟导入 StorageFactory 以避免与 storage.factory 之间的循环依赖
    from distributed_kv_manager.storage.factory import StorageFactory

    backend = StorageFactory.create_storage(config)

    # 如果配置显式标记为 v1 版本，则在后端外再包一层 hash 级 DRAM 缓存。
    kvt = getattr(config, "kv_transfer_config", config)
    use_v1 = bool(getattr(kvt, "use_v1", False))
    if use_v1 and not isinstance(backend, MemoryStorage):
        # 容量：优先使用 mem_cache_capacity_gb，其次兼容旧的 mem_cache_capacity_bytes。
        try:
            cap_gb = getattr(kvt, "mem_cache_capacity_gb", None)
        except Exception:
            cap_gb = None
        if cap_gb is not None:
            try:
                capacity_bytes = int(float(cap_gb) * 1024 * 1024 * 1024)
            except Exception:
                capacity_bytes = 256 * 1024 * 1024
        else:
            try:
                capacity_bytes = int(
                    getattr(kvt, "mem_cache_capacity_bytes", 256 * 1024 * 1024)
                )
            except Exception:
                capacity_bytes = 256 * 1024 * 1024
        try:
            admission_policy = getattr(kvt, "v1_dram_cache_admission", None)
        except Exception:
            admission_policy = None
        try:
            max_group_fraction = getattr(
                kvt, "v1_dram_cache_max_group_fraction", None
            )
        except Exception:
            max_group_fraction = None
        shared = None
        if getattr(kvt, "v1_shared_cache", False) is True:
            import json, os
            from .shared_cache import SharedCache
            try:
                model = getattr(kvt, "v1_shared_identity", None)
                root = getattr(kvt, "v1_shared_root", None)
                if not model or not root or kvt.remote_backend_type != "local" or kvt.layer_split_front != 0:
                    raise ValueError("shared L1 needs a private root, model identity and local append log")
                remote = os.path.realpath(kvt.remote_dir)
                stat = os.stat(remote)
                identity = json.dumps([model, remote, stat.st_dev, stat.st_ino,
                    os.path.realpath(kvt.dkv_storage_path), kvt.radix_meta_prefix,
                    kvt.radix_chunk_tokens, kvt.radix_store_every_n_chunks])
                shared = SharedCache(root, identity, capacity_bytes,
                    int(getattr(kvt, "v1_shared_record_bytes", None) or (4 << 20) + 19),
                    protect_hot=getattr(kvt, "v1_protect_hot", False) is True,
                    balance_cold=getattr(kvt, "v1_balance_cold", False) is True,
                    mapped_windows=getattr(kvt, "v1_mapped_windows", False) is True)
            except BaseException:
                backend.close()
                raise
        backend = V1HashCachedStorage(
            backend,
            capacity_bytes,
            shared_cache=shared,
            shared_windows=getattr(kvt, "v1_shared_windows", False) is True,
            admission_policy=admission_policy,
            max_group_fraction=max_group_fraction,
            admit_per_record=getattr(kvt, "v1_admit_per_record", False) is True,
            admit_repeat_reads=getattr(kvt, "v1_admit_repeat_reads", False) is True,
        )

    return V1Storage(backend)
