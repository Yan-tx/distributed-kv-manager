from __future__ import annotations

from typing import Optional, Tuple

import torch

from distributed_kv_manager.storage.base import AbstractStorage
from distributed_kv_manager.storage.memory_storage import MemoryStorage
from distributed_kv_manager.storage.v1.frontier_manifest import FrontierObjectManifest
from distributed_kv_manager.storage.v1.hash_cached_storage import V1HashCachedStorage


class V1Storage:
    """Thin wrapper on top of an AbstractStorage implementation.

    workflow: upload/download and pack/unpack helper utilities.
    """

    def __init__(self, backend: AbstractStorage) -> None:
        self._backend = backend

    # Basic IO
    def upload(self, file_path: str, data: bytes) -> bool:
        return self._backend.upload(file_path, data)

    def upload_batch(self, items: list[tuple[str, bytes]]) -> Optional[list[bool]]:
        fn = getattr(self._backend, "upload_batch", None)
        if callable(fn):
            return fn(items)
        return None

    def download(self, file_path: str) -> Optional[bytes]:
        return self._backend.download(file_path)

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

    def annotate_cache_entry(
        self,
        file_path: str,
        *,
        prefix_score: Optional[float] = None,
    ) -> None:
        annotate_fn = getattr(self._backend, "annotate_cache_entry", None)
        if callable(annotate_fn):
            annotate_fn(file_path, prefix_score=prefix_score)

    def cache_stats(self) -> Optional[dict[str, object]]:
        stats_fn = getattr(self._backend, "cache_stats", None)
        if callable(stats_fn):
            return stats_fn()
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
    def _get(name: str, default=None):
        val = getattr(kvt, name, None)
        if val is not None:
            return val
        extra = getattr(kvt, "extra_config", None)
        if isinstance(extra, dict) and name in extra:
            return extra[name]
        return default

    use_v1 = bool(_get("use_v1", False))
    if use_v1 and not isinstance(backend, MemoryStorage):
        # 容量：优先使用 mem_cache_capacity_gb，其次兼容旧的 mem_cache_capacity_bytes。
        try:
            cap_gb = _get("mem_cache_capacity_gb", None)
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
                    _get("mem_cache_capacity_bytes", 256 * 1024 * 1024)
                )
            except Exception:
                capacity_bytes = 256 * 1024 * 1024
        policy = str(_get("v1_hash_cache_policy", "lru") or "lru")
        log_metrics = bool(_get("v1_hash_cache_log_metrics", True))

        def _float_config(name: str, default: float) -> float:
            try:
                return float(_get(name, default))
            except Exception:
                return default

        backend = V1HashCachedStorage(
            backend,
            capacity_bytes,
            policy=policy,
            log_metrics=log_metrics,
            weight_recency=_float_config("v1_hash_cache_weight_recency", 1.0),
            weight_frequency=_float_config("v1_hash_cache_weight_frequency", 1.0),
            weight_prefix=_float_config("v1_hash_cache_weight_prefix", 1.0),
        )

    return V1Storage(backend)
