from __future__ import annotations

from typing import Optional

from distributed_kv_manager.storage.base import AbstractStorage

from .frontier_manifest import FrontierObjectManifest


class FrontierObjectStorage(AbstractStorage):
    """Wrapper that adds frontier manifest hooks without changing payload IO."""

    def __init__(
        self,
        backend: AbstractStorage,
        stripe_count: int = 3,
        manifest_suffix: str = ".frontier.manifest.json",
    ) -> None:
        self._backend = backend
        self._stripe_count = max(1, int(stripe_count))
        self._manifest_suffix = str(manifest_suffix)

    @property
    def stripe_count(self) -> int:
        return self._stripe_count

    def upload(self, file_path: str, data: bytes) -> bool:  # type: ignore[override]
        return self._backend.upload(file_path, data)

    def download(self, file_path: str) -> Optional[bytes]:  # type: ignore[override]
        return self._backend.download(file_path)

    def exists(self, file_path: str) -> bool:  # type: ignore[override]
        return self._backend.exists(file_path)

    def pack_kv_data(self, k_cache, v_cache, input_tokens, roi) -> bytes:  # type: ignore[override]
        return self._backend.pack_kv_data(k_cache, v_cache, input_tokens, roi)

    def unpack_kv_data(self, data: bytes):  # type: ignore[override]
        return self._backend.unpack_kv_data(data)

    def upload_batch(self, items: list[tuple[str, bytes]]) -> Optional[list[bool]]:
        fn = getattr(self._backend, "upload_batch", None)
        if callable(fn):
            return fn(items)
        return None

    def upload_with_info(self, file_path: str, data: bytes) -> Optional[tuple[int, int]]:
        fn = getattr(self._backend, "upload_with_info", None)
        if callable(fn):
            return fn(file_path, data)
        return None

    def upload_batch_with_info(
        self, items: list[tuple[str, bytes]]
    ) -> Optional[list[Optional[tuple[int, int]]]]:
        fn = getattr(self._backend, "upload_batch_with_info", None)
        if callable(fn):
            return fn(items)
        return None

    def download_batch(self, file_paths: list[str]) -> Optional[list[Optional[bytes]]]:
        fn = getattr(self._backend, "download_batch", None)
        if callable(fn):
            return fn(file_paths)
        return None

    def get_record_info(self, file_path: str) -> Optional[tuple[int, int]]:
        fn = getattr(self._backend, "get_record_info", None)
        if callable(fn):
            return fn(file_path)
        return None

    def download_by_offset(
        self, file_path: str, offset: int, size: int
    ) -> Optional[bytes]:
        fn = getattr(self._backend, "download_by_offset", None)
        if callable(fn):
            return fn(file_path, offset, size)
        data = self._backend.download(file_path)
        if data is None:
            return None
        return data[int(offset) : int(offset) + int(size)]

    def download_by_offset_batch(
        self, specs: list[tuple[str, int, int]]
    ) -> Optional[list[Optional[bytes]]]:
        fn = getattr(self._backend, "download_by_offset_batch", None)
        if callable(fn):
            return fn(specs)
        return [self.download_by_offset(path, offset, size) for path, offset, size in specs]

    def close(self) -> None:
        self._backend.close()

    def flush(self) -> None:
        fn = getattr(self._backend, "flush", None)
        if callable(fn):
            fn()

    def upload_frontier_manifest(
        self, frontier_prefix: str, manifest: FrontierObjectManifest
    ) -> bool:
        path = f"{frontier_prefix}{self._manifest_suffix}"
        return bool(self._backend.upload(path, manifest.to_json_bytes()))

    def download_frontier_manifest(
        self, frontier_prefix: str
    ) -> Optional[FrontierObjectManifest]:
        path = f"{frontier_prefix}{self._manifest_suffix}"
        raw = self._backend.download(path)
        if raw is None:
            return None
        try:
            return FrontierObjectManifest.from_json_bytes(raw)
        except Exception:
            return None
