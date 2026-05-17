from __future__ import annotations

import logging
import threading
from collections import OrderedDict
from typing import Optional, Tuple

import torch

from .base import AbstractStorage
from distributed_kv_manager.storage.v0.layout import (
    pack_kv_local_v0,
    unpack_kv_local_v0,
)

logger = logging.getLogger("MemoryStorage")


class MemoryStorage(AbstractStorage):
    """Process-local in-memory storage backend.

    This backend keeps payload bytes in Python process memory and never writes
    them to filesystem or remote storage. Data is intentionally not persistent:
    restarting the serving process clears all entries.
    """

    def __init__(self, capacity_bytes: Optional[int] = None) -> None:
        self._capacity_bytes = (
            int(capacity_bytes) if capacity_bytes is not None else None
        )
        if self._capacity_bytes is not None and self._capacity_bytes <= 0:
            self._capacity_bytes = None
        self._data: "OrderedDict[str, bytes]" = OrderedDict()
        self._total_bytes = 0
        self._lock = threading.RLock()
        logger.info(
            "Initialized MemoryStorage capacity_bytes=%s",
            self._capacity_bytes,
        )

    def upload(self, file_path: str, data: bytes) -> bool:
        if data is None:
            return False
        key = str(file_path)
        value = bytes(data)
        size = len(value)
        with self._lock:
            if self._capacity_bytes is not None and size > self._capacity_bytes:
                logger.warning(
                    "MemoryStorage object too large for %s: size=%d capacity=%d",
                    key,
                    size,
                    self._capacity_bytes,
                )
                return False

            old = self._data.pop(key, None)
            if old is not None:
                self._total_bytes -= len(old)

            next_total = self._total_bytes + size
            if (
                self._capacity_bytes is not None
                and next_total > self._capacity_bytes
            ):
                self._evict_lru_until_fits(size)

            self._data[key] = value
            self._data.move_to_end(key)
            self._total_bytes += size
        return True

    def _evict_lru_until_fits(self, incoming_size: int) -> None:
        if self._capacity_bytes is None:
            return
        evicted = 0
        while (
            self._total_bytes + incoming_size > self._capacity_bytes
            and self._data
        ):
            _old_key, old_data = self._data.popitem(last=False)
            self._total_bytes -= len(old_data)
            evicted += 1
        if evicted:
            logger.debug(
                "MemoryStorage evicted %d LRU entries, size=%d capacity=%d",
                evicted,
                self._total_bytes,
                self._capacity_bytes,
            )

    def _get_locked(self, key: str) -> Optional[bytes]:
        data = self._data.get(key)
        if data is not None:
            self._data.move_to_end(key)
        return data

    def upload_batch(self, items: list[tuple[str, bytes]]) -> list[bool]:
        return [self.upload(file_path, data) for file_path, data in items]

    def download(self, file_path: str) -> Optional[bytes]:
        key = str(file_path)
        with self._lock:
            data = self._get_locked(key)
        if data is None:
            return None
        return bytes(data)

    def download_batch(self, file_paths: list[str]) -> list[Optional[bytes]]:
        return [self.download(file_path) for file_path in file_paths]

    def exists(self, file_path: str) -> bool:
        key = str(file_path)
        with self._lock:
            return key in self._data

    def delete(self, file_path: str) -> bool:
        key = str(file_path)
        with self._lock:
            old = self._data.pop(key, None)
            if old is None:
                return False
            self._total_bytes -= len(old)
        return True

    def list_files(self, prefix: str = "") -> list[str]:
        prefix = str(prefix or "")
        with self._lock:
            return sorted(k for k in self._data if k.startswith(prefix))

    def clear(self) -> None:
        with self._lock:
            self._data.clear()
            self._total_bytes = 0

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "entries": len(self._data),
                "total_bytes": self._total_bytes,
                "capacity_bytes": int(self._capacity_bytes or 0),
            }

    def pack_kv_data(
        self,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        input_tokens: torch.Tensor,
        roi: torch.Tensor,
    ) -> bytes:
        return pack_kv_local_v0(k_cache, v_cache, input_tokens, roi)

    def unpack_kv_data(
        self, data: bytes
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        return unpack_kv_local_v0(data)
