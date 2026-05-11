from __future__ import annotations

import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import List, Optional

from distributed_kv_manager.metadata.etcd import KVMetadata, KVMetadataManager


class V1MetadataClient:
    """v1 外部 KV 的元数据访问封装。"""

    def __init__(self, manager: KVMetadataManager, default_expire: int = 0) -> None:
        self._manager = manager
        self._default_expire = int(default_expire or 0)
        self._hash_exists_cache_ttl_hit = max(
            0.0, float(os.getenv("DKV_META_HASH_EXISTS_TTL_HIT_SEC", "3"))
        )
        self._hash_exists_cache_ttl_miss = max(
            0.0, float(os.getenv("DKV_META_HASH_EXISTS_TTL_MISS_SEC", "1"))
        )
        self._access_update_interval_sec = max(
            0.0, float(os.getenv("DKV_META_ACCESS_UPDATE_INTERVAL_SEC", "30"))
        )
        self._hash_exists_cache: dict[str, tuple[bool, float]] = {}
        self._next_access_update_at: dict[str, float] = {}
        self._pending_access_updates: set[str] = set()
        self._lock = threading.RLock()
        self._access_update_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="v1-meta-access"
        )

    def get_metadata(
        self,
        key: str,
        layer_id: Optional[int] = None,
        session_id: Optional[bytes] = None,
    ) -> Optional[KVMetadata]:
        _ = layer_id, session_id
        return self._manager.get_metadata(key)

    def put_metadata(self, meta: KVMetadata) -> None:
        self._manager.put_metadata(meta.file_path, meta, replicate=True)

    def get_metadata_batch(self, keys: list[str]) -> list[Optional[KVMetadata]]:
        batch_fn = getattr(self._manager, "get_metadata_batch", None)
        if callable(batch_fn):
            return batch_fn(keys)
        return [self.get_metadata(key) for key in keys]

    def get_raw(self, key: str) -> Optional[bytes]:
        fn = getattr(self._manager, "get_raw", None)
        if not callable(fn):
            return None
        return fn(key)

    def get_raw_batch(self, keys: list[str]) -> list[Optional[bytes]]:
        fn = getattr(self._manager, "get_raw_batch", None)
        if callable(fn):
            return fn(keys)
        return [self.get_raw(key) for key in keys]

    def put_raw(self, key: str, value: bytes) -> None:
        fn = getattr(self._manager, "put_raw", None)
        if not callable(fn):
            return
        fn(key, value, replicate=True)

    def update_access_time(self, key: str) -> None:
        meta = self._manager.get_metadata(key)
        if meta is None:
            return
        meta.last_access = int(time.time())
        self._manager.put_metadata(key, meta, replicate=True)

    def hash_exists(self, folder_abs: str) -> bool:
        cached = self._get_cached_hash_exists(folder_abs)
        if cached is not None:
            if cached:
                self._maybe_schedule_access_update(folder_abs)
            return cached

        meta = self.get_metadata(key=folder_abs)
        exists = (
            meta is not None
            and getattr(meta, "status", 0) == 1
            and not meta.is_expired()
        )
        self._set_cached_hash_exists(folder_abs, bool(exists))
        if exists:
            self._maybe_schedule_access_update(folder_abs)
        return bool(exists)

    def hash_exists_batch(self, folder_abs_list: list[str]) -> list[bool]:
        if not folder_abs_list:
            return []

        results = [False] * len(folder_abs_list)
        missing: list[tuple[int, str]] = []
        positives_to_touch: list[str] = []

        for idx, folder_abs in enumerate(folder_abs_list):
            cached = self._get_cached_hash_exists(folder_abs)
            if cached is None:
                missing.append((idx, folder_abs))
                continue
            results[idx] = bool(cached)
            if cached:
                positives_to_touch.append(folder_abs)

        missing_keys = [folder_abs for _idx, folder_abs in missing]
        missing_metas = self.get_metadata_batch(missing_keys)
        for (idx, folder_abs), meta in zip(missing, missing_metas):
            exists = (
                meta is not None
                and getattr(meta, "status", 0) == 1
                and not meta.is_expired()
            )
            results[idx] = bool(exists)
            self._set_cached_hash_exists(folder_abs, bool(exists))
            if exists:
                positives_to_touch.append(folder_abs)

        for folder_abs in positives_to_touch:
            self._maybe_schedule_access_update(folder_abs)
        return results

    def mark_hash_stored(
        self,
        folder_abs: str,
        num_tokens: int,
        file_size: int,
    ) -> None:
        now = int(time.time())
        expire = int(self._default_expire or 0)
        session_id = b"v1_external_kv__"
        layer_id = 0
        token_idx = str(int(num_tokens))
        meta = KVMetadata(
            session_id=session_id,
            layer_id=layer_id,
            token_idx=token_idx,
            file_path=folder_abs,
            file_size=int(file_size),
            create_time=now,
            last_access=now,
            expire_time=expire,
            replica_locations=[b"", b"", b""],
            status=1,
            schema_version=1,
            ext_flags=0,
            ext_data=b"",
            ext_data_len=0,
        )
        self.put_metadata(meta)
        self._set_cached_hash_exists(folder_abs, True)

    def scan_by_session_layer(
        self,
        session_id: Optional[bytes],
        layer_id: Optional[int],
    ) -> List[KVMetadata]:
        out: List[KVMetadata] = []
        try:
            full_keys = self._manager.scan_all_metadata_keys()
        except Exception:
            full_keys = []

        prefix = getattr(self._manager, "prefix", "/kvmeta")
        sid = session_id
        lid = layer_id

        for fk in full_keys:
            try:
                rel = fk
                if isinstance(rel, str) and rel.startswith(prefix + "/"):
                    rel = rel[len(prefix) + 1 :]
                m = self._manager.get_metadata_by_full_key(fk)
                if m is None or getattr(m, "status", None) != 1:
                    continue
                if sid is not None and getattr(m, "session_id", None) != sid:
                    continue
                if lid is not None and getattr(m, "layer_id", None) != lid:
                    continue
                out.append(m)
            except Exception:
                continue
        return out

    def stop(self) -> None:
        try:
            self._access_update_executor.shutdown(wait=False, cancel_futures=True)
        except Exception:
            return

    def _get_cached_hash_exists(self, folder_abs: str) -> Optional[bool]:
        now = time.monotonic()
        with self._lock:
            item = self._hash_exists_cache.get(folder_abs)
            if item is None:
                return None
            exists, expire_at = item
            if now >= expire_at:
                self._hash_exists_cache.pop(folder_abs, None)
                return None
            return exists

    def _set_cached_hash_exists(self, folder_abs: str, exists: bool) -> None:
        ttl = (
            self._hash_exists_cache_ttl_hit
            if exists
            else self._hash_exists_cache_ttl_miss
        )
        with self._lock:
            if ttl <= 0:
                self._hash_exists_cache.pop(folder_abs, None)
                return
            self._hash_exists_cache[folder_abs] = (
                bool(exists),
                time.monotonic() + ttl,
            )

    def _maybe_schedule_access_update(self, folder_abs: str) -> None:
        if self._access_update_interval_sec <= 0:
            return
        now = time.monotonic()
        with self._lock:
            next_at = self._next_access_update_at.get(folder_abs, 0.0)
            if now < next_at:
                return
            if folder_abs in self._pending_access_updates:
                return
            self._pending_access_updates.add(folder_abs)
            self._next_access_update_at[folder_abs] = (
                now + self._access_update_interval_sec
            )
        try:
            self._access_update_executor.submit(
                self._update_access_time_background, folder_abs
            )
        except Exception:
            with self._lock:
                self._pending_access_updates.discard(folder_abs)

    def _update_access_time_background(self, folder_abs: str) -> None:
        try:
            self.update_access_time(folder_abs)
        except Exception:
            pass
        finally:
            with self._lock:
                self._pending_access_updates.discard(folder_abs)
