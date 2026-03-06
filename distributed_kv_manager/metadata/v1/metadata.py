from __future__ import annotations

import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import List, Optional

from distributed_kv_manager.metadata.etcd import KVMetadata, KVMetadataManager


class V1MetadataClient:
    """v1 外部 KV 的元数据访问封装。

    只依赖 KVMetadataManager，不使用本地三层缓存，避免与外部清理脚本状态不一致。

    提供：
    - hash_exists: 判断某个 hash 目录是否存在有效 KV 记录；
    - mark_hash_stored: 在完成一次 STORE 后写入聚合元数据。
    """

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
        """直接从 etcd 获取一条元数据（不经过本地缓存）。"""
        _ = layer_id, session_id
        return self._manager.get_metadata(key)

    def put_metadata(self, meta: KVMetadata) -> None:
        """写入元数据到 etcd。"""
        self._manager.put_metadata(meta.file_path, meta, replicate=True)

    def update_access_time(self, key: str) -> None:
        """更新某条记录的 last_access 并同步写回 etcd。"""
        meta = self._manager.get_metadata(key)
        if meta is None:
            return
        meta.last_access = int(time.time())
        self._manager.put_metadata(key, meta, replicate=True)

    # ---- v1 专用 helper：按 hash 目录维护存在性 / 聚合记录 ----

    def hash_exists(self, folder_abs: str) -> bool:
        """判断某个 hash 目录是否存在有效 KV（status==1 且未过期）。"""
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
        self._set_cached_hash_exists(folder_abs, exists)
        if exists:
            self._maybe_schedule_access_update(folder_abs)
        return exists

    def mark_hash_stored(
        self,
        folder_abs: str,
        num_tokens: int,
        file_size: int,
    ) -> None:
        """为某个 hash 目录写入一条聚合元数据记录。"""
        now = int(time.time())
        expire = int(self._default_expire or 0)
        session_id = b"v1_external_kv__"  # 16B 占位
        layer_id = 0  # v1 聚合 entry 统一用 0 作为占位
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

    # ---- 通用扫描接口：目前主要用于调试 ----

    def scan_by_session_layer(
        self,
        session_id: Optional[bytes],
        layer_id: Optional[int],
    ) -> List[KVMetadata]:
        """按 session_id + layer_id 扫描已提交的元数据（可能为空）。"""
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
        """关闭后台资源。"""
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

