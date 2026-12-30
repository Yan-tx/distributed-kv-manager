from __future__ import annotations

import os
import hashlib
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, List, Optional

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
        readiness: str = "FULL_READY",
        capsule_id: Optional[str] = None,
        frontier_version: int = 0,
    ) -> None:
        meta, state = self._stored_metadata(
            folder_abs, num_tokens, file_size, readiness, capsule_id, frontier_version
        )
        self.put_metadata(meta)
        self.put_frontier_state(folder_abs, state)
        self._set_cached_hash_exists(folder_abs, True)

    def mark_batch_stored(
        self, records: list[tuple[str, int, int, str, bytes]],
        branches: Optional[dict[str, str]] = None,
        page_tags: Optional[dict[str, bytes]] = None,
    ) -> None:
        """Commit manifests, metadata and readiness in the same transaction."""
        items = []
        for folder, tokens, size, manifest_key, manifest in records:
            meta, state = self._stored_metadata(folder, tokens, size)
            if branches and folder in branches:
                branch = branches[folder]
                # The page tags already occur in the sorted key. Bind them to
                # the commit without storing a second copy in the frontier.
                tags = (page_tags or {}).get(folder, b"")
                if tags:
                    if not branch.endswith("/" + tags.hex() + "!" + os.path.basename(folder)):
                        raise ValueError("inconsistent branch page tags")
                    state["page_key_sha256"] = hashlib.sha256(branch.encode()).hexdigest()
                else:
                    state["branch_key"] = branch
                items.append((branch, tokens.to_bytes(4, "big")))
            items.extend([
                (manifest_key, manifest),
                (folder, meta.pack()),
                (self._frontier_state_key(folder), self._encode_json(state)),
            ])
        self._manager.put_raw_transaction(items)
        for folder, *_ in records:
            self._set_cached_hash_exists(folder, True)

    def get_branch_candidates(self, starts, limit=1):
        return self._manager.get_branch_candidates(starts, limit)

    def validate_branch(self, folder, key, end):
        # The lookup is only a hint. Revalidate expiry and the *same* committed
        # branch using fresh metadata. A missing state is never positive here.
        raw, state_raw = self.get_raw_batch([folder, self._frontier_state_key(folder)])
        state = self._decode_json_object(state_raw)
        if not raw or not state:
            return False
        if key.startswith("__pages_v1__/"):
            if state.get("page_key_sha256") != hashlib.sha256(key.encode()).hexdigest():
                return False
        elif state.get("branch_key") != key:
            return False
        meta = KVMetadata.unpack(raw)
        return (state.get("readiness") == "FULL_READY" and state.get("num_tokens") == end
                and state.get("file_size") == meta.file_size > 0 and meta.status == 1
                and not meta.is_expired() and meta.token_idx == str(end)
                # The full folder is already checked by the etcd key and
                # branch key. The legacy value contains only 128 bytes.
                and meta.file_path.encode("utf-8") == folder.encode("utf-8")[:128])

    def _stored_metadata(
        self,
        folder_abs: str,
        num_tokens: int,
        file_size: int,
        readiness: str = "FULL_READY",
        capsule_id: Optional[str] = None,
        frontier_version: int = 0,
    ) -> tuple[KVMetadata, dict[str, Any]]:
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
        return meta, {
            "readiness": str(readiness),
            "capsule_id": None if capsule_id is None else str(capsule_id),
            "frontier_version": int(frontier_version),
            "num_tokens": int(num_tokens),
            "file_size": int(file_size),
            "updated_at": now,
        }

    def mark_hash_writing(
        self,
        folder_abs: str,
        num_tokens: int,
        file_size: int = 0,
        capsule_id: Optional[str] = None,
        frontier_version: int = 0,
    ) -> None:
        now = int(time.time())
        expire = int(self._default_expire or 0)
        session_id = b"v1_external_kv__"
        layer_id = 0
        token_idx = str(int(num_tokens))
        # Write the sideband state first. A reader that observes the metadata
        # must not see a missing state and treat this hash as backward-compatible
        # FULL_READY while the payload is still being written.
        self.put_frontier_state(
            folder_abs,
            {
                "readiness": "WRITING",
                "capsule_id": None if capsule_id is None else str(capsule_id),
                "frontier_version": int(frontier_version),
                "num_tokens": int(num_tokens),
                "file_size": int(file_size),
                "updated_at": now,
            },
        )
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

    def put_frontier_state(self, folder_abs: str, state: dict[str, Any]) -> None:
        try:
            self.put_raw(self._frontier_state_key(folder_abs), self._encode_json(state))
        except Exception:
            return

    def get_frontier_state(self, folder_abs: str) -> Optional[dict[str, Any]]:
        raw = self.get_raw(self._frontier_state_key(folder_abs))
        return self._decode_json_object(raw)

    def get_frontier_state_batch(
        self, folder_abs_list: list[str]
    ) -> list[Optional[dict[str, Any]]]:
        keys = [self._frontier_state_key(folder_abs) for folder_abs in folder_abs_list]
        return [self._decode_json_object(raw) for raw in self.get_raw_batch(keys)]

    def put_prefix_capsule(self, capsule_id: str, payload: dict[str, Any]) -> None:
        try:
            self.put_raw(
                self._prefix_capsule_key(capsule_id), self._encode_json(payload)
            )
        except Exception:
            return

    def get_prefix_capsule(self, capsule_id: str) -> Optional[dict[str, Any]]:
        raw = self.get_raw(self._prefix_capsule_key(capsule_id))
        return self._decode_json_object(raw)

    def put_frontier_stats(self, capsule_id: str, payload: dict[str, Any]) -> None:
        try:
            self.put_raw(
                self._frontier_stats_key(capsule_id), self._encode_json(payload)
            )
        except Exception:
            return

    def get_frontier_stats(self, capsule_id: str) -> Optional[dict[str, Any]]:
        raw = self.get_raw(self._frontier_stats_key(capsule_id))
        return self._decode_json_object(raw)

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

    @staticmethod
    def _encode_json(payload: dict[str, Any]) -> bytes:
        return json.dumps(
            payload,
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")

    @staticmethod
    def _decode_json_object(raw: Optional[bytes]) -> Optional[dict[str, Any]]:
        if not raw:
            return None
        try:
            decoded = json.loads(raw.decode("utf-8"))
        except Exception:
            return None
        return decoded if isinstance(decoded, dict) else None

    @staticmethod
    def _escape_key(value: str) -> str:
        return str(value).replace("%", "%25").replace("/", "%2F")

    def _frontier_state_key(self, folder_abs: str) -> str:
        return f"research/frontier_state/{self._escape_key(folder_abs)}"

    def _prefix_capsule_key(self, capsule_id: str) -> str:
        return f"research/prefix_capsule/{self._escape_key(capsule_id)}"

    def _frontier_stats_key(self, capsule_id: str) -> str:
        return f"research/frontier_stats/{self._escape_key(capsule_id)}"
