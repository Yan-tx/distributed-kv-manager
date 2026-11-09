from __future__ import annotations

import logging
import sys
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Optional, Tuple

import torch

from distributed_kv_manager.storage.base import AbstractStorage

logger = logging.getLogger("V1HashCachedStorage")


@dataclass
class _HashGroup:
    files: dict[str, bytes] = field(default_factory=dict)
    size: int = 0
    hit_count: int = 0
    put_count: int = 0
    prefix_score: float = 0.0
    created_at: float = field(default_factory=time.time)
    last_access: float = field(default_factory=time.time)


class V1HashDRAMCache:
    """Hash-level DRAM cache with configurable eviction policy."""

    def __init__(
        self,
        capacity_bytes: int,
        *,
        policy: str = "lru",
        log_metrics: bool = True,
        weight_recency: float = 1.0,
        weight_frequency: float = 1.0,
        weight_prefix: float = 1.0,
    ) -> None:
        self._capacity = max(int(capacity_bytes), 1)
        self._policy = self._normalize_policy(policy)
        self._log_metrics = bool(log_metrics)
        self._weight_recency = float(weight_recency)
        self._weight_frequency = float(weight_frequency)
        self._weight_prefix = float(weight_prefix)
        self._groups: "OrderedDict[str, _HashGroup]" = OrderedDict()
        self._size = 0
        self._lock = threading.RLock()
        self._hit_count = 0
        self._miss_count = 0
        self._put_count = 0
        self._eviction_count = 0
        self._evicted_group_count = 0

    @staticmethod
    def _normalize_policy(policy: str) -> str:
        value = str(policy or "lru").lower()
        if value not in {"lru", "lfu", "weighted"}:
            logger.warning("Unknown v1 hash cache policy %s, fallback to lru", policy)
            return "lru"
        return value

    @staticmethod
    def _hash_id(file_path: str) -> str:
        try:
            if "/" in file_path:
                return file_path.split("/", 1)[0]
        except Exception:
            pass
        return file_path

    def get(self, file_path: str) -> Optional[bytes]:
        hid = self._hash_id(file_path)
        with self._lock:
            group = self._groups.get(hid)
            if group is None:
                self._miss_count += 1
                self._log("miss", hash_id=hid, path=file_path)
                return None
            data = group.files.get(file_path)
            if data is None:
                self._miss_count += 1
                self._log("miss", hash_id=hid, path=file_path)
                return None
            now = time.time()
            group.hit_count += 1
            group.last_access = now
            self._hit_count += 1
            self._groups.move_to_end(hid)
            self._log("hit", hash_id=hid, path=file_path, bytes=len(data))
            return data

    def put(self, file_path: str, data: bytes) -> None:
        if data is None:
            return
        size = len(data)
        hid = self._hash_id(file_path)
        if size > self._capacity:
            self._log(
                "reject",
                hash_id=hid,
                path=file_path,
                bytes=size,
                reason="entry_larger_than_capacity",
            )
            return
        with self._lock:
            group = self._groups.get(hid)
            if group is None:
                group = _HashGroup()
                self._groups[hid] = group
            old = group.files.get(file_path)
            if old is not None:
                old_size = len(old)
                self._size -= old_size
                group.size -= old_size
            group.files[file_path] = data
            group.size += size
            group.put_count += 1
            group.last_access = time.time()
            self._groups.move_to_end(hid)
            self._size += size
            self._put_count += 1
            self._log("put", hash_id=hid, path=file_path, bytes=size)
            self._evict_if_needed()

    def annotate(self, file_path: str, *, prefix_score: Optional[float] = None) -> None:
        hid = self._hash_id(file_path)
        with self._lock:
            group = self._groups.get(hid)
            if group is None:
                return
            if prefix_score is not None:
                try:
                    group.prefix_score = max(group.prefix_score, float(prefix_score))
                except Exception:
                    pass
            self._groups.move_to_end(hid)
            self._log(
                "annotate",
                hash_id=hid,
                path=file_path,
                prefix_score=round(group.prefix_score, 6),
            )

    def stats(self) -> dict[str, object]:
        with self._lock:
            entry_count = sum(len(group.files) for group in self._groups.values())
            return {
                "policy": self._policy,
                "capacity_bytes": self._capacity,
                "current_bytes": self._size,
                "group_count": len(self._groups),
                "entry_count": entry_count,
                "hit_count": self._hit_count,
                "miss_count": self._miss_count,
                "put_count": self._put_count,
                "eviction_count": self._eviction_count,
                "evicted_group_count": self._evicted_group_count,
                "cached_hashes": list(self._groups.keys()),
                "groups": {
                    hid: {
                        "size": group.size,
                        "files": len(group.files),
                        "hit_count": group.hit_count,
                        "put_count": group.put_count,
                        "prefix_score": group.prefix_score,
                    }
                    for hid, group in self._groups.items()
                },
            }

    def _evict_if_needed(self) -> None:
        while self._size > self._capacity and self._groups:
            hid = self._select_victim_hash()
            victim = self._groups[hid]
            retained = [
                group for group_hid, group in self._groups.items() if group_hid != hid
            ]
            retained_hits = [group.hit_count for group in retained]
            retained_prefix_scores = [group.prefix_score for group in retained]
            retained_scores = [self._weighted_score(group) for group in retained]
            group = self._groups.pop(hid)
            self._size -= group.size
            self._eviction_count += len(group.files)
            self._evicted_group_count += 1
            self._log(
                "evict",
                hash_id=hid,
                bytes=group.size,
                files=len(group.files),
                group_hits=group.hit_count,
                prefix_score=round(group.prefix_score, 6),
                victim_score=round(self._weighted_score(victim), 6),
                retained_group_count=len(retained),
                retained_group_hits_max=max(retained_hits) if retained_hits else 0,
                retained_prefix_score_max=round(max(retained_prefix_scores), 6)
                if retained_prefix_scores
                else 0,
                retained_score_max=round(max(retained_scores), 6)
                if retained_scores
                else 0,
            )

    def _select_victim_hash(self) -> str:
        if self._policy == "lru":
            return min(
                self._groups.items(),
                key=lambda item: (item[1].last_access, item[1].created_at, item[0]),
            )[0]
        if self._policy == "lfu":
            return min(
                self._groups.items(),
                key=lambda item: (
                    item[1].hit_count,
                    item[1].last_access,
                    item[1].created_at,
                    item[0],
                ),
            )[0]
        return min(
            self._groups.items(),
            key=lambda item: (
                self._weighted_score(item[1]),
                item[1].last_access,
                item[1].created_at,
                item[0],
            ),
        )[0]

    def _weighted_score(self, group: _HashGroup) -> float:
        age = max(time.time() - group.last_access, 0.0)
        recency_score = 1.0 / (1.0 + age)
        return (
            self._weight_recency * recency_score
            + self._weight_frequency * float(group.hit_count)
            + self._weight_prefix * float(group.prefix_score)
        )

    def _log(self, event: str, **fields: object) -> None:
        if not self._log_metrics:
            return
        parts = [
            "[dkv_cache]",
            "layer=v1_hash_cache",
            f"event={event}",
            f"policy={self._policy}",
            f"current_bytes={self._size}",
            f"capacity_bytes={self._capacity}",
            f"hit_count={self._hit_count}",
            f"miss_count={self._miss_count}",
            f"eviction_count={self._eviction_count}",
            f"group_count={len(self._groups)}",
        ]
        for key, value in fields.items():
            parts.append(f"{key}={str(value).replace(' ', '_')}")
        line = " ".join(parts)
        logger.info(line)
        try:
            sys.stderr.write(line + "\n")
            sys.stderr.flush()
        except Exception:
            pass

    def delete(self, file_path: str) -> bool:
        hid = self._hash_id(file_path)
        with self._lock:
            group = self._groups.get(hid)
            if group is None:
                return False
            data = group.files.pop(file_path, None)
            if data is not None:
                data_size = len(data)
                self._size -= data_size
                group.size -= data_size
            if not group.files:
                self._groups.pop(hid, None)
            return data is not None


class V1HashCachedStorage(AbstractStorage):
    """Hash-directory DRAM cache wrapper for v1 storage backends."""

    def __init__(
        self,
        backend: AbstractStorage,
        capacity_bytes: int,
        *,
        policy: str = "lru",
        log_metrics: bool = True,
        weight_recency: float = 1.0,
        weight_frequency: float = 1.0,
        weight_prefix: float = 1.0,
    ) -> None:
        self._backend = backend
        self._cache = V1HashDRAMCache(
            capacity_bytes,
            policy=policy,
            log_metrics=log_metrics,
            weight_recency=weight_recency,
            weight_frequency=weight_frequency,
            weight_prefix=weight_prefix,
        )

    def upload(self, file_path: str, data: bytes) -> bool:  # type: ignore[override]
        ok = self._backend.upload(file_path, data)
        if ok:
            self._cache.put(file_path, data)
        return ok

    def upload_with_info(
        self, file_path: str, data: bytes
    ) -> Optional[tuple[int, int]]:
        upload_fn = getattr(self._backend, "upload_with_info", None)
        info: Optional[tuple[int, int]] = None
        if callable(upload_fn):
            info = upload_fn(file_path, data)
            ok = info is not None
        else:
            ok = self._backend.upload(file_path, data)
            if ok:
                info_fn = getattr(self._backend, "get_record_info", None)
                if callable(info_fn):
                    info = info_fn(file_path)
        if ok:
            self._cache.put(file_path, data)
        return info

    def upload_batch(self, items: list[tuple[str, bytes]]) -> Optional[list[bool]]:
        fn = getattr(self._backend, "upload_batch", None)
        if not callable(fn):
            return None
        results = fn(items)
        if results is None or len(results) != len(items):
            return results
        for (path, data), ok in zip(items, results):
            if ok:
                self._cache.put(path, data)
        return results

    def upload_batch_with_info(
        self, items: list[tuple[str, bytes]]
    ) -> Optional[list[Optional[tuple[int, int]]]]:
        fn = getattr(self._backend, "upload_batch_with_info", None)
        if not callable(fn):
            return None
        results = fn(items)
        if results is None or len(results) != len(items):
            return results
        for (path, data), info in zip(items, results):
            if info is not None:
                self._cache.put(path, data)
        return results

    def download(self, file_path: str) -> Optional[bytes]:  # type: ignore[override]
        data = self._cache.get(file_path)
        if data is not None:
            return data
        data = self._backend.download(file_path)
        if data is not None:
            self._cache.put(file_path, data)
        return data

    def download_batch(self, file_paths: list[str]) -> Optional[list[Optional[bytes]]]:
        if not file_paths:
            return []
        outs: list[Optional[bytes]] = [None] * len(file_paths)
        miss_positions: list[int] = []
        miss_paths: list[str] = []
        for idx, path in enumerate(file_paths):
            cached = self._cache.get(path)
            if cached is not None:
                outs[idx] = cached
            else:
                miss_positions.append(idx)
                miss_paths.append(path)
        if not miss_paths:
            return outs
        fn = getattr(self._backend, "download_batch", None)
        fetched: Optional[list[Optional[bytes]]] = None
        if callable(fn):
            fetched = fn(miss_paths)
        if fetched is None or len(fetched) != len(miss_paths):
            fetched = []
            for path in miss_paths:
                fetched.append(self._backend.download(path))
        for pos, path, data in zip(miss_positions, miss_paths, fetched):
            outs[pos] = data
            if data is not None:
                self._cache.put(path, data)
        return outs

    def download_by_offset(
        self,
        file_path: str,
        offset: int,
        size: int,
    ) -> Optional[bytes]:
        cached = self._cache.get(file_path)
        if cached is not None:
            return cached
        fn = getattr(self._backend, "download_by_offset", None)
        if not callable(fn):
            return None
        data = fn(file_path, offset, size)
        if data is not None:
            self._cache.put(file_path, data)
        return data

    def download_by_offset_batch(
        self, specs: list[tuple[str, int, int]]
    ) -> Optional[list[Optional[bytes]]]:
        if not specs:
            return []
        results: list[Optional[bytes]] = [None] * len(specs)
        missing: list[tuple[int, tuple[str, int, int]]] = []
        for idx, (path, offset, size) in enumerate(specs):
            cached = self._cache.get(path)
            if cached is None:
                missing.append((idx, (path, offset, size)))
            else:
                results[idx] = cached
        if not missing:
            return results
        fn = getattr(self._backend, "download_by_offset_batch", None)
        missing_specs = [spec for _idx, spec in missing]
        outs: Optional[list[Optional[bytes]]] = None
        if callable(fn):
            outs = fn(missing_specs)
        if outs is None or len(outs) != len(missing_specs):
            single_fn = getattr(self._backend, "download_by_offset", None)
            if not callable(single_fn):
                return None
            outs = [
                single_fn(path, offset, size)
                for path, offset, size in missing_specs
            ]
        for (idx, (path, _offset, _size)), data in zip(missing, outs):
            results[idx] = data
            if data is not None:
                self._cache.put(path, data)
        return results

    def exists(self, file_path: str) -> bool:  # type: ignore[override]
        return self._backend.exists(file_path)

    def get_record_info(self, file_path: str) -> Optional[tuple[int, int]]:
        fn = getattr(self._backend, "get_record_info", None)
        if not callable(fn):
            return None
        return fn(file_path)

    def cache_stats(self) -> dict[str, object]:
        return self._cache.stats()

    def annotate_cache_entry(
        self,
        file_path: str,
        *,
        prefix_score: Optional[float] = None,
    ) -> None:
        self._cache.annotate(file_path, prefix_score=prefix_score)

    def stage_remote_to_local(self, file_path: str) -> bool:
        fn = getattr(self._backend, "stage_remote_to_local", None)
        if not callable(fn):
            return False
        try:
            return bool(fn(file_path))
        except Exception:
            return False

    def stage_remote_to_local_batch(self, file_paths: list[str]) -> Optional[list[bool]]:
        fn = getattr(self._backend, "stage_remote_to_local_batch", None)
        if callable(fn):
            try:
                return fn(file_paths)
            except Exception:
                return None
        single_fn = getattr(self._backend, "stage_remote_to_local", None)
        if not callable(single_fn):
            return None
        out: list[bool] = []
        for path in file_paths:
            try:
                out.append(bool(single_fn(path)))
            except Exception:
                out.append(False)
        return out

    def upload_frontier_manifest(self, frontier_prefix: str, manifest) -> bool:
        fn = getattr(self._backend, "upload_frontier_manifest", None)
        if callable(fn):
            return bool(fn(frontier_prefix, manifest))
        return False

    def download_frontier_manifest(self, frontier_prefix: str):
        fn = getattr(self._backend, "download_frontier_manifest", None)
        if callable(fn):
            return fn(frontier_prefix)
        return None

    def flush(self) -> None:
        fn = getattr(self._backend, "flush", None)
        if callable(fn):
            fn()

    def pack_kv_data(  # type: ignore[override]
        self,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        input_tokens: torch.Tensor,
        roi: torch.Tensor,
    ) -> bytes:
        return self._backend.pack_kv_data(k_cache, v_cache, input_tokens, roi)

    def unpack_kv_data(  # type: ignore[override]
        self, data: bytes
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        return self._backend.unpack_kv_data(data)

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

    def extract_payload_info(self, data: bytes) -> dict:
        return self._backend.extract_payload_info(data)

    def delete(self, file_path: str) -> bool:  # type: ignore[override]
        del_fn = getattr(self._backend, "delete", None)
        ok = bool(del_fn(file_path)) if callable(del_fn) else False
        self._cache.delete(file_path)
        return ok
