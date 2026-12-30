from __future__ import annotations

import logging
import os
import threading
from collections import OrderedDict
from contextlib import contextmanager, nullcontext
from typing import Optional, Tuple

import torch

from distributed_kv_manager.storage.base import AbstractStorage
from distributed_kv_manager.storage.v1.layer_read import LayerRead

logger = logging.getLogger(__name__)


class V1HashDRAMCache:
    """Hash 级别的 DRAM 缓存。

    - key 为完整 file_path，例如 "<hash>/model.layers.N.self_attn.attn.safetensors"
    - LRU 单位为 hash 目录：淘汰时一次性驱逐该 hash 下的所有 file_path
    """

    def __init__(
        self,
        capacity_bytes: int,
        admission_policy: str = "always",
        max_group_fraction: float = 1.0,
    ) -> None:
        self._capacity = max(int(capacity_bytes), 0)
        self._admission_policy = self._normalize_policy(admission_policy)
        try:
            self._max_group_fraction = max(0.0, min(float(max_group_fraction), 1.0))
        except Exception:
            self._max_group_fraction = 1.0
        # OrderedDict: hash_id -> { file_path: bytes }
        self._groups: "OrderedDict[str, dict[str, bytes]]" = OrderedDict()
        self._group_sizes: dict[str, int] = {}
        self._size: int = 0
        self._lock = threading.RLock()
        self._stats: dict[str, int] = {
            "hits": 0,
            "misses": 0,
            "hit_bytes": 0,
            "admit_attempts": 0,
            "admitted": 0,
            "admitted_bytes": 0,
            "write_bypass": 0,
            "scan_bypass": 0,
            "oversize_bypass": 0,
            "evicted_groups": 0,
            "evicted_bytes": 0,
        }

    @staticmethod
    def _normalize_policy(value: str) -> str:
        normalized = str(value or "always").strip().lower().replace("-", "_")
        aliases = {
            "none": "always",
            "default": "always",
            "write_through": "always",
            "read": "read_only",
            "read_only": "read_only",
            "no_upload": "read_only",
            "no_write": "read_only",
            "scan": "scan_protect",
            "scan_protect": "scan_protect",
            "read_only_scan": "read_only_scan_protect",
            "read_only_scan_protect": "read_only_scan_protect",
        }
        return aliases.get(normalized, "always")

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
            if not group:
                self._stats["misses"] += 1
                return None
            data = group.get(file_path)
            if data is not None:
                # 按 hash 组 LRU
                self._groups.move_to_end(hid)
                self._stats["hits"] += 1
                self._stats["hit_bytes"] += len(data)
            else:
                self._stats["misses"] += 1
            return data

    def note_streamed(self, count: int) -> None:
        with self._lock:
            self._stats["streamed"] = self._stats.get("streamed", 0) + count

    def put(self, file_path: str, data: bytes, *, source: str = "read") -> bool:
        if data is None:
            return False
        hid = self._hash_id(file_path)
        size = len(data)
        with self._lock:
            self._stats["admit_attempts"] += 1
            if self._capacity <= 0:
                self._stats["oversize_bypass"] += 1
                return False
            group = self._groups.get(hid)
            old = group.get(file_path) if group is not None else None
            if (
                source == "write"
                and old is None
                and self._admission_policy in (
                    "read_only",
                    "read_only_scan_protect",
                )
            ):
                self._stats["write_bypass"] += 1
                return False
            old_size = len(old) if old is not None else 0
            current_group_size = self._group_sizes.get(hid, 0)
            new_group_size = current_group_size - old_size + size
            max_group_bytes = int(self._capacity * self._max_group_fraction)
            if max_group_bytes <= 0:
                max_group_bytes = self._capacity
            if size > self._capacity or new_group_size > max_group_bytes:
                self._evict_group_locked(hid)
                self._stats["oversize_bypass"] += 1
                return False
            if (
                group is None
                and self._admission_policy in (
                    "scan_protect",
                    "read_only_scan_protect",
                )
                and self._size > 0
                and self._size + new_group_size > self._capacity
            ):
                self._stats["scan_bypass"] += 1
                return False
            if group is None:
                group = {}
                self._groups[hid] = group
            if old is not None:
                self._size -= len(old)
            group[file_path] = data
            self._group_sizes[hid] = new_group_size
            self._groups.move_to_end(hid)
            self._size += size
            self._stats["admitted"] += 1
            self._stats["admitted_bytes"] += size
            self._evict_if_needed()
            return True

    def _evict_if_needed(self) -> None:
        while self._size > self._capacity and self._groups:
            # 按 hash 组淘汰
            hid, _files = next(iter(self._groups.items()))
            self._evict_group_locked(hid)

    def _evict_group_locked(self, hid: str) -> None:
        files = self._groups.pop(hid, None)
        group_size = self._group_sizes.pop(hid, 0)
        if not files:
            return
        if group_size <= 0:
            group_size = sum(len(data) for data in files.values())
        self._size = max(0, self._size - group_size)
        self._stats["evicted_groups"] += 1
        self._stats["evicted_bytes"] += group_size

    def delete(self, file_path: str) -> bool:
        hid = self._hash_id(file_path)
        with self._lock:
            group = self._groups.get(hid)
            if not group:
                return False
            data = group.pop(file_path, None)
            if data is not None:
                size = len(data)
                self._size -= size
                self._group_sizes[hid] = max(
                    0, self._group_sizes.get(hid, 0) - size
                )
            if not group:
                self._groups.pop(hid, None)
                self._group_sizes.pop(hid, None)
            return data is not None

    def stats(self) -> dict[str, int | str]:
        with self._lock:
            out: dict[str, int | str] = dict(self._stats)
            out.update(
                {
                    "capacity_bytes": self._capacity,
                    "size_bytes": self._size,
                    "groups": len(self._groups),
                    "admission_policy": self._admission_policy,
                }
            )
            return out


class _RecentReads:
    """Bound the second-touch window by bytes read and by entry count."""

    def __init__(self, capacity: int) -> None:
        self._limit = capacity
        self._position = 0
        self._seen: OrderedDict[str, int] = OrderedDict()
        self._lock = threading.Lock()

    def repeated(self, targets: list[LayerRead]) -> bool:
        return any(self.touch(targets))

    def touch(self, targets: list[LayerRead]) -> list[bool]:
        # One entry per file path (including the layer), not one per hash.
        # Repeated reads of a small working set can use ordinary admission.
        with self._lock:
            hot = []
            for t in targets:
                previous = self._seen.pop(t.path, None)
                hot.append(previous is not None and self._position - previous < self._limit)
                self._position += t.size
                self._seen[t.path] = self._position
                while self._seen and (
                    len(self._seen) > 8192
                    or self._position - next(iter(self._seen.values())) >= self._limit
                ):
                    self._seen.popitem(last=False)
            return hot


class V1HashCachedStorage(AbstractStorage):
    """基于 hash 目录的 DRAM 缓存封装，仅用于 v1 per-layer safetensors。

    upload/download 都会经过 hash 级 DRAM 缓存：
    - upload 成功后，将该 file_path 对应的 bytes 写入缓存；
    - download 先查缓存，miss 再访问后端并写入缓存。
    """

    def __init__(
        self,
        backend: AbstractStorage,
        capacity_bytes: int,
        admission_policy: str | None = None,
        max_group_fraction: float | None = None,
        admit_repeat_reads: bool = False,
        admit_per_record: bool = False,
        shared_cache=None,
        shared_windows=False,
    ) -> None:
        self._admit_per_record = admit_per_record is True
        self._recent_reads = (
            _RecentReads(capacity_bytes)
            if admit_repeat_reads is True and capacity_bytes > 0 else None
        )
        self._backend = backend
        if admission_policy is None:
            admission_policy = os.getenv("DKV_V1_DRAM_CACHE_ADMISSION", "always")
        if max_group_fraction is None:
            try:
                max_group_fraction = float(
                    os.getenv("DKV_V1_DRAM_CACHE_MAX_GROUP_FRACTION", "1.0")
                )
            except Exception:
                max_group_fraction = 1.0
        if shared_cache is not None and shared_cache.capacity != capacity_bytes:
            raise ValueError("shared cache capacity mismatch")
        self._staged = threading.local()
        self._shared = shared_cache
        self._shared_windows = shared_windows is True and shared_cache is not None
        self._helpers = getattr(getattr(backend, "_remote", None), "_read_pool", None)
        self._cache = shared_cache if shared_cache is not None else V1HashDRAMCache(
            capacity_bytes,
            admission_policy=admission_policy,
            max_group_fraction=max_group_fraction,
        )
        try:
            self._log_every = max(
                0, int(os.getenv("DKV_V1_DRAM_CACHE_LOG_EVERY", "0"))
            )
        except Exception:
            self._log_every = 0
        self._ops_since_log = 0

    def _maybe_log_cache_stats(self, op: str) -> None:
        if self._log_every <= 0:
            return
        self._ops_since_log += 1
        if self._ops_since_log < self._log_every:
            return
        self._ops_since_log = 0
        stats = self.cache_stats()
        hits = int(stats.get("hits", 0))
        misses = int(stats.get("misses", 0))
        total = hits + misses
        hit_rate = (hits / total) if total else 0.0
        message = (
            "[dkv_dram_cache] op=%s hits=%d misses=%d hit_rate=%.6f "
            "size_bytes=%s capacity_bytes=%s groups=%s admitted=%s "
            "admitted_bytes=%s write_bypass=%s scan_bypass=%s "
            "oversize_bypass=%s evicted_groups=%s evicted_bytes=%s "
            "policy=%s"
            % (
                op,
                hits,
                misses,
                hit_rate,
                stats.get("size_bytes"),
                stats.get("capacity_bytes"),
                stats.get("groups"),
                stats.get("admitted"),
                stats.get("admitted_bytes"),
                stats.get("write_bypass"),
                stats.get("scan_bypass"),
                stats.get("oversize_bypass"),
                stats.get("evicted_groups"),
                stats.get("evicted_bytes"),
                stats.get("admission_policy"),
            )
        )
        logger.info(message)
        print(message, flush=True)

    def request_trace(self, reqs: object):
        fn = getattr(self._backend, "request_trace", None)
        if callable(fn):
            return fn(reqs)
        return nullcontext()

    # ----- 基本 IO -----
    def upload(self, file_path: str, data: bytes) -> bool:  # type: ignore[override]
        ok = self._backend.upload(file_path, data)
        if ok:
            self._cache.put(file_path, data, source="write")
            self._maybe_log_cache_stats("upload")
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
            self._cache.put(file_path, data, source="write")
            self._maybe_log_cache_stats("upload_with_info")
        return info

    def download(self, file_path: str) -> Optional[bytes]:  # type: ignore[override]
        data = self._cache.get(file_path)
        if data is not None:
            return data
        data = self._backend.download(file_path)
        if data is not None:
            self._cache.put(file_path, data, source="read")
        self._maybe_log_cache_stats("download")
        return data

    def exists(self, file_path: str) -> bool:  # type: ignore[override]
        return self._backend.exists(file_path)

    def get_record_info(self, file_path: str) -> Optional[tuple[int, int]]:
        info_fn = getattr(self._backend, "get_record_info", None)
        if not callable(info_fn):
            return None
        return info_fn(file_path)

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
        data = self._cache.get(file_path)
        if data is not None:
            return data
        download_fn = getattr(self._backend, "download_by_offset", None)
        if not callable(download_fn):
            return None
        data = download_fn(file_path, offset, size)
        if data is not None:
            self._cache.put(file_path, data, source="read")
        self._maybe_log_cache_stats("download_by_offset")
        return data

    def download_by_offset_batch(
        self, specs: list[tuple[str, int, int]]
    ) -> Optional[list[Optional[bytes]]]:
        if not specs:
            return []
        results: list[Optional[bytes]] = [None] * len(specs)
        missing: list[tuple[int, tuple[str, int, int]]] = []
        for idx, (path, offset, size) in enumerate(specs):
            data = self._cache.get(path)
            if data is None:
                missing.append((idx, (path, offset, size)))
                continue
            results[idx] = data
        if missing:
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
                if data is not None:
                    self._cache.put(path, data, source="read")
                results[idx] = data
        self._maybe_log_cache_stats("download_by_offset_batch")
        return results

    def upload_batch(self, items: list[tuple[str, bytes]]) -> Optional[list[bool]]:
        fn = getattr(self._backend, "upload_batch", None)
        if not callable(fn):
            return None
        results = fn(items)
        if results is None or len(results) != len(items):
            return results
        for (path, data), ok in zip(items, results):
            if ok:
                self._cache.put(path, data, source="write")
        self._maybe_log_cache_stats("upload_batch")
        return results

    @contextmanager
    def already_admitted(self, paths):
        previous = getattr(self._staged, "paths", ())
        self._staged.paths = paths
        try:
            yield
        finally:
            self._staged.paths = previous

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
            if info is not None and path not in getattr(self._staged, "paths", ()):
                self._cache.put(path, data, source="write")
        self._maybe_log_cache_stats("upload_batch_with_info")
        return results

    def read_layer_into(self, targets: list[LayerRead]) -> Optional[int]:
        """Keep existing hits. Streaming misses never retain borrowed storage."""
        read = getattr(self._backend, "read_layer_into", None)
        if not callable(read):
            return None
        if self._shared_windows:
            missing = self._shared.read_windows(targets, self._helpers)
        elif self._shared is not None:
            missing = self._shared.read_into(targets)
        else:
            missing = []
            for t in targets:
                data = self._cache.get(t.path)
                if data is None:
                    missing.append(t)
                elif not t.copy_from(data):
                    return None
        if not missing:
            return 0
        if self._admit_per_record and self._recent_reads is not None:
            # Preserve direct preadv even when a window mixes hot and cold
            # records. A failed window must never train the admission filter.
            count = read(missing)
            if count != len(missing):
                return None
            repeated = self._recent_reads.touch(missing)
            for target, hot in zip(missing, repeated, strict=True):
                if hot and self._shared is not None:
                    self._shared.promote(target)
                elif hot:
                    owned = b"".join((target.header, target.key, target.value))
                    self._cache.put(target.path, owned, source="reuse")
            self._cache.note_streamed(count)
            self._maybe_log_cache_stats("read_layer_into")
            return count
        if self._recent_reads is not None and self._recent_reads.repeated(missing):
            # A second touch within a cacheful of misses warrants an owned
            # immutable copy. Never retain views into a borrowed staging slot.
            fetch = getattr(self._backend, "download_batch", None)
            if not callable(fetch):
                return None
            records = fetch([t.path for t in missing])
            if records is None or len(records) != len(missing):
                return None
            for t, data in zip(missing, records):
                if data is None or not t.copy_from(data):
                    return None
            for t, data in zip(missing, records):
                self._cache.put(t.path, data, source="read")
            return len(missing)
        count = read(missing)
        if count is not None:
            self._cache.note_streamed(count)
            self._maybe_log_cache_stats("read_layer_into")
        return count

    def download_batch(self, file_paths: list[str]) -> Optional[list[Optional[bytes]]]:
        fn = getattr(self._backend, "download_batch", None)
        if not callable(fn):
            return None
        if not file_paths:
            return []

        outs: list[Optional[bytes]] = [None] * len(file_paths)
        missing: list[tuple[int, str]] = []
        for idx, path in enumerate(file_paths):
            data = self._cache.get(path)
            if data is not None:
                outs[idx] = data
            else:
                missing.append((idx, path))

        if not missing:
            return outs

        missing_paths = [path for _idx, path in missing]
        fetched = fn(missing_paths)
        if fetched is None or len(fetched) != len(missing_paths):
            return fetched
        for (idx, path), data in zip(missing, fetched):
            if data is not None:
                self._cache.put(path, data, source="read")
            outs[idx] = data
        self._maybe_log_cache_stats("download_batch")
        return outs

    def cache_stats(self) -> dict[str, int | str]:
        return self._cache.stats()

    def close(self) -> None:
        try:
            self._backend.close()
        finally:
            if self._shared is not None:
                self._shared.close()

    def flush_for_publication(self) -> None:
        flush = getattr(self._backend, "flush_for_publication", None)
        if callable(flush):
            flush()
        else:
            self._backend.flush()

    def flush(self) -> None:
        flush_fn = getattr(self._backend, "flush", None)
        if not callable(flush_fn):
            return
        flush_fn()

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
        for p in file_paths:
            try:
                out.append(bool(single_fn(p)))
            except Exception:
                out.append(False)
        return out

    # ----- v0 兼容接口：直接委托给后端 -----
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

    def delete(self, file_path: str) -> bool:  # type: ignore[override]
        del_fn = getattr(self._backend, "delete", None)
        ok = False
        if callable(del_fn):
            ok = bool(del_fn(file_path))
        # 无论后端是否删除成功，都尝试清理缓存，避免返回过期数据
        self._cache.delete(file_path)
        return ok
