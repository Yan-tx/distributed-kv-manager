from __future__ import annotations

import threading
from collections import OrderedDict
from typing import Optional, Tuple

import torch

from distributed_kv_manager.storage.base import AbstractStorage


class V1HashDRAMCache:
    """Hash 级别的 DRAM 缓存。

    - key 为完整 file_path，例如 "<hash>/model.layers.N.self_attn.attn.safetensors"
    - LRU 单位为 hash 目录：淘汰时一次性驱逐该 hash 下的所有 file_path
    """

    def __init__(self, capacity_bytes: int) -> None:
        self._capacity = max(int(capacity_bytes), 1)
        # OrderedDict: hash_id -> { file_path: bytes }
        self._groups: "OrderedDict[str, dict[str, bytes]]" = OrderedDict()
        self._size: int = 0
        self._lock = threading.RLock()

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
                return None
            data = group.get(file_path)
            if data is not None:
                # 按 hash 组 LRU
                self._groups.move_to_end(hid)
            return data

    def put(self, file_path: str, data: bytes) -> None:
        if data is None:
            return
        hid = self._hash_id(file_path)
        size = len(data)
        with self._lock:
            group = self._groups.get(hid)
            if group is None:
                group = {}
                self._groups[hid] = group
            old = group.get(file_path)
            if old is not None:
                self._size -= len(old)
            group[file_path] = data
            self._groups.move_to_end(hid)
            self._size += size
            self._evict_if_needed()

    def _evict_if_needed(self) -> None:
        while self._size > self._capacity and self._groups:
            # 按 hash 组淘汰
            hid, files = self._groups.popitem(last=False)
            for _, data in files.items():
                self._size -= len(data)

    def delete(self, file_path: str) -> bool:
        hid = self._hash_id(file_path)
        with self._lock:
            group = self._groups.get(hid)
            if not group:
                return False
            data = group.pop(file_path, None)
            if data is not None:
                self._size -= len(data)
            if not group:
                self._groups.pop(hid, None)
            return data is not None


class V1HashCachedStorage(AbstractStorage):
    """基于 hash 目录的 DRAM 缓存封装，仅用于 v1 per-layer safetensors。

    upload/download 都会经过 hash 级 DRAM 缓存：
    - upload 成功后，将该 file_path 对应的 bytes 写入缓存；
    - download 先查缓存，miss 再访问后端并写入缓存。
    """

    def __init__(self, backend: AbstractStorage, capacity_bytes: int) -> None:
        self._backend = backend
        self._cache = V1HashDRAMCache(capacity_bytes)

    # ----- 基本 IO -----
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

    def download(self, file_path: str) -> Optional[bytes]:  # type: ignore[override]
        data = self._cache.get(file_path)
        if data is not None:
            return data
        data = self._backend.download(file_path)
        if data is not None:
            self._cache.put(file_path, data)
        return data

    def exists(self, file_path: str) -> bool:  # type: ignore[override]
        return self._backend.exists(file_path)

    def get_record_info(self, file_path: str) -> Optional[tuple[int, int]]:
        info_fn = getattr(self._backend, "get_record_info", None)
        if not callable(info_fn):
            return None
        return info_fn(file_path)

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
                    self._cache.put(path, data)
                results[idx] = data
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
                self._cache.put(path, data)
            outs[idx] = data
        return outs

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
