"""
v1 分层 safetensors 的追加写存储。

支持两种布局：
- per_hash：每个 hash 目录一个追加日志文件；
- per_layer：每个 layer 一个追加日志文件（全局）。
"""

from __future__ import annotations

import logging
import os
import struct
import threading
import zlib
import time
import hashlib
from concurrent.futures import ThreadPoolExecutor
from collections import deque
from dataclasses import dataclass
from collections import OrderedDict
from typing import Optional, Tuple, Dict

import torch

from distributed_kv_manager.storage.base import AbstractStorage
from distributed_kv_manager.storage.v0.layout import (
    pack_kv_local_v0,
    unpack_kv_local_v0,
)

logger = logging.getLogger("AppendLogStorage")


@dataclass
class _RecordInfo:
    offset: int
    size: int
    crc32: int


@dataclass
class _AppendRecord:
    file_path: str
    path_bytes: bytes
    data: bytes
    crc32: int


class _FileState:
    def __init__(self, path: str) -> None:
        self.path = path
        self.lock = threading.Lock()
        self.index: Dict[str, _RecordInfo] = {}
        self.dedupe: Dict[bytes, _RecordInfo] = {}
        self.index_loaded = False
        self.handle = open(path, "a+b")

    def close(self) -> None:
        try:
            self.handle.close()
        except Exception:
            pass


class RadixAppendStorage(AbstractStorage):
    """追加日志存储：按 hash 或按 layer 合并文件以减少 IOPS。"""

    MAGIC = b"APND"
    VERSION = 1
    HEADER_STRUCT = struct.Struct("<4sIIQI")
    HEADER_SIZE = HEADER_STRUCT.size
    ALIAS_MAGIC = b"AREF"
    ALIAS_STRUCT = struct.Struct("<4sQII")
    ALIAS_SIZE = ALIAS_STRUCT.size
    DATA_FILENAME = "__append__.kvlog"

    def __init__(
        self,
        base_dir: str = "/tmp/kvcache",
        max_open_files: int = 64,
        validate_crc: bool = False,
        fsync_writes: bool = False,
        flush_writes: bool = True,
        async_writes: bool = False,
        batch_max_bytes: int = 4 * 1024 * 1024,
        batch_max_records: int = 256,
        batch_max_delay_ms: int = 5,
        layout: str = "per_layer",
        enable_dedupe: bool = False,
    ) -> None:
        self.base_dir = base_dir
        self.is_append_storage = True
        self._max_open_files = max_open_files
        self._validate_crc = validate_crc
        self._fsync_writes = fsync_writes
        self._flush_writes = bool(flush_writes)
        self._async_writes = bool(async_writes)
        self._batch_max_bytes = int(batch_max_bytes)
        self._batch_max_records = int(batch_max_records)
        self._batch_max_delay_ms = int(batch_max_delay_ms)
        self._layout = str(layout or "per_layer").lower()
        self._offset_coalesce_max_gap_bytes = self._read_int_env(
            "DKV_APPEND_OFFSET_COALESCE_MAX_GAP_BYTES", 1024 * 1024
        )
        self._offset_coalesce_max_extra_bytes = self._read_int_env(
            "DKV_APPEND_OFFSET_COALESCE_MAX_EXTRA_BYTES", 1024 * 1024
        )
        self._offset_read_workers = max(
            1, self._read_int_env("DKV_APPEND_OFFSET_READ_WORKERS", 8)
        )
        self._read_executor: Optional[ThreadPoolExecutor] = (
            ThreadPoolExecutor(max_workers=self._offset_read_workers)
            if self._offset_read_workers > 1
            else None
        )
        if self._layout not in ("per_hash", "per_layer"):
            logger.warning("未知的 layout=%s，回退到 per_layer", self._layout)
            self._layout = "per_layer"
        # Optional append dedupe (only effective in per_layer layout):
        # when payload bytes already exist in a layer log, append a compact
        # alias record instead of writing the full payload again.
        self._enable_dedupe = bool(enable_dedupe) and self._layout == "per_layer"
        self._states: "OrderedDict[str, _FileState]" = OrderedDict()
        self._states_lock = threading.Lock()
        self._queue: deque[_AppendRecord] = deque()
        self._queue_cv = threading.Condition()
        self._stop_writer = False
        self._pending_async_records = 0
        self._writer_thread: Optional[threading.Thread] = None
        if self._async_writes:
            self._writer_thread = threading.Thread(
                target=self._writer_loop, name="radix-append-writer", daemon=True
            )
            self._writer_thread.start()

    @staticmethod
    def _read_int_env(name: str, default: int) -> int:
        raw = os.getenv(name)
        if raw is None or raw == "":
            return int(default)
        try:
            return int(raw)
        except Exception:
            return int(default)

    @staticmethod
    def _extract_layer_index(file_path: str) -> Optional[int]:
        """从路径中解析 layer 索引，兼容 model.layers.N 与 layer.N 两种模式。"""
        for marker in ("model.layers.", "layer."):
            idx = file_path.find(marker)
            if idx == -1:
                continue
            start = idx + len(marker)
            end = start
            length = len(file_path)
            while end < length and file_path[end].isdigit():
                end += 1
            if end == start:
                continue
            try:
                return int(file_path[start:end])
            except Exception:
                return None
        return None

    def _get_data_file(self, file_path: str) -> str:
        """根据布局返回日志文件路径。"""
        if self._layout == "per_hash":
            rel_dir = os.path.dirname(file_path)
            data_dir = os.path.join(self.base_dir, rel_dir) if rel_dir else self.base_dir
            return os.path.join(data_dir, self.DATA_FILENAME)
        # per_layer: 全局每层一个日志文件
        layer_idx = self._extract_layer_index(file_path)
        if layer_idx is None:
            layer_idx = 0
        return os.path.join(self.base_dir, f"layer.{layer_idx}.kvlog")

    def _get_state(self, data_file: str, create: bool) -> Optional[_FileState]:
        if not create and not os.path.exists(data_file):
            return None
        with self._states_lock:
            state = self._states.get(data_file)
            if state is not None:
                self._states.move_to_end(data_file)
                return state
            os.makedirs(os.path.dirname(data_file), exist_ok=True)
            state = _FileState(data_file)
            self._states[data_file] = state
            if len(self._states) > self._max_open_files:
                _, old_state = self._states.popitem(last=False)
                old_state.close()
            return state

    @staticmethod
    def _digest_bytes(data: bytes) -> bytes:
        # 16B digest keeps map compact while collision risk remains negligible.
        return hashlib.blake2b(data, digest_size=16).digest()

    def _write_alias_record_locked(
        self,
        state: _FileState,
        file_path: str,
        path_bytes: bytes,
        target: _RecordInfo,
    ) -> None:
        payload = self.ALIAS_STRUCT.pack(
            self.ALIAS_MAGIC,
            int(target.offset),
            int(target.size),
            int(target.crc32),
        )
        header = self.HEADER_STRUCT.pack(
            self.MAGIC,
            self.VERSION,
            len(path_bytes),
            len(payload),
            0,
        )
        state.handle.write(header)
        state.handle.write(path_bytes)
        state.handle.write(payload)
        state.index[file_path] = _RecordInfo(
            offset=int(target.offset),
            size=int(target.size),
            crc32=int(target.crc32),
        )

    def _write_data_record_locked(
        self,
        state: _FileState,
        file_path: str,
        path_bytes: bytes,
        data: bytes,
        crc32: int,
    ) -> _RecordInfo:
        header = self.HEADER_STRUCT.pack(
            self.MAGIC,
            self.VERSION,
            len(path_bytes),
            len(data),
            crc32,
        )
        record_start = state.handle.tell()
        state.handle.write(header)
        state.handle.write(path_bytes)
        state.handle.write(data)
        data_offset = record_start + self.HEADER_SIZE + len(path_bytes)
        info = _RecordInfo(offset=data_offset, size=len(data), crc32=crc32)
        state.index[file_path] = info
        return info

    def _append_record_locked(self, state: _FileState, rec: _AppendRecord) -> None:
        digest: Optional[bytes] = None
        if self._enable_dedupe and rec.data:
            digest = self._digest_bytes(rec.data)
            existed = state.dedupe.get(digest)
            if existed is not None and int(existed.size) == len(rec.data):
                self._write_alias_record_locked(
                    state,
                    rec.file_path,
                    rec.path_bytes,
                    existed,
                )
                return

        info = self._write_data_record_locked(
            state,
            rec.file_path,
            rec.path_bytes,
            rec.data,
            rec.crc32,
        )
        if digest is not None:
            state.dedupe[digest] = info

    def _ensure_index_loaded(self, state: _FileState) -> None:
        if state.index_loaded:
            return
        with state.lock:
            if state.index_loaded:
                return
            state.index = {}
            try:
                state.handle.seek(0)
                while True:
                    header = state.handle.read(self.HEADER_SIZE)
                    if len(header) < self.HEADER_SIZE:
                        break
                    magic, version, path_len, data_len, crc32 = self.HEADER_STRUCT.unpack(
                        header
                    )
                    if magic != self.MAGIC or version <= 0:
                        break
                    path_bytes = state.handle.read(path_len)
                    if len(path_bytes) < path_len:
                        break
                    data_offset = state.handle.tell()
                    try:
                        key = path_bytes.decode("utf-8")
                    except UnicodeDecodeError:
                        break
                    # Compact alias record: payload points to existing bytes.
                    if data_len == self.ALIAS_SIZE:
                        payload = state.handle.read(data_len)
                        if len(payload) < data_len:
                            break
                        try:
                            amagic, target_off, target_size, target_crc = (
                                self.ALIAS_STRUCT.unpack(payload)
                            )
                        except Exception:
                            amagic = b""
                            target_off = 0
                            target_size = 0
                            target_crc = 0
                        if amagic == self.ALIAS_MAGIC:
                            state.index[key] = _RecordInfo(
                                offset=int(target_off),
                                size=int(target_size),
                                crc32=int(target_crc),
                            )
                            continue
                        # Fall back to treating payload as real data.
                        state.index[key] = _RecordInfo(
                            offset=data_offset,
                            size=data_len,
                            crc32=crc32,
                        )
                        continue

                    state.handle.seek(data_len, os.SEEK_CUR)
                    if state.handle.tell() < data_offset + data_len:
                        break
                    info = _RecordInfo(
                        offset=data_offset,
                        size=data_len,
                        crc32=crc32,
                    )
                    state.index[key] = info
            except Exception as exc:
                logger.error("Failed to load append index for %s: %s", state.path, exc)
            state.index_loaded = True

    def upload(self, file_path: str, data: bytes) -> bool:
        try:
            path_bytes = file_path.encode("utf-8")
            crc32 = zlib.crc32(data) & 0xFFFFFFFF
            if self._async_writes:
                record = _AppendRecord(
                    file_path=file_path,
                    path_bytes=path_bytes,
                    data=data,
                    crc32=crc32,
                )
                with self._queue_cv:
                    self._queue.append(record)
                    self._pending_async_records += 1
                    self._queue_cv.notify()
                return True
            _ = self._write_record_sync(file_path, path_bytes, data, crc32)
            return True
        except Exception as exc:
            logger.error("Append upload failed for %s: %s", file_path, exc)
            return False

    def upload_with_info(
        self, file_path: str, data: bytes
    ) -> Optional[tuple[int, int]]:
        try:
            path_bytes = file_path.encode("utf-8")
            crc32 = zlib.crc32(data) & 0xFFFFFFFF
            if self._async_writes:
                return None
            offset = self._write_record_sync(file_path, path_bytes, data, crc32)
            return (offset, len(data))
        except Exception as exc:
            logger.error("Append upload_with_info failed for %s: %s", file_path, exc)
            return None
    def upload_batch(self, records: list[tuple[str, bytes]]) -> list[bool]:
        if not records:
            return []
        if self._async_writes:
            results: list[bool] = []
            with self._queue_cv:
                for file_path, data in records:
                    try:
                        record = _AppendRecord(
                            file_path=file_path,
                            path_bytes=file_path.encode("utf-8"),
                            data=data,
                            crc32=zlib.crc32(data) & 0xFFFFFFFF,
                        )
                        self._queue.append(record)
                        self._pending_async_records += 1
                        results.append(True)
                    except Exception:
                        results.append(False)
                self._queue_cv.notify()
            return results

        grouped: dict[str, list[tuple[int, _AppendRecord]]] = {}
        results = [False] * len(records)
        for idx, (file_path, data) in enumerate(records):
            try:
                rec = _AppendRecord(
                    file_path=file_path,
                    path_bytes=file_path.encode("utf-8"),
                    data=data,
                    crc32=zlib.crc32(data) & 0xFFFFFFFF,
                )
            except Exception:
                continue
            data_file = self._get_data_file(file_path)
            grouped.setdefault(data_file, []).append((idx, rec))

        for data_file, recs in grouped.items():
            state = self._get_state(data_file, create=True)
            if state is None:
                continue
            try:
                with state.lock:
                    state.handle.seek(0, os.SEEK_END)
                    for idx, rec in recs:
                        self._append_record_locked(state, rec)
                        results[idx] = True
                    if self._flush_writes or self._fsync_writes:
                        state.handle.flush()
                    if self._fsync_writes:
                        os.fsync(state.handle.fileno())
            except Exception as exc:
                logger.error("Append batch upload failed for %s: %s", data_file, exc)
        return results

    def _write_record_sync(
        self, file_path: str, path_bytes: bytes, data: bytes, crc32: int
    ) -> int:
        prof = os.getenv("DKV_RADIX_PROFILE", "0") == "1"
        prof_start = time.perf_counter() if prof else 0.0
        data_file = self._get_data_file(file_path)
        state = self._get_state(data_file, create=True)
        if state is None:
            raise RuntimeError("append state unavailable")
        with state.lock:
            state.handle.seek(0, os.SEEK_END)
            rec = _AppendRecord(
                file_path=file_path,
                path_bytes=path_bytes,
                data=data,
                crc32=crc32,
            )
            self._append_record_locked(state, rec)
            info = state.index.get(file_path)
            if self._flush_writes or self._fsync_writes:
                state.handle.flush()
            if self._fsync_writes:
                os.fsync(state.handle.fileno())
        if prof:
            elapsed_ms = (time.perf_counter() - prof_start) * 1000.0
            logger.info(
                "[radix_profile] append_upload file=%s bytes=%d elapsed=%.2fms",
                os.path.basename(data_file),
                len(data),
                elapsed_ms,
            )
        if info is None:
            raise RuntimeError("append record info missing")
        return int(info.offset)

    def _flush_async_writes_for_read(self) -> None:
        if self._async_writes:
            self.flush()

    def get_record_info(self, file_path: str) -> Optional[tuple[int, int]]:
        self._flush_async_writes_for_read()
        data_file = self._get_data_file(file_path)
        state = self._get_state(data_file, create=False)
        if state is None:
            return None
        self._ensure_index_loaded(state)
        info = state.index.get(file_path)
        if info is None:
            return None
        return (info.offset, info.size)

    def download_by_offset(
        self, file_path: str, offset: int, size: int
    ) -> Optional[bytes]:
        self._flush_async_writes_for_read()
        data_file = self._get_data_file(file_path)
        state = self._get_state(data_file, create=False)
        if state is None:
            return None
        if size <= 0:
            return None
        with state.lock:
            try:
                state.handle.seek(int(offset))
                data = state.handle.read(int(size))
            except Exception:
                return None
        if len(data) != int(size):
            return None
        if self._validate_crc:
            pass
        return data

    def _coalesce_offset_items(
        self, items: list[tuple[int, int, int]]
    ) -> list[list[tuple[int, int, int]]]:
        if not items:
            return []
        max_gap = max(0, int(self._offset_coalesce_max_gap_bytes))
        max_extra = max(0, int(self._offset_coalesce_max_extra_bytes))
        groups: list[list[tuple[int, int, int]]] = []
        current: list[tuple[int, int, int]] = []
        start = 0
        end = 0
        payload = 0

        for idx, offset, size in items:
            item_start = int(offset)
            item_end = item_start + int(size)
            if not current:
                current = [(idx, item_start, int(size))]
                start = item_start
                end = item_end
                payload = int(size)
                continue

            gap = max(0, item_start - end)
            next_end = max(end, item_end)
            next_payload = payload + int(size)
            next_extra = (next_end - start) - next_payload
            if gap <= max_gap and next_extra <= max_extra:
                current.append((idx, item_start, int(size)))
                end = next_end
                payload = next_payload
                continue

            groups.append(current)
            current = [(idx, item_start, int(size))]
            start = item_start
            end = item_end
            payload = int(size)

        if current:
            groups.append(current)
        return groups

    def _read_offset_items(
        self,
        data_file: str,
        items: list[tuple[int, int, int]],
    ) -> list[tuple[int, bytes]]:
        state = self._get_state(data_file, create=False)
        if state is None:
            return []
        out: list[tuple[int, bytes]] = []
        items.sort(key=lambda x: x[1])
        with state.lock:
            for group in self._coalesce_offset_items(items):
                group_start = group[0][1]
                group_end = max(offset + size for _idx, offset, size in group)
                span = group_end - group_start
                try:
                    state.handle.seek(group_start)
                    block = state.handle.read(span)
                except Exception:
                    continue
                if len(block) != span:
                    continue
                for idx, offset, size in group:
                    begin = offset - group_start
                    end = begin + size
                    data = block[begin:end]
                    if len(data) != size:
                        continue
                    out.append((idx, data))
        return out

    def download_by_offset_batch(
        self, specs: list[tuple[str, int, int]]
    ) -> list[Optional[bytes]]:
        if not specs:
            return []
        self._flush_async_writes_for_read()
        results: list[Optional[bytes]] = [None] * len(specs)
        grouped: dict[str, list[tuple[int, int, int]]] = {}
        for idx, (file_path, offset, size) in enumerate(specs):
            if size <= 0:
                continue
            data_file = self._get_data_file(file_path)
            grouped.setdefault(data_file, []).append((idx, int(offset), int(size)))

        if self._read_executor is not None and len(grouped) > 1:
            futures = [
                self._read_executor.submit(self._read_offset_items, data_file, items)
                for data_file, items in grouped.items()
            ]
            for future in futures:
                try:
                    pairs = future.result()
                except Exception:
                    pairs = []
                for idx, data in pairs:
                    results[idx] = data
            return results

        for data_file, items in grouped.items():
            for idx, data in self._read_offset_items(data_file, items):
                results[idx] = data
        return results

    def _writer_loop(self) -> None:
        while True:
            batch: list[_AppendRecord] = []
            total_bytes = 0
            with self._queue_cv:
                while not self._queue and not self._stop_writer:
                    self._queue_cv.wait()
                if self._stop_writer and not self._queue:
                    break
                start = time.perf_counter()
                while self._queue:
                    rec = self._queue.popleft()
                    batch.append(rec)
                    total_bytes += (
                        self.HEADER_SIZE + len(rec.path_bytes) + len(rec.data)
                    )
                    if (
                        len(batch) >= self._batch_max_records
                        or total_bytes >= self._batch_max_bytes
                    ):
                        break
                    elapsed_ms = (time.perf_counter() - start) * 1000.0
                    if elapsed_ms >= self._batch_max_delay_ms:
                        break
                    if not self._queue:
                        remaining = (
                            self._batch_max_delay_ms / 1000.0
                            - (time.perf_counter() - start)
                        )
                        if remaining <= 0:
                            break
                        self._queue_cv.wait(timeout=remaining)
            if not batch:
                continue
            # group by data_file to reduce seek/flush
            grouped: dict[str, list[_AppendRecord]] = {}
            for rec in batch:
                data_file = self._get_data_file(rec.file_path)
                grouped.setdefault(data_file, []).append(rec)
            for data_file, records in grouped.items():
                try:
                    state = self._get_state(data_file, create=True)
                    if state is None:
                        continue
                    with state.lock:
                        state.handle.seek(0, os.SEEK_END)
                        for rec in records:
                            self._append_record_locked(state, rec)
                        if self._flush_writes or self._fsync_writes:
                            state.handle.flush()
                        if self._fsync_writes:
                            os.fsync(state.handle.fileno())
                except Exception as exc:
                    logger.error("Append batch write failed for %s: %s", data_file, exc)
            with self._queue_cv:
                self._pending_async_records = max(
                    0, self._pending_async_records - len(batch)
                )
                self._queue_cv.notify_all()

    def download(self, file_path: str) -> Optional[bytes]:
        self._flush_async_writes_for_read()
        data_file = self._get_data_file(file_path)
        state = self._get_state(data_file, create=False)
        if state is None:
            return None
        self._ensure_index_loaded(state)
        info = state.index.get(file_path)
        if info is None:
            return None
        if info.size == 0:
            return None
        with state.lock:
            try:
                state.handle.seek(info.offset)
                data = state.handle.read(info.size)
            except Exception:
                return None
        if len(data) != info.size:
            return None
        if self._validate_crc:
            if (zlib.crc32(data) & 0xFFFFFFFF) != info.crc32:
                logger.warning("CRC mismatch for %s", file_path)
                return None
        return data

    def download_batch(self, file_paths: list[str]) -> list[Optional[bytes]]:
        if not file_paths:
            return []
        self._flush_async_writes_for_read()
        results: list[Optional[bytes]] = [None] * len(file_paths)
        grouped: dict[str, list[tuple[int, str]]] = {}
        for idx, file_path in enumerate(file_paths):
            data_file = self._get_data_file(file_path)
            grouped.setdefault(data_file, []).append((idx, file_path))

        for data_file, items in grouped.items():
            state = self._get_state(data_file, create=False)
            if state is None:
                continue
            self._ensure_index_loaded(state)
            with state.lock:
                for idx, file_path in items:
                    info = state.index.get(file_path)
                    if info is None or info.size <= 0:
                        continue
                    try:
                        state.handle.seek(info.offset)
                        data = state.handle.read(info.size)
                    except Exception:
                        continue
                    if len(data) != info.size:
                        continue
                    if self._validate_crc:
                        if (zlib.crc32(data) & 0xFFFFFFFF) != info.crc32:
                            continue
                    results[idx] = data
        return results

    def exists(self, file_path: str) -> bool:
        self._flush_async_writes_for_read()
        data_file = self._get_data_file(file_path)
        state = self._get_state(data_file, create=False)
        if state is None:
            return False
        self._ensure_index_loaded(state)
        info = state.index.get(file_path)
        return info is not None and info.size != 0

    def flush(self) -> None:
        if self._async_writes:
            deadline = time.time() + 30.0
            with self._queue_cv:
                self._queue_cv.notify_all()
                while self._pending_async_records > 0:
                    remaining = deadline - time.time()
                    if remaining <= 0:
                        break
                    self._queue_cv.wait(timeout=min(0.05, remaining))
        with self._states_lock:
            states = list(self._states.values())
        for state in states:
            with state.lock:
                try:
                    state.handle.flush()
                    if self._fsync_writes:
                        os.fsync(state.handle.fileno())
                except Exception:
                    pass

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

    def close(self) -> None:
        if self._read_executor is not None:
            try:
                self._read_executor.shutdown(wait=True)
            except Exception:
                pass
            self._read_executor = None
        if self._async_writes and self._writer_thread is not None:
            with self._queue_cv:
                self._stop_writer = True
                self._queue_cv.notify_all()
            try:
                self._writer_thread.join(timeout=5.0)
            except Exception:
                pass
        with self._states_lock:
            states = list(self._states.values())
            self._states.clear()
        for state in states:
            state.close()

    def delete(self, file_path: str) -> bool:
        data_file = self._get_data_file(file_path)
        state = self._get_state(data_file, create=False)
        if state is None:
            return False
        try:
            path_bytes = file_path.encode("utf-8")
            header = self.HEADER_STRUCT.pack(
                self.MAGIC,
                self.VERSION,
                len(path_bytes),
                0,
                0,
            )
            with state.lock:
                state.handle.seek(0, os.SEEK_END)
                record_start = state.handle.tell()
                state.handle.write(header)
                state.handle.write(path_bytes)
                if self._flush_writes or self._fsync_writes:
                    state.handle.flush()
                if self._fsync_writes:
                    os.fsync(state.handle.fileno())
                tombstone_offset = record_start + self.HEADER_SIZE + len(path_bytes)
                state.index[file_path] = _RecordInfo(
                    offset=tombstone_offset,
                    size=0,
                    crc32=0,
                )
            return True
        except Exception as exc:
            logger.error("Append delete failed for %s: %s", file_path, exc)
            return False
