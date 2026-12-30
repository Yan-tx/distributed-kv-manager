"""
v1 分层 safetensors 的追加写存储。

支持两种布局：
- per_hash：每个 hash 目录一个追加日志文件；
- per_layer：每个 layer 一个追加日志文件（全局）。
"""

from __future__ import annotations

import ctypes
import errno
import logging
import os
import struct
import threading
import time
import zlib
from collections import OrderedDict, deque
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch

from distributed_kv_manager.storage.base import AbstractStorage
from distributed_kv_manager.storage.v1.layer_read import LayerRead
from distributed_kv_manager.storage.v0.layout import (
    pack_kv_local_v0,
    unpack_kv_local_v0,
)

logger = logging.getLogger("AppendLogStorage")


def _select_payload_crc32(enabled: bool):
    """Use the same IEEE CRC-32 as zlib. Fall back when libdeflate is absent."""
    if enabled:
        try:
            import ctypes

            update = ctypes.CDLL("libdeflate.so.0").libdeflate_crc32
            update.argtypes = (ctypes.c_uint32, ctypes.c_char_p, ctypes.c_size_t)
            update.restype = ctypes.c_uint32

            def checksum(data: bytes) -> int:
                # The caller holds an immutable bytes object until the call returns.
                if type(data) is bytes:
                    return update(0, data, len(data))
                return zlib.crc32(data)

            sample = b"DKV\x00" + bytes(range(256)) * 256
            if checksum(sample) == zlib.crc32(sample):
                return checksum
        except (OSError, AttributeError):
            pass
    return zlib.crc32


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
    completion: Optional[Future[_RecordInfo]] = None


class _FileState:
    def __init__(self, path: str) -> None:
        self.path = path
        self.lock = threading.RLock()
        self.users = 0  # Includes callers waiting for the file lock.
        self.index: Dict[str, _RecordInfo] = {}
        self.dedupe: Dict[tuple[int, int], list[_RecordInfo]] = {}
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
    WRITE_TIMEOUT_SECONDS = 30.0
    DATA_FILENAME = "__append__.kvlog"
    SPLIT_READ_MIN_BYTES = 16 << 20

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
        write_workers: int = 1,
        fast_crc32: bool = False,
        parallel_layer_reads: bool = False,
        layer_read_helpers: int = 0,
    ) -> None:
        self.base_dir = base_dir
        self._payload_crc32 = _select_payload_crc32(fast_crc32 is True)
        self.is_append_storage = True
        if isinstance(write_workers, bool) or not isinstance(write_workers, int) or write_workers < 1:
            raise ValueError("radix_append_write_workers must be a positive integer")
        if max_open_files < 1:
            raise ValueError("max_open_files must be positive")
        self._max_open_files = max_open_files
        self._validate_crc = validate_crc
        self._parallel_layer_reads = parallel_layer_reads is True
        if type(layer_read_helpers) is not int or layer_read_helpers < 0:
            raise ValueError("radix_layer_read_helpers must be a nonnegative integer")
        self.layer_read_helpers = layer_read_helpers if self._parallel_layer_reads else 0
        # A separate bounded pool avoids a nested wait in the layer executor.
        # ThreadPoolExecutor starts workers lazily, only on large file misses.
        self._read_pool = (ThreadPoolExecutor(max_workers=self.layer_read_helpers,
                                              thread_name_prefix="dkv-pread")
                           if self.layer_read_helpers else None)
        self.split_reads = 0
        self._stream_writeback = False
        self._writeback = None
        self._fsync_writes = fsync_writes
        self._flush_writes = bool(flush_writes)
        self._async_writes = bool(async_writes)
        self.asynchronous_append = self._async_writes
        self._batch_max_bytes = int(batch_max_bytes)
        self._batch_max_records = int(batch_max_records)
        self._batch_max_delay_ms = int(batch_max_delay_ms)
        self._layout = str(layout or "per_layer").lower()
        if self._layout not in ("per_hash", "per_layer"):
            logger.warning("未知的 layout=%s，回退到 per_layer", self._layout)
            self._layout = "per_layer"
        # Optional append dedupe (only effective in per_layer layout):
        # when payload bytes already exist in a layer log, append a compact
        # alias record instead of writing the full payload again.
        self._enable_dedupe = bool(enable_dedupe) and self._layout == "per_layer"
        self._states: "OrderedDict[str, _FileState]" = OrderedDict()
        self._states_cv = threading.Condition()
        self._closed = False
        # Each log has exactly one FIFO consumer. A shared lock makes submission
        # of a mixed batch atomic with respect to other producers and close().
        self.write_workers = write_workers if self._async_writes else 0
        queue_lock = threading.Lock()
        self._queue_cv = threading.Condition(queue_lock)
        self._queues: list[deque[tuple[str, _AppendRecord]]] = [
            deque() for _ in range(self.write_workers)
        ]
        self._ready = [threading.Condition(queue_lock) for _ in self._queues]
        self._stop_writer = False
        self._pending_async_records = 0
        self._writer_threads: list[threading.Thread] = []
        try:
            for i in range(self.write_workers):
                worker = threading.Thread(
                    target=self._writer_loop, args=(i,),
                    name=f"radix-append-writer-{i}", daemon=True,
                )
                worker.start()
                self._writer_threads.append(worker)
        except Exception:
            self.close()
            raise

    def _writer_index(self, data_file: str) -> int:
        if self.write_workers == 1:
            return 0
        if self._layout == "per_layer":
            # Use the resolved log name, including the fallback layer. Two keys
            # that map to the same file must never go to different queues.
            layer = int(os.path.basename(data_file).split(".")[1])
            return layer % self.write_workers
        return zlib.crc32(os.fsencode(data_file)) % self.write_workers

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
            return os.path.normpath(os.path.join(data_dir, self.DATA_FILENAME))
        # per_layer: 全局每层一个日志文件
        return self.layer_log_path(self.base_dir, file_path)

    @classmethod
    def layer_log_path(cls, base_dir: str, file_path: str) -> str:
        """Resolve an append record without opening or creating the log."""
        layer_idx = cls._extract_layer_index(file_path) or 0
        return os.path.join(base_dir, f"layer.{layer_idx}.kvlog")

    def _get_state(self, data_file: str, create: bool) -> Optional[_FileState]:
        # Callers performing I/O must pin the handle via _locked_state.
        with self._states_cv:
            while True:
                if self._closed:
                    raise RuntimeError("append storage is closed")
                state = self._states.get(data_file)
                if state is not None:
                    self._states.move_to_end(data_file)
                    return state
                if not create and not os.path.exists(data_file):
                    return None
                if len(self._states) < self._max_open_files:
                    break
                idle = next((k for k, v in self._states.items() if not v.users), None)
                if idle is not None:
                    self._states.pop(idle).close()
                    break
                self._states_cv.wait()
            os.makedirs(os.path.dirname(data_file), exist_ok=True)
            state = _FileState(data_file)
            self._states[data_file] = state
            return state

    @contextmanager
    def _pinned_state(
        self, data_file: str, create: bool
    ) -> Iterator[_FileState | None]:
        # Pin under the cache lock, but never wait for file I/O under that lock.
        with self._states_cv:
            state = self._get_state(data_file, create)
            if state is not None:
                state.users += 1
        if state is None:
            yield None
            return
        try:
            yield state
        finally:
            with self._states_cv:
                state.users -= 1
                if not state.users:
                    self._states_cv.notify_all()

    @contextmanager
    def _locked_state(
        self, data_file: str, create: bool
    ) -> Iterator[_FileState | None]:
        with self._pinned_state(data_file, create) as state:
            if state is None:
                yield None
            else:
                with state.lock:
                    yield state

    @staticmethod
    def _matches_existing_payload(
        state: _FileState, record: _RecordInfo, data: bytes
    ) -> bool:
        # The CRC selects candidates. Compare their bytes before emitting an alias.
        position = state.handle.tell()
        payload = memoryview(data)
        try:
            state.handle.seek(record.offset)
            for start in range(0, len(data), 1 << 20):
                chunk = payload[start : start + (1 << 20)]
                if state.handle.read(len(chunk)) != chunk:
                    return False
            return True
        except OSError:
            return False
        finally:
            state.handle.seek(position)

    @staticmethod
    def _write_exact(state: _FileState, data: bytes) -> None:
        if state.handle.write(data) != len(data):
            raise OSError("short append write")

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
        self._write_exact(state, header)
        self._write_exact(state, path_bytes)
        self._write_exact(state, payload)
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
        self._write_exact(state, header)
        self._write_exact(state, path_bytes)
        self._write_exact(state, data)
        data_offset = record_start + self.HEADER_SIZE + len(path_bytes)
        info = _RecordInfo(offset=data_offset, size=len(data), crc32=crc32)
        state.index[file_path] = info
        return info

    def _append_record_locked(self, state: _FileState, rec: _AppendRecord) -> None:
        candidates = None
        if self._enable_dedupe and rec.data:
            candidates = state.dedupe.setdefault((len(rec.data), rec.crc32), [])
            for existed in candidates:
                if self._matches_existing_payload(state, existed, rec.data):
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
        if candidates is not None:
            candidates.append(info)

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
        if self._async_writes:
            return self.upload_batch([(file_path, data)])[0]
        try:
            path_bytes = file_path.encode("utf-8")
            crc32 = self._payload_crc32(data) & 0xFFFFFFFF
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
            crc32 = self._payload_crc32(data) & 0xFFFFFFFF
            if self._async_writes:
                return None
            offset = self._write_record_sync(file_path, path_bytes, data, crc32)
            return (offset, len(data))
        except Exception as exc:
            logger.error("Append upload_with_info failed for %s: %s", file_path, exc)
            return None

    def upload_batch_with_info(
        self, records: list[tuple[str, bytes]]
    ) -> Optional[list[Optional[tuple[int, int]]]]:
        """Wait for this batch's writes, never infer success from an older path."""
        if not self._async_writes:
            return None
        pending: list[tuple[int, _AppendRecord]] = []
        routed: dict[int, list[tuple[str, _AppendRecord]]] = {}
        results: list[Optional[tuple[int, int]]] = [None] * len(records)
        for i, (path, data) in enumerate(records):
            try:
                record = _AppendRecord(
                    path, path.encode("utf-8"), data, self._payload_crc32(data) & 0xFFFFFFFF,
                    completion=Future(),
                )
                data_file = self._get_data_file(path)
                index = self._writer_index(data_file)
                routed.setdefault(index, []).append((data_file, record))
                pending.append((i, record))
            except Exception:
                logger.exception("Invalid append record for %s", path)
        with self._queue_cv:
            if self._stop_writer:
                return results
            for index, entries in routed.items():
                self._queues[index].extend(entries)
                self._ready[index].notify()
            self._pending_async_records += len(pending)
        deadline = time.monotonic() + self.WRITE_TIMEOUT_SECONDS
        for i, record in pending:
            try:
                info = record.completion.result(timeout=max(0, deadline - time.monotonic()))
                results[i] = (info.offset, info.size)
            except Exception as exc:
                logger.error("Append failed for %s: %r", record.file_path, exc)
        return results

    def upload_batch(self, records: list[tuple[str, bytes]]) -> list[bool]:
        if not records:
            return []
        if self._async_writes:
            return [info is not None for info in self.upload_batch_with_info(records)]

        grouped: dict[str, list[tuple[int, _AppendRecord]]] = {}
        results = [False] * len(records)
        for idx, (file_path, data) in enumerate(records):
            try:
                rec = _AppendRecord(
                    file_path=file_path,
                    path_bytes=file_path.encode("utf-8"),
                    data=data,
                    crc32=self._payload_crc32(data) & 0xFFFFFFFF,
                )
            except Exception:
                continue
            data_file = self._get_data_file(file_path)
            grouped.setdefault(data_file, []).append((idx, rec))

        for data_file, recs in grouped.items():
            try:
                with self._locked_state(data_file, create=True) as state:
                    if state is None:
                        continue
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
        with self._locked_state(data_file, create=True) as state:
            if state is None:
                raise RuntimeError("append state unavailable")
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
        return self._get_committed_record_info(file_path)

    def get_record_info_batch(
        self, file_paths: list[str]
    ) -> list[Optional[tuple[int, int]]]:
        if not file_paths:
            return []
        self._flush_async_writes_for_read()
        return [self._get_committed_record_info(path) for path in file_paths]

    def _get_committed_record_info(self, file_path: str) -> Optional[tuple[int, int]]:
        data_file = self._get_data_file(file_path)
        with self._locked_state(data_file, create=False) as state:
            if state is None:
                return None
            self._ensure_index_loaded(state)
            info = state.index.get(file_path)
            return (info.offset, info.size) if info is not None else None

    def download_by_offset(
        self, file_path: str, offset: int, size: int
    ) -> Optional[bytes]:
        self._flush_async_writes_for_read()
        data_file = self._get_data_file(file_path)
        if size <= 0:
            return None
        with self._locked_state(data_file, create=False) as state:
            if state is None:
                return None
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

        for data_file, items in grouped.items():
            items.sort(key=lambda x: x[1])
            with self._locked_state(data_file, create=False) as state:
                if state is None:
                    continue
                for idx, offset, size in items:
                    try:
                        state.handle.seek(offset)
                        data = state.handle.read(size)
                    except Exception:
                        continue
                    if len(data) != size:
                        continue
                    results[idx] = data
        return results

    def enable_stream_writeback(self):
        """Kick writeback on each contiguous append. Durability still requires fdatasync."""
        fn = getattr(ctypes.CDLL(None, use_errno=True), "sync_file_range", None)
        if fn is None:
            return
        fn.argtypes = [ctypes.c_int, ctypes.c_int64, ctypes.c_int64, ctypes.c_uint]
        fn.restype = ctypes.c_int
        self._writeback, self._stream_writeback = fn, True

    def _start_writeback(self, handle, start):
        size = handle.tell() - start
        if size > 0 and self._writeback(handle.fileno(), start, size, 2) != 0:
            error = ctypes.get_errno()
            if error not in (errno.EINVAL, errno.ENOSYS, errno.EOPNOTSUPP):
                raise OSError(error, os.strerror(error))
            self._stream_writeback = False

    def _write_async_group(
        self, data_file: str, records: list[_AppendRecord]
    ) -> list[_RecordInfo]:
        with self._locked_state(data_file, create=True) as state:
            if state is None:
                raise OSError("append state unavailable")
            start = state.handle.seek(0, os.SEEK_END)
            written = []
            try:
                for rec in records:
                    self._append_record_locked(state, rec)
                    # An alias references the original payload, not its header.
                    written.append(state.index[rec.file_path])
                # Start I/O during prefill. Never use this hint as a commit fence.
                state.handle.flush()
                if self._stream_writeback and not self._fsync_writes:
                    self._start_writeback(state.handle, start)
                if self._fsync_writes:
                    os.fsync(state.handle.fileno())
                return written
            except Exception:
                # A truncated record must not hide subsequent successful writes
                # when the log is scanned on reopen.
                state.index.clear()
                state.index_loaded = False
                state.dedupe.clear()
                state.handle.truncate(start)
                raise

    def _writer_loop(self, index: int) -> None:
        queue = self._queues[index]
        ready = self._ready[index]
        while True:
            grouped: dict[str, list[_AppendRecord]] = {}
            total_bytes = count = 0
            with ready:
                ready.wait_for(lambda: queue or self._stop_writer)
                if not queue:
                    return
                deadline = time.monotonic() + self._batch_max_delay_ms / 1000.0
                while queue:
                    data_file, rec = queue.popleft()
                    grouped.setdefault(data_file, []).append(rec)
                    count += 1
                    total_bytes += self.HEADER_SIZE + len(rec.path_bytes) + len(rec.data)
                    if count >= self._batch_max_records or total_bytes >= self._batch_max_bytes:
                        break
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    if not queue and not self._stop_writer:
                        ready.wait(timeout=remaining)

            # Run I/O without the queue lock. A failed file does not invalidate
            # records written to other files in the same caller's batch.
            for data_file, records in grouped.items():
                try:
                    written = self._write_async_group(data_file, records)
                    if len(written) != len(records):
                        raise OSError("incomplete append result")
                except Exception as exc:
                    for rec in records:
                        rec.completion.set_exception(exc)
                else:
                    for rec, info in zip(records, written):
                        rec.completion.set_result(info)
            with self._queue_cv:
                self._pending_async_records -= count
                if not self._pending_async_records:
                    self._queue_cv.notify_all()
            # Do not retain the last batch's payloads while the worker is idle.
            del records, rec

    def download(self, file_path: str) -> Optional[bytes]:
        self._flush_async_writes_for_read()
        data_file = self._get_data_file(file_path)
        with self._locked_state(data_file, create=False) as state:
            if state is None:
                return None
            self._ensure_index_loaded(state)
            info = state.index.get(file_path)
            if info is None or info.size == 0:
                return None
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

    def read_layer_into(self, targets: list[LayerRead]) -> Optional[int]:
        """Read raw records into unpublished staging memory. None means retry normally."""
        if not targets or self._layout != "per_layer" or not hasattr(os, "preadv"):
            return None
        file = self._get_data_file(targets[0].path)
        if any(self._get_data_file(t.path) != file for t in targets[1:]):
            return None
        self._flush_async_writes_for_read()
        # Pin the handle against eviction and close even after releasing
        # the per-file lock. The append log never overwrites a published
        # payload. Replacement and deletion append new entries; recovery
        # finishes before we snapshot any positions. A batch therefore
        # observes a single committed index, including all alias offsets.
        with self._pinned_state(file, create=False) as state:
            if state is None:
                return None
            with state.lock:
                self._ensure_index_loaded(state)
                state.handle.flush()
                fd = state.handle.fileno()
                positions = []
                for t in targets:
                    info = state.index.get(t.path)
                    if info is None or info.size != t.size:
                        return None
                    positions.append((info.offset, info.crc32))
                if not self._parallel_layer_reads:
                    return self._read_at(fd, targets, positions)
            # Both halves use the same pinned descriptor and committed
            # offsets. No helper touches the file cursor, LRU or CUDA state.
            if (self._read_pool is None or len(targets) < 2
                    or not all(t.disjoint for t in targets)
                    or sum(t.size for t in targets) < self.SPLIT_READ_MIN_BYTES):
                return self._read_at(fd, targets, positions)
            mid = len(targets) // 2
            job = self._read_pool.submit(self._read_at, fd, targets[:mid], positions[:mid])
            try:
                right = self._read_at(fd, targets[mid:], positions[mid:])
            finally:
                # Even a short read or exception in this thread must not
                # release the handle or host buffers while preadv is active.
                left = job.result()
            if left != mid or right != len(targets) - mid:
                return None
            with self._states_cv:
                self.split_reads += 1
            return len(targets)

    def _read_at(self, fd, targets, positions) -> Optional[int]:
        for t, (offset, checksum) in zip(targets, positions, strict=True):
            header = bytearray(len(t.header))
            n = os.preadv(fd, [header, t.key, t.value], offset)
            if n != t.size or header != t.header:
                return None
            if self._validate_crc:
                crc = zlib.crc32(t.key, zlib.crc32(header))
                if zlib.crc32(t.value, crc) & 0xFFFFFFFF != checksum:
                    return None
        return len(targets)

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
            with self._locked_state(data_file, create=False) as state:
                if state is None:
                    continue
                self._ensure_index_loaded(state)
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
        info = self.get_record_info(file_path)
        return info is not None and info[1] != 0

    def _sync_file(self, file):
        with self._locked_state(file, create=False) as state:
            if state is None:
                raise OSError("missing final log")
            state.handle.flush()
            os.fdatasync(state.handle.fileno())

    def sync_records(self, paths) -> None:
        """Fence complete per-layer append logs before the final manifest."""
        for file in sorted({self._get_data_file(p) for p in paths}):
            self._sync_file(file)

    def sync_parallel(self, paths, executor):
        """Called by the stage thread only after all append jobs drained.

        Use the now-idle save pool, never the reader pool. Drain outstanding
        syscalls even if a submission fails. No caller may publish a manifest
        until every result has been checked.
        """
        files = sorted({self._get_data_file(p) for p in paths})
        if not files:
            raise ValueError("empty final log set")
        jobs = []
        try:
            for file in files:
                jobs.append(executor.submit(self._sync_file, file))
        finally:
            wait(jobs)
        for job in jobs:
            job.result()
        return len(files)

    def flush(self) -> None:
        if self._async_writes:
            # A group is counted as done only after flush (and optional fsync).
            with self._queue_cv:
                drained = self._queue_cv.wait_for(
                    lambda: self._pending_async_records == 0,
                    timeout=self.WRITE_TIMEOUT_SECONDS,
                )
                if not drained:
                    raise TimeoutError("pending append writes did not drain")
            return
        with self._states_cv:
            paths = list(self._states)
        for path in paths:
            with self._locked_state(path, create=False) as state:
                if state is not None:
                    state.handle.flush()
                    if self._fsync_writes:
                        os.fsync(state.handle.fileno())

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
        # Reject new batches, drain accepted work, then close idle handles.
        with self._queue_cv:
            self._stop_writer = True
            for ready in self._ready:
                ready.notify()
        for worker in self._writer_threads:
            worker.join()
        with self._states_cv:
            self._closed = True
            self._states_cv.notify_all()
            self._states_cv.wait_for(lambda: not any(s.users for s in self._states.values()))
            for state in self._states.values():
                state.close()
            self._states.clear()
        # No reader can still be submitting work after the last pin drained.
        if self._read_pool is not None:
            self._read_pool.shutdown(wait=True)

    def delete(self, file_path: str) -> bool:
        self._flush_async_writes_for_read()
        data_file = self._get_data_file(file_path)
        try:
            path_bytes = file_path.encode("utf-8")
            header = self.HEADER_STRUCT.pack(
                self.MAGIC,
                self.VERSION,
                len(path_bytes),
                0,
                0,
            )
            with self._locked_state(data_file, create=False) as state:
                if state is None:
                    return False
                state.handle.seek(0, os.SEEK_END)
                record_start = state.handle.tell()
                self._write_exact(state, header)
                self._write_exact(state, path_bytes)
                if self._async_writes or self._flush_writes or self._fsync_writes:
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
