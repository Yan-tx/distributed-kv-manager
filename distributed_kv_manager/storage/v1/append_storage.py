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
from collections import OrderedDict
from dataclasses import dataclass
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


class _FileState:
    def __init__(self, path: str) -> None:
        self.path = path
        self.lock = threading.Lock()
        self.index: Dict[str, _RecordInfo] = {}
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
    DATA_FILENAME = "__append__.kvlog"

    def __init__(
        self,
        base_dir: str = "/tmp/kvcache",
        max_open_files: int = 64,
        validate_crc: bool = False,
        fsync_writes: bool = False,
        layout: str = "per_layer",
    ) -> None:
        self.base_dir = base_dir
        self.is_append_storage = True
        self._max_open_files = max_open_files
        self._validate_crc = validate_crc
        self._fsync_writes = fsync_writes
        self._layout = str(layout or "per_layer").lower()
        if self._layout not in ("per_hash", "per_layer"):
            logger.warning("未知的 layout=%s，回退到 per_layer", self._layout)
            self._layout = "per_layer"
        self._states: "OrderedDict[str, _FileState]" = OrderedDict()
        self._states_lock = threading.Lock()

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
                    if magic != self.MAGIC or version != self.VERSION:
                        break
                    path_bytes = state.handle.read(path_len)
                    if len(path_bytes) < path_len:
                        break
                    data_offset = state.handle.tell()
                    state.handle.seek(data_len, os.SEEK_CUR)
                    if state.handle.tell() < data_offset + data_len:
                        break
                    try:
                        key = path_bytes.decode("utf-8")
                    except UnicodeDecodeError:
                        break
                    state.index[key] = _RecordInfo(
                        offset=data_offset,
                        size=data_len,
                        crc32=crc32,
                    )
            except Exception as exc:
                logger.error("Failed to load append index for %s: %s", state.path, exc)
            state.index_loaded = True

    def upload(self, file_path: str, data: bytes) -> bool:
        try:
            data_file = self._get_data_file(file_path)
            state = self._get_state(data_file, create=True)
            if state is None:
                return False
            path_bytes = file_path.encode("utf-8")
            crc32 = zlib.crc32(data) & 0xFFFFFFFF
            header = self.HEADER_STRUCT.pack(
                self.MAGIC,
                self.VERSION,
                len(path_bytes),
                len(data),
                crc32,
            )
            with state.lock:
                state.handle.seek(0, os.SEEK_END)
                record_start = state.handle.tell()
                state.handle.write(header)
                state.handle.write(path_bytes)
                state.handle.write(data)
                state.handle.flush()
                if self._fsync_writes:
                    os.fsync(state.handle.fileno())
                data_offset = record_start + self.HEADER_SIZE + len(path_bytes)
                state.index[file_path] = _RecordInfo(
                    offset=data_offset,
                    size=len(data),
                    crc32=crc32,
                )
            return True
        except Exception as exc:
            logger.error("Append upload failed for %s: %s", file_path, exc)
            return False

    def download(self, file_path: str) -> Optional[bytes]:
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

    def exists(self, file_path: str) -> bool:
        data_file = self._get_data_file(file_path)
        state = self._get_state(data_file, create=False)
        if state is None:
            return False
        self._ensure_index_loaded(state)
        info = state.index.get(file_path)
        return info is not None and info.size != 0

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
