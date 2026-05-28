from __future__ import annotations
import ctypes
import errno
import hashlib
import logging
import os
import posixpath
import threading
from concurrent.futures import ThreadPoolExecutor
from ctypes.util import find_library
from typing import Any, Optional, Tuple

import torch

from .base import AbstractStorage
from distributed_kv_manager.storage.v0.layout import (
    pack_kv_local_v0,
    unpack_kv_local_v0,
)

logger = logging.getLogger("IdfsStorage")
_SSIZE_T = getattr(ctypes, "c_ssize_t", ctypes.c_longlong)


class _IdfsLibClient:
    """Minimal libidfsfs client wrapper based on the documented high-level API."""

    def __init__(
        self,
        *,
        config_path: Optional[str] = None,
        mount_root: str = "/",
        client_id: Optional[str] = None,
        options: Optional[dict[str, Any]] = None,
        library_path: Optional[str] = None,
        io_chunk_size: int = 4 * 1024 * 1024,
        fsync_mode: str = "per_file",
    ) -> None:
        self._config_path = config_path
        self._mount_root = self._normalize_posix_path(mount_root, ensure_absolute=True)
        self._client_id = client_id
        self._options = dict(options or {})
        self._io_chunk_size = max(64 * 1024, int(io_chunk_size))
        self._fsync_mode = self._normalize_fsync_mode(fsync_mode)
        self._lock = threading.RLock()
        self._mount = ctypes.c_void_p()
        self._mounted = False

        self._lib = self._load_library(library_path)
        self._bind_api()
        self._initialize_mount()

    @staticmethod
    def _normalize_fsync_mode(mode: str) -> str:
        normalized = str(mode or "per_file").strip().lower()
        if normalized in ("per_file", "file", "always", "true", "1", "yes"):
            return "per_file"
        if normalized in ("batch", "none", "off", "false", "0", "no"):
            return "none" if normalized in ("none", "off", "false", "0", "no") else "batch"
        logger.warning("Unknown idfs_fsync_mode=%s; falling back to per_file", mode)
        return "per_file"

    @staticmethod
    def _normalize_posix_path(path: str, ensure_absolute: bool = True) -> str:
        normalized = str(path or "").replace("\\", "/")
        if ensure_absolute and normalized and not normalized.startswith("/"):
            normalized = "/" + normalized
        normalized = posixpath.normpath(normalized or "/")
        if ensure_absolute and not normalized.startswith("/"):
            normalized = "/" + normalized
        return normalized

    def _load_library(self, library_path: Optional[str]) -> ctypes.CDLL:
        candidates: list[str] = []
        explicit = library_path or os.environ.get("IDFSFS_LIBRARY_PATH")
        if explicit:
            candidates.append(str(explicit))

        found = find_library("idfsfs")
        if found:
            candidates.append(found)

        candidates.extend(
            [
                "libidfsfs.so",
                "libidfsfs.so.1",
                "idfsfs",
            ]
        )

        errors: list[str] = []
        for candidate in candidates:
            try:
                return ctypes.CDLL(candidate)
            except OSError as exc:
                errors.append(f"{candidate}: {exc}")

        raise OSError(
            "Unable to load libidfsfs. "
            "Set kv_transfer_config.idfs_library_path or IDFSFS_LIBRARY_PATH. "
            f"Tried: {', '.join(candidates)}. Errors: {'; '.join(errors)}"
        )

    def _bind_api(self) -> None:
        def _require(name: str, argtypes: list[Any], restype: Any) -> Any:
            fn = getattr(self._lib, name, None)
            if fn is None:
                raise AttributeError(f"libidfsfs missing required symbol: {name}")
            fn.argtypes = argtypes
            fn.restype = restype
            return fn

        def _optional(name: str, argtypes: list[Any], restype: Any) -> Any:
            fn = getattr(self._lib, name, None)
            if fn is None:
                return None
            fn.argtypes = argtypes
            fn.restype = restype
            return fn

        self._idfs_create = _require(
            "idfs_create",
            [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p],
            ctypes.c_int,
        )
        self._idfs_conf_read_file = _require(
            "idfs_conf_read_file",
            [ctypes.c_void_p, ctypes.c_char_p],
            ctypes.c_int,
        )
        self._idfs_conf_set = _optional(
            "idfs_conf_set",
            [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p],
            ctypes.c_int,
        )
        self._idfs_init = _require("idfs_init", [ctypes.c_void_p], ctypes.c_int)
        self._idfs_mount = _require(
            "idfs_mount",
            [ctypes.c_void_p, ctypes.c_char_p],
            ctypes.c_int,
        )
        self._idfs_unmount = _optional("idfs_unmount", [ctypes.c_void_p], ctypes.c_int)
        self._idfs_release = _optional("idfs_release", [ctypes.c_void_p], ctypes.c_int)
        self._idfs_open = _require(
            "idfs_open",
            [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_int],
            ctypes.c_int,
        )
        self._idfs_close = _require(
            "idfs_close",
            [ctypes.c_void_p, ctypes.c_int],
            ctypes.c_int,
        )
        self._idfs_read = _require(
            "idfs_read",
            [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_longlong],
            _SSIZE_T,
        )
        self._idfs_write = _require(
            "idfs_write",
            [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_longlong],
            _SSIZE_T,
        )
        self._idfs_fsync = _optional(
            "idfs_fsync",
            [ctypes.c_void_p, ctypes.c_int, ctypes.c_int],
            ctypes.c_int,
        )
        self._idfs_mkdirs = _optional(
            "idfs_mkdirs",
            [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int],
            ctypes.c_int,
        )
        self._idfs_unlink = _optional(
            "idfs_unlink",
            [ctypes.c_void_p, ctypes.c_char_p],
            ctypes.c_int,
        )
        self._idfs_last_error = _optional(
            "idfs_last_error",
            [ctypes.c_void_p],
            ctypes.c_char_p,
        )

    def _initialize_mount(self) -> None:
        client_id = self._encode(self._client_id) if self._client_id else None
        ret = int(self._idfs_create(ctypes.byref(self._mount), client_id))
        if ret < 0:
            raise RuntimeError(f"idfs_create failed: {self._format_error(ret)}")

        ret = int(
            self._idfs_conf_read_file(
                self._mount,
                self._encode(self._config_path) if self._config_path else None,
            )
        )
        if ret < 0:
            self.close()
            raise RuntimeError(f"idfs_conf_read_file failed: {self._format_error(ret)}")

        if self._options and self._idfs_conf_set is None:
            self.close()
            raise RuntimeError("idfs_conf_set is unavailable, but idfs_options were provided")

        for key, value in self._options.items():
            ret = int(
                self._idfs_conf_set(
                    self._mount,
                    self._encode(str(key)),
                    self._encode(str(value)),
                )
            )
            if ret < 0:
                self.close()
                raise RuntimeError(
                    f"idfs_conf_set({key}) failed: {self._format_error(ret)}"
                )

        ret = int(self._idfs_init(self._mount))
        if ret < 0:
            self.close()
            raise RuntimeError(f"idfs_init failed: {self._format_error(ret)}")

        ret = int(self._idfs_mount(self._mount, self._encode(self._mount_root)))
        if ret < 0:
            self.close()
            raise RuntimeError(f"idfs_mount failed: {self._format_error(ret)}")
        self._mounted = True

    @staticmethod
    def _encode(value: Optional[str]) -> Optional[bytes]:
        if value is None:
            return None
        return str(value).encode("utf-8")

    def _format_error(self, ret: int) -> str:
        detail = ""
        if self._idfs_last_error is not None and self._mount:
            try:
                raw = self._idfs_last_error(self._mount)
                if raw:
                    detail = raw.decode("utf-8", errors="ignore")
            except Exception:
                detail = ""
        if detail:
            return f"{ret} ({detail})"
        return str(ret)

    def close(self) -> None:
        with self._lock:
            mount = self._mount
            if not mount:
                return

            if self._mounted and self._idfs_unmount is not None:
                try:
                    self._idfs_unmount(mount)
                except Exception:
                    pass
            self._mounted = False

            if self._idfs_release is not None:
                try:
                    self._idfs_release(mount)
                except Exception:
                    pass
            self._mount = ctypes.c_void_p()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def open(self, path: str, flags: int, mode: int) -> int:
        return int(self._idfs_open(self._mount, self._encode(path), flags, mode))

    def write_file(self, path: str, data: bytes) -> bool:
        with self._lock:
            parent = posixpath.dirname(path)
            if parent and parent != "/" and self._idfs_mkdirs is not None:
                ret = int(self._idfs_mkdirs(self._mount, self._encode(parent), 0o755))
                if ret < 0 and ret != -errno.EEXIST:
                    raise RuntimeError(f"idfs_mkdirs failed for {parent}: {self._format_error(ret)}")

            flags = os.O_CREAT | os.O_WRONLY | os.O_TRUNC | getattr(os, "O_BINARY", 0)
            fd = self.open(path, flags, 0o644)
            if fd < 0:
                raise RuntimeError(f"idfs_open failed for {path}: {self._format_error(fd)}")

            try:
                offset = 0
                payload = memoryview(data)
                while offset < len(payload):
                    chunk = payload[offset : offset + self._io_chunk_size]
                    buf = ctypes.create_string_buffer(chunk.tobytes(), len(chunk))
                    wrote = int(
                        self._idfs_write(
                            self._mount,
                            fd,
                            ctypes.cast(buf, ctypes.c_void_p),
                            len(chunk),
                            offset,
                        )
                    )
                    if wrote < 0:
                        raise RuntimeError(f"idfs_write failed for {path}: {self._format_error(wrote)}")
                    if wrote == 0:
                        raise RuntimeError(f"idfs_write returned 0 for {path}")
                    offset += wrote

                if self._fsync_mode == "per_file" and self._idfs_fsync is not None:
                    ret = int(self._idfs_fsync(self._mount, fd, 0))
                    if ret < 0:
                        raise RuntimeError(f"idfs_fsync failed for {path}: {self._format_error(ret)}")
                return True
            finally:
                self._idfs_close(self._mount, fd)

    def read_file(self, path: str) -> Optional[bytes]:
        with self._lock:
            flags = os.O_RDONLY | getattr(os, "O_BINARY", 0)
            fd = self.open(path, flags, 0)
            if fd < 0:
                return None

            try:
                chunks: list[bytes] = []
                offset = 0
                while True:
                    buf = ctypes.create_string_buffer(self._io_chunk_size)
                    read_bytes = int(
                        self._idfs_read(
                            self._mount,
                            fd,
                            ctypes.cast(buf, ctypes.c_void_p),
                            self._io_chunk_size,
                            offset,
                        )
                    )
                    if read_bytes < 0:
                        raise RuntimeError(f"idfs_read failed for {path}: {self._format_error(read_bytes)}")
                    if read_bytes == 0:
                        break
                    chunks.append(buf.raw[:read_bytes])
                    offset += read_bytes
                return b"".join(chunks)
            finally:
                self._idfs_close(self._mount, fd)

    def exists(self, path: str) -> bool:
        with self._lock:
            flags = os.O_RDONLY | getattr(os, "O_BINARY", 0)
            fd = self.open(path, flags, 0)
            if fd < 0:
                return False
            self._idfs_close(self._mount, fd)
            return True

    def delete(self, path: str) -> bool:
        with self._lock:
            if self._idfs_unlink is None:
                logger.warning("libidfsfs does not expose idfs_unlink; delete is unavailable")
                return False
            ret = int(self._idfs_unlink(self._mount, self._encode(path)))
            if ret == 0:
                return True
            if ret in (-errno.ENOENT, -errno.ENOTDIR):
                return False
            logger.warning("idfs_unlink failed for %s: %s", path, self._format_error(ret))
            return False


class _IdfsClientPool:
    """Path-sharded pool of independent libidfsfs clients.

    Each _IdfsLibClient still serializes operations on its own mount handle, but
    writes to different shards can proceed through separate clients.
    """

    def __init__(
        self,
        *,
        size: int,
        config_path: Optional[str] = None,
        mount_root: str = "/",
        client_id: Optional[str] = None,
        options: Optional[dict[str, Any]] = None,
        library_path: Optional[str] = None,
        io_chunk_size: int = 4 * 1024 * 1024,
        fsync_mode: str = "per_file",
    ) -> None:
        self._clients: list[_IdfsLibClient] = []
        count = max(1, int(size))
        try:
            for idx in range(count):
                shard_client_id = (
                    f"{client_id}-{idx}" if client_id and count > 1 else client_id
                )
                self._clients.append(
                    _IdfsLibClient(
                        config_path=config_path,
                        mount_root=mount_root,
                        client_id=shard_client_id,
                        options=options,
                        library_path=library_path,
                        io_chunk_size=io_chunk_size,
                        fsync_mode=fsync_mode,
                    )
                )
        except Exception:
            self.close()
            raise

    def client_for_path(self, path: str) -> _IdfsLibClient:
        if len(self._clients) == 1:
            return self._clients[0]
        digest = hashlib.blake2b(str(path).encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(digest, "big") % len(self._clients)
        return self._clients[idx]

    def close(self) -> None:
        for client in self._clients:
            try:
                client.close()
            except Exception:
                pass
        self._clients.clear()


class IdfsStorage(AbstractStorage):
    """libidfsfs-backed storage implementation."""

    def __init__(
        self,
        idfs_dir: str,
        *,
        config_path: Optional[str] = None,
        mount_root: str = "/",
        client_id: Optional[str] = None,
        options: Optional[dict[str, Any]] = None,
        library_path: Optional[str] = None,
        client: Optional[Any] = None,
        parallel_clients: int = 1,
        upload_workers: Optional[int] = None,
        io_chunk_size: int = 4 * 1024 * 1024,
        fsync_mode: str = "per_file",
    ) -> None:
        self.idfs_dir = self._normalize_root(idfs_dir)
        self._client_pool: Optional[_IdfsClientPool] = None
        self._client: Optional[Any] = client
        self._parallel_clients = max(1, int(parallel_clients or 1))
        self._upload_workers = max(
            1,
            int(
                upload_workers
                if upload_workers is not None
                else self._parallel_clients
            ),
        )
        self._upload_executor: Optional[ThreadPoolExecutor] = (
            ThreadPoolExecutor(
                max_workers=self._upload_workers,
                thread_name_prefix="idfs-upload",
            )
            if self._upload_workers > 1
            else None
        )
        if self._client is None:
            if self._parallel_clients > 1:
                self._client_pool = _IdfsClientPool(
                    size=self._parallel_clients,
                    config_path=config_path,
                    mount_root=mount_root,
                    client_id=client_id,
                    options=options,
                    library_path=library_path,
                    io_chunk_size=io_chunk_size,
                    fsync_mode=fsync_mode,
                )
            else:
                self._client = _IdfsLibClient(
                    config_path=config_path,
                    mount_root=mount_root,
                    client_id=client_id,
                    options=options,
                    library_path=library_path,
                    io_chunk_size=io_chunk_size,
                    fsync_mode=fsync_mode,
                )
        logger.info(
            "Initialized IdfsStorage with directory: %s parallel_clients=%d upload_workers=%d fsync_mode=%s io_chunk_size=%d",
            self.idfs_dir,
            self._parallel_clients,
            self._upload_workers,
            fsync_mode,
            int(io_chunk_size),
        )

    @staticmethod
    def _normalize_root(root: str) -> str:
        normalized = str(root or "").replace("\\", "/")
        if not normalized.startswith("/"):
            normalized = "/" + normalized
        return posixpath.normpath(normalized)

    def _resolve_path(self, file_path: str) -> str:
        relative = str(file_path or "").replace("\\", "/").lstrip("/")
        if not relative:
            return self.idfs_dir
        return posixpath.join(self.idfs_dir, relative)

    def _client_for_target(self, target: str) -> Any:
        if self._client_pool is not None:
            return self._client_pool.client_for_path(target)
        return self._client

    def _upload_resolved(self, target: str, data: bytes) -> bool:
        try:
            client = self._client_for_target(target)
            return bool(client.write_file(target, data))
        except Exception as exc:
            logger.error("Failed to upload data to %s: %s", target, exc)
            return False

    def upload(self, file_path: str, data: bytes) -> bool:
        target = self._resolve_path(file_path)
        return self._upload_resolved(target, data)

    def upload_batch(self, items: list[tuple[str, bytes]]) -> list[bool]:
        if not items:
            return []
        resolved = [
            (file_path, self._resolve_path(file_path), data)
            for file_path, data in items
        ]
        executor = self._upload_executor
        if executor is None or len(resolved) == 1:
            return [
                self._upload_resolved(target, data)
                for _file_path, target, data in resolved
            ]
        futures = [
            executor.submit(self._upload_resolved, target, data)
            for _file_path, target, data in resolved
        ]
        results: list[bool] = []
        for future in futures:
            try:
                results.append(bool(future.result()))
            except Exception as exc:
                logger.error("IDFS upload worker failed: %s", exc)
                results.append(False)
        return results

    def download(self, file_path: str) -> Optional[bytes]:
        target = self._resolve_path(file_path)
        try:
            client = self._client_for_target(target)
            return client.read_file(target)
        except Exception as exc:
            logger.error("Failed to download data from %s: %s", target, exc)
            return None

    def download_batch(self, file_paths: list[str]) -> list[Optional[bytes]]:
        return [self.download(file_path) for file_path in file_paths]

    def exists(self, file_path: str) -> bool:
        target = self._resolve_path(file_path)
        try:
            client = self._client_for_target(target)
            return bool(client.exists(target))
        except Exception:
            return False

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

    def delete(self, file_path: str) -> bool:
        target = self._resolve_path(file_path)
        try:
            client = self._client_for_target(target)
            return bool(client.delete(target))
        except Exception as exc:
            logger.error("Failed to delete %s: %s", target, exc)
            return False

    def close(self) -> None:
        if self._upload_executor is not None:
            self._upload_executor.shutdown(wait=True)
            self._upload_executor = None
        if self._client_pool is not None:
            self._client_pool.close()
            self._client_pool = None
        close_fn = getattr(self._client, "close", None)
        if callable(close_fn):
            close_fn()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
