from __future__ import annotations

import logging
import os
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Optional, Tuple

import torch

from distributed_kv_manager.storage.base import AbstractStorage
from distributed_kv_manager.storage.v1.layer_read import LayerRead

logger = logging.getLogger("V1LayeredStorage")
_TRACE_REQS: ContextVar[str] = ContextVar("dkv_v1_layered_trace_reqs", default="")


def _ttft_trace_enabled() -> bool:
    return str(os.getenv("DKV_TTFT_TRACE", "0")).lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _ttft_log(event: str, **fields) -> None:
    if not _ttft_trace_enabled():
        return
    trace_reqs = _TRACE_REQS.get("")
    if trace_reqs and "req" not in fields and "reqs" not in fields:
        fields = {"reqs": trace_reqs, **fields}
    parts = [f"{k}={v}" for k, v in fields.items()]
    msg = f"[ttft_trace] event={event} {' '.join(parts)}"
    logger.info(msg)
    print(msg, flush=True)


class V1LayeredStorage(AbstractStorage):
    """V1 专用的“按层分层”存储封装。

    语义：
    - 远端（remote_tier）始终持久化所有层的文件；
    - 本地（local_tier）只缓存前 `layer_split_front` 个层；
    - 读取时优先从本地读取被缓存的层，否则回落到远端。

    适用于 v1 per-layer safetensors 路径：
    file_path 形如::

        "<hash>/model.layers.<N>.self_attn.attn.safetensors"
    """

    def __init__(
        self,
        local_tier: AbstractStorage,
        remote_tier: AbstractStorage,
        layer_split_front: Optional[int] = None,
        stage_remote_to_local: bool = False,
        remote_write_metrics_log: bool = False,
        async_local_write: bool = True,
        remote_read_delay_ms: Optional[float] = None,
        remote_write_delay_ms: Optional[float] = None,
    ) -> None:
        self._local = local_tier
        self._remote = remote_tier
        self._front_n = layer_split_front
        # Enable read-through local staging for non-front layers.
        # This keeps "front layers local + full remote" while allowing
        # remote KV to be progressively populated into local tier.
        self._stage_remote_to_local = bool(stage_remote_to_local)
        self._remote_write_metrics_log = self._resolve_remote_write_metrics_log(
            remote_write_metrics_log
        )
        self._async_local_write = bool(async_local_write)
        self._remote_read_delay_ms = self._resolve_delay_ms(
            remote_read_delay_ms,
            "DKV_V1_REMOTE_READ_DELAY_MS",
            "DKV_V1_REMOTE_DELAY_MS",
        )
        self._remote_write_delay_ms = self._resolve_delay_ms(
            remote_write_delay_ms,
            "DKV_V1_REMOTE_WRITE_DELAY_MS",
            "DKV_V1_REMOTE_DELAY_MS",
        )
        async_stage_workers = self._resolve_async_stage_workers()
        self._async_stage_executor: Optional[ThreadPoolExecutor] = (
            ThreadPoolExecutor(
                max_workers=async_stage_workers,
                thread_name_prefix="v1-layered-stage",
            )
            if async_stage_workers > 0
            else None
        )
        self._async_stage_lock = threading.Lock()
        self._async_stage_futures: set[Future] = set()
        self._async_stage_max_pending = self._resolve_async_stage_max_pending()

    # -------- helpers --------

    @contextmanager
    def request_trace(self, reqs: object):
        """Attach request ids to storage-level trace logs in this call context."""
        if isinstance(reqs, (set, list, tuple)):
            value = ",".join(str(item) for item in reqs if str(item))
        else:
            value = str(reqs or "")
        token = _TRACE_REQS.set(value)
        try:
            yield
        finally:
            _TRACE_REQS.reset(token)

    @staticmethod
    def _extract_layer_index(file_path: str) -> Optional[int]:
        """从路径中解析出 layer 索引 N（基于 'model.layers.N.' 模式）。"""
        marker = "model.layers."
        idx = file_path.find(marker)
        if idx == -1:
            return None
        start = idx + len(marker)
        end = start
        length = len(file_path)
        while end < length and file_path[end].isdigit():
            end += 1
        if end == start:
            return None
        try:
            return int(file_path[start:end])
        except Exception:
            return None

    def _should_use_local(self, file_path: str) -> bool:
        """判断该路径对应的层是否应缓存在本地。

        - `_front_n is None`：表示不做任何层缓存。
        - `_front_n < 0`：表示所有层都在本地缓存一份（如 `-1`）。
        - 其它情况：使用 `[0, front_n)`（0-based layer index）作为本地层范围。
        """
        if self._front_n is None:
            return False
        try:
            front_n = int(self._front_n)
        except Exception:
            return False
        if front_n < 0:
            # -1 及其它负数均视为“全部层均应缓存到本地”
            return True
        layer_idx = self._extract_layer_index(file_path)
        if layer_idx is None:
            return False
        # vLLM 层号目前是 0-based，这里约定 [0, front_n) 层在本地缓存。
        return layer_idx < front_n

    @staticmethod
    def _resolve_remote_write_metrics_log(config_value: bool) -> bool:
        raw = os.getenv("DKV_REMOTE_WRITE_METRICS", "").strip().lower()
        if raw in ("1", "true", "yes", "on"):
            return True
        if raw in ("0", "false", "no", "off"):
            return False
        return bool(config_value)

    @staticmethod
    def _resolve_delay_ms(config_value: Optional[float], *env_names: str) -> float:
        for env_name in env_names:
            raw = os.getenv(env_name, "").strip()
            if not raw:
                continue
            try:
                return max(0.0, float(raw))
            except Exception:
                continue
        if config_value is None:
            return 0.0
        try:
            return max(0.0, float(config_value))
        except Exception:
            return 0.0

    def _inject_remote_delay(
        self, op: str, paths: int = 1, bytes_count: int = 0
    ) -> float:
        configured_ms = (
            self._remote_write_delay_ms if op == "write" else self._remote_read_delay_ms
        )
        if configured_ms <= 0.0:
            return 0.0
        start = time.perf_counter()
        time.sleep(configured_ms / 1000.0)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        _ttft_log(
            "v1_layered_remote_delay",
            op=op,
            paths=int(paths),
            bytes=int(bytes_count),
            configured_ms=f"{configured_ms:.3f}",
            elapsed_ms=f"{elapsed_ms:.3f}",
        )
        return elapsed_ms

    def _log_remote_write(
        self,
        file_path: str,
        size_bytes: int,
        elapsed_ms: float,
        ok: bool,
        use_local: bool,
    ) -> None:
        if not self._remote_write_metrics_log:
            return
        logger.info(
            "[v1.remote_write] path=%s bytes=%d remote_ms=%.3f remote_ok=%s use_local=%s remote_backend=%s",
            file_path,
            int(size_bytes),
            float(elapsed_ms),
            bool(ok),
            bool(use_local),
            type(self._remote).__name__,
        )

    @staticmethod
    def _resolve_async_stage_workers() -> int:
        raw = os.getenv("DKV_LAYERED_ASYNC_STAGE_WORKERS", "2").strip()
        try:
            return max(0, int(raw))
        except Exception:
            return 2

    @staticmethod
    def _resolve_async_stage_max_pending() -> int:
        raw = os.getenv("DKV_LAYERED_ASYNC_STAGE_MAX_PENDING", "256").strip()
        try:
            return max(0, int(raw))
        except Exception:
            return 256

    def _drop_done_stage_futures_locked(self) -> None:
        done = [f for f in self._async_stage_futures if f.done()]
        for future in done:
            self._async_stage_futures.discard(future)

    def _local_stage_upload_task(self, file_path: str, data: bytes) -> bool:
        start = time.perf_counter()
        try:
            ok = bool(self._local.upload(file_path, data))
            result = "ok" if ok else "local_failed"
        except Exception:
            ok = False
            result = "exception"
        _ttft_log(
            "v1_layered_stage_async",
            path=file_path,
            result=result,
            bytes=len(data),
            elapsed_ms=f"{(time.perf_counter() - start) * 1000.0:.3f}",
        )
        return ok

    def _local_stage_upload_batch_task(
        self, items: list[tuple[str, bytes]]
    ) -> list[bool]:
        return self._upload_items_to_backend(self._local, items)

    def _submit_async_local_stage(self, file_path: str, data: bytes) -> str:
        executor = self._async_stage_executor
        if executor is None:
            return "disabled"
        with self._async_stage_lock:
            self._drop_done_stage_futures_locked()
            if (
                self._async_stage_max_pending > 0
                and len(self._async_stage_futures) >= self._async_stage_max_pending
            ):
                _ttft_log(
                    "v1_layered_stage_async",
                    path=file_path,
                    result="skipped_pending_full",
                    pending=len(self._async_stage_futures),
                    bytes=len(data),
                )
                return "skipped_pending_full"
            future = executor.submit(self._local_stage_upload_task, file_path, data)
            self._async_stage_futures.add(future)

        def _cleanup(done_future: Future[bool]) -> None:
            with self._async_stage_lock:
                self._async_stage_futures.discard(done_future)

        future.add_done_callback(_cleanup)
        return "submitted"

    def _submit_async_local_stage_batch(
        self, items: list[tuple[str, bytes]]
    ) -> str:
        if not items:
            return "empty"
        executor = self._async_stage_executor
        if executor is None:
            return "disabled"
        with self._async_stage_lock:
            self._drop_done_stage_futures_locked()
            if (
                self._async_stage_max_pending > 0
                and len(self._async_stage_futures) >= self._async_stage_max_pending
            ):
                return "skipped_pending_full"
            future = executor.submit(self._local_stage_upload_batch_task, list(items))
            self._async_stage_futures.add(future)

        def _cleanup(done_future: Future) -> None:
            with self._async_stage_lock:
                self._async_stage_futures.discard(done_future)

        future.add_done_callback(_cleanup)
        return "submitted"

    @staticmethod
    def _upload_items_to_backend(
        backend: AbstractStorage,
        items: list[tuple[str, bytes]],
        *,
        executor: Optional[ThreadPoolExecutor] = None,
    ) -> list[bool]:
        if not items:
            return []

        batch_fn = getattr(backend, "upload_batch", None)
        if callable(batch_fn):
            try:
                results = batch_fn(items)
            except Exception:
                results = None
            if results is not None and len(results) == len(items):
                return [bool(item) for item in results]

        if executor is None or len(items) == 1:
            out: list[bool] = []
            for path, data in items:
                try:
                    out.append(bool(backend.upload(path, data)))
                except Exception:
                    out.append(False)
            return out

        futures = [
            executor.submit(backend.upload, path, data)
            for path, data in items
        ]
        out = []
        for future in futures:
            try:
                out.append(bool(future.result()))
            except Exception:
                out.append(False)
        return out

    # -------- AbstractStorage 接口 --------

    def upload(self, file_path: str, data: bytes) -> bool:  # type: ignore[override]
        """远端始终写入；需要缓存的层额外写本地。"""
        trace_start = time.perf_counter()
        use_local = self._should_use_local(file_path)
        # 远端始终写入
        remote_start = time.perf_counter()
        remote_delay_ms = self._inject_remote_delay("write", 1, len(data))
        remote_ok = self._remote.upload(file_path, data)
        remote_elapsed_ms = (time.perf_counter() - remote_start) * 1000.0
        self._log_remote_write(
            file_path=file_path,
            size_bytes=len(data),
            elapsed_ms=remote_elapsed_ms,
            ok=remote_ok,
            use_local=use_local,
        )

        local_ok = True
        local_mode = "none"
        if remote_ok and use_local and self._async_local_write:
            local_start = time.perf_counter()
            local_mode = self._submit_async_local_stage(file_path, data)
            if local_mode == "disabled":
                local_mode = "sync"
                local_ok = self._local.upload(file_path, data)
            local_elapsed_ms = (time.perf_counter() - local_start) * 1000.0
        elif remote_ok and use_local:
            local_start = time.perf_counter()
            local_ok = self._local.upload(file_path, data)
            local_elapsed_ms = (time.perf_counter() - local_start) * 1000.0
            local_mode = "sync"
        else:
            local_elapsed_ms = 0.0

        logger.debug(
            "V1LayeredStorage.upload path=%s use_local=%s remote_ok=%s local_ok=%s",
            file_path,
            use_local,
            remote_ok,
            local_ok,
        )
        _ttft_log(
            "v1_layered_upload",
            path=file_path,
            bytes=len(data),
            use_local=use_local,
            remote_ok=remote_ok,
            local_ok=local_ok,
            local_mode=local_mode,
            remote_delay_ms=f"{remote_delay_ms:.3f}",
            remote_ms=f"{remote_elapsed_ms:.3f}",
            local_ms=f"{local_elapsed_ms:.3f}",
            elapsed_ms=f"{(time.perf_counter() - trace_start) * 1000.0:.3f}",
        )
        return bool(remote_ok and local_ok)

    def upload_batch(self, items: list[tuple[str, bytes]]) -> list[bool]:
        """Batch upload through the layered stack.

        The remote tier receives the full batch first. Front-layer objects are
        then mirrored to the local tier, using local batch support or the
        existing stage executor to avoid a single slow local loop.
        """
        return self._upload_batch(items, with_info=False)

    def upload_batch_with_info(
        self, items: list[tuple[str, bytes]]
    ) -> Optional[list[Optional[tuple[int, int]]]]:
        if not self.asynchronous_append or not callable(
            getattr(self._remote, "upload_batch_with_info", None)
        ):
            return None
        return self._upload_batch(items, with_info=True)

    def _upload_batch(self, items: list[tuple[str, bytes]], *, with_info: bool):
        trace_start = time.perf_counter()
        if not items:
            return []

        use_local_mask = [self._should_use_local(path) for path, _data in items]

        remote_start = time.perf_counter()
        remote_delay_ms = self._inject_remote_delay(
            "write",
            len(items),
            sum(len(data) for _path, data in items),
        )
        if with_info:
            infos = self._remote.upload_batch_with_info(items)
            if infos is None or len(infos) != len(items):
                return [None] * len(items)
            remote_results = [info is not None for info in infos]
        else:
            remote_results = self._upload_items_to_backend(self._remote, items)
        remote_ms = (time.perf_counter() - remote_start) * 1000.0
        if len(remote_results) != len(items):
            remote_results = [False] * len(items)

        if self._remote_write_metrics_log:
            per_item_remote_ms = remote_ms / max(1, len(items))
            for (path, data), remote_ok, use_local in zip(
                items, remote_results, use_local_mask
            ):
                self._log_remote_write(
                    file_path=path,
                    size_bytes=len(data),
                    elapsed_ms=per_item_remote_ms,
                    ok=bool(remote_ok),
                    use_local=bool(use_local),
                )

        local_results_by_idx: dict[int, bool] = {}
        local_ms = 0.0
        local_mode = "none"
        local_items_with_idx = [
            (idx, item)
            for idx, item in enumerate(items)
            if remote_results[idx] and use_local_mask[idx]
        ]
        if local_items_with_idx:
            local_start = time.perf_counter()
            local_items = [item for _idx, item in local_items_with_idx]
            if self._async_local_write:
                local_mode = self._submit_async_local_stage_batch(local_items)
                if local_mode == "disabled":
                    local_mode = "sync"
                    local_results = self._upload_items_to_backend(
                        self._local,
                        local_items,
                    )
                else:
                    local_results = [True] * len(local_items)
            else:
                local_mode = "sync"
                local_results = self._upload_items_to_backend(
                    self._local,
                    local_items,
                    executor=self._async_stage_executor,
                )
            local_ms = (time.perf_counter() - local_start) * 1000.0
            if len(local_results) != len(local_items):
                local_results = [False] * len(local_items)
            local_results_by_idx = {
                idx: bool(ok)
                for (idx, _item), ok in zip(local_items_with_idx, local_results)
            }

        results: list[bool] = []
        for idx, remote_ok in enumerate(remote_results):
            local_ok = local_results_by_idx.get(idx, True)
            results.append(bool(remote_ok and local_ok))

        _ttft_log(
            "v1_layered_upload_batch",
            paths=len(items),
            local_paths=len(local_items_with_idx),
            remote_ok=sum(1 for ok in remote_results if ok),
            local_ok=sum(1 for ok in local_results_by_idx.values() if ok),
            failed=sum(1 for ok in results if not ok),
            local_mode=local_mode,
            remote_delay_ms=f"{remote_delay_ms:.3f}",
            remote_ms=f"{remote_ms:.3f}",
            local_ms=f"{local_ms:.3f}",
            elapsed_ms=f"{(time.perf_counter() - trace_start) * 1000.0:.3f}",
        )
        if with_info:
            return [info if ok else None for info, ok in zip(infos, results)]
        return results

    def upload_with_info(
        self, file_path: str, data: bytes
    ) -> Optional[tuple[int, int]]:
        trace_start = time.perf_counter()
        use_local = self._should_use_local(file_path)
        remote_start = time.perf_counter()
        remote_delay_ms = self._inject_remote_delay("write", 1, len(data))
        remote_info: Optional[tuple[int, int]] = None
        upload_with_info_fn = getattr(self._remote, "upload_with_info", None)
        if callable(upload_with_info_fn):
            try:
                remote_info = upload_with_info_fn(file_path, data)
                remote_ok = remote_info is not None
            except Exception:
                remote_ok = False
        else:
            remote_ok = bool(self._remote.upload(file_path, data))
            if remote_ok:
                remote_info = self.get_record_info(file_path)
        remote_ms = (time.perf_counter() - remote_start) * 1000.0

        local_ok = True
        local_ms = 0.0
        local_mode = "none"
        if remote_ok and use_local:
            local_start = time.perf_counter()
            if self._async_local_write:
                local_mode = self._submit_async_local_stage(file_path, data)
                if local_mode == "disabled":
                    local_mode = "sync"
                    local_ok = bool(self._local.upload(file_path, data))
                else:
                    local_ok = True
            else:
                local_mode = "sync"
                local_ok = bool(self._local.upload(file_path, data))
            local_ms = (time.perf_counter() - local_start) * 1000.0

        _ttft_log(
            "v1_layered_upload_with_info",
            path=file_path,
            bytes=len(data),
            use_local=use_local,
            remote_ok=remote_ok,
            local_ok=local_ok,
            local_mode=local_mode,
            has_info=remote_info is not None,
            remote_delay_ms=f"{remote_delay_ms:.3f}",
            remote_ms=f"{remote_ms:.3f}",
            local_ms=f"{local_ms:.3f}",
            elapsed_ms=f"{(time.perf_counter() - trace_start) * 1000.0:.3f}",
        )
        if not (remote_ok and local_ok):
            return None
        return remote_info

    def get_record_info(self, file_path: str) -> Optional[tuple[int, int]]:
        info_fn = getattr(self._remote, "get_record_info", None)
        if not callable(info_fn):
            return None
        try:
            return info_fn(file_path)
        except Exception:
            return None

    def get_record_info_batch(
        self, file_paths: list[str]
    ) -> Optional[list[Optional[tuple[int, int]]]]:
        info_fn = getattr(self._remote, "get_record_info_batch", None)
        return info_fn(file_paths) if callable(info_fn) else None

    @property
    def asynchronous_append(self) -> bool:
        return bool(getattr(self._remote, "asynchronous_append", False))

    def download(self, file_path: str) -> Optional[bytes]:  # type: ignore[override]
        """优先从本地读取被缓存的层，否则回退到远端。

        当启用 `_stage_remote_to_local` 时，非前层也会先尝试本地；
        若远端命中则异步 best-effort 写入本地，避免 local 回填阻塞 TTFT。
        """
        trace_start = time.perf_counter()
        front_local = self._should_use_local(file_path)
        use_local = front_local or self._stage_remote_to_local
        local_ms = 0.0
        remote_ms = 0.0
        stage_ms = 0.0
        stage_mode = "none"
        if use_local:
            local_start = time.perf_counter()
            should_download_local = front_local
            if not should_download_local:
                try:
                    should_download_local = self._local.exists(file_path)
                except Exception:
                    should_download_local = False
            data = self._local.download(file_path) if should_download_local else None
            local_ms = (time.perf_counter() - local_start) * 1000.0
            if data is not None:
                logger.debug("V1LayeredStorage.download hit local for %s", file_path)
                _ttft_log(
                    "v1_layered_download",
                    path=file_path,
                    result="local_hit",
                    bytes=len(data),
                    use_local=use_local,
                    local_ms=f"{local_ms:.3f}",
                    remote_ms=f"{remote_ms:.3f}",
                    stage_ms=f"{stage_ms:.3f}",
                    elapsed_ms=f"{(time.perf_counter() - trace_start) * 1000.0:.3f}",
                )
                return data

        # 回退到远端
        remote_start = time.perf_counter()
        remote_delay_ms = self._inject_remote_delay("read", 1, 0)
        data = self._remote.download(file_path)
        remote_ms = (time.perf_counter() - remote_start) * 1000.0
        if data is not None:
            logger.debug("V1LayeredStorage.download hit remote for %s", file_path)
            if self._stage_remote_to_local:
                stage_start = time.perf_counter()
                stage_mode = self._submit_async_local_stage(file_path, data)
                stage_ms = (time.perf_counter() - stage_start) * 1000.0
            _ttft_log(
                "v1_layered_download",
                path=file_path,
                result="remote_hit",
                bytes=len(data),
                use_local=use_local,
                local_ms=f"{local_ms:.3f}",
                remote_delay_ms=f"{remote_delay_ms:.3f}",
                remote_ms=f"{remote_ms:.3f}",
                stage_ms=f"{stage_ms:.3f}",
                stage_mode=stage_mode,
                elapsed_ms=f"{(time.perf_counter() - trace_start) * 1000.0:.3f}",
            )
        else:
            _ttft_log(
                "v1_layered_download",
                path=file_path,
                result="miss",
                bytes=0,
                use_local=use_local,
                local_ms=f"{local_ms:.3f}",
                remote_delay_ms=f"{remote_delay_ms:.3f}",
                remote_ms=f"{remote_ms:.3f}",
                stage_ms=f"{stage_ms:.3f}",
                elapsed_ms=f"{(time.perf_counter() - trace_start) * 1000.0:.3f}",
            )
        return data

    def read_layer_into(self, targets: list[LayerRead]) -> Optional[int]:
        # Keep the ordinary path for tier placement, prefetch and delay experiments.
        if (self._stage_remote_to_local or self._remote_read_delay_ms
                or any(self._should_use_local(t.path) for t in targets)):
            return None
        read = getattr(self._remote, "read_layer_into", None)
        return read(targets) if callable(read) else None

    def download_batch(self, file_paths: list[str]) -> list[Optional[bytes]]:
        trace_start = time.perf_counter()
        if not file_paths:
            return []

        results: list[Optional[bytes]] = [None] * len(file_paths)
        remote_items: list[tuple[int, str]] = []
        local_hits = 0
        local_ms = 0.0
        stage_submit_ms = 0.0

        for idx, file_path in enumerate(file_paths):
            front_local = self._should_use_local(file_path)
            use_local = front_local or self._stage_remote_to_local
            if not use_local:
                remote_items.append((idx, file_path))
                continue
            local_start = time.perf_counter()
            should_download_local = front_local
            if not should_download_local:
                try:
                    should_download_local = self._local.exists(file_path)
                except Exception:
                    should_download_local = False
            data = self._local.download(file_path) if should_download_local else None
            local_ms += (time.perf_counter() - local_start) * 1000.0
            if data is None:
                remote_items.append((idx, file_path))
                continue
            results[idx] = data
            local_hits += 1

        remote_hits = 0
        remote_ms = 0.0
        remote_delay_ms = 0.0
        if remote_items:
            remote_paths = [path for _idx, path in remote_items]
            remote_start = time.perf_counter()
            remote_delay_ms = self._inject_remote_delay(
                "read",
                len(remote_paths),
                0,
            )
            batch_fn = getattr(self._remote, "download_batch", None)
            if callable(batch_fn):
                try:
                    remote_list = batch_fn(remote_paths)
                except Exception:
                    remote_list = None
            else:
                remote_list = None
            if remote_list is None or len(remote_list) != len(remote_paths):
                remote_list = [self._remote.download(path) for path in remote_paths]
            remote_ms = (time.perf_counter() - remote_start) * 1000.0

            for (idx, path), data in zip(remote_items, remote_list):
                if data is None:
                    continue
                results[idx] = data
                remote_hits += 1
                if self._stage_remote_to_local:
                    stage_start = time.perf_counter()
                    self._submit_async_local_stage(path, data)
                    stage_submit_ms += (time.perf_counter() - stage_start) * 1000.0

        _ttft_log(
            "v1_layered_download_batch",
            paths=len(file_paths),
            local_hits=local_hits,
            remote_hits=remote_hits,
            misses=sum(1 for item in results if item is None),
            local_ms=f"{local_ms:.3f}",
            remote_delay_ms=f"{remote_delay_ms:.3f}",
            remote_ms=f"{remote_ms:.3f}",
            stage_ms=f"{stage_submit_ms:.3f}",
            elapsed_ms=f"{(time.perf_counter() - trace_start) * 1000.0:.3f}",
        )
        return results

    def download_by_offset(
        self, file_path: str, offset: int, size: int
    ) -> Optional[bytes]:
        trace_start = time.perf_counter()
        front_local = self._should_use_local(file_path)
        use_local = front_local or self._stage_remote_to_local
        local_ms = 0.0
        remote_ms = 0.0
        stage_ms = 0.0
        stage_mode = "none"

        if use_local:
            local_start = time.perf_counter()
            should_download_local = front_local
            if not should_download_local:
                try:
                    should_download_local = self._local.exists(file_path)
                except Exception:
                    should_download_local = False
            data = self._local.download(file_path) if should_download_local else None
            local_ms = (time.perf_counter() - local_start) * 1000.0
            if data is not None:
                _ttft_log(
                    "v1_layered_download_offset",
                    path=file_path,
                    result="local_hit",
                    bytes=len(data),
                    local_ms=f"{local_ms:.3f}",
                    remote_ms=f"{remote_ms:.3f}",
                    stage_ms=f"{stage_ms:.3f}",
                    elapsed_ms=f"{(time.perf_counter() - trace_start) * 1000.0:.3f}",
                )
                return data

        remote_start = time.perf_counter()
        remote_delay_ms = self._inject_remote_delay("read", 1, int(size or 0))
        offset_fn = getattr(self._remote, "download_by_offset", None)
        if callable(offset_fn):
            try:
                data = offset_fn(file_path, offset, size)
            except Exception:
                data = None
        else:
            data = None
        if data is None:
            data = self._remote.download(file_path)
        remote_ms = (time.perf_counter() - remote_start) * 1000.0
        if data is not None and self._stage_remote_to_local:
            stage_start = time.perf_counter()
            stage_mode = self._submit_async_local_stage(file_path, data)
            stage_ms = (time.perf_counter() - stage_start) * 1000.0

        _ttft_log(
            "v1_layered_download_offset",
            path=file_path,
            result="remote_hit" if data is not None else "miss",
            bytes=len(data) if data is not None else 0,
            local_ms=f"{local_ms:.3f}",
            remote_delay_ms=f"{remote_delay_ms:.3f}",
            remote_ms=f"{remote_ms:.3f}",
            stage_ms=f"{stage_ms:.3f}",
            stage_mode=stage_mode,
            elapsed_ms=f"{(time.perf_counter() - trace_start) * 1000.0:.3f}",
        )
        return data

    def download_by_offset_batch(
        self, specs: list[tuple[str, int, int]]
    ) -> list[Optional[bytes]]:
        trace_start = time.perf_counter()
        if not specs:
            return []

        results: list[Optional[bytes]] = [None] * len(specs)
        remote_items: list[tuple[int, tuple[str, int, int]]] = []
        local_hits = 0
        local_ms = 0.0

        for idx, (file_path, offset, size) in enumerate(specs):
            front_local = self._should_use_local(file_path)
            use_local = front_local or self._stage_remote_to_local
            if not use_local:
                remote_items.append((idx, (file_path, offset, size)))
                continue
            local_start = time.perf_counter()
            should_download_local = front_local
            if not should_download_local:
                try:
                    should_download_local = self._local.exists(file_path)
                except Exception:
                    should_download_local = False
            data = self._local.download(file_path) if should_download_local else None
            local_ms += (time.perf_counter() - local_start) * 1000.0
            if data is None:
                remote_items.append((idx, (file_path, offset, size)))
                continue
            results[idx] = data
            local_hits += 1

        remote_hits = 0
        remote_ms = 0.0
        remote_delay_ms = 0.0
        stage_submit_ms = 0.0
        if remote_items:
            remote_specs = [spec for _idx, spec in remote_items]
            remote_start = time.perf_counter()
            remote_delay_ms = self._inject_remote_delay(
                "read",
                len(remote_specs),
                sum(int(size or 0) for _path, _offset, size in remote_specs),
            )
            batch_fn = getattr(self._remote, "download_by_offset_batch", None)
            raw_list: Optional[list[Optional[bytes]]] = None
            if callable(batch_fn):
                try:
                    raw_list = batch_fn(remote_specs)
                except Exception:
                    raw_list = None
            if raw_list is None or len(raw_list) != len(remote_specs):
                single_fn = getattr(self._remote, "download_by_offset", None)
                if callable(single_fn):
                    raw_list = [
                        single_fn(path, offset, size)
                        for path, offset, size in remote_specs
                    ]
                else:
                    raw_list = [self._remote.download(path) for path, _offset, _size in remote_specs]
            remote_ms = (time.perf_counter() - remote_start) * 1000.0

            for (idx, (path, _offset, _size)), data in zip(remote_items, raw_list):
                if data is None:
                    continue
                results[idx] = data
                remote_hits += 1
                if self._stage_remote_to_local:
                    stage_start = time.perf_counter()
                    self._submit_async_local_stage(path, data)
                    stage_submit_ms += (time.perf_counter() - stage_start) * 1000.0

        _ttft_log(
            "v1_layered_download_offset_batch",
            paths=len(specs),
            local_hits=local_hits,
            remote_hits=remote_hits,
            misses=sum(1 for item in results if item is None),
            local_ms=f"{local_ms:.3f}",
            remote_delay_ms=f"{remote_delay_ms:.3f}",
            remote_ms=f"{remote_ms:.3f}",
            stage_ms=f"{stage_submit_ms:.3f}",
            elapsed_ms=f"{(time.perf_counter() - trace_start) * 1000.0:.3f}",
        )
        return results

    def exists(self, file_path: str) -> bool:  # type: ignore[override]
        """本地/远端只要有一个存在即认为存在。"""
        use_local = self._should_use_local(file_path) or self._stage_remote_to_local
        if use_local and self._local.exists(file_path):
            return True
        return self._remote.exists(file_path)

    def close(self) -> None:
        if self._async_stage_executor is not None:
            self._async_stage_executor.shutdown(wait=True)
        try:
            # External backends can implement the older interface without close.
            close = getattr(self._remote, "close", None)
            if callable(close):
                close()
        finally:
            self._local.close()

    def flush_for_publication(self) -> None:
        # Never publish offsets after an unconfirmed append. Ordinary cleanup
        # keeps its original best-effort semantics.
        for backend in (self._local, self._remote):
            flush = getattr(backend, "flush", None)
            if callable(flush):
                flush()

    def flush(self) -> None:
        for backend in (self._local, self._remote):
            flush_fn = getattr(backend, "flush", None)
            if not callable(flush_fn):
                continue
            try:
                flush_fn()
            except Exception:
                pass

    # -------- staging helpers --------
    def stage_remote_to_local(self, file_path: str) -> bool:
        """Best-effort stage: ensure data is present in local tier.

        Returns True if local already had the file or stage succeeds.
        """
        trace_start = time.perf_counter()
        if not self._stage_remote_to_local:
            return False
        if self._local.exists(file_path):
            _ttft_log(
                "v1_layered_stage",
                path=file_path,
                result="local_exists",
                elapsed_ms=f"{(time.perf_counter() - trace_start) * 1000.0:.3f}",
            )
            return True
        remote_start = time.perf_counter()
        remote_delay_ms = self._inject_remote_delay("read", 1, 0)
        data = self._remote.download(file_path)
        remote_ms = (time.perf_counter() - remote_start) * 1000.0
        if data is None:
            _ttft_log(
                "v1_layered_stage",
                path=file_path,
                result="remote_miss",
                remote_delay_ms=f"{remote_delay_ms:.3f}",
                remote_ms=f"{remote_ms:.3f}",
                elapsed_ms=f"{(time.perf_counter() - trace_start) * 1000.0:.3f}",
            )
            return False
        try:
            local_start = time.perf_counter()
            ok = bool(self._local.upload(file_path, data))
            local_ms = (time.perf_counter() - local_start) * 1000.0
            _ttft_log(
                "v1_layered_stage",
                path=file_path,
                result="ok" if ok else "local_failed",
                bytes=len(data),
                remote_delay_ms=f"{remote_delay_ms:.3f}",
                remote_ms=f"{remote_ms:.3f}",
                local_ms=f"{local_ms:.3f}",
                elapsed_ms=f"{(time.perf_counter() - trace_start) * 1000.0:.3f}",
            )
            return ok
        except Exception:
            _ttft_log(
                "v1_layered_stage",
                path=file_path,
                result="exception",
                remote_delay_ms=f"{remote_delay_ms:.3f}",
                remote_ms=f"{remote_ms:.3f}",
                elapsed_ms=f"{(time.perf_counter() - trace_start) * 1000.0:.3f}",
            )
            return False

    def stage_remote_to_local_batch(
        self, file_paths: list[str]
    ) -> list[bool]:
        trace_start = time.perf_counter()
        if not file_paths:
            return []
        if not self._stage_remote_to_local:
            return [False] * len(file_paths)

        missing_idx: list[int] = []
        results = [False] * len(file_paths)
        for i, p in enumerate(file_paths):
            try:
                if self._local.exists(p):
                    results[i] = True
                else:
                    missing_idx.append(i)
            except Exception:
                missing_idx.append(i)

        if not missing_idx:
            _ttft_log(
                "v1_layered_stage_batch",
                paths=len(file_paths),
                missing=0,
                elapsed_ms=f"{(time.perf_counter() - trace_start) * 1000.0:.3f}",
            )
            return results

        missing_paths = [file_paths[i] for i in missing_idx]
        raw_list: Optional[list[Optional[bytes]]] = None
        remote_start = time.perf_counter()
        remote_delay_ms = self._inject_remote_delay("read", len(missing_paths), 0)
        batch_fn = getattr(self._remote, "download_batch", None)
        if callable(batch_fn):
            try:
                raw_list = batch_fn(missing_paths)
            except Exception:
                raw_list = None
        if raw_list is None or len(raw_list) != len(missing_paths):
            raw_list = [self._remote.download(p) for p in missing_paths]
        remote_ms = (time.perf_counter() - remote_start) * 1000.0

        local_ms = 0.0
        hit_count = 0
        for idx, raw in zip(missing_idx, raw_list):
            if raw is None:
                results[idx] = False
                continue
            hit_count += 1
            try:
                local_start = time.perf_counter()
                results[idx] = bool(self._local.upload(file_paths[idx], raw))
                local_ms += (time.perf_counter() - local_start) * 1000.0
            except Exception:
                results[idx] = False
        _ttft_log(
            "v1_layered_stage_batch",
            paths=len(file_paths),
            missing=len(missing_paths),
            remote_hits=hit_count,
            remote_delay_ms=f"{remote_delay_ms:.3f}",
            remote_ms=f"{remote_ms:.3f}",
            local_ms=f"{local_ms:.3f}",
            elapsed_ms=f"{(time.perf_counter() - trace_start) * 1000.0:.3f}",
        )
        return results

    def pack_kv_data(  # type: ignore[override]
        self,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        input_tokens: torch.Tensor,
        roi: torch.Tensor,
    ) -> bytes:
        """v0 兼容接口：直接委托给远端后端。"""
        if hasattr(self._remote, "pack_kv_data"):
            return self._remote.pack_kv_data(k_cache, v_cache, input_tokens, roi)  # type: ignore[no-any-return]
        # 后备：使用本地后端（理论上 v1_layered 只在 v1 路径使用，不依赖该接口）
        return self._local.pack_kv_data(k_cache, v_cache, input_tokens, roi)

    def unpack_kv_data(  # type: ignore[override]
        self, data: bytes
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """v0 兼容接口：直接委托给远端后端。"""
        if hasattr(self._remote, "unpack_kv_data"):
            return self._remote.unpack_kv_data(data)  # type: ignore[no-any-return]
        return self._local.unpack_kv_data(data)

    # 可选：删除时同时尝试删除本地和远端
    def delete(self, file_path: str) -> bool:
        local_ok = True
        remote_ok = True
        del_local = getattr(self._local, "delete", None)
        del_remote = getattr(self._remote, "delete", None)
        if callable(del_local):
            try:
                local_ok = bool(del_local(file_path))
            except Exception:
                local_ok = False
        if callable(del_remote):
            try:
                remote_ok = bool(del_remote(file_path))
            except Exception:
                remote_ok = False
        return bool(local_ok and remote_ok)
