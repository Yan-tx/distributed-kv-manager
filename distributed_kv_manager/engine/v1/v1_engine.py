from __future__ import annotations

import logging
import json
import os
import threading
import hashlib
import sys
import time
import struct
from array import array
from collections import deque
from contextlib import contextmanager, nullcontext
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from typing import Any, Iterator, Optional

import safetensors.torch
from . import packed_kv, live_prefix, kv_move, latency
from .write_pipeline import WritePipeline
from .copy_fence import CopyFence
from .publish_state import FinalBatch
from . import branch

try:
    from ._raw_join import join_raw as _parallel_join
except ImportError:
    _parallel_join = None
import torch

from .base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
)
from distributed_kv_manager.config_loader import load_config_from_json
from distributed_kv_manager.metadata.etcd import KVMetadataManager, KVMetadata
from distributed_kv_manager.metadata.v1.metadata import V1MetadataClient
from distributed_kv_manager.storage.v1.layer_read import LayerRead
from distributed_kv_manager.engine.v1 import attention_entry
from distributed_kv_manager.storage.v1.storage import V1Storage, create_v1_storage

try:
    from vllm.logger import init_logger as _vllm_init_logger  # type: ignore

    logger = _vllm_init_logger(__name__)
except Exception:  # pragma: no cover
    logger = logging.getLogger(__name__)


def _ttft_trace_enabled() -> bool:
    return str(os.getenv("DKV_TTFT_TRACE", "0")).lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _ttft_log(event: str, **fields: Any) -> None:
    if not _ttft_trace_enabled():
        return
    parts = [f"{k}={v}" for k, v in fields.items()]
    msg = f"[ttft_trace] event={event} {' '.join(parts)}"
    logger.info(msg)
    print(msg, flush=True)


# ---------------- Data structures ----------------


@dataclass
class _ReqMeta:
    req_id: str
    token_ids: torch.Tensor
    slot_mapping: torch.Tensor
    is_store: bool
    mm_hashes: list[str]
    folder_abs: Optional[str] = None
    # Ranges always use global prefix coordinates. A local STORE carries only
    # [start, end) in token_ids and slot_mapping; never slice it twice.
    radix_chunk_ranges: Optional[list[tuple[int, int, str]]] = None
    store_slots_local: bool = False
    live_source: Optional[live_prefix.Source] = None
    branch_path: Optional[branch.Path] = None
    donor: Optional[branch.Slice] = None

    @staticmethod
    def make_meta(
        req_id: str,
        token_ids: list[int],
        block_ids: list[int],
        block_size: int,
        is_store: bool,
        mm_hashes: list[str],
        folder_abs: Optional[str] = None,
        radix_chunk_ranges: Optional[list[tuple[int, int, str]]] = None,
        store_slots_local: bool = False,
    ) -> "_ReqMeta":
        valid_num_tokens = _align_to_block_size(len(token_ids), block_size)
        token_ids_tensor = torch.tensor(token_ids, dtype=torch.int64)[:valid_num_tokens]
        block_ids_tensor = torch.tensor(block_ids, dtype=torch.int64)
        num_blocks = int(block_ids_tensor.shape[0])
        block_offsets = torch.arange(0, block_size)
        slot_mapping = (
            block_offsets.reshape((1, block_size))
            + block_ids_tensor.reshape((num_blocks, 1)) * block_size
        )
        slot_mapping = slot_mapping.flatten()[:valid_num_tokens]
        return _ReqMeta(
            req_id=req_id,
            token_ids=token_ids_tensor,
            slot_mapping=slot_mapping,
            is_store=is_store,
            mm_hashes=mm_hashes,
            folder_abs=folder_abs,
            radix_chunk_ranges=radix_chunk_ranges,
            store_slots_local=store_slots_local,
        )


@dataclass
class _V1Metadata(KVConnectorMetadata):
    requests: list[_ReqMeta] = field(default_factory=list)
    more_prompt: bool = False
    defer_after_restore: bool = False
    decode_only: bool = False
    deadlines_ns: dict[str, int] = field(default_factory=dict)
    # TODO: 按层流水化时可扩展字段：
    # - reqs_to_load_layers: dict[req_id, dict[layer_name, TransferSpecLike]]
    # - reqs_to_store_layers: dict[req_id, dict[layer_name, TransferSpecLike]]
    # 填充位置：Scheduler.build_connector_meta；消费位置：start_load_kv / wait_for_layer_load / save_kv_layer

    def add_request(
        self,
        req_id: str,
        token_ids: list[int],
        block_ids: list[int],
        block_size: int,
        is_store: bool,
        mm_hashes: list[str],
        folder_abs: Optional[str] = None,
        radix_chunk_ranges: Optional[list[tuple[int, int, str]]] = None,
        store_slots_local: bool = False,
    ) -> None:
        self.requests.append(
            _ReqMeta.make_meta(
                req_id,
                token_ids,
                block_ids,
                block_size,
                is_store,
                mm_hashes,
                folder_abs=folder_abs,
                radix_chunk_ranges=radix_chunk_ranges,
                store_slots_local=store_slots_local,
            )
        )


@dataclass
class _RadixMatch:
    matched_tokens: int
    matched_index: int
    matched_hash: Optional[str]
    chunk_ends: list[int]
    chunk_hashes: list[str]
    donor: Optional[branch.Slice] = None


@dataclass
class _PendingMeta:
    num_tokens: int
    total_size: int
    failed: bool
    layer_paths: dict[str, str] = field(default_factory=dict)
    branch_path: Optional[branch.Path] = None


@dataclass
class _BufferedWrite:
    req_id: str
    folder_abs: str
    rel_path: str
    data: bytes
    num_tokens: int


@dataclass
class _LayerWriteTask:
    req_id: str
    rel_path: str
    folder_abs: str
    data: bytes
    num_tokens: int
    layer_name: str
    fmt: str
    token_ids: torch.Tensor
    mm_hashes: list[str]
    branch_path: Optional[branch.Path] = None


@dataclass
class _LayerWritePlan:
    rel_path: str
    folder_abs: str
    num_tokens: int
    layer_name: str
    fmt: str
    kv_layer: torch.Tensor
    attn_metadata: Any
    req: _ReqMeta
    ready_event: Optional[torch.cuda.Event] = None
    fence: Optional[CopyFence] = None


@dataclass
class _SaveStagingSlot:
    host: torch.Tensor
    device: torch.Tensor
    host_slots: torch.Tensor
    slots: torch.Tensor
    stream: torch.cuda.Stream
    copied: torch.cuda.Event
    save_copied: Optional[torch.cuda.Event] = None


@dataclass
class _DirectLayer:
    """One attempt. The staging slot stays private until every range checks out."""

    paths: list[str]
    followers: tuple[_ReqMeta, ...] = ()
    from_file: int = 0
    read_ms: float = 0.0
    overlapped: int = 0

    def __len__(self) -> int:
        return len(self.paths)


# ---------------- Engine (connector) implementation ----------------


class V1KVEngineImpl(KVConnectorBase_V1):
    """V1 KV connector for vLLM v1 external cache.
    """

    def __init__(self, vllm_config: Any, role: KVConnectorRole):
        super().__init__(vllm_config, role)
        self.vllm_config = vllm_config
        self._resident = None
        self._direct_prefix = os.getenv('DKV_DIRECT_PREFIX') == '1'
        self._direct_hits = {}
        if self._direct_prefix and not live_prefix.supported(vllm_config, direct=True):
            raise ValueError('unsupported DKV direct prefix configuration')
        try:
            bs = getattr(getattr(vllm_config, "cache_config", None), "block_size", 16)
        except Exception:
            bs = 16
        self._block_size = int(bs)
        self._requests_need_load: dict[str, Any] = {}
        self._radix_matches: dict[str, _RadixMatch] = {}
        # Scheduler only. Retain *logical* checkpoint identities for a running
        # prompt, never worker page tables, load permissions or device slots.
        self._prompt_plans: dict[str, tuple[list[int], list[str], _RadixMatch]] = {}
        self._pending_meta: dict[str, _PendingMeta] = {}
        self._pending_meta_lock = threading.Lock()
        self._pending_write_lock = threading.Lock()
        self._pending_write_shards: list[dict[str, _LayerWritePlan]] = [{}]
        self._pending_write_shard_locks: list[threading.Lock] = [threading.Lock()]
        self._pending_write_shard_scheduled: list[bool] = [False]
        self._offset_meta_cache: dict[str, tuple[int, int, str]] = {}
        self._offset_meta_cache_lock = threading.Lock()
        self._offset_manifest_cache: dict[
            str, dict[str, tuple[str, Optional[int], Optional[int], str]]
        ] = {}
        self._offset_manifest_pending: dict[
            str, dict[str, tuple[str, Optional[int], Optional[int], str]]
        ] = {}
        self._offset_manifest_lock = threading.Lock()
        try:
            self._offset_meta_cache_max = max(
                0, int(os.getenv("DKV_OFFSET_META_CACHE_MAX", "65536"))
            )
        except Exception:
            self._offset_meta_cache_max = 65536
        try:
            self._offset_manifest_cache_max = max(
                0, int(os.getenv("DKV_OFFSET_MANIFEST_CACHE_MAX", "8192"))
            )
        except Exception:
            self._offset_manifest_cache_max = 8192
        self._write_reserved_tokens: dict[str, int] = {}
        self._write_committed_tokens: dict[str, int] = {}
        self._request_store_emitted_tokens: dict[str, int] = {}
        self._request_store_target_tokens: dict[str, int] = {}
        self._pending_store_reqs: dict[tuple[Any, ...], _ReqMeta] = {}
        self._pending_store_lock = threading.Lock()
        self._pending_store_revision = 0
        self._planned_store_revisions: dict[str, int] = {}
        self._writing_meta_marked: set[str] = set()
        self._writing_meta_lock = threading.Lock()
        self._async_store_pending_req_ids: set[str] = set()
        self._async_store_started_req_ids: set[str] = set()
        self._async_store_finished_req_ids: set[str] = set()
        self._async_store_cleanup_req_ids: set[str] = set()
        self._async_store_lock = threading.Lock()
        self._store_submission_lock = threading.Lock()
        self._store_forward_in_progress = False
        self._closing = threading.Event()
        self._prefetch_thread: Optional[threading.Thread] = None
        self._async_store_finalizer_lock = threading.Lock()
        self._async_store_finalizer_thread: Optional[threading.Thread] = None
        self._requests: dict[str, Any] = {}
        self._request_block_ids: dict[str, list[int]] = {}

        self._storage_path = self._resolve_dkv_path(vllm_config) or "/tmp/kvcache/v1"
        logger.info("[v1_engine] dkv_storage_path=%s", self._storage_path)

        # v1 storage backend (A1) + metadata (B1)
        self._v1_storage: Optional[V1Storage] = None
        self._v1_meta: Optional[V1MetadataClient] = None
        self._v1_kv_expire_time: int = 0
        self._radix_enable = False
        self._radix_chunk_strategy = "semantic"
        self._radix_chunk_tokens = 128
        self._radix_chunk_min_tokens = 64
        self._radix_chunk_max_tokens = 192
        self._radix_boundary_mode = "paragraph_first"
        self._radix_boundary_detect = "token_id_then_decode"
        self._radix_boundary_pick = "near_min"
        self._radix_paragraph_breaks = ["\n\n", "\r\n\r\n"]
        self._radix_single_newline_as_sentence_end = False
        self._radix_punct_token_ids: dict[str, set[int]] = {}
        self._radix_punct_texts: dict[str, list[str]] = {
            "sentence_end": [".", "!", "?"],
            "clause": [";", ":"],
            "comma": [","],
        }
        self._radix_store_intermediate = True
        self._radix_store_every_n = 1
        self._radix_chunked_storage = False
        self._radix_compact_store_meta = False
        self._batch_publish = False
        self._radix_request_batch_io = True
        self._radix_profile = False
        self._radix_profile_every = 1
        self._radix_profile_count = 0
        self._radix_buffered_writes = False
        self._radix_buffered_max_bytes = 0
        self._radix_serialize_format = "safetensors"
        self._radix_offset_meta = False
        self._pinned_cpu_save = False
        self._offset_meta_legacy_write = False
        self._offset_manifest_enabled = True
        self._offset_batch_read = False
        self._allow_partial_ready_match = False
        self._v1_meta_batch_probe = False
        self._cross_layer_batch_load = True
        self._cross_layer_preload_raw = False
        try:
            from types import SimpleNamespace

            # 优先用 config.json 里的 kv_transfer_config
            try:
                cfg_path = self._get_config_path(vllm_config)
                if cfg_path:
                    self._config_dir = os.path.dirname(os.path.abspath(cfg_path))
                else:
                    self._config_dir = os.getcwd()
                cfg_json = load_config_from_json(cfg_path) if cfg_path else load_config_from_json()
                kvt_json = getattr(cfg_json, "kv_transfer_config", None)
            except Exception:
                self._config_dir = os.getcwd()
                kvt_json = None

            if kvt_json is not None:
                if getattr(kvt_json, "storage_dir", None) is None:
                    setattr(kvt_json, "storage_dir", self._storage_path)
                if getattr(kvt_json, "local_dir", None) is None:
                    setattr(kvt_json, "local_dir", self._storage_path)
                effective_kvt = kvt_json
            else:
                # 退回到 vLLM 自带的 kv_transfer_config
                kvt_cfg = getattr(vllm_config, "kv_transfer_config", None)
                if kvt_cfg is not None:
                    if getattr(kvt_cfg, "storage_dir", None) is None:
                        setattr(kvt_cfg, "storage_dir", self._storage_path)
                    if getattr(kvt_cfg, "local_dir", None) is None:
                        setattr(kvt_cfg, "local_dir", self._storage_path)
                    effective_kvt = kvt_cfg
                else:
                    # 再退回：完全没配时使用 local
                    effective_kvt = SimpleNamespace(
                        storage_type="local",
                        storage_dir=self._storage_path,
                        local_dir=self._storage_path,
                    )

            self._kv_transfer_config = effective_kvt
            cfg = SimpleNamespace(kv_transfer_config=effective_kvt)
            self._v1_storage = create_v1_storage(cfg)
            logger.info(
                "[v1_engine] v1_storage backend initialized for %s (storage_type=%s)",
                self._storage_path,
                getattr(effective_kvt, "storage_type", "local"),
            )

            self._radix_enable = bool(
                self._get_kv_transfer_value("radix_enable", False)
            )
            self._radix_chunk_strategy = str(
                self._get_kv_transfer_value("radix_chunk_strategy", "semantic")
            ).lower()
            self._radix_chunk_tokens = self._get_int_config(
                "radix_chunk_tokens", 128
            )
            self._radix_chunk_min_tokens = self._get_int_config(
                "radix_chunk_min_tokens", 64
            )
            self._radix_chunk_max_tokens = self._get_int_config(
                "radix_chunk_max_tokens", 192
            )
            self._radix_boundary_mode = str(
                self._get_kv_transfer_value(
                    "radix_chunk_boundary_mode", "paragraph_first"
                )
            ).lower()
            self._radix_boundary_detect = str(
                self._get_kv_transfer_value(
                    "radix_chunk_boundary_detect", "token_id_then_decode"
                )
            ).lower()
            self._radix_boundary_pick = str(
                self._get_kv_transfer_value(
                    "radix_chunk_boundary_pick", "near_min"
                )
            ).lower()
            self._radix_paragraph_breaks = self._get_list_config(
                "radix_chunk_paragraph_breaks", ["\n\n", "\r\n\r\n"]
            )
            self._radix_single_newline_as_sentence_end = bool(
                self._get_kv_transfer_value(
                    "radix_chunk_treat_single_newline_as_sentence_end", False
                )
            )
            self._radix_punct_token_ids = self._normalize_punct_token_ids(
                self._get_dict_config("radix_chunk_punct_token_ids", {})
            )
            self._radix_punct_texts = self._normalize_punct_texts(
                self._get_dict_config(
                    "radix_chunk_punct_texts",
                    {
                        "sentence_end": [".", "!", "?"],
                        "clause": [";", ":"],
                        "comma": [","],
                    },
                )
            )
            self._radix_store_intermediate = bool(
                self._get_kv_transfer_value("radix_store_intermediate", True)
            )
            self._radix_store_every_n = max(
                1,
                self._get_int_config("radix_store_every_n_chunks", 1),
            )
            radix_append_storage = bool(
                self._get_kv_transfer_value("radix_append_storage", False)
            )
            self._radix_chunked_storage = bool(
                self._get_kv_transfer_value(
                    "radix_chunked_storage",
                    radix_append_storage,
                )
            )
            # A fixed chunk is the fine matching unit. At most one extra
            # checkpoint is allowed in the unfinished group at the end.
            self._radix_tail_checkpoint = (
                self._get_kv_transfer_value("radix_tail_checkpoint", False) is True
                and self._radix_enable and self._radix_chunked_storage
                and self._radix_store_intermediate and self._radix_store_every_n > 1
                and self._radix_chunk_strategy == "fixed"
                and self._radix_chunk_tokens > 0 and self._block_size > 0
                and self._radix_chunk_tokens % self._block_size == 0
            )
            compact = self._get_kv_transfer_value("radix_compact_store_meta", False)
            self._radix_compact_store_meta = (
                self._radix_enable and self._radix_chunked_storage
                and str(compact).strip().lower() in ("1", "true", "yes", "on")
            )
            self._radix_request_batch_io = bool(
                self._get_kv_transfer_value("radix_request_batch_io", True)
            )
            self._v1_meta_batch_probe = bool(
                int(
                    os.getenv(
                        "DKV_V1_METADATA_BATCH_PROBE",
                        "1"
                        if self._get_kv_transfer_value(
                            "v1_metadata_batch_probe",
                            True,
                        )
                        else "0",
                    )
                )
            )
            self._cross_layer_batch_load = bool(
                int(
                    os.getenv(
                        "DKV_V1_CROSS_LAYER_BATCH_LOAD",
                        "1"
                        if self._get_kv_transfer_value(
                            "v1_cross_layer_batch_load",
                            True,
                        )
                        else "0",
                    )
                )
            )
            self._cross_layer_preload_raw = bool(
                int(
                    os.getenv(
                        "DKV_V1_CROSS_LAYER_PRELOAD_RAW",
                        "1"
                        if self._get_kv_transfer_value(
                            "v1_cross_layer_preload_raw",
                            False,
                        )
                        else "0",
                    )
                )
            )
            try:
                self._radix_profile = bool(
                    int(os.getenv("DKV_RADIX_PROFILE", "0"))
                ) or bool(self._get_kv_transfer_value("radix_profile", False))
            except Exception:
                self._radix_profile = bool(
                    self._get_kv_transfer_value("radix_profile", False)
                )
            try:
                self._radix_profile_every = int(
                    os.getenv("DKV_RADIX_PROFILE_EVERY", "1")
                )
            except Exception:
                self._radix_profile_every = 1

            self._radix_buffered_writes = bool(
                self._get_kv_transfer_value("radix_buffered_writes", False)
            )
            self._radix_buffered_max_bytes = self._get_optional_int_config(
                "radix_buffered_max_bytes"
            )
            if self._radix_buffered_max_bytes is None:
                self._radix_buffered_max_bytes = 0
            self._radix_serialize_format = str(
                self._get_kv_transfer_value("radix_serialize_format", "safetensors")
            ).lower()
            if self._radix_serialize_format == "kvbin":
                self._radix_serialize_format = "raw"
            if self._radix_serialize_format not in ("safetensors", "raw"):
                self._radix_serialize_format = "safetensors"
            self._radix_offset_meta = bool(
                self._get_kv_transfer_value("radix_offset_meta", False)
            )
            self._pinned_cpu_save = bool(
                self._get_kv_transfer_value("v1_pinned_cpu_save", False)
            )
            self._offset_meta_legacy_write = bool(
                int(
                    os.getenv(
                        "DKV_OFFSET_META_LEGACY_WRITE",
                        "1"
                        if self._get_kv_transfer_value(
                            "offset_meta_legacy_write",
                            False,
                        )
                        else "0",
                    )
                )
            )
            self._offset_manifest_enabled = bool(
                int(
                    os.getenv(
                        "DKV_V1_OFFSET_MANIFEST",
                        "1"
                        if self._get_kv_transfer_value(
                            "v1_offset_manifest",
                            True,
                        )
                        else "0",
                    )
                )
            )
            self._offset_batch_read = bool(
                int(
                    os.getenv(
                        "DKV_V1_OFFSET_BATCH_READ",
                        "1"
                        if self._get_kv_transfer_value(
                            "v1_offset_batch_read",
                            False,
                        )
                        else "0",
                    )
                )
            )
            self._allow_partial_ready_match = bool(
                self._get_kv_transfer_value("research_allow_partial_ready_match", False)
            )

            # 初始化 v1 元数据 (etcd). 如果失败则视为关闭 External Cache
            try:
                endpoints = getattr(
                    self._kv_transfer_config, "etcd_endpoints", ["127.0.0.1:2379"]
                )
                prefix = (
                    str(
                        self._get_kv_transfer_value(
                            "radix_meta_prefix", "/kvmeta_v1/radix"
                        )
                    )
                    if self._radix_enable
                    else "/kvmeta_v1"
                )
                self._v1_kv_expire_time = int(
                    getattr(self._kv_transfer_config, "kv_expire_time", 0)
                )
                meta_manager = KVMetadataManager(endpoints=endpoints, prefix=prefix)
                if (
                    self._get_kv_transfer_value("v1_batch_publish", False) is True
                    and self._radix_enable and self._radix_chunked_storage
                    and self._radix_offset_meta and self._offset_manifest_enabled
                    and not self._offset_meta_legacy_write and len(endpoints) <= 1
                ):
                    client = meta_manager.connection_pool.get_connection()
                    # [] explicitly selects the local cross-process SQLite backend.
                    method = "transaction" if endpoints else "put_many"
                    self._batch_publish = callable(getattr(client, method, None))
                    meta_manager.batch_reads = self._batch_publish
                    if (self._batch_publish and len(endpoints) == 1
                            and self._get_kv_transfer_value("v1_reuse_etcd_client", False) is True):
                        meta_manager.connection_pool.reuse_single_endpoint = True
                self._v1_meta = V1MetadataClient(
                    meta_manager, default_expire=self._v1_kv_expire_time
                )
                logger.info(
                    "[v1_engine] v1 metadata initialized: endpoints=%s prefix=%s expire=%s",
                    endpoints,
                    prefix,
                    self._v1_kv_expire_time,
                )
                # 可选：基于 last_access 预取部分热点 hash 到 DRAM 缓存
                try:
                    enable_prefetch = bool(
                        getattr(self._kv_transfer_config, "enable_prefetch", False)
                    )
                    top_k = int(
                        getattr(self._kv_transfer_config, "v1_prefetch_top_k", 0) or 0
                    )
                except Exception:
                    enable_prefetch = False
                    top_k = 0
                if enable_prefetch and top_k > 0:
                    t = threading.Thread(
                        target=self._run_initial_prefetch,
                        args=(top_k,),
                        daemon=True,
                    )
                    t.start()
                    self._prefetch_thread = t
                    logger.info(
                        "[v1_engine] scheduled initial v1 prefetch for top_k=%d hashes",
                        top_k,
                    )
            except Exception:
                self._v1_meta = None
                self._v1_kv_expire_time = 0
        except Exception:
            logger.exception("[v1_engine] storage initialization failed")
            if self._v1_storage is not None:
                self._v1_storage.close()
            self._v1_storage = None
            if getattr(getattr(self, "_kv_transfer_config", None), "v1_shared_cache", False) is True:
                raise
        self._layer_load_futures: dict[str, list[Any]] = {}
        self._save_futures: list[Any] = []
        self._futures_lock = threading.Lock()
        self._radix_buffer_lock = threading.Lock()
        self._radix_buffered_writes_map: dict[str, list[_BufferedWrite]] = {}
        self._radix_buffered_bytes: dict[str, int] = {}
        self._radix_buffered_total_bytes = 0
        self._layer_split_front = self._get_optional_int_config("layer_split_front")
        self._layer_pipeline_back_m = self._get_optional_int_config(
            "layer_pipeline_back_m"
        )
        if self._layer_pipeline_back_m is None:
            self._layer_pipeline_back_m = self._get_optional_int_config(
                "layer_split_back"
            )
        self._observed_num_layers: Optional[int] = None
        self._stage_remote_to_local = bool(
            self._get_kv_transfer_value("layer_stage_remote_to_local", True)
        )
        self._async_load_workers = self._get_int_config("v1_async_load_workers", 4)
        self._packed_load_bytes = 0
        if packed_kv.enabled():
            mib = int(self._get_kv_transfer_value("v1_packed_load_mib", 0))
            if mib < 0:
                raise ValueError("v1_packed_load_mib must be nonnegative")
            self._packed_load_bytes = mib << 20
            logger.info("DKV packed load MiB=%d workers=%d", mib, self._async_load_workers)
        self._pinned_layer_load = bool(
            self._get_kv_transfer_value("v1_pinned_layer_load", False)
        )
        self._direct_layer_read = (
            self._pinned_layer_load
            and self._get_kv_transfer_value("v1_direct_layer_read", False) is True
        )
        self._share_prefix_load = (
            self._direct_layer_read
            and self._get_kv_transfer_value("v1_share_prefix_load", False) is True
        )
        self._window_shared_prefix = (
            self._share_prefix_load
            and self._get_kv_transfer_value("v1_window_shared_prefix", False) is True
        )
        self._reuse_live_prefix = (
            self._share_prefix_load
            and self._get_kv_transfer_value("v1_reuse_live_prefix", False) is True
            and packed_kv.enabled() and live_prefix.supported(vllm_config)
        )
        self._skip_empty_save = (
            self._get_kv_transfer_value("v1_skip_empty_save", False) is True
        )
        self._last_scheduled_loads = {}
        self._last_worker_loads = {}
        self._skip_idle_layers = (
            self._get_kv_transfer_value("v1_skip_idle_layers", False) is True
        )
        # This condition owns *only* the free list. Never hold it over CUDA
        # events, serialization, a file read or publication.
        self._slot_available = threading.Condition()
        self._async_stage_workers = self._get_int_config(
            "v1_async_stage_workers", max(1, self._async_load_workers)
        )
        self._async_save_workers = self._get_int_config("v1_async_save_workers", 2)
        default_flush_shards = max(1, self._async_save_workers)
        self._save_flush_shards = max(
            1, self._get_int_config("v1_save_flush_shards", default_flush_shards)
        )
        self._save_flush_workers = max(
            1, self._get_int_config("v1_save_flush_workers", self._save_flush_shards)
        )
        if self._async_save_workers > 0:
            self._async_save_workers = max(
                self._async_save_workers,
                self._save_flush_workers,
            )
        self._defer_save_commit = bool(
            self._get_kv_transfer_value("v1_defer_save_commit", True)
        )
        self._save_sync_front_layers = bool(
            self._get_kv_transfer_value("v1_save_sync_front_layers", False)
        )
        self._save_staging_pool: deque[_SaveStagingSlot] = deque()
        self._save_staging_enabled = False
        self._load_staging_pool: deque[_SaveStagingSlot] = deque()
        # The 32K replay shares the original six 64 MiB save slots. The 65K
        # replay keeps the four independent 128 MiB load slots of Figure 5.
        self._share_layer_buffers = (
            self._get_kv_transfer_value("v1_share_layer_buffers", False) is True
        )
        # Only lend capacity in excess of one slot per load worker. There
        # are no extra allocations and borrowing never waits for a writer.
        self._overlap_file_windows = (
            self._direct_layer_read and self._share_layer_buffers
            and self._get_kv_transfer_value("v1_overlap_file_windows", False) is True
        )
        self._dynamic_staging = (
            self._overlap_file_windows
            and self._get_kv_transfer_value("v1_dynamic_staging", False) is True
        )
        self._pipeline_hits = (
            self._dynamic_staging and self._get_kv_transfer_value("v1_pipeline_hits", False) is True
        )
        self._ahead_hits = 0
        self._ahead_active = self._ahead_mixed = self._load_waiters = 0
        self._read_ahead_permits = threading.BoundedSemaphore(
            max(0, self._save_flush_shards - max(1, self._async_load_workers))
        )
        self._save_staging_bytes = 0
        # Save slots can also serve short reads. Only the copy submitted
        # by a save worker should park its host thread while the GPU runs.
        self._fused_kv_move = (
            self._get_kv_transfer_value("v1_fused_kv_move", False) is True
        )
        self._block_save_wait = (
            self._get_kv_transfer_value("v1_block_save_wait", False) is True
        )
        self._packed_save_into = (
            self._get_kv_transfer_value("v1_packed_save_into", False) is True
        )
        self._balance_save_layers = (
            self._get_kv_transfer_value("v1_balance_save_layers", False) is True
        )
        self._save_coalesce_ms = max(
            0, self._get_int_config("v1_save_coalesce_ms", 2)
        )
        self._async_store_publish = bool(
            self._get_kv_transfer_value("v1_async_store_publish", False)
        )
        self._append_write_handoff = bool(
            self._async_store_publish
            and self._radix_request_batch_io
            and self._defer_save_commit
            and self._async_save_workers > 0
            and self._v1_meta is not None
            and self._radix_offset_meta
            and self._offset_manifest_enabled
            and not self._offset_meta_legacy_write
            and getattr(self._v1_storage, "asynchronous_append", False)
        )
        self._retire_published_stores = (
            self._get_kv_transfer_value("v1_retire_published_stores", False) is True
            and self._batch_publish and not self._async_store_publish
            and self._radix_compact_store_meta
        )
        self._parallel_pack = (
            self._get_kv_transfer_value("v1_parallel_pack", False) is True
            and _parallel_join is not None
        )
        self._pipeline_writes = (
            self._get_kv_transfer_value("v1_pipeline_writes", False) is True
            and not self._async_store_publish
            and self._radix_request_batch_io
            and self._defer_save_commit
            and self._async_save_workers > 0
            and getattr(self._v1_storage, "asynchronous_append", False)
        )
        self._write_pipeline = (
            WritePipeline(self._save_flush_shards, self._commit_layer_write_tasks, 256 << 20)
            if self._pipeline_writes else None
        )
        # One in-flight host batch. Save workers and staging capacity are
        # unchanged. The existing stage pool waits for them and publishes.
        self._reuse_store_plan = self._get_kv_transfer_value(
            "radix_reuse_store_plan", False
        ) is True
        self._branch_lookup = (
            self._get_kv_transfer_value("radix_branch_lookup", False) is True
            and self._retire_published_stores and self._direct_layer_read
            and self._radix_request_batch_io and not self._offset_batch_read
            and self._radix_serialize_format == "raw" and self._block_size == 16
            and self._radix_chunk_strategy == "fixed" and self._radix_store_intermediate
            and not self._radix_tail_checkpoint and self._radix_chunk_tokens == branch.UNIT
            and self._radix_store_every_n == branch.STRIDE
        )
        self._branch_pages = (
            self._branch_lookup
            and self._get_kv_transfer_value("radix_branch_pages", False) is True
        )
        self._overlap_save = (
            self._get_kv_transfer_value("v1_overlap_save", False) is True
            and self._retire_published_stores and self._radix_request_batch_io
            and live_prefix.supported(vllm_config, direct=self._direct_prefix)
            and getattr(vllm_config.model_config, "enforce_eager", False) is True
            and self._defer_save_commit and self._pinned_cpu_save
            and self._async_save_workers > 0 and self._async_stage_workers > 0
            and not self._pipeline_writes and self._radix_serialize_format == "raw"
            and getattr(self._v1_storage, "asynchronous_append", False)
        )
        self._selective_save_wait = (
            self._overlap_save
            and self._get_kv_transfer_value("v1_selective_save_wait", False) is True
        )
        self._prefill_only = (
            self._selective_save_wait
            and self._get_kv_transfer_value("v1_overlap_prefill_only", False) is True
        )
        cached = getattr(self._v1_storage, "_backend", None)
        self._local_l1 = getattr(cached, "_shared", None)
        self._two_phase_publish = (
            self._prefill_only and self._local_l1 is not None
            and self._get_kv_transfer_value("v1_two_phase_publish", False) is True
        )
        self._sync_final_log = self._get_kv_transfer_value("v1_sync_final_log", False) is True
        self._parallel_sync = (
            self._two_phase_publish and self._sync_final_log
            and self._get_kv_transfer_value("v1_parallel_sync", False) is True
        )
        if (self._two_phase_publish and self._sync_final_log
                and self._get_kv_transfer_value("v1_stream_writeback", False) is True):
            remote = getattr(getattr(cached, "_backend", None), "_remote", None)
            if hasattr(remote, "enable_stream_writeback"):
                remote.enable_stream_writeback()
        self._sync_prefill = (self._parallel_sync
            and self._get_kv_transfer_value("v1_sync_prefill", False) is True)
        self._early_final_sync = (self._sync_prefill
            and self._get_kv_transfer_value("v1_early_final_sync", False) is True)
        self._early_final_groups = 0
        self._prefill_files = 0
        self._prefill_sync_seconds = 0.0
        self._sync_seconds = 0.0
        self._sync_files = 0
        self._decode_overlap = (
            self._two_phase_publish and self._sync_final_log
            and self._get_kv_transfer_value("v1_decode_overlap", False) is True
        )
        self._max_publish_ms = max(0, self._get_int_config("v1_max_publish_ms", 2500))
        self._ttft_slo_ms = max(0, self._get_int_config("v1_ttft_slo_ms", 0))
        self._due_ns = {}
        self._decode_until = 0
        self._decode_skips = self._slo_batches = self._slo_reorders = 0
        self._final_batch = None
        self._final_detaches = self._final_fallbacks = 0
        self._early_layers = []
        self._early_count = 0
        self._entry_backend = None
        if (self._prefill_only and self._branch_lookup and packed_kv.enabled()
                and getattr(vllm_config, 'speculative_config', None) is None
                and self._get_kv_transfer_value('v1_attention_entry_save', False) is True):
            self._entry_backend = attention_entry.flash_backend()
        self._entry_sources = {}
        self._entry_ready = None
        self._entry_uses = 0
        self._allow_after_restore = (
            self._prefill_only and self._branch_lookup
            and self._get_kv_transfer_value("v1_overlap_after_restore", False) is True
            and self._get_kv_transfer_value("v1_attention_entry_save", False) is True
        )
        self._restore_meta = None
        self._restore_ready_layers = set()
        self._restore_returns = 0
        self._private_copies = 0
        self._host_folders = frozenset()
        self._unconfirmed = None
        self._copy_fence = None
        self._host_batch = None
        self._host_batch_lock = threading.Lock()
        self._overlap_returns = 0
        self._pending_write_shards = [
            {} for _ in range(self._save_flush_shards)
        ]
        self._pending_write_shard_locks = [
            threading.Lock() for _ in range(self._save_flush_shards)
        ]
        self._pending_write_shard_scheduled = [
            False for _ in range(self._save_flush_shards)
        ]
        self._load_warmup_layers = max(
            0, self._get_int_config("v1_load_warmup_layers", 0)
        )
        self._wait_trace = str(os.getenv("DKV_WAIT_TRACE", "0")).lower() in (
            "1",
            "true",
            "yes",
            "on",
        )
        self._pipeline_trace = str(os.getenv("DKV_PIPELINE_TRACE", "0")).lower() in (
            "1",
            "true",
            "yes",
            "on",
        )
        self._probe_trace = str(os.getenv("DKV_PROBE_TRACE", "0")).lower() in (
            "1",
            "true",
            "yes",
            "on",
        )
        self._load_executor = (
            ThreadPoolExecutor(max_workers=self._async_load_workers)
            if self._async_load_workers > 0
            else None
        )
        self._stage_executor = (
            ThreadPoolExecutor(max_workers=self._async_stage_workers)
            if self._async_stage_workers > 0
            else None
        )
        self._save_executor = (
            ThreadPoolExecutor(max_workers=self._async_save_workers)
            if self._async_save_workers > 0
            else None
        )
        logger.info(
            "[v1_engine] async config: load_workers=%s stage_workers=%s save_workers=%s layer_split_front=%s layer_pipeline_back_m=%s stage_remote_to_local=%s warmup_layers=%s defer_save_commit=%s save_coalesce_ms=%s save_flush_shards=%s save_flush_workers=%s save_sync_front_layers=%s async_store_publish=%s",
            self._async_load_workers,
            self._async_stage_workers,
            self._async_save_workers,
            self._layer_split_front,
            self._layer_pipeline_back_m,
            self._stage_remote_to_local,
            self._load_warmup_layers,
            self._defer_save_commit,
            self._save_coalesce_ms,
            self._save_flush_shards,
            self._save_flush_workers,
            self._save_sync_front_layers,
            self._async_store_publish,
        )
        logger.info(
            "[v1_engine] metadata_batch_probe=%s cross_layer_batch_load=%s cross_layer_preload_raw=%s pinned_cpu_save=%s offset_meta_legacy_write=%s offset_manifest=%s offset_batch_read=%s",
            self._v1_meta_batch_probe,
            self._cross_layer_batch_load,
            self._cross_layer_preload_raw,
            self._pinned_cpu_save,
            self._offset_meta_legacy_write,
            self._offset_manifest_enabled,
            self._offset_batch_read,
        )

    def _clean_req_ids(self, req_ids: set[str]) -> set[str]:
        return {str(req_id) for req_id in req_ids if str(req_id)}

    def _mark_async_store_pending(self, req_ids: set[str]) -> None:
        if not self._async_store_publish or not req_ids:
            return
        cleaned = self._clean_req_ids(req_ids)
        if not cleaned:
            return
        with self._async_store_lock:
            self._async_store_pending_req_ids.update(cleaned)
        _ttft_log("async_store_pending", reqs=",".join(sorted(cleaned)))

    def _mark_async_store_started(self, req_ids: set[str]) -> None:
        if not self._async_store_publish or not req_ids:
            return
        cleaned = self._clean_req_ids(req_ids)
        if not cleaned:
            return
        with self._async_store_lock:
            self._async_store_pending_req_ids.update(cleaned)
            self._async_store_started_req_ids.update(cleaned)
            if getattr(self, "_append_write_handoff", False):
                self._async_store_finished_req_ids.difference_update(cleaned)
        _ttft_log("async_store_started", reqs=",".join(sorted(cleaned)))

    def _store_req_key(self, req: Any) -> tuple[Any, ...]:
        ranges = tuple(getattr(req, "radix_chunk_ranges", None) or ())
        folder_abs = str(getattr(req, "folder_abs", None) or "")
        token_ids = getattr(req, "token_ids", None)
        try:
            token_count = int(token_ids.numel()) if token_ids is not None else 0
        except Exception:
            token_count = 0
        if getattr(req, "store_slots_local", False):
            token_count = self._store_prefix_end(req)
        return (
            str(getattr(req, "req_id", "") or ""),
            folder_abs,
            ranges,
            token_count,
        )

    def _remember_pending_store_requests(self, requests: list[Any]) -> None:
        store_reqs = [
            req for req in requests if bool(getattr(req, "is_store", False))
        ]
        if not store_reqs:
            return
        with self._pending_store_lock:
            for req in store_reqs:
                self._pending_store_reqs[self._store_req_key(req)] = req
            self._pending_store_revision += 1
        _ttft_log("pending_store_remember", reqs=len(store_reqs))

    def _store_requests_with_pending(self, current: list[Any]) -> list[Any]:
        merged: dict[tuple[Any, ...], Any] = {}
        for req in current:
            merged[self._store_req_key(req)] = req
        with self._pending_store_lock:
            for key, req in self._pending_store_reqs.items():
                merged.setdefault(key, req)
        if len(merged) != len(current):
            _ttft_log(
                "pending_store_use",
                current=len(current),
                merged=len(merged),
            )
        return list(merged.values())

    def _drop_pending_store_requests(self, req_id: str) -> None:
        if not req_id:
            return
        with self._pending_store_lock:
            stale = [
                key
                for key in self._pending_store_reqs
                if key and str(key[0]) == str(req_id)
            ]
            for key in stale:
                self._pending_store_reqs.pop(key, None)
            if stale:
                self._pending_store_revision += 1
        if stale:
            _ttft_log("pending_store_drop", req=req_id, count=len(stale))

    # ---------------- Worker-side ----------------

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]) -> None:
        if os.getenv("DKV_ARENA"):
            from . import arena_worker, resident
            if (not self._entry_backend
                    or not self._pinned_layer_load or not self._two_phase_publish):
                raise RuntimeError("GPU arena requires the R10 profile")
            self._resident = resident.Resident(arena_worker.active, kv_caches)
        if packed_kv.enabled():
            if not kv_caches:
                raise ValueError("DKV received no KV layers")
            self._packed_num_layers = len(kv_caches)
            for layer in kv_caches.values():
                _, page_size, _, _ = packed_kv.geometry(layer)
                if page_size != self._block_size:
                    raise ValueError(f"page size mismatch {page_size} != {self._block_size}")
            print(f"DKV flash026 registered {len(kv_caches)} KV layers", flush=True)
        if getattr(getattr(self, "_v1_storage", None), "asynchronous_append", False):
            self._expected_append_layers = frozenset(kv_caches)
        if not (
            self._pinned_cpu_save
            and self._radix_request_batch_io
            and self._defer_save_commit
            and self._save_executor is not None
        ):
            return
        cache = next((cache for cache in kv_caches.values() if cache.is_cuda), None)
        if cache is None or self._save_staging_pool:
            return
        staging_bytes = min(cache.nbytes, 64 << 20)
        if staging_bytes == 0:
            return
        max_slots = min(staging_bytes // cache.element_size(), 1 << 17)
        try:
            self._save_staging_pool.extend(
                _SaveStagingSlot(
                    host=torch.empty(staging_bytes, dtype=torch.uint8, pin_memory=True),
                    device=torch.empty(
                        staging_bytes, dtype=torch.uint8, device=cache.device
                    ),
                    host_slots=torch.empty(max_slots, dtype=torch.long, pin_memory=True),
                    slots=torch.empty(max_slots, dtype=torch.long, device=cache.device),
                    stream=torch.cuda.Stream(device=cache.device),
                    copied=torch.cuda.Event(blocking=getattr(self, "_pipeline_hits", False)),
                    save_copied=(torch.cuda.Event(blocking=True)
                                 if self._block_save_wait else None),
                )
                for _ in range(self._save_flush_shards)
            )
        except RuntimeError as exc:
            self._save_staging_pool.clear()
            logger.warning("Could not preallocate pinned KV save buffers: %s", exc)
        self._save_staging_enabled = bool(self._save_staging_pool)
        self._save_staging_bytes = staging_bytes if self._save_staging_enabled else 0

        # F05 loads 63,488 BF16 tokens (124 MiB) per layer. Do not enlarge
        # the single save shard or alter how the write path schedules work.
        if (self._pinned_layer_load and self._save_staging_enabled
                and not getattr(self, "_share_layer_buffers", False)):
            load_bytes = min(cache.nbytes, 128 << 20)
            self._load_staging_pool.extend(
                _SaveStagingSlot(
                    host=torch.empty(load_bytes, dtype=torch.uint8, pin_memory=True),
                    device=torch.empty(
                        load_bytes, dtype=torch.uint8, device=cache.device
                    ),
                    host_slots=torch.empty(max_slots, dtype=torch.long, pin_memory=True),
                    slots=torch.empty(max_slots, dtype=torch.long, device=cache.device),
                    stream=torch.cuda.Stream(device=cache.device),
                    copied=torch.cuda.Event(),
                )
                for _ in range(max(1, self._async_load_workers))
            )

    def _can_skip_layer_io(self, metadata: Any) -> bool:
        """Only the model thread submits layer work during the forward."""
        return (
            self._skip_idle_layers
            and isinstance(metadata, _V1Metadata)
            and not metadata.requests
            and not self._layer_load_futures
            and not self._probe_trace
            and not self._wait_trace
        )

    def _can_skip_layer_save(self, layer_name: str) -> bool:
        """An empty step can still contain a retry or newly pending writes."""
        with self._pending_store_lock:
            return not self._pending_store_reqs or (
                self._radix_request_batch_io
                and self._defer_save_commit
                and self._planned_store_revisions.get(layer_name)
                == self._pending_store_revision
            )

    def _take_shared_slot(self, *, load: bool) -> Optional[_SaveStagingSlot]:
        # A writer can be finishing a previous layer as the next read starts.
        # Wait at most 100 ms for one of the existing slots, then use the
        # ordinary fallback. Saves never wait for a load.
        if getattr(self, "_direct_layer_read", False):
            with self._slot_available:
                if load and not self._save_staging_pool:
                    self._load_waiters += 1
                    try:
                        self._slot_available.wait_for(
                            lambda: bool(self._save_staging_pool), timeout=0.1
                        )
                    finally:
                        self._load_waiters -= 1
                if self._save_staging_pool:
                    return self._save_staging_pool.popleft()
                return None
        try:
            return self._save_staging_pool.popleft()
        except IndexError:
            return None

    def _return_shared_slot(self, slot: _SaveStagingSlot) -> None:
        if getattr(self, "_direct_layer_read", False):
            with self._slot_available:
                self._save_staging_pool.append(slot)
                self._slot_available.notify()
        else:
            self._save_staging_pool.append(slot)

    def _borrow_read_ahead(self, primary):
        # Six slots, four primary loads. Reserve one of the two spares
        # for a pending save. A waiting primary always has priority.
        dynamic = getattr(self, "_dynamic_staging", False)
        mixed = bool(self._pending_store_reqs)
        if not dynamic and mixed:
            return None
        with self._slot_available:
            if dynamic and (self._load_waiters or (mixed and (
                    self._ahead_active or len(self._save_staging_pool) <= 1
                    or self._save_flush_shards <= self._async_load_workers + 1))):
                return None
            if not self._read_ahead_permits.acquire(blocking=False):
                return None
            spare = self._take_shared_slot(load=False)
            if dynamic:
                self._ahead_active += 1
        if spare is not None:
            if (spare.device.device == primary.device.device
                    and spare.host.nbytes >= primary.host.nbytes
                    and spare.device.nbytes >= primary.device.nbytes
                    and spare.host_slots.numel() >= primary.host_slots.numel()
                    and spare.slots.numel() >= primary.slots.numel()):
                if dynamic and mixed:
                    self._ahead_mixed += 1
                return spare
            self._return_shared_slot(spare)
        self._release_read_ahead()
        return None

    def _release_read_ahead(self):
        with self._slot_available:
            if getattr(self, "_dynamic_staging", False):
                self._ahead_active -= 1
            self._read_ahead_permits.release()
        return None

    def _get_bound_requests(self, caller: str) -> list[Any]:
        metadata = self._get_connector_metadata()
        requests = getattr(metadata, "requests", None)
        if requests is None:
            if self._probe_trace:
                try:
                    sys.stderr.write(
                        f"[probe] {caller}: metadata={type(metadata).__name__} requests=missing\n"
                    )
                except Exception:
                    pass
            return []
        try:
            return list(requests)
        except Exception:
            return []

    def _can_overlap_decode(self):
        # Only the fully staged, last prefill batch owns this lease. It has
        # no GPU readers left. A new load/store, close, timeout or error must
        # observe completion before the worker touches any other state.
        if (not self._decode_until or self._host_batch is None
                or self._closing.is_set() or self._host_batch.done()
                or self._early_layers or self._final_batch or self._copy_fence
                or self._layer_load_futures or time.monotonic_ns() >= self._decode_until):
            return False
        meta = self._get_connector_metadata()
        return isinstance(meta, _V1Metadata) and meta.decode_only and not meta.requests

    def _prioritize_loads(self, jobs, layers):
        deadlines = getattr(self._get_connector_metadata(), "deadlines_ns", None)
        if not deadlines or not layers or len(jobs) < 2 or self._local_l1 is None:
            return jobs
        name, layer, *_ = layers[0]
        if not packed_kv.enabled() or layer.ndim != 4:
            return jobs
        def hit_fraction(req):
            spans = req.radix_chunk_ranges
            # At most eight non-promoting probes. No payload read on this path.
            paths = [self._get_kv_rel_paths(key, name)[0][0]
                     for _, _, key in spans[::(len(spans)+7)//8]]
            return len(self._local_l1._lookup(paths)) / len(paths)
        _, _, heads, dim = packed_kv.geometry(layer)
        ordered = latency.order(jobs, deadlines, hit_fraction, len(layers),
                                2 * heads * dim * layer.element_size(), self._block_size)
        self._slo_batches += 1
        self._slo_reorders += int(any(a is not b for a,b in zip(jobs, ordered)))
        return ordered

    def start_load_kv(self, forward_context: Any, **kwargs) -> None:
        trace_start = time.perf_counter()
        sync_layer_count = 0
        async_layer_count = 0
        stage_submit_count = 0
        metadata_requests = self._get_bound_requests("start_load_kv")
        if getattr(self, "_resident", None) is not None:
            if self._host_batch is not None and any(not r.is_store for r in metadata_requests):
                self._join_host_batch()
            meta = self._get_connector_metadata()
            self._resident.lease.decode = bool(
                self._can_skip_layer_io(meta) and getattr(meta, 'decode_only', False)
                and not self._early_layers and self._final_batch is None
                and not self._copy_fence and not self._entry_sources
                and all(self._can_skip_layer_save(k) for k in self._resident.layers))
            metadata_requests = self._resident.begin(forward_context, metadata_requests)
        self._restore_meta = None
        self._restore_ready_layers.clear()
        self._entry_ready = None
        self._entry_sources = {}
        if (self._entry_backend is not None and self._save_staging_enabled
                and any(r.is_store for r in metadata_requests)
                and all(not r.is_store or r.store_slots_local for r in metadata_requests)):
            self._entry_sources = attention_entry.sources(
                forward_context, self._entry_backend, getattr(self, "_expected_append_layers", None)
            )
        if self._overlap_save and self._host_batch is not None and any(
                not r.is_store for r in metadata_requests):
            self._join_host_batch()
        if self._allow_after_restore and self._entry_sources:
            meta = self._get_connector_metadata()
            if (getattr(meta, "defer_after_restore", False)
                    and not getattr(meta, "more_prompt", False)
                    and self._host_batch is None
                    and len({r.req_id for r in metadata_requests}) == 1
                    and any(not r.is_store for r in metadata_requests)):
                self._restore_meta = meta
        if getattr(self, "_reuse_live_prefix", False):
            previous = self._last_worker_loads
            if previous:
                self._last_worker_loads = {}
        if not metadata_requests:
            _ttft_log(
                "start_load_kv_skip",
                reason="missing_metadata",
                elapsed_ms=f"{(time.perf_counter() - trace_start) * 1000.0:.3f}",
            )
            return
        attn_metadata = getattr(forward_context, "attn_metadata", None)

        layers = getattr(forward_context, "no_compile_layers", {})
        self._update_observed_num_layers(list(layers.keys()))
        warmup_layer_names = self._select_warmup_layers(
            list(layers.keys()), self._load_warmup_layers
        )
        requests = [r for r in metadata_requests if not getattr(r, "is_store", False)]
        load_req_count = len(requests)
        if not requests:
            return
        if self._pinned_layer_load:
            # Populate each manifest once before the per-layer workers fan out.
            self._prefetch_offset_manifests(
                [h for req in requests for _, _, h in (req.radix_chunk_ranges or ())]
            )
        layer_jobs: list[tuple[str, torch.Tensor, Any, Optional[Any]]] = []
        for layer_name, layer in layers.items():
            kv_cache_attr = getattr(layer, "kv_cache", None)
            if kv_cache_attr is None:
                continue
            if isinstance(kv_cache_attr, torch.Tensor):
                kv_cache_layer = kv_cache_attr
            else:
                kv_cache_layer = kv_cache_attr[
                    getattr(forward_context, "virtual_engine", 0)
                ]
            layer_attn_metadata = attn_metadata
            if isinstance(attn_metadata, dict):
                layer_attn_metadata = attn_metadata.get(layer_name, attn_metadata)
            # Do not stage remote layers before load. The load path can read
            # remote bytes directly, and layered storage backfills local tier
            # asynchronously after a remote hit.
            stage_future = None
            layer_jobs.append(
                (layer_name, kv_cache_layer, layer_attn_metadata, stage_future)
            )

        if packed_kv.enabled() and len(layer_jobs) != self._packed_num_layers:
            raise RuntimeError(f"DKV incomplete load: {len(layer_jobs)} of {self._packed_num_layers} layers")

        if getattr(self, "_reuse_live_prefix", False) and layer_jobs and not self._layer_load_futures:
            self._last_worker_loads = {r.req_id: r for r in requests}
            if previous and any(r.live_source for r in requests):
                copied = self._copy_live_prefix(previous, requests, layer_jobs)
                requests = [r for r in requests if r.req_id not in copied]
                if not requests:
                    return

        def load_jobs():
            for req in requests:
                yield req, self._submit_cross_layer_preload(req, layer_jobs)

        # Attention waits for the same layer of all requests. Submit those
        # first, so it can run while later layers are still being loaded.
        if self._pinned_layer_load:
            jobs = list(load_jobs())
            if (len(jobs) > 1 and getattr(self, "_share_prefix_load", False)
                    and len({r.folder_abs for r, _ in jobs}) < len(jobs)):
                jobs = self._coalesce_prefix_jobs(jobs)
            if getattr(self, "_ttft_slo_ms", 0) and len(jobs) > 1:
                jobs = self._prioritize_loads(jobs, layer_jobs)
            order = ((job, layer) for layer in layer_jobs for job in jobs)
        else:
            order = ((job, layer) for job in load_jobs() for layer in layer_jobs)
        for (req, preload_future), layer_job in order:
            layer_name, kv_cache_layer, layer_attn_metadata, stage_future = layer_job
            args = (
                layer_name,
                kv_cache_layer,
                req,
                layer_attn_metadata,
                stage_future,
                preload_future,
            )
            load = self._load_shared_layer if isinstance(req, tuple) else self._load_and_inject
            if self._load_executor is None or self._should_sync_layer(layer_name):
                load(*args)
                sync_layer_count += 1
                continue
            future = self._load_executor.submit(load, *args)
            with self._futures_lock:
                self._layer_load_futures.setdefault(layer_name, []).append(future)
            async_layer_count += 1

        if self._load_executor is not None and warmup_layer_names:
            if self._wait_trace:
                logger.info(
                    "[wait_trace] warmup_begin layers=%s",
                    ",".join(warmup_layer_names),
                )
            for layer_name in warmup_layer_names:
                self.wait_for_layer_load(layer_name)
            if self._wait_trace:
                logger.info(
                    "[wait_trace] warmup_end count=%d",
                    len(warmup_layer_names),
                )
        _ttft_log(
            "start_load_kv",
            load_reqs=load_req_count,
            sync_layers=sync_layer_count,
            async_layers=async_layer_count,
            stage_submits=stage_submit_count,
            warmup_layers=len(warmup_layer_names),
            elapsed_ms=f"{(time.perf_counter() - trace_start) * 1000.0:.3f}",
        )

    def wait_for_layer_load(self, layer_name: str) -> None:
        # A donor slice can be part of a new STORE. Its LOAD must complete
        # before recording the producer event for that layer.
        self._entry_ready = None
        self._wait_for_layer_load(layer_name)
        kv = self._entry_sources.pop(layer_name, None)
        if kv is not None:
            event = torch.cuda.Event()
            event.record(torch.cuda.current_stream(kv.device))
            self._entry_ready = (self._get_connector_metadata(), layer_name, kv, event)

    def _wait_for_layer_load(self, layer_name: str) -> None:
        if self._load_executor is None:
            return
        wait_start = time.perf_counter()
        with self._futures_lock:
            futures = self._layer_load_futures.pop(layer_name, [])
        for f in futures:
            try:
                f.result()
            except Exception as exc:
                if packed_kv.enabled():
                    raise RuntimeError(f"DKV incomplete async load {layer_name}") from exc
                logger.warning(
                    "[v1_engine] wait_for_layer_load failed: layer=%s err=%s",
                    layer_name,
                    exc,
                )
        if futures and _ttft_trace_enabled():
            stats = getattr(getattr(self._v1_storage, "_backend", None), "cache_stats", None)
            if callable(stats):
                _ttft_log("load_cache", layer=layer_name, **stats())
        if self._wait_trace:
            wait_ms = (time.perf_counter() - wait_start) * 1000.0
            logger.info(
                "[wait_trace] layer=%s futures=%d wait_ms=%.3f",
                layer_name,
                len(futures),
                wait_ms,
            )
        _ttft_log(
            "wait_for_layer_load",
            layer=layer_name,
            futures=len(futures),
            elapsed_ms=f"{(time.perf_counter() - wait_start) * 1000.0:.3f}",
        )
        return

    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: Any,
        **kwargs,
    ) -> None:
        if self._probe_trace:
            try:
                sys.stderr.write(
                    f"[probe] save_kv_layer layer={layer_name} attn_none={attn_metadata is None}\n"
                )
            except Exception:
                pass
        metadata_requests = self._get_bound_requests("save_kv_layer")
        # Consume once in the paired exit callback. Never start a STORE
        # on entry, and never reuse an event for another layer or forward.
        ready_event = kwargs.get("_dkv_ready")
        saved, self._entry_ready = self._entry_ready, None
        if (saved is not None and ready_event is None
                and saved[0] is self._get_connector_metadata()
                and saved[1] == layer_name and saved[2] is kv_layer):
            ready_event = saved[3]
            self._entry_uses += 1
            if self._restore_meta is not None and self._restore_meta is saved[0]:
                self._restore_ready_layers.add(layer_name)
        # Keep references within this forward only. Record the producer stream
        # now, so replay does not depend on work queued by later layers.
        if self._overlap_save and self._host_batch is not None:
            if self._can_overlap_decode():
                return
            if (self._selective_save_wait and not self._host_batch.done()
                    and len(self._early_layers) < 4 and metadata_requests
                    and all(r.is_store and r.store_slots_local for r in metadata_requests)
                    and self._save_staging_enabled and kv_layer.is_cuda):
                event = ready_event
                if event is None:
                    event = torch.cuda.Event()
                    event.record(torch.cuda.current_stream(kv_layer.device))
                self._early_layers.append((layer_name, kv_layer, attn_metadata, event))
                self._early_count += 1
                return
            self._join_host_batch()
        if self._early_layers:
            self._replay_early_layers()
        # TODO: 分层异步存储思路：
        # - 构造 layer_name 对应的 payload bytes（或 GPU -> host copy）后交给后台线程/IO 队列
        # - 记录 layer -> future，等待 wait_for_save 或 get_finished 清理
        # - 当前实现按 layer_split_front 同步前层/异步后层。
        store_reqs = [
            req for req in metadata_requests if bool(getattr(req, "is_store", False))
        ]
        deferred_batch = self._radix_request_batch_io and self._defer_save_commit
        if deferred_batch:
            with self._pending_store_lock:
                pending_revision = self._pending_store_revision
                if (
                    not store_reqs
                    and self._planned_store_revisions.get(layer_name) == pending_revision
                ):
                    return
        store_reqs = self._store_requests_with_pending(store_reqs)
        if not store_reqs:
            return
        if self._radix_request_batch_io:
            if deferred_batch:
                self._save_layer_batched(
                    layer_name,
                    kv_layer,
                    attn_metadata,
                    store_reqs,
                    ready_event=ready_event,
                )
                # Empty decode steps reuse the same pending metadata. A new
                # store or a released reservation makes this layer eligible again.
                with self._pending_store_lock:
                    self._planned_store_revisions[layer_name] = pending_revision
                return
            if self._save_executor is None or self._should_sync_save_layer(layer_name):
                self._save_layer_batched(
                    layer_name,
                    kv_layer,
                    attn_metadata,
                    store_reqs,
                )
                return
            future = self._save_executor.submit(
                self._save_layer_batched,
                layer_name,
                kv_layer,
                attn_metadata,
                store_reqs,
            )
            with self._futures_lock:
                self._save_futures.append(future)
            return

        for req in store_reqs:
            if self._defer_save_commit:
                self._save_one_layer(layer_name, kv_layer, attn_metadata, req)
                continue
            if self._save_executor is None or self._should_sync_save_layer(layer_name):
                self._save_one_layer(layer_name, kv_layer, attn_metadata, req)
                continue
            future = self._save_executor.submit(
                self._save_one_layer,
                layer_name,
                kv_layer,
                attn_metadata,
                req,
            )
            with self._futures_lock:
                self._save_futures.append(future)

    def _empty_sync_save(self) -> bool:
        # Called on the model thread after layer callbacks. In this mode only
        # this thread submits tasks. A running writer is represented by its
        # future until wait_for_save has joined it. Preserve retries, partial
        # manifests, buffered writes, close() and all asynchronous paths.
        if (self._async_store_publish or self._write_pipeline is not None
                or not self._retire_published_stores or not self._defer_save_commit
                or not self._radix_request_batch_io or not self._radix_enable
                or self._closing.is_set() or not getattr(self, "_expected_append_layers", None)
                or self._save_executor is None or not self._radix_chunked_storage):
            return False
        with self._futures_lock:
            if self._save_futures:
                return False
        with self._pending_store_lock:
            if self._pending_store_reqs:
                return False
        return (not self._pending_meta and not self._offset_manifest_pending
                and not self._radix_buffered_writes_map and not self._radix_buffered_total_bytes
                and not self._write_reserved_tokens
                and not any(self._pending_write_shards)
                and not any(self._pending_write_shard_scheduled))

    def _replay_early_layers(self):
        assert self._host_batch is None
        early, self._early_layers = self._early_layers, []
        for layer, kv, metadata, event in early:
            self.save_kv_layer(layer, kv, metadata, _dkv_ready=event)

    def _complete_host_batch(self, folders):
        # Once pages have been returned, retrying from those mappings would
        # read unrelated KV. A missing publication must stop this worker.
        self._unconfirmed = set(folders)
        try:
            self._finish_save_batch()
            if self._unconfirmed:
                raise RuntimeError("KV publication incomplete after page release")
        finally:
            self._unconfirmed = None

    def _join_host_batch(self):
        with self._host_batch_lock:
            job = self._host_batch
            if job is not None:
                job.result()
                self._host_batch = None
                self._decode_until = 0
                self._host_folders = frozenset()

    def _defer_host_batch(self):
        fence, self._copy_fence = self._copy_fence, None
        if fence is None or self._closing.is_set():
            return False
        # Only the model thread submits tasks. Submission is closed here.
        # A failed or partial step must use the original full join.
        with self._futures_lock:
            futures = tuple(self._save_futures)
        for job in futures:
            job.add_done_callback(fence.worker_done)
        if not futures or not fence.detached(getattr(self, "_expected_append_layers", None)):
            return False
        with self._host_batch_lock:
            if self._closing.is_set():
                return False
            assert self._host_batch is None
            folders = tuple(fence.layers_by_folder)
            self._host_folders = frozenset(os.path.basename(f) for f in folders)
            self._host_batch = self._stage_executor.submit(self._complete_host_batch, folders)
            self._private_copies += fence.private_copies
            self._overlap_returns += 1
        return True

    def _restore_complete(self):
        # The scheduler cannot tell whether the backend actually issued the
        # paired load and save callbacks. Check that fact on this worker.
        expected = getattr(self, "_expected_append_layers", None)
        if (self._restore_meta is None or self._restore_meta is not self._get_connector_metadata()
                or not expected or self._restore_ready_layers != expected
                or self._entry_sources or self._entry_ready is not None):
            return False
        with self._futures_lock:
            return not self._layer_load_futures

    def wait_for_save(self):
        self._finish_step()
        if getattr(self, "_resident", None) is not None and not self._closing.is_set():
            self._resident.complete(self)

    def _finish_step(self):
        mixed = self._restore_meta is not None
        if mixed and self._copy_fence is not None and not self._restore_complete():
            self._copy_fence.cancel()
        self._restore_meta = None
        self._restore_ready_layers.clear()
        self._entry_ready = None
        self._entry_sources.clear()
        if self._overlap_save:
            if self._host_batch is not None:
                if self._can_overlap_decode():
                    self._decode_skips += 1
                    return
                self._join_host_batch()
            if self._early_layers:
                self._replay_early_layers()
            if self._final_batch is not None:
                self._seal_final()
                return
            if self._copy_fence is not None and self._defer_host_batch():
                if mixed:
                    self._restore_returns += 1
                return
        if getattr(self, "_skip_empty_save", False) and self._empty_sync_save():
            return
        if self._save_executor is None:
            self._flush_pending_write_tasks()
            self._flush_storage_writes()
            self._finalize_pending_meta()
            return
        if self._async_store_publish:
            if self._append_write_handoff:
                with self._store_submission_lock:
                    self._store_forward_in_progress = False
                self._ensure_async_store_finalizer()
            else:
                self._poll_async_store_completion(block=False)
            _ttft_log("wait_for_save_defer_store_publish")
            return
        self._finish_save_batch()

    def _seal_final(self):
        batch = self._final_batch
        fence, self._copy_fence = self._copy_fence, None
        try:
            # No worker waits for a sibling. The model thread closes the
            # producer set, then validates all copies and every layer.
            self._drain_save_workers()
            self._final_batch = None
            layers = getattr(self, "_expected_append_layers", None)
            if (not self._closing.is_set() and fence is not None
                    and fence.detached(layers)
                    and batch.activate(fence.layers_by_folder, layers)):
                with self._host_batch_lock:
                    assert self._host_batch is None
                    folders = tuple(fence.layers_by_folder)
                    self._host_folders = frozenset(os.path.basename(f) for f in folders)
                    self._host_batch = self._stage_executor.submit(self._append_final, batch, folders)
                    if self._decode_overlap and self._max_publish_ms:
                        self._decode_until = time.monotonic_ns() + self._max_publish_ms * 1_000_000
                    self._final_detaches += 1
                    self._private_copies += fence.private_copies
                    self._overlap_returns += 1
                    return
        except BaseException:
            batch.finish(False)
            raise
        finally:
            self._final_batch = None
        self._final_fallbacks += 1
        batch.unlock()
        self._append_final(batch, ())

    def _append_final(self, batch, folders):
        def write(group):
            cached = self._v1_storage._backend
            with cached.already_admitted(batch.paths if batch.ready else ()):
                self._commit_layer_write_tasks(group)

        confirmed = False
        self._unconfirmed = set(folders) if folders else None
        try:
            jobs = []
            try:
                if not getattr(self, "_early_final_sync", False):
                    for group in batch.groups:
                        jobs.append(self._save_executor.submit(write, group))
            finally:
                wait(jobs)
            for job in jobs:
                job.result()
            self._flush_storage_writes()
            if batch.ready and self._sync_final_log:
                remote = self._v1_storage._backend._backend._remote
                if self._parallel_sync:
                    start = time.monotonic()
                    self._sync_files += remote.sync_parallel(batch.paths, self._save_executor)
                    self._sync_seconds += time.monotonic() - start
                else:
                    remote.sync_records(batch.paths)
            self._finalize_pending_meta()
            if self._unconfirmed:
                raise RuntimeError("final KV publication incomplete after page release")
            confirmed = True
        finally:
            self._unconfirmed = None
            batch.finish(confirmed)

    def _drain_save_workers(self):
        staging_error = None
        while True:
            with self._futures_lock:
                futures = list(self._save_futures)
                self._save_futures.clear()
            if not futures:
                break
            for f in futures:
                try:
                    f.result()
                except Exception as exc:
                    staging_error = exc
                    logger.warning(
                        "[v1_engine] wait_for_save failed: err=%s",
                        exc,
                    )
        if self._overlap_save and staging_error is not None:
            raise RuntimeError("KV staging failed before publication") from staging_error
        self._flush_pending_write_tasks()
        return staging_error

    def _finish_save_batch(self):
        staging_error = self._drain_save_workers()
        pipeline = getattr(self, "_write_pipeline", None)
        if pipeline is not None:
            pipeline.drain()
            if staging_error is not None:
                raise RuntimeError("KV staging failed before publication") from staging_error
        self._flush_storage_writes()
        if getattr(self, "_sync_prefill", False) and self._unconfirmed:
            # The producer set is closed and every append has completed. Issue
            # one fence per touched layer from the stage thread, concurrently
            # with the next GPU prefill. Never do this on a save worker.
            with self._pending_meta_lock:
                paths = [path for entry in self._pending_meta.values()
                         for path in entry.layer_paths.values()]
            if paths:
                start = time.monotonic()
                remote = self._v1_storage._backend._backend._remote
                self._prefill_files += remote.sync_parallel(paths, self._save_executor)
                self._prefill_sync_seconds += time.monotonic()-start
        self._finalize_pending_meta()
        return

    def close(self) -> None:
        """Drain submitted work before closing storage, even on early shutdown."""
        with self._async_store_finalizer_lock:
            if self._closing.is_set():
                return
            self._closing.set()
            finalizer = self._async_store_finalizer_thread
        if finalizer is not None:
            finalizer.join()
        if self._prefetch_thread is not None:
            self._prefetch_thread.join()
        try:
            if not self._async_store_publish or self._save_executor is None:
                self.wait_for_save()
            else:
                # Leave exceptions on the futures for the normal publication
                # checks. A producer may add more futures while it runs.
                while True:
                    with self._futures_lock:
                        active = [f for f in self._save_futures if not f.done()]
                    if not active:
                        break
                    wait(active)
                if self._append_write_handoff:
                    self._publish_staged_append_writes()
                else:
                    self._poll_async_store_completion(block=True)
        finally:
            for pool in (self._save_executor, self._load_executor, self._stage_executor):
                if pool is not None:
                    pool.shutdown(wait=True)
            pipeline = getattr(self, "_write_pipeline", None)
            if pipeline is not None:
                pipeline.close()
            if self._v1_storage is not None:
                self._v1_storage.close()
        if getattr(self, "_resident", None) is not None:
            self._resident.close()

    def get_finished(
        self, finished_req_ids: set[str]
    ) -> tuple[Optional[set[str]], Optional[set[str]]]:
        if self._decode_until and self._host_batch is not None and (
                finished_req_ids or self._host_batch.done()):
            self._join_host_batch()
        if not self._async_store_publish:
            return None, None
        if self._append_write_handoff:
            self._ensure_async_store_finalizer()
        else:
            self._poll_async_store_completion(block=False)
        with self._async_store_lock:
            ready = set(self._async_store_finished_req_ids)
            if finished_req_ids:
                ready &= set(finished_req_ids) | set(self._async_store_cleanup_req_ids)
            ready &= set(self._async_store_cleanup_req_ids)
            self._async_store_finished_req_ids.difference_update(ready)
            self._async_store_cleanup_req_ids.difference_update(ready)
        for req_id in ready:
            self._cleanup_request_state(req_id)
        if ready:
            _ttft_log("async_store_get_finished", reqs=",".join(sorted(ready)))
        return ready, set()

    def take_events(self) -> list[Any]:
        return []

    # ---------------- Scheduler-side ----------------

    def _wait_for_lookup(self, request):
        job = self._host_batch
        if job is None:
            return
        if self._selective_save_wait and self._host_folders and not job.done():
            try:
                tokens = self._get_prompt_token_ids(request)[:-1]
                _, keys = self._radix_build_chain(tokens, self._get_mm_hashes(request))
                if keys and self._host_folders.isdisjoint(keys):
                    return
            except Exception:
                pass  # Unknown dependencies must wait for publication.
        self._join_host_batch()

    def get_num_new_matched_tokens(
        self,
        request: "Any",
        num_computed_tokens: int,
    ) -> tuple[int, bool]:
        trace_start = time.perf_counter()
        if getattr(self, '_direct_prefix', False):
            req_id = self._get_req_id(request)
            self._direct_hits.pop(req_id, None)
            if num_computed_tokens:
                count = ((request.num_tokens - 1) // self._block_size) * self._block_size
                if num_computed_tokens != count or self._get_mm_hashes(request):
                    raise ValueError('unexpected partial local DKV prefix')
                # The scheduler pins these pages via the normal vLLM refcounts.
                # Keep them entirely out of any writable restore descriptor.
                self._requests_need_load.pop(req_id, None)
                self._radix_matches.pop(req_id, None)
                self._direct_hits[req_id] = count
                return 0, False
        if getattr(self, "_ttft_slo_ms", 0):
            self._due_ns.setdefault(self._get_req_id(request), latency.deadline_ns(request, self._ttft_slo_ms))
        if self._overlap_save and self._host_batch is not None:
            self._wait_for_lookup(request)
        # 只根据 etcd/v1 元数据判断 External Cache 是否命中
        if self._probe_trace:
            try:
                sys.stderr.write(
                    f"[probe] get_num_new_matched_tokens req={self._get_req_id(request)} "
                    f"num_computed={int(num_computed_tokens)}\n"
                )
            except Exception:
                pass
        try:
            token_ids = self._get_prompt_token_ids(request)
            mm_hashes = self._get_mm_hashes(request)
            req_id = self._get_req_id(request)
            raw_tokens = token_ids[: max(0, len(token_ids) - 1)]
            self._set_request_store_target(req_id, len(raw_tokens))
            if len(raw_tokens) <= 0:
                return 0, False

            if not self._radix_enable:
                num_tokens_to_check = _align_to_block_size(
                    len(raw_tokens), self._block_size
                )
                folder = self._generate_foldername_debug(
                    torch.tensor(raw_tokens)[:num_tokens_to_check],
                    mm_hashes,
                    create_folder=False,
                )
                if num_tokens_to_check <= 0:
                    _ttft_log(
                        "get_num_new_matched_tokens",
                        req=req_id,
                        mode="full",
                        result="empty",
                        elapsed_ms=f"{(time.perf_counter() - trace_start) * 1000.0:.3f}",
                    )
                    return 0, False

                # 如果 v1 元数据不可用，视为无 External Cache：直接 miss，不做磁盘存在性检查
                if self._v1_meta is None:
                    logger.info(
                        "[v1_engine] get_num_new_matched_tokens: req=%s len=%d aligned=%d folder=%s meta_enabled=%s meta_exists=%s num_computed=%d",
                        req_id,
                        len(token_ids),
                        num_tokens_to_check,
                        folder,
                        False,
                        False,
                        int(num_computed_tokens),
                    )
                    _ttft_log(
                        "get_num_new_matched_tokens",
                        req=req_id,
                        mode="full",
                        result="miss_no_meta",
                        aligned=num_tokens_to_check,
                        elapsed_ms=f"{(time.perf_counter() - trace_start) * 1000.0:.3f}",
                    )
                    return 0, False

                meta_start = time.perf_counter()
                try:
                    meta_exists = self._frontier_exists(
                        folder, min_tokens=num_tokens_to_check
                    )
                except Exception:
                    meta_exists = False
                meta_ms = (time.perf_counter() - meta_start) * 1000.0

                logger.info(
                    "[v1_engine] get_num_new_matched_tokens: req=%s len=%d aligned=%d folder=%s meta_enabled=%s meta_exists=%s num_computed=%d",
                    req_id,
                    len(token_ids),
                    num_tokens_to_check,
                    folder,
                    True,
                    bool(meta_exists),
                    int(num_computed_tokens),
                )
                if not meta_exists:
                    _ttft_log(
                        "get_num_new_matched_tokens",
                        req=req_id,
                        mode="full",
                        result="miss",
                        aligned=num_tokens_to_check,
                        meta_ms=f"{meta_ms:.3f}",
                        elapsed_ms=f"{(time.perf_counter() - trace_start) * 1000.0:.3f}",
                    )
                    return 0, False

                logger.info("External Cache Hit!")
                self._requests[req_id] = request
                self._requests_need_load[req_id] = request
                _ttft_log(
                    "get_num_new_matched_tokens",
                    req=req_id,
                    mode="full",
                    result="hit",
                    aligned=num_tokens_to_check,
                    meta_ms=f"{meta_ms:.3f}",
                    delta=max(0, num_tokens_to_check - int(num_computed_tokens)),
                    elapsed_ms=f"{(time.perf_counter() - trace_start) * 1000.0:.3f}",
                )
                return max(0, num_tokens_to_check - int(num_computed_tokens)), False

            match_start = time.perf_counter()
            match = self._radix_match_prefix(raw_tokens, mm_hashes)
            match_ms = (time.perf_counter() - match_start) * 1000.0
            self._radix_matches[req_id] = match
            try:
                matched_chunks = match.matched_index + 1 if match.matched_index >= 0 else 0
                logger.info(
                    "[v1_engine] radix_match: req=%s total_tokens=%d chunks=%d matched_tokens=%d matched_chunks=%d",
                    req_id,
                    len(raw_tokens),
                    len(match.chunk_ends),
                    match.matched_tokens,
                    matched_chunks,
                )
            except Exception:
                pass
            logger.info(
                "[v1_engine] get_num_new_matched_tokens(radix): req=%s len=%d matched=%d meta_enabled=%s num_computed=%d",
                req_id,
                len(token_ids),
                match.matched_tokens,
                self._v1_meta is not None,
                int(num_computed_tokens),
            )
            if match.matched_tokens <= 0:
                _ttft_log(
                    "get_num_new_matched_tokens",
                    req=req_id,
                    mode="radix",
                    result="miss",
                    chunks=len(match.chunk_ends),
                    matched=match.matched_tokens,
                    match_ms=f"{match_ms:.3f}",
                    elapsed_ms=f"{(time.perf_counter() - trace_start) * 1000.0:.3f}",
                )
                return 0, False
            self._requests[req_id] = request
            self._requests_need_load[req_id] = request
            _ttft_log(
                "get_num_new_matched_tokens",
                req=req_id,
                mode="radix",
                result="hit",
                chunks=len(match.chunk_ends),
                matched=match.matched_tokens,
                match_ms=f"{match_ms:.3f}",
                delta=max(0, match.matched_tokens - int(num_computed_tokens)),
                elapsed_ms=f"{(time.perf_counter() - trace_start) * 1000.0:.3f}",
            )
            return max(0, match.matched_tokens - int(num_computed_tokens)), False
        except Exception:
            _ttft_log(
                "get_num_new_matched_tokens",
                result="exception",
                elapsed_ms=f"{(time.perf_counter() - trace_start) * 1000.0:.3f}",
            )
            return 0, False

    def update_state_after_alloc(
        self,
        request: "Any",
        blocks: "Any",
        num_external_tokens: int,
    ):
        if getattr(self, '_direct_hits', {}).get(self._get_req_id(request)):
            if num_external_tokens:
                raise RuntimeError('cannot mix borrowed and external pages')
            return
        # Allocation only updates request-local mappings. Actual restores
        # still join the preceding publication in start_load_kv.
        if self._overlap_save and self._host_batch is not None and not self._selective_save_wait:
            self._join_host_batch()
        try:
            req_id = self._get_req_id(request)
        except Exception:
            req_id = ""
        if req_id:
            self._requests[req_id] = request
            try:
                token_ids = self._get_prompt_token_ids(request)
                raw_len = max(0, len(token_ids) - 1)
                self._set_request_store_target(req_id, raw_len)
            except Exception:
                pass
        try:
            block_groups = blocks.get_block_ids() if blocks is not None else None
        except Exception:
            block_groups = None
        block_ids = self._normalize_block_ids(block_groups)
        if req_id and block_ids:
            self._merge_block_ids(req_id, block_ids)
        if int(num_external_tokens or 0) > 0:
            if req_id:
                self._requests_need_load[req_id] = request
        return

    def _add_full_load_request(
        self,
        meta: _V1Metadata,
        *,
        req_id: str,
        raw_tokens: list[int],
        mm_hashes: list[str],
        block_ids: list[int],
        num_tokens_to_check: int,
    ) -> bool:
        if not req_id or num_tokens_to_check <= 0 or not block_ids:
            return False
        available_tokens = max(0, len(block_ids) * int(self._block_size))
        if available_tokens < num_tokens_to_check:
            _ttft_log(
                "defer_load_metadata",
                req=req_id,
                mode="full",
                reason="insufficient_blocks",
                needed=num_tokens_to_check,
                available=available_tokens,
            )
            return False
        aligned_tokens = raw_tokens[:num_tokens_to_check]
        meta.add_request(
            req_id=req_id,
            token_ids=aligned_tokens,
            block_ids=block_ids,
            block_size=self._block_size,
            is_store=False,
            mm_hashes=mm_hashes,
        )
        return True

    def _add_radix_load_request(
        self,
        meta: _V1Metadata,
        *,
        req_id: str,
        raw_tokens: list[int],
        mm_hashes: list[str],
        block_ids: list[int],
        match: _RadixMatch,
        available_tokens: int,
    ) -> bool:
        if (
            not req_id
            or not block_ids
            or match.matched_tokens <= 0
            or not match.matched_hash
        ):
            return False
        if available_tokens <= 0:
            available_tokens = max(0, len(block_ids) * int(self._block_size))
        if available_tokens <= 0:
            _ttft_log(
                "defer_load_metadata",
                req=req_id,
                mode="radix",
                reason="no_blocks",
                matched=match.matched_tokens,
            )
            return False
        if self._radix_chunked_storage:
            aligned_ranges = self._radix_build_aligned_ranges(match)
            load_ranges: list[tuple[int, int, str]] = []
            for idx, start, end, h in aligned_ranges:
                if idx > match.matched_index:
                    break
                if end > match.matched_tokens:
                    break
                if end > available_tokens:
                    break
                if end <= start:
                    continue
                load_ranges.append((start, end, h))
            if match.donor is not None:
                donor = match.donor
                if ((load_ranges[-1][1] if load_ranges else 0) != donor.start
                        or donor.end != match.matched_tokens or donor.end > available_tokens):
                    return False
                load_ranges.append((donor.start, donor.end, donor.name))
            if not load_ranges:
                _ttft_log(
                    "defer_load_metadata",
                    req=req_id,
                    mode="radix",
                    reason="no_aligned_ranges",
                    matched=match.matched_tokens,
                    available=available_tokens,
                )
                return False
            load_end = load_ranges[-1][1]
            folder_abs = os.path.join(self._storage_path, load_ranges[-1][2])
            meta.add_request(
                req_id=req_id,
                token_ids=raw_tokens[:load_end],
                block_ids=block_ids,
                block_size=self._block_size,
                is_store=False,
                mm_hashes=mm_hashes,
                folder_abs=folder_abs,
                radix_chunk_ranges=load_ranges,
            )
            meta.requests[-1].donor = match.donor
            return True

        matched_tokens = _align_to_block_size(match.matched_tokens, self._block_size)
        if matched_tokens <= 0 or available_tokens < matched_tokens:
            _ttft_log(
                "defer_load_metadata",
                req=req_id,
                mode="radix_full",
                reason="insufficient_blocks",
                matched=matched_tokens,
                available=available_tokens,
            )
            return False
        folder_abs = os.path.join(self._storage_path, match.matched_hash)
        meta.add_request(
            req_id=req_id,
            token_ids=raw_tokens[:matched_tokens],
            block_ids=block_ids,
            block_size=self._block_size,
            is_store=False,
            mm_hashes=mm_hashes,
            folder_abs=folder_abs,
        )
        return True

    def _add_radix_stores(
        self,
        meta: _V1Metadata,
        req_id: str,
        tokens: list[int],
        block_ids: list[int],
        mm_hashes: list[str],
        match: _RadixMatch,
        available: int,
    ) -> None:
        """Emit one STORE per checkpoint, retaining the full-prefix hash."""
        block = self._block_size
        available = min(available, len(tokens), len(block_ids) * block)
        if available < block:
            return
        compact = self._radix_chunked_storage and getattr(
            self, "_radix_compact_store_meta", False
        )
        ranges = {}
        if self._radix_chunked_storage:
            ranges = {h: (start, end) for _, start, end, h in
                      self._radix_build_aligned_ranges(match)}
        for end, digest in self._radix_select_store_prefixes(match):
            if end > available:
                break
            if not self._should_emit_store_prefix(req_id, end):
                continue
            start = 0
            chunk_ranges = None
            if self._radix_chunked_storage:
                aligned = ranges.get(digest)
                if aligned is None:
                    break
                start, aligned_end = aligned
                if not (0 <= start < end == aligned_end) or start % block or end % block:
                    break
                chunk_ranges = [(start, end, digest)]
            selected = block_ids[start // block:end // block] if compact else block_ids
            if compact and any(b < 0 for b in selected):
                break
            meta.add_request(
                req_id=req_id,
                token_ids=tokens[start:end] if compact else tokens[:end],
                block_ids=selected,
                block_size=block,
                is_store=True,
                mm_hashes=mm_hashes,
                folder_abs=os.path.join(self._storage_path, digest),
                radix_chunk_ranges=chunk_ranges,
                store_slots_local=compact,
            )
            if getattr(self, "_branch_lookup", False):
                first = start // branch.UNIT
                last = (end + branch.UNIT - 1) // branch.UNIT
                path = branch.Path(start, tuple(match.chunk_hashes[first:last]))
                if path.ids[-1] != digest:
                    raise ValueError("STORE branch and checkpoint disagree")
                if getattr(self, "_branch_pages", False):
                    tags = branch.page_tags(self._pack_token_ids_u32(tokens[start:end]), path.ids)
                    path = branch.Path(start, path.ids, tags)
                meta.requests[-1].branch_path = path
            self._mark_store_prefix_emitted(req_id, end)

    def _remember_store_plan(self, req_id, tokens, mm_hashes, match):
        if getattr(self, "_reuse_store_plan", False) and self._radix_chunked_storage:
            self._prompt_plans[req_id] = (tokens.copy(), mm_hashes.copy(), match)

    def _continued_store_plan(self, req_id, tokens, mm_hashes):
        # Only a STORE continuation can reuse the initial lookup. LOADs and
        # preemptions always go through the ordinary availability checks.
        previous = getattr(self, "_prompt_plans", {}).get(req_id)
        if previous and previous[0] == tokens and previous[1] == mm_hashes:
            return previous[2]
        match = self._radix_match_prefix(tokens, mm_hashes)
        self._remember_store_plan(req_id, tokens, mm_hashes, match)
        return match

    def _radix_available_tokens(
        self, blocks: list[int], computed: int, scheduled: Optional[int]
    ) -> int:
        capacity = len(blocks) * self._block_size
        if scheduled is None:
            return capacity  # Older scheduler outputs omit the per-request budget.
        total = max(0, int(computed)) + max(0, int(scheduled))
        return min(capacity, _align_to_block_size(total, self._block_size))

    def build_connector_meta(self, scheduler_output: Any) -> KVConnectorMetadata:
        trace_start = time.perf_counter()
        meta = _V1Metadata()
        processed_req_ids: set[str] = set()
        emitted_load_req_ids: set[str] = set()

        # 新调度请求
        for new_req in getattr(scheduler_output, "scheduled_new_reqs", []) or []:
            direct = getattr(self, '_direct_hits', {}).get(self._get_req_id(new_req))
            if direct:
                if new_req.num_computed_tokens != direct:
                    raise ValueError('prefix assignment changed after admission')
                continue
            token_ids = self._get_prompt_token_ids(new_req)
            mm_hashes = self._get_mm_hashes(new_req)
            req_id = self._get_req_id(new_req)
            processed_req_ids.add(req_id)
            raw_tokens = token_ids[: max(0, len(token_ids) - 1)]
            store_target = self._set_request_store_target(req_id, len(raw_tokens))
            if len(raw_tokens) <= 0:
                continue
            # Prefer full block id list captured earlier; merge any new ids from scheduler output.
            new_block_ids = self._normalize_block_ids(getattr(new_req, "block_ids", None))
            block_ids = self._merge_block_ids(req_id, new_block_ids) if new_block_ids else self._request_block_ids.get(req_id, [])
            if not block_ids:
                if self._radix_enable:
                    # Keep pending LOADs until the scheduler allocates real blocks.
                    continue
                block_ids = [0]
            scheduled = getattr(scheduler_output, "num_scheduled_tokens", {}).get(req_id)
            block_capacity_tokens = len(block_ids) * self._block_size
            available_tokens = block_capacity_tokens
            if self._radix_enable:
                computed = int(getattr(new_req, "num_computed_tokens", 0) or 0)
                available_tokens = self._radix_available_tokens(block_ids, computed, scheduled)
            elif scheduled and int(scheduled) >= self._block_size:
                available_tokens = min(
                    available_tokens, _align_to_block_size(int(scheduled), self._block_size)
                )

            if not self._radix_enable:
                num_tokens_to_check = _align_to_block_size(
                    len(raw_tokens), self._block_size
                )
                if num_tokens_to_check <= 0:
                    continue
                aligned_tokens = raw_tokens[:num_tokens_to_check]
                if req_id in self._requests_need_load:
                    logger.info(
                        "[v1_engine] build_connector_meta: new_req=%s -> LOAD",
                        req_id,
                    )
                    if self._add_full_load_request(
                        meta,
                        req_id=req_id,
                        raw_tokens=raw_tokens,
                        mm_hashes=mm_hashes,
                        block_ids=block_ids,
                        num_tokens_to_check=num_tokens_to_check,
                    ):
                        emitted_load_req_ids.add(req_id)
                        self._mark_store_prefix_emitted(req_id, num_tokens_to_check)
                else:
                    folder = self._generate_foldername_debug(
                        torch.tensor(aligned_tokens),
                        mm_hashes,
                        create_folder=False,
                    )

                    # 若元数据不可用，则一律视为需要 STORE（不做磁盘存在性判断）
                    if self._v1_meta is None:
                        logger.info(
                            "[v1_engine] build_connector_meta: new_req=%s len=%d aligned=%d folder=%s meta_enabled=%s meta_exists=%s -> STORE",
                            getattr(new_req, "req_id", None),
                            len(token_ids),
                            num_tokens_to_check,
                            folder,
                            False,
                            False,
                        )
                        if available_tokens >= num_tokens_to_check:
                            meta.add_request(
                                req_id=req_id,
                                token_ids=aligned_tokens,
                                block_ids=block_ids,
                                block_size=self._block_size,
                                is_store=True,
                                mm_hashes=mm_hashes,
                            )
                            self._mark_store_prefix_emitted(
                                req_id, num_tokens_to_check
                            )
                    else:
                        try:
                            meta_exists = self._frontier_exists(
                                folder, min_tokens=num_tokens_to_check
                            )
                        except Exception:
                            meta_exists = False
                        logger.info(
                            "[v1_engine] build_connector_meta: new_req=%s len=%d aligned=%d folder=%s meta_enabled=%s meta_exists=%s",
                            getattr(new_req, "req_id", None),
                            len(token_ids),
                            num_tokens_to_check,
                            folder,
                            True,
                            bool(meta_exists),
                        )
                        if meta_exists:
                            self._mark_store_prefix_emitted(
                                req_id, num_tokens_to_check
                            )
                        elif available_tokens >= num_tokens_to_check:
                            logger.info(
                                "[v1_engine] build_connector_meta: new_req=%s -> STORE",
                                getattr(new_req, "req_id", None),
                            )
                            meta.add_request(
                                req_id=req_id,
                                token_ids=aligned_tokens,
                                block_ids=block_ids,
                                block_size=self._block_size,
                                is_store=True,
                                mm_hashes=mm_hashes,
                            )
                            self._mark_store_prefix_emitted(
                                req_id, num_tokens_to_check
                            )
                continue

            match = self._radix_matches.pop(req_id, None)
            if match is None:
                if (
                    self._v1_meta_batch_probe
                    and available_tokens <= 0
                    and req_id not in self._requests_need_load
                ):
                    continue
                match = self._radix_match_prefix(raw_tokens, mm_hashes)

            if store_target > 0 and match.matched_tokens >= store_target:
                self._mark_store_prefix_emitted(req_id, store_target)

            if req_id in self._requests_need_load:
                if match.matched_tokens > 0 and match.matched_hash:
                    logger.info(
                        "[v1_engine] build_connector_meta(radix): req=%s -> LOAD prefix=%d",
                        req_id,
                        match.matched_tokens,
                    )
                    if self._add_radix_load_request(
                        meta,
                        req_id=req_id,
                        raw_tokens=raw_tokens,
                        mm_hashes=mm_hashes,
                        block_ids=block_ids,
                        match=match,
                        available_tokens=block_capacity_tokens,
                    ):
                        emitted_load_req_ids.add(req_id)

            if req_id in emitted_load_req_ids:
                # Some schedulers already include the external hit in computed.
                available_tokens = self._radix_available_tokens(
                    block_ids, max(computed, match.matched_tokens), scheduled
                )
            self._remember_store_plan(req_id, raw_tokens, mm_hashes, match)
            self._add_radix_stores(
                meta, req_id, raw_tokens, block_ids, mm_hashes, match,
                min(available_tokens, store_target),
            )

        # 已缓存请求（可选）
        cached_reqs = getattr(scheduler_output, "scheduled_cached_reqs", None)
        try:
            req_ids = list(getattr(cached_reqs, "req_ids", []) or [])
            resumed_ids = set(getattr(cached_reqs, "resumed_req_ids", None) or ())
            resumed = getattr(cached_reqs, "resumed_from_preemption", None) or ()
            resumed_ids.update(req_id for req_id, flag in zip(req_ids, resumed) if flag)
            new_block_ids = list(getattr(cached_reqs, "new_block_ids", []) or [])
            num_computed = list(
                getattr(cached_reqs, "num_computed_tokens", []) or []
            )
        except Exception:
            req_ids, resumed_ids, new_block_ids, num_computed = [], set(), [], []

        for i, req_id in enumerate(req_ids):
            if req_id in getattr(self, '_direct_hits', {}):
                continue
            nbids = new_block_ids[i] if i < len(new_block_ids) else None
            flat = self._normalize_block_ids(nbids)
            if req_id in resumed_ids and (self._radix_enable or packed_kv.enabled()):
                # vLLM supplies a replacement table after preemption.
                # The old physical blocks may already belong to another request.
                getattr(self, "_prompt_plans", {}).pop(req_id, None)
                self._request_block_ids[req_id] = flat
                self._drop_pending_store_requests(req_id)
            elif flat:
                self._merge_block_ids(req_id, flat)
            if req_id in self._requests_need_load:
                request = self._requests_need_load[req_id]
                total_tokens = int(
                    (num_computed[i] if i < len(num_computed) else 0)
                    + getattr(
                        scheduler_output,
                        "num_scheduled_tokens",
                        {},
                    ).get(req_id, 0)
                )
                token_ids = list(
                    getattr(request, "all_token_ids", [])[:total_tokens]
                )
                block_ids = self._request_block_ids.get(req_id, [])
                if not block_ids:
                    if self._radix_enable:
                        continue
                    block_ids = [0]
                mm_hashes = [
                    getattr(f, "identifier", "")
                    for f in (getattr(request, "mm_features", []) or [])
                ]
                if self._radix_enable:
                    request_prompt_tokens = self._get_prompt_token_ids(request)
                    raw_tokens = request_prompt_tokens[
                        : max(0, len(request_prompt_tokens) - 1)
                    ]
                    if not mm_hashes:
                        mm_hashes = self._get_mm_hashes(request)
                    match = self._radix_matches.get(req_id)
                    if match is None:
                        match = self._radix_match_prefix(raw_tokens, mm_hashes)
                        self._radix_matches[req_id] = match
                    available_tokens = max(0, len(block_ids) * int(self._block_size))
                    if self._add_radix_load_request(
                        meta,
                        req_id=req_id,
                        raw_tokens=raw_tokens,
                        mm_hashes=mm_hashes,
                        block_ids=block_ids,
                        match=match,
                        available_tokens=available_tokens,
                    ):
                        emitted_load_req_ids.add(req_id)
                else:
                    request_prompt_tokens = self._get_prompt_token_ids(request)
                    raw_tokens = request_prompt_tokens[
                        : max(0, len(request_prompt_tokens) - 1)
                    ]
                    num_tokens_to_check = _align_to_block_size(
                        len(raw_tokens), self._block_size
                    )
                    if self._add_full_load_request(
                        meta,
                        req_id=req_id,
                        raw_tokens=raw_tokens,
                        mm_hashes=mm_hashes,
                        block_ids=block_ids,
                        num_tokens_to_check=num_tokens_to_check,
                    ):
                        emitted_load_req_ids.add(req_id)

            if (
                req_id not in processed_req_ids
                and req_id not in self._requests_need_load
                and self._request_store_is_complete(req_id)
            ):
                continue

            # Continue scheduling full-prefix STORE as blocks accumulate for
            # chunked prefill. The first scheduler step may have only a prefix
            # of the prompt allocated, so publishing the full prompt hash there
            # would create a false cache hit.
            if not self._radix_enable and req_id not in processed_req_ids:
                req_obj = self._requests.get(req_id)
                if req_obj is None:
                    continue
                token_ids_full = self._get_prompt_token_ids(req_obj)
                mm_hashes_full = self._get_mm_hashes(req_obj)
                raw_tokens_full = token_ids_full[: max(0, len(token_ids_full) - 1)]
                num_tokens_to_check = _align_to_block_size(
                    len(raw_tokens_full), self._block_size
                )
                if num_tokens_to_check <= 0:
                    continue
                if not self._should_emit_store_prefix(req_id, num_tokens_to_check):
                    continue
                block_ids_full = self._request_block_ids.get(req_id, [])
                if not block_ids_full:
                    continue
                available_tokens = max(
                    0, len(block_ids_full) * int(self._block_size)
                )
                try:
                    total_tokens = int(
                        (num_computed[i] if i < len(num_computed) else 0)
                        + getattr(
                            scheduler_output,
                            "num_scheduled_tokens",
                            {},
                        ).get(req_id, 0)
                    )
                except Exception:
                    total_tokens = 0
                if total_tokens > 0:
                    total_tokens = _align_to_block_size(total_tokens, self._block_size)
                    available_tokens = min(available_tokens, total_tokens)
                if available_tokens < num_tokens_to_check:
                    continue
                aligned_tokens = raw_tokens_full[:num_tokens_to_check]
                folder = self._generate_foldername_debug(
                    torch.tensor(aligned_tokens),
                    mm_hashes_full,
                    create_folder=False,
                )
                if self._v1_meta is not None:
                    try:
                        if self._frontier_exists(
                            folder, min_tokens=num_tokens_to_check
                        ):
                            self._mark_store_prefix_emitted(
                                req_id, num_tokens_to_check
                            )
                            continue
                    except Exception:
                        pass
                logger.info(
                    "[v1_engine] build_connector_meta: cached_req=%s -> STORE len=%d",
                    req_id,
                    num_tokens_to_check,
                )
                meta.add_request(
                    req_id=req_id,
                    token_ids=aligned_tokens,
                    block_ids=block_ids_full,
                    block_size=self._block_size,
                    is_store=True,
                    mm_hashes=mm_hashes_full,
                )
                self._mark_store_prefix_emitted(req_id, num_tokens_to_check)
                continue

            # Continue scheduling radix STORE as blocks accumulate for cached reqs.
            # This is required for non-chunked radix too, otherwise first scheduler
            # step may have too few allocated blocks and STORE never gets scheduled.
            if self._radix_enable and req_id not in processed_req_ids:
                req_obj = self._requests.get(req_id)
                if req_obj is None:
                    continue
                token_ids_full = self._get_prompt_token_ids(req_obj)
                mm_hashes_full = self._get_mm_hashes(req_obj)
                raw_tokens_full = token_ids_full[: max(0, len(token_ids_full) - 1)]
                if len(raw_tokens_full) <= 0:
                    continue
                block_ids_full = self._request_block_ids.get(req_id, [])
                if not block_ids_full:
                    continue
                available_tokens = self._radix_available_tokens(
                    block_ids_full,
                    num_computed[i] if i < len(num_computed) else 0,
                    getattr(scheduler_output, "num_scheduled_tokens", {}).get(req_id),
                )
                if available_tokens <= 0:
                    continue
                match = self._continued_store_plan(req_id, raw_tokens_full, mm_hashes_full)
                target_tokens = self._set_request_store_target(
                    req_id, len(raw_tokens_full)
                )
                if target_tokens > 0 and match.matched_tokens >= target_tokens:
                    self._mark_store_prefix_emitted(req_id, target_tokens)
                    continue
                self._add_radix_stores(
                    meta, req_id, raw_tokens_full, block_ids_full, mm_hashes_full, match,
                    min(available_tokens, target_tokens),
                )

        if getattr(self, "_reuse_live_prefix", False):
            # A single step of history. No added lifetime for model KV pages.
            if meta.requests:
                loads = [r for r in meta.requests if not r.is_store]
                if loads and self._last_scheduled_loads:
                    live_prefix.authorize(self._last_scheduled_loads, loads, scheduler_output,
                                          self._request_block_ids, self._block_size)
                self._last_scheduled_loads = {r.req_id: r for r in loads}
            elif self._last_scheduled_loads:
                self._last_scheduled_loads.clear()
        for req_id in emitted_load_req_ids:
            self._requests_need_load.pop(req_id, None)
        try:
            load_reqs = sum(1 for req in meta.requests if not req.is_store)
            store_reqs = sum(1 for req in meta.requests if req.is_store)
            chunk_ranges = sum(len(req.radix_chunk_ranges or []) for req in meta.requests)
        except Exception:
            load_reqs = store_reqs = chunk_ranges = 0
        if getattr(self, "_prefill_only", False) and meta.requests:
            # Never transfer a final prompt wait to the first decode step.
            # Check the entire scheduled batch, including requests that have
            # no new STORE records (e.g. a concurrent decode).
            scheduled = set(getattr(scheduler_output, "num_scheduled_tokens", {}) or {})
            storing = {r.req_id for r in meta.requests if r.is_store}
            continues = (
                bool(scheduled) and scheduled == storing
                and all(not r.is_store or r.store_slots_local for r in meta.requests)
                and all(self._request_store_target_tokens.get(k, 0) >
                        self._request_store_emitted_tokens.get(k, 0) for k in scheduled)
            )
            meta.more_prompt = continues and all(r.is_store for r in meta.requests)
            meta.defer_after_restore = (
                self._allow_after_restore and continues and load_reqs > 0
                and len(scheduled) == 1 and all(r.req_id in scheduled for r in meta.requests)
            )
        if getattr(self, "_ttft_slo_ms", 0) and load_reqs:
            meta.deadlines_ns = {r.req_id: self._due_ns[r.req_id] for r in meta.requests
                                 if not r.is_store and r.req_id in self._due_ns}
        if getattr(self, "_decode_overlap", False) and not meta.requests:
            meta.decode_only = latency.pure_decode(scheduler_output, self._ready_for_decode)
        self._remember_pending_store_requests(list(meta.requests))
        _ttft_log(
            "build_connector_meta",
            requests=len(meta.requests),
            load_reqs=load_reqs,
            store_reqs=store_reqs,
            chunk_ranges=chunk_ranges,
            elapsed_ms=f"{(time.perf_counter() - trace_start) * 1000.0:.3f}",
        )
        return meta

    def request_finished(
        self,
        request: Any,
        block_ids: list[int],
    ) -> tuple[bool, Optional[dict[str, Any]]]:
        if self._overlap_save and self._host_batch is not None:
            self._join_host_batch()
        try:
            req_id = self._get_req_id(request)
        except Exception:
            req_id = ""
        if req_id:
            if self._async_store_publish:
                if not self._append_write_handoff:
                    self._poll_async_store_completion(block=False)
                with self._async_store_lock:
                    pending = req_id in self._async_store_pending_req_ids
                    finished = req_id in self._async_store_finished_req_ids
                    if pending and not finished:
                        self._async_store_cleanup_req_ids.add(req_id)
                if pending and not finished:
                    self._ensure_async_store_finalizer()
                    _ttft_log("request_finished_defer_free", req=req_id)
                    return True, None
            self._cleanup_request_state(req_id)
        if not self._append_write_handoff:
            self._finalize_pending_meta()
        return False, None

    # ---------------- helpers ----------------

    def _cleanup_request_state(self, req_id: str) -> None:
        if not req_id:
            return
        if self._radix_buffered_writes:
            self._flush_buffered_writes(req_id)
        self._requests_need_load.pop(req_id, None)
        self._requests.pop(req_id, None)
        getattr(self, "_due_ns", {}).pop(req_id, None)
        getattr(self, "_direct_hits", {}).pop(req_id, None)
        getattr(self, "_last_scheduled_loads", {}).pop(req_id, None)
        self._request_block_ids.pop(req_id, None)
        self._radix_matches.pop(req_id, None)
        getattr(self, "_prompt_plans", {}).pop(req_id, None)
        self._request_store_emitted_tokens.pop(req_id, None)
        self._request_store_target_tokens.pop(req_id, None)
        self._drop_pending_store_requests(req_id)
        if self._async_store_publish:
            with self._async_store_lock:
                self._async_store_pending_req_ids.discard(req_id)
                self._async_store_started_req_ids.discard(req_id)
                self._async_store_finished_req_ids.discard(req_id)
                self._async_store_cleanup_req_ids.discard(req_id)

    def _ensure_async_store_finalizer(self) -> None:
        if not self._async_store_publish:
            return
        with self._async_store_lock:
            if not self._async_store_pending_req_ids:
                return
        with self._async_store_finalizer_lock:
            if self._closing.is_set():
                return
            thread = self._async_store_finalizer_thread
            if thread is not None and thread.is_alive():
                return
            thread = threading.Thread(
                target=self._async_store_finalizer_loop,
                name="dkv-async-store-finalizer",
                daemon=True,
            )
            self._async_store_finalizer_thread = thread
            thread.start()

    def _async_store_finalizer_loop(self) -> None:
        try:
            while not self._closing.is_set():
                with self._async_store_lock:
                    has_pending = bool(self._async_store_pending_req_ids)
                if not has_pending:
                    return
                if self._append_write_handoff:
                    done = self._publish_staged_append_writes()
                else:
                    done = self._poll_async_store_completion(block=True)
                if done:
                    continue
                self._closing.wait(0.01)
        finally:
            with self._async_store_finalizer_lock:
                if self._async_store_finalizer_thread is threading.current_thread():
                    self._async_store_finalizer_thread = None
            if self._append_write_handoff:
                self._ensure_async_store_finalizer()

    def _publish_staged_append_writes(self) -> bool:
        with self._store_submission_lock:
            if self._store_forward_in_progress:
                return False
            with self._futures_lock:
                if not all(future.done() for future in self._save_futures):
                    return False
                futures = self._save_futures[:]
                self._save_futures.clear()
            with self._pending_meta_lock:
                pending = dict(self._pending_meta)
                self._pending_meta.clear()
            with self._offset_manifest_lock:
                manifests = dict(self._offset_manifest_pending)
                self._offset_manifest_pending.clear()
            with self._async_store_lock:
                staged = self._async_store_pending_req_ids & self._async_store_started_req_ids
                self._async_store_pending_req_ids.difference_update(staged)
                self._async_store_started_req_ids.difference_update(staged)
                # The append queue owns independent bytes. The scheduler may
                # return the source GPU blocks while these records are persisted.
                self._async_store_finished_req_ids.update(staged)

        for future in futures:
            try:
                future.result()
            except Exception:
                logger.exception("Could not stage a KV write")
                for entry in pending.values():
                    entry.failed = True
        if not staged and not pending and not manifests:
            return False

        self._flush_storage_writes()
        paths = [path for entries in manifests.values()
                 for path, offset, *_ in entries.values() if offset is None]
        offsets = self._lookup_write_offsets(paths) if paths else {}
        for folder_rel, entries in manifests.items():
            folder_abs = os.path.join(self._storage_path, folder_rel)
            for layer, (path, confirmed, _, fmt) in entries.items():
                if confirmed is not None:
                    continue
                info = offsets.get(path)
                if info is None:
                    if folder_abs in pending:
                        pending[folder_abs].failed = True
                    continue
                offset, size = info
                entries[layer] = path, offset, size, fmt
                self._cache_offset_meta_info(path, (offset, size, fmt))
        # Use only the detached snapshot, after the queue has acknowledged
        # all offsets. The next forward may already be filling live maps.
        if getattr(self, "_batch_publish", False) and getattr(self, "_expected_append_layers", None):
            self._publish_append_batch(pending, manifests)
        else:
            self._flush_offset_manifests(manifests)
            self._publish_pending_hashes(pending)
        return True

    def _poll_async_store_completion(self, block: bool = False) -> bool:
        if not self._async_store_publish:
            return True
        with self._async_store_lock:
            pending_req_ids = set(self._async_store_pending_req_ids)
            started_req_ids = set(self._async_store_started_req_ids)
        if not pending_req_ids:
            return True
        publishable_req_ids = pending_req_ids & started_req_ids
        if not publishable_req_ids:
            _ttft_log(
                "async_store_wait_start",
                pending=len(pending_req_ids),
                started=len(started_req_ids),
            )
            return False

        while True:
            with self._futures_lock:
                futures = list(self._save_futures)
            if not futures:
                all_done = True
            else:
                all_done = all(getattr(f, "done", lambda: True)() for f in futures)
            if all_done or not block:
                break
            time.sleep(0.01)
        if not all_done:
            _ttft_log(
                "async_store_wait_futures",
                pending=len(pending_req_ids),
                started=len(started_req_ids),
                futures=len(futures),
            )
            return False

        with self._futures_lock:
            futures = list(self._save_futures)
            self._save_futures.clear()
        for f in futures:
            try:
                f.result()
            except Exception as exc:
                logger.warning("[v1_engine] async store failed: err=%s", exc)
        self._flush_pending_write_tasks()
        self._flush_storage_writes()
        self._finalize_pending_meta()
        with self._async_store_lock:
            finished = set(self._async_store_pending_req_ids) & set(
                self._async_store_started_req_ids
            )
            self._async_store_pending_req_ids.difference_update(finished)
            self._async_store_started_req_ids.difference_update(finished)
            self._async_store_finished_req_ids.update(finished)
        if finished:
            _ttft_log("async_store_ready", reqs=",".join(sorted(finished)))
        return True

    def _get_config_path(self, vllm_config: Any) -> Optional[str]:
        try:
            kvt = getattr(vllm_config, "kv_transfer_config", None)
            if kvt is not None:
                path = getattr(kvt, "config_path", None)
                if path:
                    return str(path)
                extra = getattr(kvt, "kv_connector_extra_config", None)
                if isinstance(extra, dict):
                    p = extra.get("config_path")
                    if p:
                        return str(p)
                extra = getattr(kvt, "extra_config", None)
                if isinstance(extra, dict):
                    p = extra.get("config_path")
                    if p:
                        return str(p)
        except Exception:
            pass
        return None

    def _resolve_dkv_path(self, vllm_config: Any) -> Optional[str]:
        """从 kv_transfer_config / config.json 解析 dkv_storage_path."""
        # 1) 先看 vllm_config.kv_transfer_config 是否显式提供 dkv_storage_path
        try:
            kvt = getattr(vllm_config, "kv_transfer_config", None)
            if kvt is not None:
                path = getattr(kvt, "dkv_storage_path", None)
                if path:
                    return str(path)
                extra = getattr(kvt, "extra_config", None)
                if isinstance(extra, dict):
                    p = extra.get("dkv_storage_path")
                    if p:
                        return str(p)
        except Exception:
            pass

        # 2) 否则从 config.json.kv_transfer_config 读取
        try:
            cfg_path = self._get_config_path(vllm_config)
            cfg = load_config_from_json(cfg_path) if cfg_path else load_config_from_json()
            kvt_json = getattr(cfg, "kv_transfer_config", None)
            if kvt_json is not None:
                path = getattr(kvt_json, "dkv_storage_path", None)
                if path:
                    return str(path)
                path2 = getattr(kvt_json, "storage_dir", None) or getattr(
                    kvt_json, "local_dir", None
                )
                if path2:
                    return str(path2)
        except Exception:
            pass

        # 3) 仍然失败则交由调用方使用默认路径
        return None

    def _get_kv_transfer_value(self, name: str, default: Any) -> Any:
        for kvt in (
            getattr(self, "_kv_transfer_config", None),
            getattr(self.vllm_config, "kv_transfer_config", None),
        ):
            if kvt is None:
                continue
            try:
                val = getattr(kvt, name)
            except Exception:
                val = None
            if val is not None:
                return val
            extra = getattr(kvt, "kv_connector_extra_config", None)
            if isinstance(extra, dict) and name in extra:
                return extra.get(name)
            extra = getattr(kvt, "extra_config", None)
            if isinstance(extra, dict) and name in extra:
                return extra.get(name)
        return default

    def _get_int_config(self, name: str, default: int) -> int:
        val = self._get_kv_transfer_value(name, default)
        try:
            return int(val)
        except Exception:
            return int(default)

    def _get_optional_int_config(self, name: str) -> Optional[int]:
        val = self._get_kv_transfer_value(name, None)
        if val is None:
            return None
        try:
            return int(val)
        except Exception:
            return None

    def _get_list_config(self, name: str, default: list[str]) -> list[str]:
        val = self._get_kv_transfer_value(name, default)
        if val is None:
            return list(default)
        if isinstance(val, (list, tuple, set)):
            return [str(v) for v in val]
        if isinstance(val, str):
            return [val]
        return list(default)

    def _get_dict_config(self, name: str, default: dict[str, Any]) -> dict[str, Any]:
        val = self._get_kv_transfer_value(name, default)
        return val if isinstance(val, dict) else dict(default)

    def _resolve_config_path(self, path: str) -> Optional[str]:
        if not path:
            return None
        try:
            p = str(path)
        except Exception:
            return None
        if os.path.isabs(p):
            return p
        base = getattr(self, "_config_dir", None) or os.getcwd()
        return os.path.join(base, p)

    def _load_token_id_file(self, path: str) -> list[int]:
        resolved = self._resolve_config_path(path)
        if not resolved or not os.path.exists(resolved):
            logger.warning("[v1_engine] punct token id file not found: %s", path)
            return []
        try:
            with open(resolved, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as exc:
            logger.warning(
                "[v1_engine] failed to read punct token id file %s: %s",
                resolved,
                exc,
            )
            return []
        if isinstance(data, dict):
            data = data.get("sentence_end", [])
        if isinstance(data, (list, tuple, set)):
            items = data
        else:
            items = [data]
        cleaned: list[int] = []
        for item in items:
            try:
                cleaned.append(int(item))
            except Exception:
                continue
        return cleaned

    def _normalize_punct_token_ids(
        self, raw: dict[str, Any]
    ) -> dict[str, set[int]]:
        out: dict[str, set[int]] = {}
        for key, value in (raw or {}).items():
            if value is None:
                continue
            k = str(key)
            if k.endswith("_file"):
                base_key = k[: -len("_file")]
                loaded = self._load_token_id_file(value)
                if loaded:
                    out.setdefault(base_key, set()).update(loaded)
                continue
            if isinstance(value, str):
                maybe_path = self._resolve_config_path(value)
                if maybe_path and os.path.exists(maybe_path):
                    loaded = self._load_token_id_file(value)
                    if loaded:
                        out.setdefault(k, set()).update(loaded)
                    continue
            if isinstance(value, (list, tuple, set)):
                items = value
            else:
                items = [value]
            cleaned: set[int] = set()
            for item in items:
                try:
                    cleaned.add(int(item))
                except Exception:
                    continue
            out[k] = cleaned
        return out

    @staticmethod
    def _normalize_punct_texts(
        raw: dict[str, Any]
    ) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for key, value in (raw or {}).items():
            if value is None:
                continue
            if isinstance(value, (list, tuple, set)):
                items = value
            else:
                items = [value]
            cleaned: list[str] = []
            for item in items:
                try:
                    cleaned.append(str(item))
                except Exception:
                    continue
            out[str(key)] = cleaned
        return out

    def _get_req_id(self, request: Any) -> str:
        return str(getattr(request, "request_id", getattr(request, "req_id", "?")))

    def _storage_request_trace(self, reqs: object):
        storage = self._v1_storage
        trace_fn = getattr(storage, "request_trace", None) if storage is not None else None
        if callable(trace_fn):
            try:
                return trace_fn(reqs)
            except Exception:
                return nullcontext()
        return nullcontext()

    def _get_prompt_token_ids(self, request: Any) -> list[int]:
        return list(getattr(request, "prompt_token_ids", []) or [])

    def _get_mm_hashes(self, request: Any) -> list[str]:
        mm_hashes = getattr(request, "mm_hashes", None)
        if isinstance(mm_hashes, list) and mm_hashes:
            return [str(h) for h in mm_hashes if h is not None]
        out: list[str] = []
        for feat in (getattr(request, "mm_features", []) or []):
            ident = getattr(feat, "identifier", None)
            if ident:
                out.append(str(ident))
        return out

    @staticmethod
    def _extract_layer_index(layer_name: str) -> Optional[int]:
        marker = "model.layers."
        idx = layer_name.find(marker)
        if idx == -1:
            return None
        start = idx + len(marker)
        end = start
        length = len(layer_name)
        while end < length and layer_name[end].isdigit():
            end += 1
        if end == start:
            return None
        try:
            return int(layer_name[start:end])
        except Exception:
            return None

    def _update_observed_num_layers(self, layer_names: list[str]) -> None:
        max_idx: Optional[int] = None
        for layer_name in layer_names:
            layer_idx = self._extract_layer_index(layer_name)
            if layer_idx is None:
                continue
            if max_idx is None or layer_idx > max_idx:
                max_idx = layer_idx
        if max_idx is None:
            return
        observed = max_idx + 1
        prev = getattr(self, "_observed_num_layers", None)
        if prev is None or observed > prev:
            self._observed_num_layers = observed

    def _should_sync_layer(self, layer_name: str) -> bool:
        front_n = self._layer_split_front
        back_m = getattr(self, "_layer_pipeline_back_m", None)

        if front_n is not None and front_n < 0:
            return True

        layer_idx = self._extract_layer_index(layer_name)
        if layer_idx is None:
            return False

        if front_n is not None and layer_idx < front_n:
            return True

        if back_m is None:
            return False

        try:
            back_m = int(back_m)
        except Exception:
            return False

        if back_m <= 0:
            return True

        total_layers = getattr(self, "_observed_num_layers", None)
        if total_layers is None or total_layers <= 0:
            return False

        tail_start = max(0, int(total_layers) - back_m)
        sync_cutoff = tail_start
        if front_n is not None and front_n > sync_cutoff:
            sync_cutoff = int(front_n)
        return layer_idx < sync_cutoff

    def _should_sync_save_layer(self, layer_name: str) -> bool:
        if not getattr(self, "_save_sync_front_layers", False):
            return False
        return self._should_sync_layer(layer_name)

    def _radix_match_prefix(
        self, token_ids: list[int], mm_hashes: list[str]
    ) -> _RadixMatch:
        chunk_ends, chunk_hashes = self._radix_build_chain(token_ids, mm_hashes)
        matched_tokens = 0
        matched_index = -1
        matched_hash = None
        if self._v1_meta is None:
            return _RadixMatch(
                matched_tokens,
                matched_index,
                matched_hash,
                chunk_ends,
                chunk_hashes,
            )
        if self._radix_chunked_storage:
            checkpoint_indices = self._radix_checkpoint_indices(len(chunk_hashes), chunk_ends)
            if getattr(self, "_two_phase_publish", False):
                self._local_l1.await_handoff([chunk_hashes[i] for i in checkpoint_indices])
            exists_list: Optional[list[bool]] = None
            if self._v1_meta_batch_probe and len(checkpoint_indices) > 1:
                try:
                    exists_list = self._frontier_exists_batch(
                        [
                            os.path.join(self._storage_path, chunk_hashes[i])
                            for i in checkpoint_indices
                        ]
                    )
                except Exception:
                    exists_list = None
            exists_by_index: dict[int, bool] = {}
            if exists_list is not None and len(exists_list) == len(checkpoint_indices):
                exists_by_index = dict(zip(checkpoint_indices, exists_list))
            for i in checkpoint_indices:
                exists = exists_by_index.get(i)
                if exists is None:
                    folder_abs = os.path.join(self._storage_path, chunk_hashes[i])
                    try:
                        exists = bool(self._frontier_exists(folder_abs))
                    except Exception:
                        exists = False
                if not exists:
                    break
                matched_tokens = chunk_ends[i]
                matched_index = i
                matched_hash = chunk_hashes[i]
            # The last LOAD may be a prefix of a different record. Do not
            # advance matched_index: the new branch must publish a full record.
            first = matched_index + 1
            if getattr(self, "_branch_lookup", False) and first < len(chunk_hashes):
                last = first + branch.STRIDE
                path = branch.Path(matched_tokens, tuple(chunk_hashes[first:last]))
                try:
                    ends = chunk_ends[first:last]
                    packed = (self._pack_token_ids_u32(token_ids[matched_tokens:ends[-1]])
                              if getattr(self, "_branch_pages", False) else None)
                    donor = path.resolve(self._storage_path, self._v1_meta, ends, packed)
                except Exception:
                    logger.warning("DKV branch lookup failed, using full checkpoints",
                                   exc_info=True)
                    donor = None
                if donor:
                    return _RadixMatch(donor.end, matched_index, donor.name, chunk_ends,
                                       chunk_hashes, donor)
            return _RadixMatch(matched_tokens, matched_index, matched_hash,
                               chunk_ends, chunk_hashes)
        exists_list: Optional[list[bool]] = None
        if self._v1_meta_batch_probe and len(chunk_hashes) > 1:
            try:
                exists_list = self._frontier_exists_batch(
                    [os.path.join(self._storage_path, h) for h in chunk_hashes]
                )
            except Exception:
                exists_list = None
        for i, (end_idx, h) in enumerate(zip(chunk_ends, chunk_hashes)):
            if exists_list is not None and i < len(exists_list):
                exists = bool(exists_list[i])
            else:
                folder_abs = os.path.join(self._storage_path, h)
                try:
                    exists = self._frontier_exists(folder_abs)
                except Exception:
                    exists = False
            if not exists:
                break
            matched_tokens = end_idx
            matched_index = i
            matched_hash = h
        return _RadixMatch(
            matched_tokens,
            matched_index,
            matched_hash,
            chunk_ends,
            chunk_hashes,
        )

    def _frontier_exists(
        self, folder_abs: str, min_tokens: Optional[int] = None
    ) -> bool:
        if self._v1_meta is None:
            return False
        if not self._v1_meta.hash_exists(folder_abs):
            return False
        try:
            state = self._v1_meta.get_frontier_state(folder_abs)
        except Exception:
            state = None
        if not self._is_frontier_state_matchable(state):
            return False
        if min_tokens is None:
            return True
        try:
            required = int(min_tokens)
        except Exception:
            required = 0
        if required <= 0:
            return True
        if state is None:
            return False
        try:
            stored = int(state.get("num_tokens", 0) or 0)
        except Exception:
            stored = 0
        return stored >= required

    def _frontier_exists_batch(self, folder_abs_list: list[str]) -> list[bool]:
        if self._v1_meta is None:
            return [False] * len(folder_abs_list)
        exists_list = self._v1_meta.hash_exists_batch(folder_abs_list)
        positives = [
            folder_abs
            for folder_abs, exists in zip(folder_abs_list, exists_list)
            if exists
        ]
        states_by_folder: dict[str, Optional[dict[str, Any]]] = {}
        if positives:
            try:
                state_list = self._v1_meta.get_frontier_state_batch(positives)
                states_by_folder = dict(zip(positives, state_list))
            except Exception:
                states_by_folder = {folder_abs: None for folder_abs in positives}
        return [
            bool(exists)
            and self._is_frontier_state_matchable(states_by_folder.get(folder_abs))
            for folder_abs, exists in zip(folder_abs_list, exists_list)
        ]

    def _is_frontier_state_matchable(
        self, state: Optional[dict[str, Any]]
    ) -> bool:
        if state is None:
            return True
        readiness = str(state.get("readiness") or "FULL_READY").upper()
        if readiness in ("FULL_READY", "READY"):
            return True
        if readiness == "PARTIAL_READY":
            return bool(getattr(self, "_allow_partial_ready_match", False))
        return False

    def _radix_tail_split(self, ends: list[int]) -> bool:
        if not getattr(self, "_radix_tail_checkpoint", False) or len(ends) < 2:
            return False
        # The previous complete chunk must be inside the final group.
        return (
            (len(ends) - 1) % self._radix_store_every_n != 0
            and 0 < ends[-1] - ends[-2] < self._radix_chunk_tokens
        )

    def _radix_checkpoint_indices(
        self, chunk_count: int, ends: Optional[list[int]] = None
    ) -> list[int]:
        if chunk_count <= 0:
            return []
        if not self._radix_store_intermediate:
            return [chunk_count - 1]
        extra = chunk_count - 2 if ends and self._radix_tail_split(ends) else -1
        out: list[int] = []
        for i in range(chunk_count):
            is_last = i == chunk_count - 1
            if i != extra and not is_last and self._radix_store_every_n > 1:
                if ((i + 1) % self._radix_store_every_n) != 0:
                    continue
            out.append(i)
        return out

    def _radix_select_store_prefixes(
        self, match: _RadixMatch
    ) -> list[tuple[int, str]]:
        if not match.chunk_ends:
            return []
        out: list[tuple[int, str]] = []
        for i in self._radix_checkpoint_indices(len(match.chunk_ends), match.chunk_ends):
            end_idx = match.chunk_ends[i]
            h = match.chunk_hashes[i]
            if self._v1_meta is not None and i <= match.matched_index:
                continue
            out.append((end_idx, h))
        return out

    def _should_emit_store_prefix(self, req_id: str, end_idx: int) -> bool:
        prev = self._request_store_emitted_tokens.get(req_id, 0)
        return int(end_idx) > int(prev)

    def _mark_store_prefix_emitted(self, req_id: str, end_idx: int) -> None:
        prev = self._request_store_emitted_tokens.get(req_id, 0)
        if int(end_idx) > int(prev):
            self._request_store_emitted_tokens[req_id] = int(end_idx)

    def _set_request_store_target(self, req_id: str, num_tokens: int) -> int:
        target = _align_to_block_size(int(num_tokens), self._block_size)
        if not req_id or target <= 0:
            return target
        prev = self._request_store_target_tokens.get(req_id, 0)
        if target > int(prev):
            self._request_store_target_tokens[req_id] = target
        return self._request_store_target_tokens.get(req_id, target)

    def _ready_for_decode(self, req_id: str) -> bool:
        # Native full hits have no writable connector ranges. Do not mark
        # them published. pure_decode independently requires a generated token,
        # excludes new/resumed requests and checks every running sequence.
        return bool(getattr(self, '_direct_hits', {}).get(req_id)) or self._request_store_is_complete(req_id)

    def _request_store_is_complete(self, req_id: str) -> bool:
        target = int(self._request_store_target_tokens.get(req_id, 0) or 0)
        if target <= 0:
            return False
        emitted = int(self._request_store_emitted_tokens.get(req_id, 0) or 0)
        return emitted >= target

    @staticmethod
    def _normalize_block_ids(raw: Any) -> list[int]:
        """Flatten nested block id groups into a list[int]."""
        if raw is None:
            return []
        # common shapes: [[...]] or (...) of lists
        items: list[Any]
        if isinstance(raw, (list, tuple)):
            items = list(raw)
        else:
            items = [raw]
        out: list[int] = []
        for item in items:
            if isinstance(item, (list, tuple)):
                for v in item:
                    try:
                        out.append(int(v))
                    except Exception:
                        continue
            else:
                try:
                    out.append(int(item))
                except Exception:
                    continue
        return out

    def _merge_block_ids(self, req_id: str, new_ids: list[int]) -> list[int]:
        if not new_ids:
            return self._request_block_ids.get(req_id, [])
        existing = self._request_block_ids.get(req_id, [])
        if not existing:
            self._request_block_ids[req_id] = list(new_ids)
            return self._request_block_ids[req_id]
        # if new_ids already contains existing as prefix, replace with new_ids
        if len(new_ids) >= len(existing) and new_ids[: len(existing)] == existing:
            self._request_block_ids[req_id] = list(new_ids)
            return self._request_block_ids[req_id]
        # otherwise, append missing ids in order
        merged = list(existing)
        seen = set(merged)
        for bid in new_ids:
            if bid in seen:
                continue
            merged.append(bid)
            seen.add(bid)
        self._request_block_ids[req_id] = merged
        return merged

    def _radix_build_aligned_ranges(
        self, match: _RadixMatch
    ) -> list[tuple[int, int, int, str]]:
        """Build aligned slot-mapping ranges per sparse radix checkpoint.

        Returns list of (chunk_index, start, end, hash_hex) where start/end
        are block-aligned global prefix coordinates.
        """
        ranges: list[tuple[int, int, int, str]] = []
        checkpoint_indices = self._radix_checkpoint_indices(len(match.chunk_ends), match.chunk_ends)
        prev_aligned = 0
        for i in checkpoint_indices:
            end_idx = match.chunk_ends[i]
            h = match.chunk_hashes[i]
            aligned_end = _align_to_block_size(end_idx, self._block_size)
            if aligned_end <= prev_aligned:
                continue
            ranges.append((i, prev_aligned, aligned_end, h))
            prev_aligned = aligned_end
        return ranges

    def _radix_build_chain(
        self, token_ids: list[int], mm_hashes: list[str]
    ) -> tuple[list[int], list[str]]:
        chunk_ends = self._radix_chunk_ends(token_ids)
        chunk_hashes: list[str] = []
        prev_hash: Optional[str] = None
        cursor = 0
        for end_idx in chunk_ends:
            chunk = token_ids[cursor:end_idx]
            h = self._radix_hash_chunk(prev_hash, chunk, mm_hashes)
            chunk_hashes.append(h)
            prev_hash = h
            cursor = end_idx
        if self._radix_tail_split(chunk_ends):
            # An old, unsplit record ends at the same token but starts earlier.
            # Name only the short suffix separately, after building the chain.
            # All other stored ranges keep their existing identities.
            chunk_hashes[-1] += f"-s{chunk_ends[-2]:x}"
        return chunk_ends, chunk_hashes

    def _radix_chunk_ends(self, token_ids: list[int]) -> list[int]:
        total = len(token_ids)
        if total <= 0:
            return []
        if total < self._radix_chunk_min_tokens:
            end = self._radix_align_end(0, total, total)
            return [end] if end > 0 else []
        strategy = self._radix_chunk_strategy
        if strategy == "fixed":
            return self._radix_fixed_chunks(token_ids, self._radix_chunk_tokens)
        if strategy == "heuristic":
            return self._radix_heuristic_chunks(token_ids, self._radix_chunk_tokens)
        return self._radix_semantic_chunks(token_ids)

    def _radix_fixed_chunks(self, token_ids: list[int], size: int) -> list[int]:
        total = len(token_ids)
        if size <= 0:
            return [total]
        out: list[int] = []
        cursor = 0
        while cursor < total:
            end = min(cursor + size, total)
            end = self._radix_align_end(cursor, end, total)
            if end <= cursor:
                break
            out.append(end)
            cursor = end
        return out

    def _radix_heuristic_chunks(
        self, token_ids: list[int], size: int
    ) -> list[int]:
        total = len(token_ids)
        if size <= 0:
            return [total]
        out: list[int] = []
        cursor = 0
        lookback = min(8, max(1, size))
        while cursor < total:
            target_end = min(cursor + size, total)
            window_start = max(cursor + self._radix_chunk_min_tokens, cursor)
            look_start = max(window_start, target_end - lookback)
            end = self._radix_find_boundary(
                token_ids,
                look_start,
                target_end,
                target=cursor + size,
            )
            if end is None:
                end = target_end
            end = self._radix_align_end(cursor, end, total)
            if end <= cursor:
                break
            out.append(end)
            cursor = end
        return out

    def _radix_semantic_chunks(self, token_ids: list[int]) -> list[int]:
        total = len(token_ids)
        out: list[int] = []
        cursor = 0
        while cursor < total:
            remaining = total - cursor
            if remaining <= self._radix_chunk_min_tokens:
                end = total
            else:
                window_start = min(cursor + self._radix_chunk_min_tokens, total)
                window_end = min(cursor + self._radix_chunk_max_tokens, total)
                end = self._radix_find_boundary(
                    token_ids,
                    window_start,
                    window_end,
                    target=cursor + self._radix_chunk_tokens,
                )
                if end is None:
                    end = window_end
            end = self._radix_align_end(cursor, end, total)
            if end <= cursor:
                break
            out.append(end)
            cursor = end
        return out

    def _radix_align_end(self, cursor: int, end: int, total: int) -> int:
        if self._block_size <= 1:
            return end
        aligned_len = _align_to_block_size(end - cursor, self._block_size)
        return min(total, cursor + aligned_len)

    def _radix_find_boundary(
        self,
        token_ids: list[int],
        start: int,
        end: int,
        target: int,
    ) -> Optional[int]:
        if end <= start:
            return None
        priorities = self._radix_boundary_priorities()
        candidates: dict[str, list[int]] = {
            "paragraph": [],
            "sentence_end": [],
            "clause": [],
            "comma": [],
        }
        for idx in range(start, end):
            token_id = token_ids[idx]
            token_text = self._radix_decode_token(token_id)
            if self._radix_is_paragraph(token_text):
                candidates["paragraph"].append(idx + 1)
            if self._radix_is_sentence_end(token_id, token_text):
                candidates["sentence_end"].append(idx + 1)
            if self._radix_is_clause(token_id, token_text):
                candidates["clause"].append(idx + 1)
            if self._radix_is_comma(token_id, token_text):
                candidates["comma"].append(idx + 1)

        for key in priorities:
            if candidates.get(key):
                return self._radix_pick_boundary(
                    candidates[key], start, end, target
                )
        return None

    def _radix_boundary_priorities(self) -> list[str]:
        mode = self._radix_boundary_mode
        if mode == "sentence_first":
            return ["sentence_end", "paragraph", "clause", "comma"]
        if mode in ("sentence_only", "paragraph_sentence_only"):
            return ["paragraph", "sentence_end"]
        return ["paragraph", "sentence_end", "clause", "comma"]

    def _radix_pick_boundary(
        self,
        candidates: list[int],
        window_start: int,
        window_end: int,
        target: int,
    ) -> int:
        pick = self._radix_boundary_pick
        if pick == "near_max":
            return max(candidates)
        if pick == "near_target":
            return min(candidates, key=lambda x: abs(x - target))
        return min(candidates)

    def _radix_decode_token(self, token_id: int) -> Optional[str]:
        if self._radix_boundary_detect not in ("decode", "token_id_then_decode"):
            return None
        tokenizer = None
        if tokenizer is None:
            return None
        try:
            return tokenizer.decode([int(token_id)])
        except Exception:
            return None

    def _radix_use_token_ids(self) -> bool:
        return self._radix_boundary_detect in ("token_id", "token_id_then_decode")

    def _radix_is_paragraph(self, token_text: Optional[str]) -> bool:
        if not token_text:
            return False
        for marker in self._radix_paragraph_breaks:
            if marker and marker in token_text:
                return True
        return False

    def _radix_is_sentence_end(
        self, token_id: int, token_text: Optional[str]
    ) -> bool:
        if self._radix_use_token_ids():
            ids = self._radix_punct_token_ids.get("sentence_end", set())
            if ids and token_id in ids:
                return True
        if token_text is None:
            return False
        if self._radix_single_newline_as_sentence_end and "\n" in token_text:
            return True
        for mark in self._radix_punct_texts.get("sentence_end", []):
            if mark and mark in token_text:
                return True
        return False

    def _radix_is_clause(
        self, token_id: int, token_text: Optional[str]
    ) -> bool:
        if self._radix_use_token_ids():
            ids = self._radix_punct_token_ids.get("clause", set())
            if ids and token_id in ids:
                return True
        if token_text is None:
            return False
        for mark in self._radix_punct_texts.get("clause", []):
            if mark and mark in token_text:
                return True
        return False

    def _radix_is_comma(
        self, token_id: int, token_text: Optional[str]
    ) -> bool:
        if self._radix_use_token_ids():
            ids = self._radix_punct_token_ids.get("comma", set())
            if ids and token_id in ids:
                return True
        if token_text is None:
            return False
        for mark in self._radix_punct_texts.get("comma", []):
            if mark and mark in token_text:
                return True
        return False

    def _radix_hash_chunk(
        self,
        prev_hash: Optional[str],
        chunk_ids: list[int],
        mm_hashes: list[str],
    ) -> str:
        hasher = hashlib.md5()
        if prev_hash:
            try:
                hasher.update(bytes.fromhex(prev_hash))
                hasher.update(b"\x00")
            except Exception:
                pass
        elif mm_hashes:
            try:
                hasher.update("|".join(mm_hashes).encode("utf-8"))
                hasher.update(b"\x00")
            except Exception:
                pass
        hasher.update(self._pack_token_ids_u32(chunk_ids))
        return hasher.hexdigest()

    @staticmethod
    def _pack_token_ids_u32(token_ids: list[int]) -> bytes:
        if not token_ids:
            return b""
        try:
            arr = array("I", token_ids)
        except OverflowError:
            arr = array("I", [(tid & 0xFFFFFFFF) for tid in token_ids])
        if sys.byteorder != "little":
            arr.byteswap()
        return arr.tobytes()

    def _update_pending_meta(
        self, folder_abs: str, num_tokens: int, file_size: int, ok: bool,
        rel_path: Optional[str] = None, branch_path: Optional[branch.Path] = None,
    ) -> None:
        if self._v1_meta is None:
            return
        with self._pending_meta_lock:
            entry = self._pending_meta.get(folder_abs)
            if entry is None:
                entry = _PendingMeta(
                    num_tokens=int(num_tokens or 0),
                    total_size=0,
                    failed=False, branch_path=branch_path,
                )
                self._pending_meta[folder_abs] = entry
            if entry.branch_path != branch_path:
                entry.failed = True
            if rel_path and getattr(self, "_expected_append_layers", None):
                name = os.path.splitext(os.path.basename(rel_path))[0]
                if name in entry.layer_paths or num_tokens != entry.num_tokens:
                    entry.failed = True
                entry.layer_paths[name] = rel_path
            entry.num_tokens = max(entry.num_tokens, int(num_tokens or 0))
            entry.total_size += int(file_size or 0)
            if not ok:
                entry.failed = True

    def _mark_hash_writing_once(self, folder_abs: str, num_tokens: int) -> None:
        if (
            not self._async_store_publish
            or self._v1_meta is None
            or not folder_abs
        ):
            return
        with self._writing_meta_lock:
            if folder_abs in self._writing_meta_marked:
                return
            self._writing_meta_marked.add(folder_abs)
        try:
            self._v1_meta.mark_hash_writing(
                folder_abs,
                num_tokens=int(num_tokens or 0),
                file_size=0,
            )
        except Exception:
            return

    def _buffer_radix_write(
        self,
        req_id: str,
        folder_abs: str,
        rel_path: str,
        data: bytes,
        num_tokens: int,
    ) -> None:
        if not req_id:
            return
        buffered = _BufferedWrite(
            req_id=req_id,
            folder_abs=folder_abs,
            rel_path=rel_path,
            data=data,
            num_tokens=num_tokens,
        )
        flush_req = None
        size = len(data)
        with self._radix_buffer_lock:
            self._radix_buffered_writes_map.setdefault(req_id, []).append(buffered)
            self._radix_buffered_bytes[req_id] = (
                self._radix_buffered_bytes.get(req_id, 0) + size
            )
            self._radix_buffered_total_bytes += size
            if (
                self._radix_buffered_max_bytes
                and self._radix_buffered_total_bytes >= self._radix_buffered_max_bytes
            ):
                flush_req = req_id
        if flush_req:
            self._flush_buffered_writes(flush_req)

    def _flush_buffered_writes(self, req_id: Optional[str]) -> None:
        if self._v1_storage is None:
            with self._radix_buffer_lock:
                if req_id is None:
                    self._radix_buffered_writes_map.clear()
                    self._radix_buffered_bytes.clear()
                    self._radix_buffered_total_bytes = 0
                else:
                    self._radix_buffered_writes_map.pop(req_id, None)
                    removed = self._radix_buffered_bytes.pop(req_id, 0)
                    self._radix_buffered_total_bytes = max(
                        0, self._radix_buffered_total_bytes - removed
                    )
            return

        with self._radix_buffer_lock:
            if req_id is None:
                buffered = []
                for _, items in self._radix_buffered_writes_map.items():
                    buffered.extend(items)
                self._radix_buffered_writes_map.clear()
                self._radix_buffered_bytes.clear()
                self._radix_buffered_total_bytes = 0
            else:
                buffered = self._radix_buffered_writes_map.pop(req_id, [])
                removed = self._radix_buffered_bytes.pop(req_id, 0)
                self._radix_buffered_total_bytes = max(
                    0, self._radix_buffered_total_bytes - removed
                )

        if not buffered:
            return

        trace_req_ids = sorted({rec.req_id for rec in buffered if rec.req_id})
        trace_reqs = ",".join(trace_req_ids)
        upload_start = time.perf_counter()
        total_bytes = sum(len(rec.data) for rec in buffered)
        with self._storage_request_trace(trace_req_ids):
            results, infos = self._upload_write_batch(
                [(rec.rel_path, rec.data) for rec in buffered]
            )
        upload_ms = (time.perf_counter() - upload_start) * 1000.0
        _ttft_log(
            "request_store_buffered_upload",
            reqs=trace_reqs,
            records=len(buffered),
            bytes=total_bytes,
            ok=sum(1 for item in results if item),
            failed=sum(1 for item in results if not item),
            elapsed_ms=f"{upload_ms:.3f}",
        )

        for rec, ok, offset_info in zip(buffered, results, infos):
            if not ok and not getattr(self._v1_storage, "asynchronous_append", False):
                try:
                    os.makedirs(rec.folder_abs, exist_ok=True)
                    filename = os.path.join(
                        rec.folder_abs, os.path.basename(rec.rel_path)
                    )
                    with open(filename, "wb") as f:
                        f.write(rec.data)
                except Exception:
                    pass
            fmt = "raw" if rec.rel_path.endswith(".kvbin") else "safetensors"
            layer_name = os.path.splitext(os.path.basename(rec.rel_path))[0]
            if offset_info is not None:
                if self._offset_meta_legacy_write:
                    self._store_offset_meta(
                        rec.rel_path,
                        layer_name,
                        rec.num_tokens,
                        offset_info[0],
                        offset_info[1],
                        fmt,
                    )
                self._cache_offset_meta_info(
                    rec.rel_path,
                    (int(offset_info[0]), int(offset_info[1]), fmt),
                )
            if ok:
                self._record_offset_manifest_entry(
                    rec.rel_path,
                    layer_name,
                    None if offset_info is None else int(offset_info[0]),
                    len(rec.data) if offset_info is None else int(offset_info[1]),
                    fmt,
                )
            self._update_pending_meta(
                rec.folder_abs, rec.num_tokens, len(rec.data), ok, rec.rel_path
            )

    def _upload_write_batch(
        self, items: list[tuple[str, bytes]]
    ) -> tuple[list[bool], list[Optional[tuple[int, int]]]]:
        """Keep each append's result paired with its own offset, including aliases."""
        storage = self._v1_storage
        confirmed = getattr(storage, "upload_batch_with_info", None)
        if getattr(storage, "asynchronous_append", False) and callable(confirmed):
            try:
                infos = confirmed(items)
            except Exception:
                logger.exception("Could not confirm append batch")
                infos = [None] * len(items)
            if infos is not None:
                if len(infos) != len(items):
                    return [False] * len(items), [None] * len(items)
                return [info is not None for info in infos], infos

        upload_batch = getattr(storage, "upload_batch", None)
        try:
            results = upload_batch(items) if callable(upload_batch) else None
        except Exception:
            results = None
        if results is None or len(results) != len(items):
            results = []
            for path, data in items:
                try:
                    results.append(storage.upload(path, data))
                except Exception:
                    results.append(False)
        offsets = {}
        if not self._append_write_handoff:
            offsets = self._lookup_write_offsets(
                [path for (path, _), ok in zip(items, results) if ok]
            )
        return results, [offsets.get(path) if ok else None
                         for (path, _), ok in zip(items, results)]

    def _lookup_write_offsets(
        self, paths: list[str]
    ) -> dict[str, Optional[tuple[int, int]]]:
        if not paths or not self._radix_offset_meta or self._v1_meta is None:
            return {}
        storage = self._v1_storage
        if storage is None:
            return {}
        try:
            batch = getattr(storage, "get_record_info_batch", None)
            offsets = batch(paths) if callable(batch) else None
        except Exception:
            offsets = None
        if offsets is not None and len(offsets) == len(paths):
            return dict(zip(paths, offsets))

        result = {}
        for path in paths:
            try:
                result[path] = storage.get_record_info(path)
            except Exception:
                result[path] = None
        return result

    def _flush_storage_writes(self) -> None:
        if self._v1_storage is None:
            return
        if self._overlap_save:
            self._v1_storage.flush_for_publication()
            return
        try:
            self._v1_storage.flush()
        except Exception:
            pass

    def _finalize_pending_meta(self) -> None:
        if self._v1_meta is None:
            with self._pending_meta_lock:
                self._pending_meta.clear()
            with self._offset_manifest_lock:
                self._offset_manifest_pending.clear()
            return
        if (
            getattr(self, "_batch_publish", False)
            and not self._async_store_publish
            and getattr(self, "_expected_append_layers", None)
        ):
            self._finalize_append_batch()
            return
        self._flush_offset_manifests()
        with self._pending_meta_lock:
            pending = dict(self._pending_meta)
            self._pending_meta.clear()
        self._publish_pending_hashes(pending)

    def _finalize_append_batch(self) -> None:
        """Synchronous only. All save futures have completed before the snapshot."""
        with self._pending_meta_lock:
            pending = self._pending_meta
            self._pending_meta = {}
        with self._offset_manifest_lock:
            manifests = self._offset_manifest_pending
            self._offset_manifest_pending = {}
        self._publish_append_batch(pending, manifests)

    def _publish_append_batch(self, pending, manifests) -> None:
        """Validate a completed snapshot and publish only whole segments."""
        ready = []
        rejected = {}
        expected = self._expected_append_layers
        for folder, entry in pending.items():
            rel = os.path.basename(folder)
            manifest = manifests.get(rel, {})
            if (
                entry.failed or entry.layer_paths.keys() != expected
                or manifest.keys() != expected
                or any(path != entry.layer_paths[layer] or offset is None
                       or size is None or size <= 0
                       for layer, (path, offset, size, _) in manifest.items())
            ):
                entry.failed = True
                rejected[folder] = entry
                continue
            ready.append((
                folder, entry.num_tokens, entry.total_size,
                self._offset_manifest_key(rel), self._encode_offset_manifest(manifest),
            ))

        if getattr(self, "_unconfirmed", None) and getattr(self, "_two_phase_publish", False) and (
                rejected or not self._unconfirmed.issubset({item[0] for item in ready})):
            # Never publish the other folders of an incomplete detached step.
            raise RuntimeError("final KV publication incomplete before metadata commit")
        for start in range(0, len(ready), 32):
            batch = ready[start : start + 32]
            try:
                if getattr(self, "_branch_lookup", False):
                    # All layer tasks agreed on this exact path. No dependency on
                    # scheduler-local state. Four operations per record at most.
                    branches = {}
                    for folder, end, *_ in batch:
                        path = pending[folder].branch_path
                        if (path and path.ids[-1] == os.path.basename(folder)
                                and (end - path.start + branch.UNIT - 1) // branch.UNIT == len(path.ids)
                                and all(info[3] == "raw" for info in manifests[path.ids[-1]].values())):
                            branches[folder] = path.key(self._storage_path)
                    if getattr(self, "_branch_pages", False):
                        tags = {folder: pending[folder].branch_path.tags for folder in branches}
                        self._v1_meta.mark_batch_stored(batch, branches, tags)
                    else:
                        self._v1_meta.mark_batch_stored(batch, branches)
                else:
                    self._v1_meta.mark_batch_stored(batch)
            except Exception:
                logger.exception("Could not confirm append metadata transaction")
                for folder, *_ in batch:
                    pending[folder].failed = True
                    rejected[folder] = pending[folder]
            else:
                if getattr(self, "_retire_published_stores", False):
                    self._retire_confirmed_stores(batch)
                if getattr(self, "_unconfirmed", None) is not None:
                    self._unconfirmed.difference_update(row[0] for row in batch)
                for folder, *_ in batch:
                    rel = os.path.basename(folder)
                    self._cache_offset_manifest(rel, manifests[rel])
                    if hasattr(self, "_writing_meta_lock"):
                        with self._writing_meta_lock:
                            self._writing_meta_marked.discard(folder)
        if rejected:
            # Invalidate local hints and release reservations for a full retry.
            with self._offset_manifest_lock:
                for folder in rejected:
                    self._offset_manifest_cache.pop(os.path.basename(folder), None)
            with self._offset_meta_cache_lock:
                for entry in rejected.values():
                    for path in entry.layer_paths.values():
                        self._offset_meta_cache.pop(path, None)
            self._publish_pending_hashes(rejected)

    def _retire_confirmed_stores(self, batch):
        # Only sync publication can retire entries here. For a chunk the
        # folder encodes all preceding tokens. Successful atomic publication
        # covers all siblings requesting that same chunk at the same offset.
        done = {(folder, length) for folder, length, *_ in batch}
        with self._pending_store_lock:
            finished = [
                key for key, req in self._pending_store_reqs.items()
                if req.store_slots_local and (req.folder_abs, key[-1]) in done
            ]
            for key in finished:
                del self._pending_store_reqs[key]
            # Removing completed entries introduces no work. Keep the revision
            # so that an idle step can still skip the remaining, planned layers.
            # Errors and new requests independently invalidate the revision.

    def _publish_pending_hashes(self, pending: dict[str, _PendingMeta]) -> None:
        if self._v1_meta is None:
            return
        expected = getattr(self, "_expected_append_layers", None)
        for folder_abs, entry in pending.items():
            if entry.failed or (expected and entry.layer_paths.keys() != expected):
                # Retry all layers together. A successful sibling of a failed
                # write must not permanently suppress the next complete batch.
                if entry.layer_paths:
                    with self._pending_write_lock:
                        for path in entry.layer_paths.values():
                            if self._write_committed_tokens.get(path) == entry.num_tokens:
                                self._write_committed_tokens.pop(path)
                    with self._pending_store_lock:
                        self._pending_store_revision += 1
                continue
            try:
                self._v1_meta.mark_hash_stored(
                    folder_abs,
                    num_tokens=entry.num_tokens,
                    file_size=entry.total_size,
                )
                with self._writing_meta_lock:
                    self._writing_meta_marked.discard(folder_abs)
            except Exception:
                continue

    @staticmethod
    def _offset_manifest_key(folder_rel: str) -> str:
        return f"__manifest__/{str(folder_rel).strip('/')}"

    def _decode_offset_manifest(
        self, raw: Optional[bytes]
    ) -> dict[str, tuple[str, Optional[int], Optional[int], str]]:
        if not raw:
            return {}
        try:
            obj = json.loads(raw.decode("utf-8"))
        except Exception:
            return {}
        layers = obj.get("layers", {}) if isinstance(obj, dict) else {}
        out: dict[str, tuple[str, Optional[int], Optional[int], str]] = {}
        if not isinstance(layers, dict):
            return out
        for layer_name, item in layers.items():
            if not isinstance(item, dict):
                continue
            rel_path = item.get("p")
            fmt = str(item.get("f") or "safetensors")
            if not rel_path:
                continue
            offset = item.get("o")
            size = item.get("s")
            try:
                offset_v = None if offset is None else int(offset)
            except Exception:
                offset_v = None
            try:
                size_v = None if size is None else int(size)
            except Exception:
                size_v = None
            out[str(layer_name)] = (str(rel_path), offset_v, size_v, fmt)
        return out

    def _encode_offset_manifest(
        self, manifest: dict[str, tuple[str, Optional[int], Optional[int], str]]
    ) -> bytes:
        layers: dict[str, dict[str, Any]] = {}
        for layer_name, (rel_path, offset, size, fmt) in manifest.items():
            item: dict[str, Any] = {"p": rel_path, "f": fmt}
            if offset is not None and size is not None:
                item["o"] = int(offset)
                item["s"] = int(size)
            layers[layer_name] = item
        return json.dumps(
            {"v": 1, "layers": layers},
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")

    def _cache_offset_manifest(
        self,
        folder_rel: str,
        manifest: dict[str, tuple[str, Optional[int], Optional[int], str]],
    ) -> None:
        if self._offset_manifest_cache_max <= 0:
            return
        with self._offset_manifest_lock:
            if len(self._offset_manifest_cache) >= self._offset_manifest_cache_max:
                self._offset_manifest_cache.clear()
            self._offset_manifest_cache[folder_rel] = dict(manifest)

    def _get_offset_manifest(
        self, folder_rel: str
    ) -> dict[str, tuple[str, Optional[int], Optional[int], str]]:
        if (
            not self._radix_offset_meta
            or not self._offset_manifest_enabled
            or self._v1_meta is None
        ):
            return {}
        folder_rel = str(folder_rel).strip("/")
        with self._offset_manifest_lock:
            cached = self._offset_manifest_cache.get(folder_rel)
            if cached is not None:
                return dict(cached)
        try:
            raw = self._v1_meta.get_raw(self._offset_manifest_key(folder_rel))
        except Exception:
            raw = None
        manifest = self._decode_offset_manifest(raw)
        if manifest:
            self._cache_offset_manifest(folder_rel, manifest)
        return manifest

    def _prefetch_offset_manifests(self, folder_rels: list[str]) -> None:
        if (
            not self._radix_offset_meta
            or not self._offset_manifest_enabled
            or self._v1_meta is None
            or not folder_rels
        ):
            return
        unique: list[str] = []
        seen: set[str] = set()
        for folder_rel in folder_rels:
            rel = str(folder_rel).strip("/")
            if not rel or rel in seen:
                continue
            with self._offset_manifest_lock:
                if rel in self._offset_manifest_cache:
                    seen.add(rel)
                    continue
            seen.add(rel)
            unique.append(rel)
        if not unique:
            return
        keys = [self._offset_manifest_key(rel) for rel in unique]
        try:
            raw_list = self._v1_meta.get_raw_batch(keys)
        except Exception:
            raw_list = []
        if len(raw_list) != len(unique):
            raw_list = [None] * len(unique)
        for rel, raw in zip(unique, raw_list):
            manifest = self._decode_offset_manifest(raw)
            if manifest:
                self._cache_offset_manifest(rel, manifest)

    def _record_offset_manifest_entry(
        self,
        rel_path: str,
        layer_name: str,
        offset: Optional[int],
        size: Optional[int],
        fmt: str,
    ) -> None:
        if (
            not self._radix_offset_meta
            or not self._offset_manifest_enabled
            or self._v1_meta is None
        ):
            return
        folder_rel = os.path.dirname(str(rel_path)).strip("/")
        if not folder_rel or not layer_name:
            return
        entry = (
            str(rel_path),
            None if offset is None else int(offset),
            None if size is None else int(size),
            str(fmt or "safetensors"),
        )
        with self._offset_manifest_lock:
            self._offset_manifest_pending.setdefault(folder_rel, {})[
                str(layer_name)
            ] = entry
            cached = self._offset_manifest_cache.setdefault(folder_rel, {})
            cached[str(layer_name)] = entry

    def _flush_offset_manifests(
        self,
        pending: Optional[dict[str, dict[str, tuple[str, Optional[int], Optional[int], str]]]] = None,
    ) -> None:
        if (
            not self._radix_offset_meta
            or not self._offset_manifest_enabled
            or self._v1_meta is None
        ):
            with self._offset_manifest_lock:
                self._offset_manifest_pending.clear()
            return
        if pending is None:
            with self._offset_manifest_lock:
                pending = {
                    folder_rel: dict(entries)
                    for folder_rel, entries in self._offset_manifest_pending.items()
                }
                self._offset_manifest_pending.clear()
        for folder_rel, entries in pending.items():
            try:
                manifest = self._get_offset_manifest(folder_rel)
                manifest.update(entries)
                self._v1_meta.put_raw(
                    self._offset_manifest_key(folder_rel),
                    self._encode_offset_manifest(manifest),
                )
                self._cache_offset_manifest(folder_rel, manifest)
            except Exception:
                with self._offset_manifest_lock:
                    self._offset_manifest_pending.setdefault(folder_rel, {}).update(
                        entries
                    )

    def _submit_cross_layer_preload(
        self,
        req: _ReqMeta,
        layer_jobs: list[tuple[str, torch.Tensor, Any, Optional[Any]]],
    ) -> Optional[Any]:
        if (
            not self._cross_layer_batch_load
            or not self._radix_request_batch_io
            or req.is_store
            or self._v1_storage is None
        ):
            return None
        if not layer_jobs:
            return None
        if not self._cross_layer_preload_raw:
            return None
        layer_names = [layer_name for layer_name, _kv, _attn, _stage in layer_jobs]
        executor = self._stage_executor or self._load_executor
        if executor is None:
            return None

        if self._radix_enable and self._radix_chunked_storage and req.radix_chunk_ranges:
            valid_ranges = [
                (start, end, hash_hex)
                for start, end, hash_hex in req.radix_chunk_ranges
                if end > start
            ]
            if not valid_ranges:
                return None
            try:
                self._prefetch_offset_manifests(
                    [hash_hex for _start, _end, hash_hex in valid_ranges]
                )
            except Exception:
                pass
            try:
                return executor.submit(
                    self._preload_cross_layer_raw_chunks,
                    req.req_id,
                    layer_names,
                    valid_ranges,
                )
            except Exception:
                return None

        if self._radix_enable:
            return None

        folder_abs = (
            req.folder_abs
            or self._generate_foldername_debug(
                req.token_ids, req.mm_hashes, create_folder=False
            )
        )
        folder_rel = os.path.basename(folder_abs)
        try:
            return executor.submit(
                self._preload_cross_layer_raw_full,
                req.req_id,
                layer_names,
                folder_rel,
            )
        except Exception:
            return None

    def _preload_cross_layer_raw_full(
        self,
        req_id: str,
        layer_names: list[str],
        folder_rel: str,
    ) -> dict[str, tuple[bytes, str]]:
        trace_start = time.perf_counter()
        out: dict[str, tuple[bytes, str]] = {}
        if self._v1_storage is None:
            return out

        offset_specs: list[tuple[str, int, int]] = []
        offset_keys: list[tuple[str, str]] = []
        direct_specs: list[tuple[str, str, str]] = []
        fallback_specs: dict[str, list[tuple[str, str, Optional[tuple[int, int, str]]]]] = {}
        for layer_name in layer_names:
            candidates = self._get_kv_load_candidates(folder_rel, layer_name)
            if not candidates:
                continue
            rel_path, fmt, offset_info = candidates[0]
            fallback_specs[layer_name] = candidates[1:]
            if offset_info is not None and self._offset_batch_read:
                offset_specs.append(
                    (rel_path, int(offset_info[0]), int(offset_info[1]))
                )
                offset_keys.append((layer_name, offset_info[2] or fmt))
            else:
                direct_specs.append((layer_name, rel_path, fmt))

        offset_ms = 0.0
        offset_hits = 0
        if offset_specs:
            offset_start = time.perf_counter()
            raw_list = None
            batch_fn = getattr(self._v1_storage, "download_by_offset_batch", None)
            with self._storage_request_trace(req_id):
                if callable(batch_fn):
                    try:
                        raw_list = batch_fn(offset_specs)
                    except Exception:
                        raw_list = None
                if raw_list is None or len(raw_list) != len(offset_specs):
                    raw_list = []
                    for rel_path, offset, size in offset_specs:
                        try:
                            raw_list.append(
                                self._v1_storage.download_by_offset(rel_path, offset, size)
                            )
                        except Exception:
                            raw_list.append(None)
            offset_ms = (time.perf_counter() - offset_start) * 1000.0
            for (layer_name, fmt), raw in zip(offset_keys, raw_list):
                if raw is None:
                    continue
                out[layer_name] = (raw, fmt)
                offset_hits += 1

        direct_paths = [rel_path for _layer, rel_path, _fmt in direct_specs]
        direct_ms = 0.0
        direct_hits = 0
        if direct_paths:
            direct_start = time.perf_counter()
            with self._storage_request_trace(req_id):
                try:
                    raw_list = self._v1_storage.download_batch(direct_paths)
                except Exception:
                    raw_list = None
                if raw_list is None or len(raw_list) != len(direct_paths):
                    raw_list = []
                    for path in direct_paths:
                        try:
                            raw_list.append(self._v1_storage.download(path))
                        except Exception:
                            raw_list.append(None)
            direct_ms = (time.perf_counter() - direct_start) * 1000.0
            for (layer_name, _rel_path, fmt), raw in zip(direct_specs, raw_list):
                if raw is None:
                    continue
                out[layer_name] = (raw, fmt)
                direct_hits += 1

        fallback_ms = 0.0
        fallback_hits = 0
        missing_layers = [name for name in layer_names if name not in out]
        if missing_layers:
            fallback_start = time.perf_counter()
            with self._storage_request_trace(req_id):
                for layer_name in missing_layers:
                    for rel_path, fmt, offset_info in fallback_specs.get(layer_name, []):
                        raw = None
                        try:
                            if offset_info is not None:
                                raw = self._v1_storage.download_by_offset(
                                    rel_path,
                                    int(offset_info[0]),
                                    int(offset_info[1]),
                                )
                                if raw is not None:
                                    fmt = offset_info[2] or fmt
                            if raw is None:
                                raw = self._v1_storage.download(rel_path)
                        except Exception:
                            raw = None
                        if raw is None:
                            continue
                        out[layer_name] = (raw, fmt)
                        fallback_hits += 1
                        break
            fallback_ms = (time.perf_counter() - fallback_start) * 1000.0

        _ttft_log(
            "cross_layer_preload_full",
            req=req_id,
            layers=len(layer_names),
            offset_specs=len(offset_specs),
            offset_hits=offset_hits,
            direct_paths=len(direct_paths),
            direct_hits=direct_hits,
            fallback_hits=fallback_hits,
            offset_ms=f"{offset_ms:.3f}",
            direct_ms=f"{direct_ms:.3f}",
            fallback_ms=f"{fallback_ms:.3f}",
            elapsed_ms=f"{(time.perf_counter() - trace_start) * 1000.0:.3f}",
        )
        return out

    def _preload_cross_layer_raw_chunks(
        self,
        req_id: str,
        layer_names: list[str],
        valid_ranges: list[tuple[int, int, str]],
    ) -> dict[tuple[str, int, int, str], tuple[bytes, str]]:
        trace_start = time.perf_counter()
        out: dict[tuple[str, int, int, str], tuple[bytes, str]] = {}
        if self._v1_storage is None:
            return out

        self._prefetch_offset_manifests([hash_hex for _s, _e, hash_hex in valid_ranges])
        offset_specs: list[tuple[str, int, int]] = []
        offset_keys: list[tuple[str, int, int, str, str]] = []
        direct_paths: list[str] = []
        direct_keys: list[tuple[str, int, int, str, str]] = []
        seen_offset: set[tuple[str, int, int]] = set()
        seen_direct: set[str] = set()

        for layer_name in layer_names:
            for start, end, hash_hex in valid_ranges:
                for rel_path, fmt, offset_info in self._get_kv_load_candidates(
                    hash_hex, layer_name
                ):
                    key = (layer_name, start, end, hash_hex, fmt)
                    if offset_info is not None:
                        spec = (rel_path, int(offset_info[0]), int(offset_info[1]))
                        if spec in seen_offset:
                            continue
                        seen_offset.add(spec)
                        offset_specs.append(spec)
                        offset_keys.append(key)
                    else:
                        if rel_path in seen_direct:
                            continue
                        seen_direct.add(rel_path)
                        direct_paths.append(rel_path)
                        direct_keys.append(key)

        offset_ms = 0.0
        direct_ms = 0.0
        offset_hits = 0
        direct_hits = 0
        if offset_specs:
            raw_list = None
            batch_fn = (
                getattr(self._v1_storage, "download_by_offset_batch", None)
                if self._offset_batch_read
                else None
            )
            offset_start = time.perf_counter()
            with self._storage_request_trace(req_id):
                if callable(batch_fn):
                    try:
                        raw_list = batch_fn(offset_specs)
                    except Exception:
                        raw_list = None
                if raw_list is None or len(raw_list) != len(offset_specs):
                    raw_list = []
                    for rel_path, offset, size in offset_specs:
                        try:
                            raw_list.append(
                                self._v1_storage.download_by_offset(rel_path, offset, size)
                            )
                        except Exception:
                            raw_list.append(None)
            offset_ms = (time.perf_counter() - offset_start) * 1000.0
            for (layer_name, start, end, hash_hex, fmt), raw in zip(
                offset_keys, raw_list
            ):
                if raw is None:
                    continue
                out[(layer_name, start, end, hash_hex)] = (raw, fmt)
                offset_hits += 1

        if direct_paths:
            direct_start = time.perf_counter()
            with self._storage_request_trace(req_id):
                try:
                    raw_list = self._v1_storage.download_batch(direct_paths)
                except Exception:
                    raw_list = None
                if raw_list is None or len(raw_list) != len(direct_paths):
                    raw_list = []
                    for path in direct_paths:
                        try:
                            raw_list.append(self._v1_storage.download(path))
                        except Exception:
                            raw_list.append(None)
            direct_ms = (time.perf_counter() - direct_start) * 1000.0
            for (layer_name, start, end, hash_hex, fmt), raw in zip(
                direct_keys, raw_list
            ):
                if raw is None:
                    continue
                out[(layer_name, start, end, hash_hex)] = (raw, fmt)
                direct_hits += 1

        _ttft_log(
            "cross_layer_preload",
            req=req_id,
            layers=len(layer_names),
            chunks=len(valid_ranges),
            offset_specs=len(offset_specs),
            direct_paths=len(direct_paths),
            offset_hits=offset_hits,
            direct_hits=direct_hits,
            offset_ms=f"{offset_ms:.3f}",
            direct_ms=f"{direct_ms:.3f}",
            elapsed_ms=f"{(time.perf_counter() - trace_start) * 1000.0:.3f}",
        )
        return out

    def _load_layer_kv(
        self,
        layer_name: str,
        kv_cache_layer: torch.Tensor,
        req: _ReqMeta,
        folder_abs_override: Optional[str] = None,
        expected_tokens: Optional[int] = None,
    ) -> Optional[torch.Tensor]:
        trace_start = time.perf_counter()
        meta_ms = 0.0
        download_ms = 0.0
        file_fallback_ms = 0.0
        deserialize_ms = 0.0
        finalize_ms = 0.0
        loaded_path = ""
        loaded_fmt = ""
        loaded_bytes = 0
        source = "storage"
        kv_cache = None
        folder_abs = (
            folder_abs_override
            or req.folder_abs
            or self._generate_foldername_debug(
                req.token_ids, req.mm_hashes, create_folder=False
            )
        )
        folder_rel = os.path.basename(folder_abs)
        load_candidates = self._get_kv_load_candidates(folder_rel, layer_name)
        logger.info(
            "[v1_engine] load path: layer=%s, folder_abs=%s, rel_path=%s",
            layer_name,
            folder_abs,
            load_candidates[0][0] if load_candidates else "",
        )
        if self._v1_storage is not None:
            try:
                with self._storage_request_trace(req.req_id):
                    for rel_path, fmt, offset_info in load_candidates:
                        raw = None
                        if offset_info is not None:
                            download_start = time.perf_counter()
                            raw = self._v1_storage.download_by_offset(
                                rel_path, offset_info[0], offset_info[1]
                            )
                            download_ms += (time.perf_counter() - download_start) * 1000.0
                            if raw is not None:
                                fmt = offset_info[2]
                        if raw is None:
                            download_start = time.perf_counter()
                            raw = self._v1_storage.download(rel_path)
                            download_ms += (time.perf_counter() - download_start) * 1000.0
                        if raw is None:
                            continue
                        loaded_path = rel_path
                        loaded_fmt = fmt
                        loaded_bytes = len(raw)
                        deser_start = time.perf_counter()
                        kv_cache = self._deserialize_kv(raw, fmt)
                        deserialize_ms += (time.perf_counter() - deser_start) * 1000.0
                        if kv_cache is not None:
                            break
            except Exception:
                kv_cache = None

        if kv_cache is None:
            source = "file_fallback"
            for rel_path, fmt, _offset_info in load_candidates:
                filename = self._generate_filename_debug(
                    layer_name,
                    req.token_ids,
                    req.mm_hashes,
                    folder_abs=folder_abs,
                    ext=self._get_kv_ext(fmt),
                )
                try:
                    file_start = time.perf_counter()
                    with open(filename, "rb") as f:
                        raw = f.read()
                    file_fallback_ms += (time.perf_counter() - file_start) * 1000.0
                    loaded_path = rel_path
                    loaded_fmt = fmt
                    loaded_bytes = len(raw)
                    deser_start = time.perf_counter()
                    kv_cache = self._deserialize_kv(raw, fmt)
                    deserialize_ms += (time.perf_counter() - deser_start) * 1000.0
                except Exception:
                    kv_cache = None
                if kv_cache is not None:
                    break
            if kv_cache is None:
                _ttft_log(
                    "load_layer_kv",
                    req=req.req_id,
                    layer=layer_name,
                    result="miss",
                    candidates=len(load_candidates),
                    meta_ms=f"{meta_ms:.3f}",
                    download_ms=f"{download_ms:.3f}",
                    file_ms=f"{file_fallback_ms:.3f}",
                    deser_ms=f"{deserialize_ms:.3f}",
                    elapsed_ms=f"{(time.perf_counter() - trace_start) * 1000.0:.3f}",
                )
                return None
        finalize_start = time.perf_counter()
        out = self._finalize_loaded_kv(
            kv_cache,
            kv_cache_layer,
            expected_tokens=expected_tokens,
        )
        finalize_ms = (time.perf_counter() - finalize_start) * 1000.0
        _ttft_log(
            "load_layer_kv",
            req=req.req_id,
            layer=layer_name,
            result="ok",
            source=source,
            path=loaded_path,
            fmt=loaded_fmt,
            bytes=loaded_bytes,
            expected_tokens=expected_tokens or 0,
            meta_ms=f"{meta_ms:.3f}",
            download_ms=f"{download_ms:.3f}",
            file_ms=f"{file_fallback_ms:.3f}",
            deser_ms=f"{deserialize_ms:.3f}",
            finalize_ms=f"{finalize_ms:.3f}",
            elapsed_ms=f"{(time.perf_counter() - trace_start) * 1000.0:.3f}",
        )
        return out

    def _build_stage_rel_paths(self, layer_name: str, req: _ReqMeta) -> list[str]:
        if (
            self._radix_chunked_storage
            and self._radix_enable
            and not req.is_store
            and req.radix_chunk_ranges
        ):
            paths: list[str] = []
            for start, end, hash_hex in req.radix_chunk_ranges:
                if end <= start:
                    continue
                paths.extend(self._get_kv_stage_rel_paths(hash_hex, layer_name))
            # Keep order and drop duplicates.
            seen: set[str] = set()
            deduped: list[str] = []
            for p in paths:
                if p in seen:
                    continue
                seen.add(p)
                deduped.append(p)
            return deduped
        folder_abs = (
            req.folder_abs
            or self._generate_foldername_debug(
                req.token_ids, req.mm_hashes, create_folder=False
            )
        )
        folder_rel = os.path.basename(folder_abs)
        return self._get_kv_stage_rel_paths(folder_rel, layer_name)

    def _trace_pipeline(
        self, event: str, layer_name: str, req: _ReqMeta, extra: str = ""
    ) -> None:
        if not getattr(self, "_pipeline_trace", False):
            return
        try:
            now_ms = time.perf_counter() * 1000.0
            tid = threading.get_ident()
            logger.info(
                "[pipeline] t=%.3fms tid=%s req=%s layer=%s event=%s %s",
                now_ms,
                tid,
                req.req_id,
                layer_name,
                event,
                extra,
            )
            try:
                sys.stderr.write(
                    f"[pipeline] t={now_ms:.3f}ms tid={tid} req={req.req_id} "
                    f"layer={layer_name} event={event} {extra}\n"
                )
            except Exception:
                pass
        except Exception:
            return

    def _stage_remote_layer_to_local(self, layer_name: str, req: _ReqMeta) -> None:
        trace_start = time.perf_counter()
        if req.is_store or self._v1_storage is None:
            return
        self._trace_pipeline("stage_begin", layer_name, req)
        rel_paths = self._build_stage_rel_paths(layer_name, req)
        if not rel_paths:
            self._trace_pipeline("stage_skip_empty", layer_name, req)
            return
        batch_fn = getattr(self._v1_storage, "stage_remote_to_local_batch", None)
        if callable(batch_fn):
            try:
                _ = batch_fn(rel_paths)
                self._trace_pipeline(
                    "stage_end_batch", layer_name, req, f"paths={len(rel_paths)}"
                )
                _ttft_log(
                    "stage_remote_to_local",
                    req=req.req_id,
                    layer=layer_name,
                    paths=len(rel_paths),
                    mode="batch",
                    elapsed_ms=f"{(time.perf_counter() - trace_start) * 1000.0:.3f}",
                )
                return
            except Exception:
                pass
        single_fn = getattr(self._v1_storage, "stage_remote_to_local", None)
        if callable(single_fn):
            for rel in rel_paths:
                try:
                    _ = single_fn(rel)
                except Exception:
                    continue
        self._trace_pipeline("stage_end_single", layer_name, req, f"paths={len(rel_paths)}")
        _ttft_log(
            "stage_remote_to_local",
            req=req.req_id,
            layer=layer_name,
            paths=len(rel_paths),
            mode="single",
            elapsed_ms=f"{(time.perf_counter() - trace_start) * 1000.0:.3f}",
        )

    def _finalize_loaded_kv(
        self,
        kv_cache: torch.Tensor,
        kv_cache_layer: torch.Tensor,
        expected_tokens: Optional[int] = None,
        defer_copy: bool = False,
    ) -> torch.Tensor:
        if expected_tokens is not None:
            try:
                expected = int(expected_tokens)
            except Exception:
                expected = 0
            if expected > 0:
                try:
                    if kv_cache.dim() >= 2 and int(kv_cache.shape[0]) == 2:
                        if int(kv_cache.shape[1]) > expected:
                            kv_cache = kv_cache[:, -expected:, ...]
                    else:
                        if int(kv_cache.shape[0]) > expected:
                            kv_cache = kv_cache[-expected:, ...]
                except Exception:
                    pass
        if defer_copy and kv_cache.device.type == "cpu" and kv_cache.dtype == kv_cache_layer.dtype:
            return kv_cache
        try:
            kv_cache = kv_cache.to(
                device=kv_cache_layer.device, dtype=kv_cache_layer.dtype
            )
        except Exception:
            try:
                kv_cache = kv_cache.to(device=kv_cache_layer.device)
            except Exception:
                pass
        return kv_cache

    def _stage_raw_layer(
        self,
        layer: torch.Tensor,
        slots: torch.Tensor,
        ranges: list[tuple[int, int, str]],
        records: list[Optional[bytes]] | _DirectLayer,
        staging: _SaveStagingSlot,
        donor_tokens: int = 0,
    ) -> Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Pack exact raw K/V payloads in slot order. Do not modify the destination."""
        dtype_code = self._RAW_DTYPES.get(layer.dtype)
        flash = packed_kv.enabled()
        if (
            dtype_code is None
            or layer.ndim < 4
            or (not flash and layer.shape[0] != 2)
            or slots.device.type != "cpu"
            or slots.ndim != 1
            or len(records) != len(ranges)
            or not ranges
        ):
            return None
        if flash:
            pages, page_size, heads, dim = packed_kv.geometry(layer)
            capacity = pages * page_size
            width = heads * dim
            # Keep the physical strides, including vLLM's transposed NHD view.
            view = layer
        else:
            capacity = layer.shape[1] * layer.shape[2]
            width = layer.numel() // (2 * capacity)
            try:
                view = layer.view(2, capacity, width)
            except RuntimeError:
                return None
        count = slots.numel()
        if (
            not 0
            < count
            <= min(capacity, staging.host_slots.numel(), staging.slots.numel())
        ):
            return None
        row_bytes = width * layer.element_size()
        size = 2 * count * row_bytes
        if size > min(staging.host.nbytes, staging.device.nbytes):
            return None
        if flash:
            if slots.dtype not in (torch.int32, torch.int64):
                raise TypeError("expected integer DKV slots")
            if int(slots.min()) < 0 or int(slots.max()) >= capacity:
                raise IndexError("DKV slot outside page pool")
        # Avoid a tensor allocation and an unaligned frombuffer() per record.
        # NumPy copies the two runs of bytes without holding the Python GIL.
        import numpy as np

        host = staging.host[:size].view(2, count, row_bytes).numpy()
        # A donor has [all K][all V]. Merely shortening the contiguous read
        # would put part of K into V. Verify the physical record first.
        tail = None
        if donor_tokens:
            n = ranges[-1][1] - ranges[-1][0]
            if not 0 < n <= donor_tokens <= branch.UNIT * branch.STRIDE:
                return None
        if isinstance(records, _DirectLayer):
            targets = []
            cursor = 0
            for path, (start, end, _) in zip(records.paths, ranges):
                if start != cursor or not start < end <= count:
                    return None
                dst = host[:, start:end]
                if end == count and donor_tokens > end - start:
                    tail = dst = np.empty((2, donor_tokens, row_bytes), dtype=np.uint8)
                header = self._RAW_HEADER.pack(
                    self._RAW_MAGIC, self._RAW_VERSION, dtype_code, 3
                ) + struct.pack("<III", 2, dst.shape[1], width)
                targets.append(LayerRead(
                    path, header, memoryview(dst[0]).cast("B"), memoryview(dst[1]).cast("B"),
                    disjoint=True,
                ))
                cursor = end
            if cursor != count:
                return None
            read = getattr(self._v1_storage, "read_layer_into", None)
            if not callable(read):
                return None
            start_time = time.perf_counter()
            try:
                from_file = read(targets)
            except (OSError, BufferError, ValueError, NotImplementedError):
                return None
            records.read_ms = (time.perf_counter() - start_time) * 1000.0
            if from_file is None:
                return None
            records.from_file = from_file
            if tail is not None:
                host[:, -n:] = tail[:, :n]
        else:
            cursor = 0
            for (start, end, _), data in zip(ranges, records):
                if start != cursor or not start < end <= count or data is None:
                    return None
                header = self._RAW_HEADER.pack(
                    self._RAW_MAGIC, self._RAW_VERSION, dtype_code, 3
                )
                physical = donor_tokens if end == count and donor_tokens else end - start
                header += struct.pack("<III", 2, physical, width)
                if len(data) != len(header) + 2 * physical * row_bytes or not data.startswith(header):
                    return None
                raw = np.frombuffer(data, dtype=np.uint8, offset=len(header))
                host[:, start:end, :] = raw.reshape(2, physical, row_bytes)[:, :end-start]
                cursor = end
            if cursor != count:
                return None
        indices = staging.host_slots[:count]
        indices.copy_(slots)
        return (
            view,
            staging.host[:size].view(layer.dtype).view(2, count, width),
            indices,
        )

    def _copy_live_prefix(self, previous, requests, layer_jobs):
        """Copy from active pages in place, before attention, on the model stream."""
        block = self._block_size
        first = layer_jobs[0][1]
        if (not first.is_cuda or not self._save_staging_enabled
                or not self._share_layer_buffers or self._offset_batch_read):
            return set()
        plan = live_prefix.plan(previous, requests, block, first.shape[0])
        if not plan:
            return set()
        views = []
        for name, layer, attn, stage in layer_jobs:
            if (stage is not None or _is_mla_attention_metadata(attn)
                    or first.shape != layer.shape or first.dtype != layer.dtype
                    or first.device != layer.device):
                return set()
            flat = live_prefix.physical_view(layer, block)
            if flat is None:
                return set()
            views.append((name, flat))
        copied = set()
        with torch.inference_mode():
            for source, rows in plan:
                start = time.perf_counter()
                count = len(source.pages)
                width = views[0][1].shape[1]
                slot = self._take_shared_slot(load=True)
                if slot is None:
                    break
                reusable = True
                try:
                    if slot.device.device != first.device:
                        continue
                    limit = min(slot.device.nbytes // (width * first.element_size()),
                                min(slot.slots.numel(), slot.host_slots.numel()) // (1 + len(rows)))
                    if not limit or (count > limit and not self._window_shared_prefix):
                        continue
                    table = [source.pages] + [dest for _, dest in rows]
                    stream = torch.cuda.current_stream(first.device)
                    for offset in range(0, count, limit):
                        n = min(limit, count - offset)
                        size = n * len(table)
                        host = slot.host_slots[:size].view(len(table), n)
                        host.copy_(torch.tensor([v[offset:offset+n] for v in table],
                                                dtype=torch.long, device="cpu"))
                        indices = slot.slots[:size].view_as(host)
                        scratch = slot.device[:n*width*first.element_size()].view(first.dtype).view(n, width)
                        reusable = False
                        try:
                            indices.copy_(host, non_blocking=True)
                            for _, view in views:
                                live_prefix.copy_pages(view, indices, scratch)
                        finally:
                            slot.copied.record(stream)
                            slot.copied.synchronize()
                            reusable = True
                finally:
                    if reusable:
                        self._return_shared_slot(slot)
                self._verify_live_copy(rows, layer_jobs)
                took = (time.perf_counter() - start)*1000.0
                for req, _ in rows:
                    copied.add(req.req_id)
                    chunks = len(req.radix_chunk_ranges)
                    for name, _ in views:
                        _ttft_log("load_and_inject", req=req.req_id, layer=name,
                                  result="ok_packed", chunks=chunks, tokens=req.slot_mapping.numel(),
                                  file_segments=0, cached_segments=0, shared_segments=chunks,
                                  live_segments=chunks, live_group_ms=round(took, 3))
        return copied

    def _verify_live_copy(self, rows, layer_jobs):
        """Optional diagnostic hook. No device readback on performance runs."""

    def _coalesce_prefix_jobs(self, jobs):
        """Only merge complete, identical LOAD paths within this forward.

        No cross-step reuse, no concatenation of partly matching requests
        and no shared writable KV slots. Check tokens once, before fan-out.
        """
        if not (self._radix_enable and self._radix_chunked_storage
                and self._radix_request_batch_io and not self._offset_batch_read):
            return jobs
        by_path = {}
        groups = []
        for req, preload in jobs:
            spans = req.radix_chunk_ranges
            if (preload is not None or req.is_store or not spans
                    or req.token_ids.device.type != "cpu"
                    or req.slot_mapping.device.type != "cpu"
                    or req.slot_mapping.dtype not in (torch.int32, torch.int64)
                    or req.slot_mapping.ndim != 1
                    or req.slot_mapping.numel() != spans[-1][1]
                    or req.token_ids.numel() != spans[-1][1]):
                groups.append(([(req, preload)], None))
                continue
            key = (req.folder_abs, tuple(req.mm_hashes), tuple(map(tuple, spans)))
            previous = by_path.get(key)
            if previous is None:
                by_path[key] = previous = []
                groups.append((previous, key))
            previous.append((req, preload))
        merged = []
        for group, key in groups:
            if len(group) < 2 or not key:
                merged.extend(group)
                continue
            reqs = tuple(req for req, _ in group)
            n = reqs[0].slot_mapping.numel()
            if (not n or (n * len(reqs) > 1 << 17 and not self._window_shared_prefix)
                    or any(not torch.equal(q.token_ids, reqs[0].token_ids)
                           or q.donor != reqs[0].donor for q in reqs[1:])):
                merged.extend(group)
                continue
            # Verify that every receiving block belongs to a single request.
            # The connector constructs slot mappings in whole blocks.
            block = self._block_size
            if n % block:
                merged.extend(group)
                continue
            slots = torch.cat([q.slot_mapping for q in reqs]).view(-1, block)
            starts = slots[:, 0]
            if (int(starts.min()) < 0 or starts.remainder(block).any()
                    or starts.unique().numel() != starts.numel()
                    or not torch.equal(slots, starts[:, None] + torch.arange(block))):
                merged.extend(group)
                continue
            merged.append((reqs, None))
        return merged

    def _load_shared_layer(
        self, layer_name, layer, reqs, attn_metadata, stage_future=None, preload_future=None
    ) -> None:
        """One host read and one data transfer. One destination map per request."""
        start = time.perf_counter()
        ranges = reqs[0].radix_chunk_ranges
        paths = []
        if self._v1_storage is not None and stage_future is None and preload_future is None:
            for _, _, h in ranges:
                candidates = self._get_kv_load_candidates(h, layer_name)
                if len(candidates) != 1 or candidates[0][1] != "raw":
                    break
                paths.append(candidates[0][0])
        if paths and len(paths) == len(ranges):
            meta_ms = (time.perf_counter() - start) * 1000.0
            records = _DirectLayer(paths, followers=reqs[1:])
            with self._storage_request_trace([q.req_id for q in reqs]):
                ok = self._inject_raw_layer(layer, reqs[0], ranges, records, attn_metadata)
            if ok:
                duration = (time.perf_counter() - start) * 1000.0
                for i, req in enumerate(reqs):
                    _ttft_log(
                        "load_and_inject", req=req.req_id, layer=layer_name,
                        result="ok_packed", chunks=len(ranges), tokens=req.slot_mapping.numel(),
                        file_segments=0 if i else records.from_file,
                        cached_segments=0 if i else len(paths) - records.from_file,
                        shared_segments=len(paths) if i else 0,
                        batch_meta_ms=f"{meta_ms:.3f}" if not i else "0",
                        batch_download_ms=f"{records.read_ms:.3f}" if not i else "0",
                        inject_ms=f"{duration - meta_ms - records.read_ms:.3f}" if not i else "0",
                        elapsed_ms=f"{duration:.3f}",
                    )
                return
        # A failed preparation never submits a partial group to CUDA.
        for req in reqs:
            self._load_and_inject(
                layer_name, layer, req, attn_metadata, stage_future, preload_future
            )

    @staticmethod
    def _shared_indices(records, indices, staging, capacity, start=0, total=None):
        """All maps must fit the index memory already owned by the slot."""
        if not isinstance(records, _DirectLayer) or not records.followers:
            return indices
        n = indices.numel()
        size = (len(records.followers) + 1) * n
        if size > min(staging.host_slots.numel(), staging.slots.numel()):
            return None
        maps = staging.host_slots[:size].view(-1, n)
        for row, req in zip(maps[1:], records.followers, strict=True):
            if req.slot_mapping.numel() != (n if total is None else total):
                return None
            row.copy_(req.slot_mapping[start:start+n])
        low, high = torch.aminmax(maps)
        if int(low) < 0 or int(high) >= capacity:
            raise IndexError("shared KV slot outside page pool")
        return maps.flatten()

    @staticmethod
    def _load_windows(ranges, count, limit):
        """Split only between KV records. Validate the full cover before DMA."""
        if not ranges or count <= 0 or limit <= 0:
            return None
        first = start = cursor = 0
        windows = []
        for i, (lo, hi, _) in enumerate(ranges):
            if lo != cursor or not lo < hi <= count or hi - lo > limit:
                return None
            if hi - start > limit:
                windows.append((first, i, start, lo))
                first, start = i, lo
            cursor = hi
        if cursor != count:
            return None
        windows.append((first, len(ranges), start, count))
        return windows

    def _inject_raw_layer(
        self,
        layer: torch.Tensor,
        req: _ReqMeta,
        ranges: list[tuple[int, int, str]],
        records: list[Optional[bytes]] | _DirectLayer,
        attn_metadata: Any,
    ) -> bool:
        if (
            not self._pinned_layer_load
            or not layer.is_cuda
            or not self._save_staging_enabled
            or _is_mla_attention_metadata(attn_metadata)
        ):
            return False
        shared = getattr(self, "_share_layer_buffers", False)
        if shared:
            staging = self._take_shared_slot(load=True)
            if staging is None:
                return False
        else:
            try:
                staging = self._load_staging_pool.popleft()
            except IndexError:
                return False
        reusable = True
        pending = False
        spare = None
        source = staging
        # Both pinned sources feed the same stream. Each records the point
        # after its final consumer. The device scratch is stream-ordered.
        pipeline = shared and getattr(self, "_pipeline_hits", False)
        completion = staging.copied
        try:
            if staging.device.device != layer.device:
                return False
            with torch.inference_mode():
                mapping = req.slot_mapping
                total = mapping.numel()
                windows = [(0, len(ranges), 0, total)]
                direct = isinstance(records, _DirectLayer)
                if packed_kv.enabled():
                    pages, block, heads, dim = packed_kv.geometry(layer)
                    limit = min(
                        min(staging.host.nbytes, staging.device.nbytes)
                        // (2 * heads * dim * layer.element_size()),
                        staging.host_slots.numel(), staging.slots.numel(),
                    )
                    multi = direct and bool(records.followers)
                    if multi and getattr(self, "_window_shared_prefix", False):
                        # The coalescer already proved page ownership across the
                        # entire group. Check all device bounds before the first DMA.
                        for follower in records.followers:
                            m = follower.slot_mapping
                            if (m.ndim != 1 or m.numel() != total or not total
                                    or m.device.type != "cpu" or m.dtype not in (torch.long, torch.int)):
                                return False
                            lo, hi = torch.aminmax(m)
                            if int(lo) < 0 or int(hi) >= pages * block:
                                raise IndexError("shared KV slot outside page pool")
                        limit = min(limit, min(staging.host_slots.numel(), staging.slots.numel())
                                    // (len(records.followers) + 1))
                    if total > limit:
                        if ((multi and not getattr(self, "_window_shared_prefix", False))
                                or len(records) != len(ranges)):
                            return False
                        windows = self._load_windows(ranges, total, limit)
                        if (not windows or mapping.ndim != 1
                                or mapping.device.type != "cpu"
                                or mapping.dtype not in (torch.int32, torch.int64)):
                            return False
                        lo, hi = torch.aminmax(mapping)
                        if int(lo) < 0 or int(hi) >= pages * block:
                            raise IndexError("KV slot outside page pool")
                for first, last, start, stop in windows:
                    spans, part = ranges, records
                    if len(windows) > 1:
                        spans = [(a - start, b - start, key)
                                 for a, b, key in ranges[first:last]]
                        part = (_DirectLayer(records.paths[first:last])
                                if direct else records[first:last])
                    donor = getattr(req, "donor", None)
                    physical = 0
                    if donor and last == len(ranges):
                        if ranges[-1] != (donor.start, donor.end, donor.name):
                            raise ValueError("unexpected DKV branch range")
                        physical = donor.record_tokens
                    packed = self._stage_raw_layer(
                        layer, mapping[start:stop], spans, part, source, physical
                    )
                    if packed is None:
                        if start:
                            # Never expose a partial layer to attention.
                            raise RuntimeError(f"DKV failed to stage KV window at {start}/{total}")
                        return False
                    if direct and part is not records:
                        records.from_file += part.from_file
                        records.read_ms += part.read_ms
                    view, host, indices = packed
                    count = indices.numel()
                    if isinstance(records, _DirectLayer) and records.followers:
                        capacity = view.shape[0] * view.shape[2] if packed_kv.enabled() else view.shape[1]
                        indices = self._shared_indices(records, indices, source, capacity, start, total)
                        if indices is None:
                            if start:
                                raise RuntimeError("incomplete multi-window destination map")
                            return False
                    # Only CPU staging of the next window may overlap the
                    # previous H2D. Use the original stream and device buffer
                    # for every transfer, even if the CPU source alternates.
                    prior_pending = pending
                    if pending and not pipeline:
                        pending = False
                        completion.synchronize()
                    # From here until record succeeds a failed launch must
                    # quarantine both buffers, including any earlier DMA.
                    pending = False
                    reusable = False
                    with torch.cuda.stream(staging.stream):
                        buf = staging.device[: host.nbytes].view(layer.dtype).view_as(host)
                        device_slots = staging.slots[: indices.numel()]
                        device_slots.copy_(indices, non_blocking=True)
                        buf.copy_(host, non_blocking=True)
                        targets = (device_slots,) if indices.numel() == count else device_slots.split(count)
                        for dest in targets:
                            if packed_kv.enabled():
                                if not (getattr(self, "_fused_kv_move", False)
                                        and kv_move.restore_validated(view, buf, dest)):
                                    packed_kv.inject(view, buf, dest)
                            else:
                                dest.clamp_(0, view.shape[1] - 1)
                                view.index_copy_(1, dest, buf)
                        completion = source.copied if pipeline else staging.copied
                        completion.record()
                    pending = True
                    if (shared and direct and stop < total and (part.from_file or pipeline)
                            and spare is None and getattr(self, "_overlap_file_windows", False)):
                        spare = self._borrow_read_ahead(staging)
                    if spare is not None and stop < total:
                        if pipeline and not part.from_file:
                            self._ahead_hits += 1
                        records.overlapped += 1
                        source = spare if source is staging else staging
                        if pipeline and prior_pending:
                            # The next CPU write may reuse the older source
                            # while the just-launched copy is still running.
                            source.copied.synchronize()
                    else:
                        pending = False
                        completion.synchronize()
                        reusable = True
            return True
        finally:
            try:
                if pending:
                    # A short read, corrupt donor or exception in window N+1
                    # must drain N before either pinned source can be reused.
                    completion.synchronize()
                    reusable = True
            finally:
                # A failed launch or failed event leaves its buffers unsafe.
                if spare is not None:
                    if reusable:
                        self._return_shared_slot(spare)
                    self._release_read_ahead()
                if reusable:
                    if shared:
                        self._return_shared_slot(staging)
                    else:
                        self._load_staging_pool.append(staging)

    @staticmethod
    def _slice_donor(req, key, tensor):
        donor = getattr(req, "donor", None)
        if donor and key == donor.name:
            if tuple(tensor.shape[:2]) != (2, donor.record_tokens):
                raise ValueError("inconsistent donor KV record")
            return tensor[:, :donor.end - donor.start].contiguous()
        return tensor

    def _load_and_inject(
        self,
        layer_name: str,
        kv_cache_layer: torch.Tensor,
        req: _ReqMeta,
        attn_metadata: Any,
        stage_future: Optional[Any] = None,
        preload_future: Optional[Any] = None,
    ) -> None:
        trace_start = time.perf_counter()
        stage_wait_ms = 0.0
        self._trace_pipeline("load_begin", layer_name, req)
        if stage_future is not None:
            self._trace_pipeline("load_wait_stage_begin", layer_name, req)
            wait_start = time.perf_counter()
            try:
                stage_future.result()
            except Exception:
                # Best-effort staging: load path can still fallback to remote.
                pass
            stage_wait_ms = (time.perf_counter() - wait_start) * 1000.0
            self._trace_pipeline("load_wait_stage_end", layer_name, req)
        if (
            self._radix_chunked_storage
            and self._radix_enable
            and not req.is_store
            and req.radix_chunk_ranges
        ):
            chunks: list[tuple[int, int, torch.Tensor]] = []
            budget = self._packed_load_bytes
            valid_ranges = [
                (start, end, hash_hex)
                for start, end, hash_hex in req.radix_chunk_ranges
                if end > start
            ]
            loaded_by_range: dict[tuple[int, int, str], torch.Tensor] = {}
            batch_meta_ms = 0.0
            batch_download_ms = 0.0
            batch_deser_ms = 0.0
            preload_wait_ms = 0.0
            preload_hits = 0
            if preload_future is not None:
                preload_wait_start = time.perf_counter()
                try:
                    preloaded = preload_future.result()
                except Exception:
                    preloaded = {}
                preload_wait_ms = (time.perf_counter() - preload_wait_start) * 1000.0
                if isinstance(preloaded, dict):
                    for start, end, hash_hex in valid_ranges:
                        item = preloaded.get((layer_name, start, end, hash_hex))
                        if item is None:
                            continue
                        raw, fmt = item
                        try:
                            deser_start = time.perf_counter()
                            kv_raw = self._deserialize_kv(raw, fmt)
                            batch_deser_ms += (
                                time.perf_counter() - deser_start
                            ) * 1000.0
                        except Exception:
                            kv_raw = None
                        if kv_raw is None:
                            continue
                        loaded_by_range[(start, end, hash_hex)] = (
                            self._finalize_loaded_kv(
                                self._slice_donor(req, hash_hex, kv_raw),
                                kv_cache_layer,
                                expected_tokens=end - start,
                                defer_copy=bool(budget),
                            )
                        )
                        preload_hits += 1
            if self._radix_request_batch_io and self._v1_storage is not None:
                direct_specs: list[tuple[int, int, str, str, str]] = []
                offset_specs: list[tuple[str, int, int]] = []
                offset_keys: list[tuple[int, int, str, str, str]] = []
                batch_meta_start = time.perf_counter()
                for start, end, hash_hex in valid_ranges:
                    if (start, end, hash_hex) in loaded_by_range:
                        continue
                    for rel_path, fmt, offset_info in self._get_kv_load_candidates(
                        hash_hex, layer_name
                    ):
                        if self._offset_batch_read and offset_info is not None:
                            offset_specs.append(
                                (rel_path, int(offset_info[0]), int(offset_info[1]))
                            )
                            offset_keys.append(
                                (start, end, hash_hex, rel_path, offset_info[2] or fmt)
                            )
                        else:
                            direct_specs.append((start, end, hash_hex, rel_path, fmt))
                batch_meta_ms = (time.perf_counter() - batch_meta_start) * 1000.0

                if offset_specs:
                    offset_start = time.perf_counter()
                    raw_list = None
                    batch_fn = getattr(self._v1_storage, "download_by_offset_batch", None)
                    with self._storage_request_trace(req.req_id):
                        if callable(batch_fn):
                            try:
                                raw_list = batch_fn(offset_specs)
                            except Exception:
                                raw_list = None
                        if raw_list is None or len(raw_list) != len(offset_specs):
                            raw_list = []
                            for rel_path, offset, size in offset_specs:
                                try:
                                    raw_list.append(
                                        self._v1_storage.download_by_offset(
                                            rel_path, offset, size
                                        )
                                    )
                                except Exception:
                                    raw_list.append(None)
                    batch_download_ms += (time.perf_counter() - offset_start) * 1000.0
                    for key_spec, raw in zip(offset_keys, raw_list):
                        start, end, hash_hex, rel_path, fmt = key_spec
                        if raw is None:
                            direct_specs.append((start, end, hash_hex, rel_path, fmt))
                            continue
                        key = (start, end, hash_hex)
                        if key in loaded_by_range:
                            continue
                        try:
                            deser_start = time.perf_counter()
                            kv_raw = self._deserialize_kv(raw, fmt)
                            batch_deser_ms += (
                                time.perf_counter() - deser_start
                            ) * 1000.0
                        except Exception:
                            continue
                        if kv_raw is None:
                            continue
                        loaded_by_range[key] = self._finalize_loaded_kv(
                            self._slice_donor(req, hash_hex, kv_raw),
                            kv_cache_layer,
                            expected_tokens=end - start,
                            defer_copy=bool(budget),
                        )

                rel_paths = [spec[3] for spec in direct_specs]
                can_pack = (
                    not loaded_by_range and not offset_specs
                    and len(direct_specs) == len(valid_ranges)
                    and all(spec[4] == "raw" and spec[:3] == span
                            for spec, span in zip(direct_specs, valid_ranges))
                )
                if can_pack and rel_paths and getattr(self, "_direct_layer_read", False):
                    direct = _DirectLayer(rel_paths)
                    begin = time.perf_counter()
                    with self._storage_request_trace(req.req_id):
                        ok = self._inject_raw_layer(
                            kv_cache_layer, req, valid_ranges, direct, attn_metadata
                        )
                    if ok:
                        duration = (time.perf_counter() - begin) * 1000.0
                        self._trace_pipeline("load_end_chunked", layer_name, req)
                        _ttft_log(
                            "load_and_inject", req=req.req_id, layer=layer_name,
                            result="ok_packed", chunks=len(valid_ranges),
                            tokens=int(req.slot_mapping.numel()),
                            file_segments=direct.from_file,
                            overlapped_windows=direct.overlapped,
                            cached_segments=len(direct) - direct.from_file,
                            batch_meta_ms=f"{batch_meta_ms:.3f}",
                            batch_download_ms=f"{direct.read_ms:.3f}",
                            inject_ms=f"{duration - direct.read_ms:.3f}",
                            elapsed_ms=f"{(time.perf_counter() - trace_start) * 1000.0:.3f}",
                        )
                        return
                raw_list = None
                if rel_paths:
                    try:
                        batch_start = time.perf_counter()
                        with self._storage_request_trace(req.req_id):
                            raw_list = self._v1_storage.download_batch(rel_paths)
                        batch_download_ms += (
                            time.perf_counter() - batch_start
                        ) * 1000.0
                    except Exception:
                        raw_list = None
                if raw_list is not None and len(raw_list) == len(direct_specs):
                    if can_pack:
                        inject_start = time.perf_counter()
                        if self._inject_raw_layer(
                            kv_cache_layer, req, valid_ranges, raw_list, attn_metadata
                        ):
                            self._trace_pipeline("load_end_chunked", layer_name, req)
                            _ttft_log(
                                "load_and_inject",
                                req=req.req_id,
                                layer=layer_name,
                                result="ok_packed",
                                chunks=len(valid_ranges),
                                tokens=int(req.slot_mapping.numel()),
                                batch_meta_ms=f"{batch_meta_ms:.3f}",
                                batch_download_ms=f"{batch_download_ms:.3f}",
                                inject_ms=f"{(time.perf_counter() - inject_start) * 1000.0:.3f}",
                                elapsed_ms=f"{(time.perf_counter() - trace_start) * 1000.0:.3f}",
                            )
                            return
                    for (start, end, hash_hex, _rel_path, fmt), raw in zip(
                        direct_specs, raw_list
                    ):
                        if raw is None:
                            continue
                        key = (start, end, hash_hex)
                        if key in loaded_by_range:
                            continue
                        try:
                            deser_start = time.perf_counter()
                            kv_raw = self._deserialize_kv(raw, fmt)
                            batch_deser_ms += (time.perf_counter() - deser_start) * 1000.0
                        except Exception:
                            continue
                        if kv_raw is None:
                            continue
                        loaded_by_range[key] = self._finalize_loaded_kv(
                            self._slice_donor(req, hash_hex, kv_raw),
                            kv_cache_layer,
                            expected_tokens=end - start,
                            defer_copy=bool(budget),
                        )

            for start, end, hash_hex in valid_ranges:
                kv_chunk = loaded_by_range.get((start, end, hash_hex))
                if kv_chunk is None:
                    folder_abs = os.path.join(self._storage_path, hash_hex)
                    kv_chunk = self._load_layer_kv(
                        layer_name,
                        kv_cache_layer,
                        req,
                        folder_abs_override=folder_abs,
                        expected_tokens=(None if getattr(req, "donor", None)
                                         and hash_hex == req.donor.name else end - start),
                    )
                    if kv_chunk is not None:
                        kv_chunk = self._slice_donor(req, hash_hex, kv_chunk)
                if kv_chunk is None:
                    if packed_kv.enabled():
                        raise RuntimeError(f"DKV incomplete chunk {layer_name}/{start}:{end}")
                    _ttft_log(
                        "load_and_inject",
                        req=req.req_id,
                        layer=layer_name,
                        result="miss_chunked",
                        chunks=len(valid_ranges),
                        stage_wait_ms=f"{stage_wait_ms:.3f}",
                        batch_meta_ms=f"{batch_meta_ms:.3f}",
                        batch_download_ms=f"{batch_download_ms:.3f}",
                        batch_deser_ms=f"{batch_deser_ms:.3f}",
                        preload_wait_ms=f"{preload_wait_ms:.3f}",
                        preload_hits=preload_hits,
                        elapsed_ms=f"{(time.perf_counter() - trace_start) * 1000.0:.3f}",
                    )
                    return
                chunks.append((start, end, kv_chunk))
            inject_start = time.perf_counter()
            if packed_kv.enabled():
                pos = 0
                for lo, hi, _ in chunks:
                    if lo != pos or hi <= lo:
                        raise RuntimeError("DKV incomplete or overlapping ranges")
                    pos = hi
                if pos != req.slot_mapping.numel():
                    raise RuntimeError("DKV incomplete slot coverage")
            batched = bool(budget) and all(
                x.device.type == "cpu" and x.dtype == kv_cache_layer.dtype
                for _, _, x in chunks
            )
            if batched:
                transfers = packed_kv.inject_chunks(
                    kv_cache_layer, chunks, req.slot_mapping, budget
                )
            else:
                transfers = len(chunks)
                for start, end, kv_chunk in chunks:
                    # A direct-read fallback may have already moved some ranges.
                    if budget:
                        kv_chunk = kv_chunk.to(kv_cache_layer.device)
                    _inject_kv_into_layer(
                        kv_cache_layer,
                        kv_chunk,
                        req.slot_mapping[start:end],
                        attn_metadata,
                    )
            inject_ms = (time.perf_counter() - inject_start) * 1000.0
            self._trace_pipeline("load_end_chunked", layer_name, req)
            _ttft_log(
                "load_and_inject",
                req=req.req_id,
                layer=layer_name,
                result="ok_chunked",
                batched=int(batched),
                inject_groups=transfers,
                workers=self._async_load_workers,
                chunks=len(chunks),
                tokens=int(req.slot_mapping.numel()),
                stage_wait_ms=f"{stage_wait_ms:.3f}",
                batch_meta_ms=f"{batch_meta_ms:.3f}",
                batch_download_ms=f"{batch_download_ms:.3f}",
                batch_deser_ms=f"{batch_deser_ms:.3f}",
                preload_wait_ms=f"{preload_wait_ms:.3f}",
                preload_hits=preload_hits,
                inject_ms=f"{inject_ms:.3f}",
                elapsed_ms=f"{(time.perf_counter() - trace_start) * 1000.0:.3f}",
            )
            return

        preload_wait_ms = 0.0
        preload_deser_ms = 0.0
        preload_finalize_ms = 0.0
        preload_hit = False
        kv_cache = None
        if preload_future is not None and not self._radix_enable:
            preload_wait_start = time.perf_counter()
            try:
                preloaded = preload_future.result()
            except Exception:
                preloaded = {}
            preload_wait_ms = (time.perf_counter() - preload_wait_start) * 1000.0
            if isinstance(preloaded, dict):
                item = preloaded.get(layer_name)
                if item is not None:
                    raw, fmt = item
                    deser_start = time.perf_counter()
                    kv_raw = self._deserialize_kv(raw, fmt)
                    preload_deser_ms = (
                        time.perf_counter() - deser_start
                    ) * 1000.0
                    if kv_raw is not None:
                        finalize_start = time.perf_counter()
                        kv_cache = self._finalize_loaded_kv(
                            kv_raw,
                            kv_cache_layer,
                            expected_tokens=int(req.slot_mapping.numel()),
                        )
                        preload_finalize_ms = (
                            time.perf_counter() - finalize_start
                        ) * 1000.0
                        preload_hit = True

        load_start = time.perf_counter()
        try:
            expected_tokens = int(req.slot_mapping.numel())
        except Exception:
            expected_tokens = None
        if kv_cache is None:
            kv_cache = self._load_layer_kv(
                layer_name,
                kv_cache_layer,
                req,
                expected_tokens=expected_tokens,
            )
        load_ms = (time.perf_counter() - load_start) * 1000.0
        if kv_cache is None:
            if packed_kv.enabled():
                raise RuntimeError(f"DKV incomplete layer {layer_name}")
            self._trace_pipeline("load_end_miss", layer_name, req)
            _ttft_log(
                "load_and_inject",
                req=req.req_id,
                layer=layer_name,
                result="miss",
                preload_wait_ms=f"{preload_wait_ms:.3f}",
                preload_deser_ms=f"{preload_deser_ms:.3f}",
                preload_finalize_ms=f"{preload_finalize_ms:.3f}",
                stage_wait_ms=f"{stage_wait_ms:.3f}",
                load_ms=f"{load_ms:.3f}",
                elapsed_ms=f"{(time.perf_counter() - trace_start) * 1000.0:.3f}",
            )
            return
        inject_start = time.perf_counter()
        _inject_kv_into_layer(
            kv_cache_layer,
            kv_cache,
            req.slot_mapping,
            attn_metadata,
        )
        inject_ms = (time.perf_counter() - inject_start) * 1000.0
        self._trace_pipeline("load_end", layer_name, req)
        _ttft_log(
            "load_and_inject",
            req=req.req_id,
            layer=layer_name,
            result="ok",
            tokens=int(req.slot_mapping.numel()),
            preload_hit=int(preload_hit),
            preload_wait_ms=f"{preload_wait_ms:.3f}",
            preload_deser_ms=f"{preload_deser_ms:.3f}",
            preload_finalize_ms=f"{preload_finalize_ms:.3f}",
            stage_wait_ms=f"{stage_wait_ms:.3f}",
            load_ms=f"{load_ms:.3f}",
            inject_ms=f"{inject_ms:.3f}",
            elapsed_ms=f"{(time.perf_counter() - trace_start) * 1000.0:.3f}",
        )

    def _save_layer_batched(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: Any,
        reqs: list[_ReqMeta],
        ready_event=None,
    ) -> None:
        plans = self._collect_layer_write_plans(
            layer_name,
            kv_layer,
            attn_metadata,
            reqs,
        )
        if not plans:
            return
        if self._defer_save_commit:
            if kv_layer.is_cuda and self._save_staging_enabled:
                if ready_event is None:
                    ready_event = torch.cuda.Event()
                    ready_event.record(torch.cuda.current_stream(kv_layer.device))
                for plan in plans:
                    plan.ready_event = ready_event
            mixed = self._restore_meta is not None and self._restore_meta is self._get_connector_metadata()
            more = getattr(self._get_connector_metadata(), "more_prompt", False)
            final = (self._two_phase_publish and not mixed and not more
                     and all(q.is_store for q in self._get_bound_requests("final")))
            if self._overlap_save and (final or mixed or not self._prefill_only or more):
                if self._copy_fence is None:
                    self._copy_fence = CopyFence(after_restore=mixed)
                    if final:
                        self._final_batch = FinalBatch(self._local_l1)
                self._copy_fence.add(plans)
                for p in plans:
                    p.fence = self._copy_fence
                if (not all(p.ready_event is not None and p.fmt == "raw" for p in plans)
                        or (not mixed and any(not q.is_store for q in self._get_bound_requests("overlap")))):
                    self._copy_fence.cancel()
            if self._append_write_handoff:
                with self._store_submission_lock:
                    self._store_forward_in_progress = True
                    self._enqueue_write_tasks(plans)
            else:
                self._enqueue_write_tasks(plans)
            return
        tasks = self._build_layer_write_tasks_from_plans(plans)
        if tasks:
            self._commit_layer_write_tasks(tasks)

    def _collect_layer_write_plans(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: Any,
        reqs: list[_ReqMeta],
    ) -> list[_LayerWritePlan]:
        plans: list[_LayerWritePlan] = []
        for req in reqs:
            plan = self._build_layer_write_plan(
                layer_name,
                kv_layer,
                attn_metadata,
                req,
            )
            if plan is not None:
                plans.append(plan)
        return plans

    def _write_shard_id(self, rel_path: str) -> int:
        shards = max(1, int(getattr(self, "_save_flush_shards", 1)))
        if shards == 1:
            return 0
        digest = hashlib.blake2b(str(rel_path).encode("utf-8"), digest_size=8).digest()
        return int.from_bytes(digest, "big") % shards

    def _stage_shard_id(self, task: _LayerWritePlan) -> int:
        if task.ready_event is None:
            return self._write_shard_id(task.rel_path)
        if getattr(self, "_balance_save_layers", False):
            i = self._extract_layer_index(task.layer_name)
            if i is not None:
                return i % self._save_flush_shards
        return self._write_shard_id(task.layer_name)

    def _enqueue_write_tasks(self, tasks: list[_LayerWritePlan]) -> None:
        if not tasks:
            return
        if self._async_store_publish:
            req_ids = {
                str(getattr(task.req, "req_id", "") or "")
                for task in tasks
                if str(getattr(task.req, "req_id", "") or "")
            }
            self._mark_async_store_started(req_ids)
        grouped: dict[int, list[_LayerWritePlan]] = {}
        for task in tasks:
            grouped.setdefault(self._stage_shard_id(task), []).append(task)

        scheduled_futures: list[Any] = []
        for shard_id, shard_tasks in grouped.items():
            should_schedule = False
            lock = self._pending_write_shard_locks[shard_id]
            with lock:
                shard = self._pending_write_shards[shard_id]
                for task in shard_tasks:
                    prev = shard.get(task.rel_path)
                    if prev is None or task.num_tokens >= prev.num_tokens:
                        shard[task.rel_path] = task
                if (
                    self._save_executor is not None
                    and not self._pending_write_shard_scheduled[shard_id]
                    and shard
                ):
                    self._pending_write_shard_scheduled[shard_id] = True
                    should_schedule = True
            if not should_schedule:
                continue
            try:
                future = self._save_executor.submit(
                    self._flush_pending_write_tasks_for_shard,
                    shard_id,
                    True,
                )
            except Exception:
                with lock:
                    self._pending_write_shard_scheduled[shard_id] = False
                raise
            scheduled_futures.append(future)

        if scheduled_futures:
            with self._futures_lock:
                self._save_futures.extend(scheduled_futures)

    def _flush_pending_write_tasks(self, coalesce: bool = False) -> None:
        for shard_id in range(len(self._pending_write_shards)):
            self._flush_pending_write_tasks_for_shard(shard_id, coalesce)

    def _flush_pending_write_tasks_for_shard(
        self, shard_id: int, coalesce: bool = False
    ) -> None:
        lock = self._pending_write_shard_locks[shard_id]
        while True:
            if coalesce and self._save_coalesce_ms > 0:
                # After committing the last batch, do not make the final
                # publication wait another coalescing interval for no work.
                # An enqueue after this transition schedules its own drain.
                with lock:
                    if not self._pending_write_shards[shard_id]:
                        self._pending_write_shard_scheduled[shard_id] = False
                        return
                time.sleep(self._save_coalesce_ms / 1000.0)
            with lock:
                shard = self._pending_write_shards[shard_id]
                if not shard:
                    self._pending_write_shard_scheduled[shard_id] = False
                    return
                plans = list(shard.values())
                shard.clear()
            merged = self._build_layer_write_tasks_from_plans(plans)
            if merged:
                pipeline = getattr(self, "_write_pipeline", None)
                if pipeline is None:
                    final = getattr(self, "_final_batch", None)
                    if final is None or not final.stage(merged):
                        self._commit_layer_write_tasks(merged)
                    elif self._early_final_sync:
                        # Consume the same immutable bytes immediately after staging,
                        # while subsequent layers are still executing. The records
                        # remain unreachable until the ordinary final manifest fence.
                        cached = self._v1_storage._backend
                        paths = frozenset(task.rel_path for task in merged)
                        with cached.already_admitted(paths):
                            self._commit_layer_write_tasks(merged)
                        cached._backend._remote.sync_records(paths)
                        with final.lock:
                            self._early_final_groups += 1
                else:
                    pipeline.submit(shard_id, merged)

    def _reserve_write_progress(self, rel_path: str, num_tokens: int) -> bool:
        with self._pending_write_lock:
            committed = self._write_committed_tokens.get(rel_path, 0)
            reserved = self._write_reserved_tokens.get(rel_path, 0)
            if num_tokens <= max(committed, reserved):
                return True
            self._write_reserved_tokens[rel_path] = num_tokens
            return False

    def _release_write_progress(self, rel_path: str, num_tokens: int) -> None:
        with self._pending_write_lock:
            reserved = self._write_reserved_tokens.get(rel_path)
            committed = self._write_committed_tokens.get(rel_path, 0)
            if reserved is None:
                return
            if reserved == num_tokens and committed < num_tokens:
                self._write_reserved_tokens.pop(rel_path, None)
            else:
                return
        with self._pending_store_lock:
            self._pending_store_revision += 1

    def _mark_write_progress_committed(self, rel_path: str, num_tokens: int) -> None:
        with self._pending_write_lock:
            prev = self._write_committed_tokens.get(rel_path, 0)
            if num_tokens > prev:
                self._write_committed_tokens[rel_path] = num_tokens
            reserved = self._write_reserved_tokens.get(rel_path, 0)
            if reserved <= num_tokens:
                self._write_reserved_tokens.pop(rel_path, None)

    def _store_prefix_end(self, req: _ReqMeta) -> int:
        if not getattr(req, "store_slots_local", False):
            return int(req.slot_mapping.numel())
        ranges = req.radix_chunk_ranges
        if not (self._radix_enable and self._radix_chunked_storage and req.is_store
                and ranges and len(ranges) == 1):
            raise ValueError("local STORE requires one radix chunk")
        start, end, digest = ranges[0]
        if (not digest or req.folder_abs != os.path.join(self._storage_path, digest)
                or not 0 <= start < end or start % self._block_size or end % self._block_size
                or req.token_ids.numel() != end - start
                or req.slot_mapping.numel() != end - start):
            raise ValueError("inconsistent local STORE range, folder or tensor length")
        return end

    def _store_slots(self, req: _ReqMeta) -> torch.Tensor:
        if getattr(req, "store_slots_local", False):
            self._store_prefix_end(req)
            return req.slot_mapping
        if (self._radix_chunked_storage and self._radix_enable and req.is_store
                and req.radix_chunk_ranges):
            start, end, _ = req.radix_chunk_ranges[0]
            return req.slot_mapping[start:end]
        return req.slot_mapping

    def _validate_local_slots(
        self, req: _ReqMeta, layer: torch.Tensor, attn_metadata: Any
    ) -> None:
        if not getattr(req, "store_slots_local", False):
            return
        axis = 0 if _is_mla_attention_metadata(attn_metadata) else 1
        # flash026 uses [page, head, slot, K|V], also for strided views.
        pages, page_size = (packed_kv.geometry(layer)[:2] if packed_kv.enabled()
                            else layer.shape[axis:axis + 2])
        capacity = pages * page_size
        low, high = torch.aminmax(req.slot_mapping)
        if req.slot_mapping.numel() > capacity or low.item() < 0 or high.item() >= capacity:
            raise ValueError("local STORE references an unallocated physical slot")

    def _build_layer_write_plan(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: Any,
        req: _ReqMeta,
    ) -> Optional[_LayerWritePlan]:
        num_tokens = self._store_prefix_end(req)
        self._validate_local_slots(req, kv_layer, attn_metadata)
        folder_abs = req.folder_abs or self._generate_foldername_debug(
            req.token_ids, req.mm_hashes, create_folder=False
        )
        if (
            self._radix_chunked_storage
            and self._radix_enable
            and req.is_store
            and req.radix_chunk_ranges
        ):
            start, end, hash_hex = req.radix_chunk_ranges[0]
            if end <= start:
                _ttft_log(
                    "write_plan_skip",
                    req=req.req_id,
                    layer=layer_name,
                    reason="empty_range",
                    start=start,
                    end=end,
                )
                return None
            folder_abs = os.path.join(self._storage_path, hash_hex)

        folder_rel = os.path.basename(folder_abs)
        fmt = self._radix_serialize_format
        rel_path = os.path.join(folder_rel, f"{layer_name}{self._get_kv_ext(fmt)}")
        if self._reserve_write_progress(rel_path, num_tokens):
            _ttft_log(
                "write_plan_skip",
                req=req.req_id,
                layer=layer_name,
                reason="reserved",
                rel_path=rel_path,
                tokens=num_tokens,
            )
            return None
        # Treat async publish as started only after a concrete layer write plan
        # exists. Metadata can advertise STORE for requests that later produce
        # no write range, which would otherwise keep the finalizer waiting
        # forever for a non-existent write.
        if not (self._radix_request_batch_io and self._defer_save_commit):
            self._mark_async_store_started({req.req_id})
            self._mark_hash_writing_once(folder_abs, num_tokens)
        _ttft_log(
            "write_plan_add",
            req=req.req_id,
            layer=layer_name,
            rel_path=rel_path,
            tokens=num_tokens,
        )
        return _LayerWritePlan(
            rel_path=rel_path,
            folder_abs=folder_abs,
            num_tokens=num_tokens,
            layer_name=layer_name,
            fmt=fmt,
            kv_layer=kv_layer,
            attn_metadata=attn_metadata,
            req=req,
        )

    def _build_layer_write_task(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: Any,
        req: _ReqMeta,
    ) -> Optional[_LayerWriteTask]:
        plan = self._build_layer_write_plan(
            layer_name,
            kv_layer,
            attn_metadata,
            req,
        )
        if plan is None:
            return None
        return self._build_layer_write_task_from_plan(plan)

    def _plan_slot_mapping(self, plan: _LayerWritePlan) -> torch.Tensor:
        return self._store_slots(plan.req)

    def _build_layer_write_task_from_plan(
        self, plan: _LayerWritePlan, staged: Optional[torch.Tensor] = None
    ) -> Optional[_LayerWriteTask]:
        req = plan.req
        if staged is None:
            slots = self._plan_slot_mapping(plan)
            if slots.numel() == 0:
                if plan.fence is not None:
                    plan.fence.cancel()
                self._release_write_progress(plan.rel_path, plan.num_tokens)
                return None
            context = self._stage_layer_for_serialization(plan, slots)
        else:
            context = nullcontext(staged)
        fmt = plan.fmt
        rel_path = plan.rel_path
        with context as kv_cache:
            if staged is None and plan.fence is not None:
                if plan.ready_event is None or kv_cache.is_cuda:
                    plan.fence.cancel()
                else:
                    plan.fence.copied(1)
            data = self._serialize_kv(kv_cache, fmt)
            if data is None and fmt != "safetensors":
                self._release_write_progress(plan.rel_path, plan.num_tokens)
                fmt = "safetensors"
                rel_path = os.path.join(
                    os.path.basename(plan.folder_abs),
                    f"{plan.layer_name}{self._get_kv_ext(fmt)}",
                )
                if self._reserve_write_progress(rel_path, plan.num_tokens):
                    return None
                data = self._serialize_kv(kv_cache, fmt)
        if data is None:
            self._release_write_progress(rel_path, plan.num_tokens)
            return None
        return _LayerWriteTask(
            req_id=req.req_id,
            rel_path=rel_path,
            folder_abs=plan.folder_abs,
            data=data,
            num_tokens=plan.num_tokens,
            layer_name=plan.layer_name,
            fmt=fmt,
            token_ids=req.token_ids,
            mm_hashes=req.mm_hashes,
            branch_path=getattr(req, "branch_path", None),
        )

    @contextmanager
    def _stage_layer_for_serialization(
        self, plan: _LayerWritePlan, slots: torch.Tensor
    ) -> Iterator[torch.Tensor]:
        if plan.ready_event is None:
            cache = _extract_kv_from_layer(plan.kv_layer, slots, plan.attn_metadata)
            yield self._copy_to_pinned_cpu(cache) if self._pinned_cpu_save else cache
            return

        # Each shard holds a staging slot until it has made an independent
        # serialized copy. The producer event orders reads of the paged KV.
        staging = self._take_shared_slot(load=False)
        if staging is None:
            # A restore may occupy all shared slots. The existing fallback
            # copies into a *private* pinned allocation and synchronizes its
            # completion event before returning. An exception instead returns
            # the GPU tensor; that path must always force the original join.
            stream = torch.cuda.current_stream(plan.kv_layer.device)
            stream.wait_event(plan.ready_event)
            cache = _extract_kv_from_layer(plan.kv_layer, slots, plan.attn_metadata)
            private = self._copy_to_pinned_cpu(cache)
            if plan.fence is not None:
                if (plan.fence.after_restore and packed_kv.enabled()
                        and cache.is_cuda and private.device.type == "cpu"
                        and private.is_pinned() and private.shape == cache.shape
                        and private.dtype == cache.dtype):
                    plan.fence.note_private_copy()
                else:
                    plan.fence.cancel()
            yield private
            return
        completed = False
        try:
            with torch.inference_mode(), torch.cuda.stream(staging.stream):
                staging.stream.wait_event(plan.ready_event)
                cache = self._gather_layer_into_staging(plan, slots, staging)
                if cache.nbytes <= staging.host.nbytes:
                    host = staging.host[:cache.nbytes].view(cache.dtype).view(cache.shape)
                    host.copy_(cache, non_blocking=True)
                else:
                    host = self._copy_to_pinned_cpu(cache)
                # This event is private to the checked-out slot. On a
                # shared slot the load path continues to use copied.
                copied = staging.save_copied if staging.save_copied is not None else staging.copied
                copied.record()
            copied.synchronize()
            completed = True
            yield host
        finally:
            if completed:
                self._return_shared_slot(staging)

    def _gather_layer_into_staging(
        self, plan: _LayerWritePlan, slots: torch.Tensor, staging: _SaveStagingSlot
    ) -> torch.Tensor:
        layer = plan.kv_layer
        if packed_kv.enabled():
            if getattr(self, "_fused_kv_move", False):
                moved = kv_move.save(layer, slots, staging)
                if moved is not None:
                    return moved
            if getattr(self, "_packed_save_into", False):
                saved = packed_kv.gather_into(layer, slots, staging)
                if saved is not None:
                    return saved
            return packed_kv.gather(layer, slots)
        mla = _is_mla_attention_metadata(plan.attn_metadata)
        token_axis = 0 if mla else 1
        pages, page_size = (packed_kv.geometry(layer)[:2] if packed_kv.enabled()
                            else layer.shape[token_axis : token_axis + 2])
        capacity = pages * page_size
        take = min(slots.numel(), capacity)
        width = layer.numel() // (capacity if mla else 2 * capacity)
        shape = (take, width) if mla else (2, take, width)
        nbytes = layer.element_size() * (take * width if mla else 2 * take * width)
        if take <= staging.slots.numel() and nbytes <= staging.device.nbytes:
            try:
                view = layer.view(capacity, width) if mla else layer.view(2, capacity, width)
            except RuntimeError:
                pass
            else:
                host_indices = staging.host_slots[:take]
                host_indices.copy_(slots.reshape(-1)[:take])
                indices = staging.slots[:take]
                indices.copy_(host_indices, non_blocking=True)
                indices.clamp_(0, capacity - 1)
                out = staging.device[:nbytes].view(layer.dtype).view(shape)
                return torch.index_select(view, token_axis, indices, out=out)
        device_slots = slots.to(device=layer.device, non_blocking=True)
        return _extract_kv_from_layer(layer, device_slots, plan.attn_metadata)

    def _copy_to_pinned_cpu(self, tensor: torch.Tensor) -> torch.Tensor:
        if not tensor.is_cuda:
            return tensor
        try:
            cpu = torch.empty(
                tuple(tensor.shape),
                dtype=tensor.dtype,
                device="cpu",
                pin_memory=True,
            )
            device = tensor.device
            current_stream = torch.cuda.current_stream(device)
            stream = torch.cuda.Stream(device=device)
            with torch.cuda.stream(stream):
                stream.wait_stream(current_stream)
                cpu.copy_(tensor.detach(), non_blocking=True)
            event = torch.cuda.Event()
            event.record(stream)
            event.synchronize()
            return cpu
        except Exception:
            return tensor

    def _build_layer_write_tasks_from_plans(
        self, plans: list[_LayerWritePlan]
    ) -> list[_LayerWriteTask]:
        groups: dict[torch.cuda.Event, list[_LayerWritePlan]] = {}
        tasks: list[_LayerWriteTask] = []
        for plan in plans:
            if self._defer_save_commit:
                self._mark_hash_writing_once(plan.folder_abs, plan.num_tokens)
            if plan.ready_event is not None and plan.fmt == "raw":
                groups.setdefault(plan.ready_event, []).append(plan)
                continue
            task = self._build_layer_write_task_from_plan(plan)
            if task is not None:
                tasks.append(task)
        for group in groups.values():
            tasks.extend(self._stage_layer_group(group))
        return tasks

    def _stage_layer_group(self, plans: list[_LayerWritePlan]) -> list[_LayerWriteTask]:
        first = plans[0]
        layer = first.kv_layer
        mla = _is_mla_attention_metadata(first.attn_metadata)
        token_axis = 0 if mla else 1
        pages, page_size = (packed_kv.geometry(layer)[:2] if packed_kv.enabled()
                            else layer.shape[token_axis : token_axis + 2])
        capacity = pages * page_size
        max_tokens = min(capacity, self._save_staging_bytes * capacity // layer.nbytes)
        batches: list[list[tuple[_LayerWritePlan, torch.Tensor]]] = []
        batch: list[tuple[_LayerWritePlan, torch.Tensor]] = []
        batch_tokens = 0
        for plan in plans:
            slots = self._plan_slot_mapping(plan)
            if batch and batch_tokens + slots.numel() > max_tokens:
                batches.append(batch)
                batch = []
                batch_tokens = 0
            batch.append((plan, slots))
            batch_tokens += slots.numel()
        if batch:
            batches.append(batch)

        tasks: list[_LayerWriteTask] = []
        for batch in batches:
            if len(batch) == 1:
                task = self._build_layer_write_task_from_plan(batch[0][0])
                if task is not None:
                    tasks.append(task)
                continue
            slots = torch.cat([slots for _, slots in batch])
            with self._stage_layer_for_serialization(first, slots) as staged:
                if first.fence is not None:
                    if staged.is_cuda:
                        first.fence.cancel()
                    else:
                        first.fence.copied(len(batch))
                start = 0
                for plan, plan_slots in batch:
                    size = plan_slots.numel()
                    cache = staged.narrow(token_axis, start, size)
                    task = self._build_layer_write_task_from_plan(plan, staged=cache)
                    if task is not None:
                        tasks.append(task)
                    start += size
        return tasks

    def _select_warmup_layers(
        self, layer_names: list[str], warmup_n: int
    ) -> list[str]:
        if warmup_n <= 0 or not layer_names:
            return []

        def _sort_key(name: str) -> tuple[int, int, str]:
            idx = self._extract_layer_index(name)
            if idx is None:
                return (1, 1 << 30, name)
            return (0, idx, name)

        ordered = sorted(layer_names, key=_sort_key)
        return ordered[: min(len(ordered), int(warmup_n))]

    def _commit_layer_write_tasks(self, tasks: list[_LayerWriteTask]) -> None:
        if not tasks:
            return
        if self._v1_storage is None:
            for task in tasks:
                filename = self._generate_filename_debug(
                    task.layer_name,
                    task.token_ids,
                    task.mm_hashes,
                    folder_abs=task.folder_abs,
                    ext=self._get_kv_ext(task.fmt),
                )
                try:
                    with open(filename, "wb") as f:
                        f.write(task.data)
                except Exception:
                    pass
                file_size = 0
                try:
                    file_size = int(os.path.getsize(filename))
                except Exception:
                    file_size = 0
                self._update_pending_meta(
                    task.folder_abs,
                    task.num_tokens,
                    file_size,
                    True,
                )
                self._mark_write_progress_committed(task.rel_path, task.num_tokens)
            return

        trace_req_ids = sorted({task.req_id for task in tasks if task.req_id})
        trace_reqs = ",".join(trace_req_ids)
        upload_start = time.perf_counter()
        total_bytes = sum(len(task.data) for task in tasks)
        with self._storage_request_trace(trace_req_ids):
            results, infos = self._upload_write_batch(
                [(task.rel_path, task.data) for task in tasks]
            )
        upload_ms = (time.perf_counter() - upload_start) * 1000.0
        _ttft_log(
            "request_store_upload_batch",
            reqs=trace_reqs,
            tasks=len(tasks),
            bytes=total_bytes,
            ok=sum(1 for item in results if item),
            failed=sum(1 for item in results if not item),
            elapsed_ms=f"{upload_ms:.3f}",
        )

        for task, ok, offset_info in zip(tasks, results, infos):
            self._update_pending_meta(
                task.folder_abs,
                task.num_tokens,
                len(task.data),
                ok,
                task.rel_path, getattr(task, "branch_path", None),
            )
            if ok:
                if offset_info is not None:
                    if self._offset_meta_legacy_write:
                        self._store_offset_meta(
                            task.rel_path,
                            task.layer_name,
                            task.num_tokens,
                            offset_info[0],
                            offset_info[1],
                            task.fmt,
                        )
                    self._cache_offset_meta_info(
                        task.rel_path,
                        (int(offset_info[0]), int(offset_info[1]), task.fmt),
                    )
                self._record_offset_manifest_entry(
                    task.rel_path,
                    task.layer_name,
                    None if offset_info is None else int(offset_info[0]),
                    len(task.data) if offset_info is None else int(offset_info[1]),
                    task.fmt,
                )
                self._mark_write_progress_committed(task.rel_path, task.num_tokens)
                continue
            self._release_write_progress(task.rel_path, task.num_tokens)
            if getattr(self._v1_storage, "asynchronous_append", False):
                continue  # A standalone file cannot satisfy an append-log retry.
            filename = self._generate_filename_debug(
                task.layer_name,
                task.token_ids,
                task.mm_hashes,
                folder_abs=task.folder_abs,
                ext=self._get_kv_ext(task.fmt),
            )
            try:
                with open(filename, "wb") as f:
                    f.write(task.data)
                self._mark_write_progress_committed(task.rel_path, task.num_tokens)
            except Exception:
                pass

    def _save_one_layer(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: Any,
        req: _ReqMeta,
    ) -> None:
        if self._radix_request_batch_io:
            task = self._build_layer_write_task(
                layer_name,
                kv_layer,
                attn_metadata,
                req,
            )
            if task is not None:
                self._commit_layer_write_tasks([task])
            return

        prof_start = time.perf_counter() if self._radix_profile else 0.0
        prof_extract_start = prof_start
        num_tokens = self._store_prefix_end(req)
        self._validate_local_slots(req, kv_layer, attn_metadata)
        chunk_slot_mapping = self._store_slots(req)
        folder_abs = req.folder_abs or self._generate_foldername_debug(
            req.token_ids, req.mm_hashes, create_folder=False
        )
        chunk_info = ""
        if (
            self._radix_chunked_storage
            and self._radix_enable
            and req.is_store
            and req.radix_chunk_ranges
        ):
            start, end, hash_hex = req.radix_chunk_ranges[0]
            if end <= start:
                return
            folder_abs = os.path.join(self._storage_path, hash_hex)
            try:
                chunk_info = f"chunk=[{start},{end})"
            except Exception:
                chunk_info = "chunk=?"

        kv_cache = _extract_kv_from_layer(
            kv_layer, chunk_slot_mapping, attn_metadata
        )
        prof_extract_end = time.perf_counter() if self._radix_profile else 0.0
        folder_rel = os.path.basename(folder_abs)
        fmt = self._radix_serialize_format
        data = self._serialize_kv(kv_cache, fmt)
        if data is None and fmt != "safetensors":
            fmt = "safetensors"
            data = self._serialize_kv(kv_cache, fmt)
        rel_path = os.path.join(folder_rel, f"{layer_name}{self._get_kv_ext(fmt)}")
        logger.info(
            "[v1_engine] save path: layer=%s, folder_abs=%s, rel_path=%s, is_store=%s",
            layer_name,
            folder_abs,
            rel_path,
            req.is_store,
        )
        prof_serialize_end = time.perf_counter() if self._radix_profile else 0.0

        if self._v1_storage is not None and data is not None:
            if self._radix_buffered_writes and req.req_id:
                self._buffer_radix_write(
                    req.req_id,
                    folder_abs,
                    rel_path,
                    data,
                    num_tokens,
                )
                prof_upload_end = time.perf_counter() if self._radix_profile else 0.0
            else:
                ok = False
                try:
                    offset_info = None
                    upload_start = time.perf_counter()
                    with self._storage_request_trace(req.req_id):
                        async_append = getattr(self._v1_storage, "asynchronous_append", False)
                        if async_append:
                            results, infos = self._upload_write_batch([(rel_path, data)])
                            ok, offset_info = results[0], infos[0]
                        elif self._radix_offset_meta and self._v1_meta is not None:
                            offset_info = self._v1_storage.upload_with_info(rel_path, data)
                        if offset_info is not None:
                            ok = True
                            if self._offset_meta_legacy_write:
                                self._store_offset_meta(
                                    rel_path,
                                    layer_name,
                                    num_tokens,
                                    offset_info[0],
                                    offset_info[1],
                                    fmt,
                                )
                            self._cache_offset_meta_info(
                                rel_path,
                                (int(offset_info[0]), int(offset_info[1]), fmt),
                            )
                        elif not async_append:
                            ok = self._v1_storage.upload(rel_path, data)
                    _ttft_log(
                        "request_store_upload",
                        req=req.req_id,
                        layer=layer_name,
                        path=rel_path,
                        bytes=len(data),
                        ok=ok,
                        has_info=offset_info is not None,
                        elapsed_ms=f"{(time.perf_counter() - upload_start) * 1000.0:.3f}",
                    )
                except Exception:
                    ok = False
                prof_upload_end = time.perf_counter() if self._radix_profile else 0.0
                file_size = len(data) if data is not None else 0
                if ok:
                    self._record_offset_manifest_entry(
                        rel_path,
                        layer_name,
                        None if offset_info is None else int(offset_info[0]),
                        file_size if offset_info is None else int(offset_info[1]),
                        fmt,
                    )
                self._update_pending_meta(folder_abs, num_tokens, file_size, ok, rel_path)

                if not ok and not getattr(self._v1_storage, "asynchronous_append", False):
                    filename = self._generate_filename_debug(
                        layer_name,
                        req.token_ids,
                        req.mm_hashes,
                        folder_abs=folder_abs,
                        ext=self._get_kv_ext(fmt),
                    )
                    try:
                        with open(filename, "wb") as f:
                            f.write(data)
                    except Exception:
                        pass
        else:
            filename = self._generate_filename_debug(
                layer_name,
                req.token_ids,
                req.mm_hashes,
                folder_abs=folder_abs,
                ext=self._get_kv_ext(fmt),
            )
            try:
                if data is None:
                    raise RuntimeError("serialization failed")
                with open(filename, "wb") as f:
                    ok = f.write(data) == len(data)
            except Exception:
                ok = False
            prof_upload_end = time.perf_counter() if self._radix_profile else 0.0
            file_size = 0
            try:
                file_size = int(os.path.getsize(filename))
            except Exception:
                file_size = 0
            self._update_pending_meta(folder_abs, num_tokens, file_size, ok, rel_path)

        if self._radix_profile:
            self._radix_profile_count += 1
            if self._radix_profile_count % max(1, self._radix_profile_every) == 0:
                try:
                    token_count = int(chunk_slot_mapping.numel())
                except Exception:
                    token_count = 0
                total_ms = (time.perf_counter() - prof_start) * 1000.0
                extract_ms = (prof_extract_end - prof_extract_start) * 1000.0
                serialize_ms = (prof_serialize_end - prof_extract_end) * 1000.0
                upload_ms = (prof_upload_end - prof_serialize_end) * 1000.0
                bytes_len = len(data) if data is not None else 0
                logger.info(
                    "[radix_profile] layer=%s %s tokens=%d bytes=%d extract=%.2fms serialize=%.2fms upload=%.2fms total=%.2fms",
                    layer_name,
                    chunk_info,
                    token_count,
                    bytes_len,
                    extract_ms,
                    serialize_ms,
                    upload_ms,
                    total_ms,
                )

    def _generate_foldername_debug(
        self,
        token_ids: torch.Tensor,
        mm_hashes: list[str],
        create_folder: bool = False,
    ) -> str:
        try:
            token_bytes = token_ids.cpu().numpy().tobytes()
        except Exception:
            token_bytes = bytes()
        if mm_hashes:
            try:
                token_bytes += "-".join(mm_hashes).encode("utf-8")
            except Exception:
                pass
        try:
            import hashlib as _hash

            input_ids_hash = _hash.md5(
                token_bytes, usedforsecurity=False  # type: ignore[arg-type]
            ).hexdigest()
        except Exception:
            input_ids_hash = ""
        foldername = os.path.join(self._storage_path, input_ids_hash)
        if create_folder:
            try:
                os.makedirs(foldername, exist_ok=True)
            except Exception:
                pass
        return foldername

    def _run_initial_prefetch(self, top_k: int) -> None:
        """一次性预取最近访问的部分 hash 到 DRAM Cache（按 last_access 排序）"""
        if self._v1_meta is None or self._v1_storage is None:
            return
        try:
            metas = self._v1_meta.scan_by_session_layer(session_id=None, layer_id=None)
        except Exception:
            return
        valid: list[Any] = []
        for m in metas:
            try:
                if getattr(m, "status", 0) != 1:
                    continue
                if m.is_expired():
                    continue
                valid.append(m)
            except Exception:
                continue
        if not valid:
            logger.info("[v1_engine] prefetch: no valid metadata entries found")
            return
        try:
            valid.sort(key=lambda m: getattr(m, "last_access", 0), reverse=True)
        except Exception:
            pass
        selected = valid[: int(top_k)]
        logger.info(
            "[v1_engine] prefetch: top_k=%d, actual=%d",
            int(top_k),
            len(selected),
        )
        for m in selected:
            if self._closing.is_set():
                return
            folder_abs = getattr(m, "file_path", None)
            if not folder_abs:
                continue
            hash_id = os.path.basename(str(folder_abs))
            if not hash_id:
                continue
            try:
                self._prefetch_hash_layers(hash_id)
            except Exception:
                continue

    def _prefetch_hash_layers(self, hash_id: str) -> None:
        """针对某个 hash 目录，遍历已有的 layer 文件并触发一次下载以填充 DRAM Cache"""
        if self._v1_storage is None:
            return
        base_local = getattr(self._kv_transfer_config, "local_dir", None)
        base_remote = getattr(self._kv_transfer_config, "remote_dir", None) or getattr(
            self._kv_transfer_config, "crail_dir", None
        )
        roots: list[str] = []
        for base in (base_local, base_remote):
            if not base:
                continue
            root = os.path.join(str(base), hash_id)
            if os.path.isdir(root):
                roots.append(root)
        if not roots:
            return
        seen: set[str] = set()
        for root in roots:
            for fn in os.listdir(root):
                    if not (fn.endswith(".safetensors") or fn.endswith(".kvbin")):
                        continue
                    rel_path = os.path.join(hash_id, fn)
                    if rel_path in seen:
                        continue
                    seen.add(rel_path)
                    try:
                        # 调用 download 即可触发 CachingStorage 将 bytes 写入内存缓存
                        _ = self._v1_storage.download(rel_path)
                    except Exception:
                        continue

    def _get_kv_ext(self, fmt: str) -> str:
        if fmt == "raw":
            return ".kvbin"
        return ".safetensors"

    def _get_kv_rel_paths(
        self, folder_rel: str, layer_name: str
    ) -> list[tuple[str, str]]:
        primary_fmt = self._radix_serialize_format
        rel_primary = os.path.join(
            folder_rel, f"{layer_name}{self._get_kv_ext(primary_fmt)}"
        )
        if primary_fmt == "raw":
            rel_fallback = os.path.join(folder_rel, f"{layer_name}.safetensors")
            return [(rel_primary, "raw"), (rel_fallback, "safetensors")]
        return [(rel_primary, "safetensors")]

    def _get_kv_rel_paths_for_load(
        self, folder_rel: str, layer_name: str
    ) -> list[tuple[str, str]]:
        return [
            (rel_path, fmt)
            for rel_path, fmt, _info in self._get_kv_load_candidates(
                folder_rel, layer_name
            )
        ]

    def _get_kv_load_candidates(
        self, folder_rel: str, layer_name: str
    ) -> list[tuple[str, str, Optional[tuple[int, int, str]]]]:
        candidates = self._get_kv_rel_paths(folder_rel, layer_name)
        if not self._radix_offset_meta or self._v1_meta is None:
            return [(rel_path, fmt, None) for rel_path, fmt in candidates]
        manifest = self._get_offset_manifest(folder_rel)
        entry = manifest.get(layer_name)
        if entry is not None:
            rel_path, offset, size, fmt = entry
            info = (
                (int(offset), int(size), fmt)
                if offset is not None and size is not None and int(size) > 0
                else None
            )
            return [(rel_path, fmt, info)]
        existing: list[tuple[str, str, Optional[tuple[int, int, str]]]] = []
        for rel_path, fmt in candidates:
            info, _meta_ms, _cache_hit = self._get_offset_meta_info(rel_path)
            if info is not None:
                existing.append((rel_path, info[2] or fmt, info))
        if existing:
            return existing
        return [(rel_path, fmt, None) for rel_path, fmt in candidates]

    def _get_kv_stage_rel_paths(self, folder_rel: str, layer_name: str) -> list[str]:
        candidates = self._get_kv_rel_paths_for_load(folder_rel, layer_name)
        if len(candidates) == 1:
            return [candidates[0][0]]
        # Staging runs before first token, so avoid probing fallback formats here.
        # The load path still keeps backward-compatible fallback if the primary
        # format is not present.
        primary, _fmt = self._get_kv_rel_paths(folder_rel, layer_name)[0]
        return [primary]

    def _get_offset_meta_info(
        self, rel_path: str
    ) -> tuple[Optional[tuple[int, int, str]], float, bool]:
        if not self._radix_offset_meta or self._v1_meta is None:
            return None, 0.0, False
        with self._offset_meta_cache_lock:
            cached = self._offset_meta_cache.get(rel_path)
        if cached is not None:
            return cached, 0.0, True

        meta_start = time.perf_counter()
        try:
            meta = self._v1_meta.get_metadata(rel_path)
        except Exception:
            meta = None
        meta_ms = (time.perf_counter() - meta_start) * 1000.0
        info = self._decode_offset_meta(meta) if meta is not None else None
        if info is not None:
            self._cache_offset_meta_info(rel_path, info)
        return info, meta_ms, False

    def _cache_offset_meta_info(
        self, rel_path: str, info: tuple[int, int, str]
    ) -> None:
        if self._offset_meta_cache_max <= 0:
            return
        with self._offset_meta_cache_lock:
            if len(self._offset_meta_cache) >= self._offset_meta_cache_max:
                self._offset_meta_cache.clear()
            self._offset_meta_cache[rel_path] = info

    def _serialize_kv(self, kv_cache: torch.Tensor, fmt: str) -> Optional[bytes]:
        if fmt == "raw":
            return self._serialize_kv_raw(kv_cache)
        try:
            return safetensors.torch.save({"kv_cache": kv_cache.detach().cpu()})
        except Exception:
            return None

    def _deserialize_kv(self, data: bytes, fmt: str) -> Optional[torch.Tensor]:
        if fmt == "raw":
            return self._deserialize_kv_raw(data)
        try:
            return safetensors.torch.load(data)["kv_cache"]
        except Exception:
            return None

    _RAW_MAGIC = b"KVBN"
    _RAW_VERSION = 1
    _RAW_HEADER = struct.Struct("<4sBBB")
    _RAW_DTYPES = {
        torch.float16: 1,
        torch.bfloat16: 2,
        torch.float32: 3,
        torch.float64: 4,
        torch.int8: 5,
        torch.uint8: 6,
        torch.int16: 7,
        torch.int32: 8,
        torch.int64: 9,
    }
    _OFFSET_META = struct.Struct("<QQB")
    _OFFSET_FMT = {
        "safetensors": 0,
        "raw": 1,
    }

    def _serialize_kv_raw(self, kv_cache: torch.Tensor) -> Optional[bytes]:
        try:
            dtype_code = self._RAW_DTYPES.get(kv_cache.dtype)
            if dtype_code is None:
                return None
            cpu = kv_cache.detach().cpu()
            shape = tuple(int(s) for s in cpu.shape)
            ndims = len(shape)
            if ndims > 255:
                return None
            header = self._RAW_HEADER.pack(
                self._RAW_MAGIC, self._RAW_VERSION, dtype_code, ndims
            )
            if ndims:
                header += struct.pack("<" + "I" * ndims, *shape)
            if cpu.ndim > 1 and cpu.shape[0] == 2 and not cpu.is_contiguous():
                # A batched gather stores keys and values in separate contiguous
                # regions. Serialize a subrange directly in the existing format.
                key, value = cpu.unbind()
                if key.is_contiguous() and value.is_contiguous():
                    return self._pack_raw_record(
                        header,
                        memoryview(key.view(torch.uint8).numpy()).cast("B"),
                        memoryview(value.view(torch.uint8).numpy()).cast("B"),
                    )
            byte_view = cpu.contiguous().view(torch.uint8)
            return self._pack_raw_record(header, memoryview(byte_view.numpy()).cast("B"))
        except Exception:
            return None

    def _pack_raw_record(self, header, *parts):
        # The caller owns all source slices through this synchronous copy.
        # libdeflate and the application cache still receive immutable bytes.
        if getattr(self, "_parallel_pack", False) and len(parts[0]) >= (64 << 10):
            return _parallel_join(header, *parts)
        return b"".join((header, *parts))

    def _deserialize_kv_raw(self, data: bytes) -> Optional[torch.Tensor]:
        try:
            if len(data) < self._RAW_HEADER.size:
                return None
            magic, version, dtype_code, ndims = self._RAW_HEADER.unpack(
                data[: self._RAW_HEADER.size]
            )
            if magic != self._RAW_MAGIC or version != self._RAW_VERSION:
                return None
            offset = self._RAW_HEADER.size
            shape: tuple[int, ...] = ()
            if ndims:
                dims_size = 4 * int(ndims)
                if len(data) < offset + dims_size:
                    return None
                shape = struct.unpack(
                    "<" + "I" * int(ndims), data[offset : offset + dims_size]
                )
                offset += dims_size
            dtype = None
            for k, v in self._RAW_DTYPES.items():
                if v == dtype_code:
                    dtype = k
                    break
            if dtype is None:
                return None
            expected_elems = 1
            for s in shape:
                expected_elems *= int(s)
            raw = memoryview(data)[offset:]
            try:
                t = torch.frombuffer(raw, dtype=dtype)
                if expected_elems > 0:
                    t = t[:expected_elems]
                return t.reshape(shape)
            except Exception:
                import numpy as np

                if dtype is torch.bfloat16:
                    arr = np.frombuffer(raw, dtype=np.uint16, count=expected_elems)
                    t = torch.from_numpy(arr).view(torch.bfloat16)
                    return t.reshape(shape)
                np_dtype_map = {
                    torch.float16: np.float16,
                    torch.float32: np.float32,
                    torch.float64: np.float64,
                    torch.int8: np.int8,
                    torch.uint8: np.uint8,
                    torch.int16: np.int16,
                    torch.int32: np.int32,
                    torch.int64: np.int64,
                }
                np_dtype = np_dtype_map.get(dtype)
                if np_dtype is None:
                    return None
                arr = np.frombuffer(raw, dtype=np_dtype, count=expected_elems)
                t = torch.from_numpy(arr)
                return t.reshape(shape)
        except Exception:
            return None

    @staticmethod
    def _extract_layer_index_from_name(layer_name: str) -> Optional[int]:
        for marker in ("model.layers.", "layer."):
            idx = layer_name.find(marker)
            if idx == -1:
                continue
            start = idx + len(marker)
            end = start
            length = len(layer_name)
            while end < length and layer_name[end].isdigit():
                end += 1
            if end == start:
                continue
            try:
                return int(layer_name[start:end])
            except Exception:
                return None
        return None

    def _encode_offset_meta(self, offset: int, size: int, fmt: str) -> bytes:
        fmt_code = self._OFFSET_FMT.get(fmt, 0)
        return self._OFFSET_META.pack(int(offset), int(size), int(fmt_code))

    def _decode_offset_meta(
        self, meta: Optional[KVMetadata]
    ) -> Optional[tuple[int, int, str]]:
        if meta is None:
            return None
        try:
            length = int(getattr(meta, "ext_data_len", 0) or 0)
        except Exception:
            length = 0
        if length < self._OFFSET_META.size:
            return None
        data = getattr(meta, "ext_data", b"")[:length]
        try:
            offset, size, fmt_code = self._OFFSET_META.unpack(
                data[: self._OFFSET_META.size]
            )
        except Exception:
            return None
        fmt = "raw" if int(fmt_code) == self._OFFSET_FMT.get("raw", 1) else "safetensors"
        return (int(offset), int(size), fmt)

    def _store_offset_meta(
        self,
        rel_path: str,
        layer_name: str,
        num_tokens: int,
        offset: int,
        size: int,
        fmt: str,
    ) -> None:
        if self._v1_meta is None:
            return
        now = int(time.time())
        expire = int(self._v1_kv_expire_time or 0)
        session_id = b"v1_external_kv__"
        layer_id = self._extract_layer_index_from_name(layer_name) or 0
        token_idx = str(int(num_tokens))[:16]
        payload = self._encode_offset_meta(offset, size, fmt)
        meta = KVMetadata(
            session_id=session_id,
            layer_id=layer_id,
            token_idx=token_idx,
            file_path=rel_path,
            file_size=int(size),
            create_time=now,
            last_access=now,
            expire_time=expire,
            replica_locations=[b"", b"", b""],
            status=1,
            schema_version=1,
            ext_flags=1,
            ext_data=payload,
            ext_data_len=len(payload),
        )
        try:
            self._v1_meta.put_metadata(meta)
        except Exception:
            return

    def _generate_filename_debug(
        self,
        layer_name: str,
        token_ids: torch.Tensor,
        mm_hashes: list[str],
        folder_abs: Optional[str] = None,
        ext: str = ".safetensors",
    ) -> str:
        foldername = folder_abs
        if foldername is None:
            foldername = self._generate_foldername_debug(
                token_ids,
                mm_hashes,
                create_folder=True,
            )
        else:
            try:
                os.makedirs(foldername, exist_ok=True)
            except Exception:
                pass
        return os.path.join(foldername, f"{layer_name}{ext}")


# ---------------- functional helpers ----------------


def _inject_kv_into_layer(
    dst_kv_cache_layer: torch.Tensor,
    src_kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    attn_metadata: Any,
) -> None:
    if packed_kv.enabled():
        return packed_kv.inject(dst_kv_cache_layer, src_kv_cache, slot_mapping)
    shape = dst_kv_cache_layer.shape
    if _is_mla_attention_metadata(attn_metadata):
        num_pages, page_size = int(shape[0]), int(shape[1])
        view = dst_kv_cache_layer.reshape(num_pages * page_size, -1)
        slots = slot_mapping.reshape(-1).to(dtype=torch.long)
        take = min(int(slots.numel()), int(src_kv_cache.shape[0]), int(view.shape[0]))
        if take <= 0:
            return
        slots = slots[:take].clamp(0, view.shape[0] - 1)
        kv = src_kv_cache[:take, ...]
        view[slots, ...] = kv
        view.reshape(shape)
    else:
        num_pages, page_size = int(shape[1]), int(shape[2])
        view = dst_kv_cache_layer.reshape(2, num_pages * page_size, -1)
        slots = slot_mapping.reshape(-1).to(dtype=torch.long)
        take = min(int(slots.numel()), int(src_kv_cache.shape[1]), int(view.shape[1]))
        if take <= 0:
            return
        slots = slots[:take].clamp(0, view.shape[1] - 1)
        kv = src_kv_cache[:, :take, ...]
        view[:, slots, ...] = kv
        view.reshape(shape)


def _extract_kv_from_layer(
    layer: torch.Tensor,
    slot_mapping: torch.Tensor,
    attn_metadata: Any,
) -> torch.Tensor:
    if packed_kv.enabled():
        return packed_kv.gather(layer, slot_mapping)
    if _is_mla_attention_metadata(attn_metadata):
        num_pages, page_size = int(layer.shape[0]), int(layer.shape[1])
        view = layer.reshape(num_pages * page_size, -1)
        slots = slot_mapping.reshape(-1).to(dtype=torch.long)
        take = min(int(slots.numel()), int(view.shape[0]))
        if take <= 0:
            return view[:0, ...]
        slots = slots[:take].clamp(0, view.shape[0] - 1)
        return view[slots, ...]
    num_pages, page_size = int(layer.shape[1]), int(layer.shape[2])
    view = layer.reshape(2, num_pages * page_size, -1)
    slots = slot_mapping.reshape(-1).to(dtype=torch.long)
    take = min(int(slots.numel()), int(view.shape[1]))
    if take <= 0:
        return view[:, :0, ...]
    slots = slots[:take].clamp(0, view.shape[1] - 1)
    return view[:, slots, ...]


def _is_mla_attention_metadata(attn_metadata: Any) -> bool:
    try:
        from vllm.v1.attention.backends.mla.common import (  # type: ignore
            MLACommonMetadata as _MLA,
        )
    except Exception:  # pragma: no cover
        return False
    return isinstance(attn_metadata, _MLA)


def _align_to_block_size(num_tokens: int, block_size: int) -> int:
    """Floor to nearest multiple of block_size (>=0)."""
    if num_tokens <= 0 or block_size <= 0:
        return 0
    return (num_tokens // block_size) * block_size


# ---------------- Module-level helpers (singleton) ----------------

_CORE_SINGLETON: Optional[V1KVEngineImpl] = None


def init_v1_engine(vllm_config: Any, role: Any = None) -> V1KVEngineImpl:
    global _CORE_SINGLETON
    if _CORE_SINGLETON is None:
        real_role = role if role is not None else KVConnectorRole.WORKER
        _CORE_SINGLETON = V1KVEngineImpl(vllm_config, real_role)
    return _CORE_SINGLETON


def destroy_v1_engine() -> None:
    global _CORE_SINGLETON
    core, _CORE_SINGLETON = _CORE_SINGLETON, None
    if core is not None:
        core.close()
