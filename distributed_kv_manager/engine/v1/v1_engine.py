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
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Optional

import safetensors
import torch
import torch.nn.functional as F

from .base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
)
from distributed_kv_manager.config_loader import load_config_from_json
from distributed_kv_manager.metadata.etcd import KVMetadataManager, KVMetadata
from distributed_kv_manager.metadata.v1.metadata import V1MetadataClient
from distributed_kv_manager.storage.v1.storage import V1Storage, create_v1_storage

try:
    from vllm.logger import init_logger as _vllm_init_logger  # type: ignore

    logger = _vllm_init_logger(__name__)
except Exception:  # pragma: no cover
    logger = logging.getLogger(__name__)


# ---------------- Data structures ----------------


@dataclass
class _ReqMeta:
    req_id: str
    token_ids: torch.Tensor
    slot_mapping: torch.Tensor
    is_store: bool
    mm_hashes: list[str]
    folder_abs: Optional[str] = None
    # radix chunked storage: list of (start, end, hash_hex) with slot_mapping indices
    radix_chunk_ranges: Optional[list[tuple[int, int, str]]] = None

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
    ) -> "_ReqMeta":
        valid_num_tokens = _align_to_block_size(len(token_ids), block_size)
        token_ids_tensor = torch.tensor(token_ids)[:valid_num_tokens]
        block_ids_tensor = torch.tensor(block_ids)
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
        )


@dataclass
class _V1Metadata(KVConnectorMetadata):
    requests: list[_ReqMeta] = field(default_factory=list)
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
            )
        )


@dataclass
class _RadixMatch:
    matched_tokens: int
    matched_index: int
    matched_hash: Optional[str]
    chunk_ends: list[int]
    chunk_hashes: list[str]


@dataclass
class _PendingMeta:
    num_tokens: int
    total_size: int
    failed: bool


@dataclass
class _BufferedWrite:
    req_id: str
    folder_abs: str
    rel_path: str
    data: bytes
    num_tokens: int


@dataclass
class _LayerWriteTask:
    rel_path: str
    folder_abs: str
    data: bytes
    summary_rel_path: Optional[str]
    summary_data: Optional[bytes]
    num_tokens: int
    layer_name: str
    token_ids: torch.Tensor
    mm_hashes: list[str]


@dataclass
class _LayerWritePlan:
    rel_path: str
    folder_abs: str
    num_tokens: int
    layer_name: str
    kv_layer: torch.Tensor
    attn_metadata: Any
    req: _ReqMeta


@dataclass
class _SparseAnchorPlan:
    rel_path: str
    summary_rel_path: str
    selected_blocks: list[int]
    token_ranges: list[tuple[int, int]]
    total_blocks: int
    covered_tokens: int


# ---------------- Engine (connector) implementation ----------------


class V1KVEngineImpl(KVConnectorBase_V1):
    """V1 KV connector for vLLM v1 external cache.
    """

    def __init__(self, vllm_config: Any, role: KVConnectorRole):
        super().__init__(vllm_config, role)
        self.vllm_config = vllm_config
        try:
            bs = getattr(getattr(vllm_config, "cache_config", None), "block_size", 16)
        except Exception:
            bs = 16
        self._block_size = int(bs)
        self._requests_need_load: dict[str, Any] = {}
        self._radix_matches: dict[str, _RadixMatch] = {}
        self._pending_meta: dict[str, _PendingMeta] = {}
        self._pending_meta_lock = threading.Lock()
        self._pending_write_plans: dict[str, _LayerWritePlan] = {}
        self._pending_write_lock = threading.Lock()
        self._pending_write_flush_scheduled = False
        self._write_reserved_tokens: dict[str, int] = {}
        self._write_committed_tokens: dict[str, int] = {}
        self._request_store_emitted_tokens: dict[str, int] = {}
        self._requests: dict[str, Any] = {}
        self._sparse_anchor_plans: dict[tuple[str, str], list[_SparseAnchorPlan]] = {}
        self._sparse_anchor_lock = threading.Lock()
        self._request_block_ids: dict[str, list[int]] = {}

        self._storage_path = self._resolve_dkv_path(vllm_config) or "/tmp/kvcache/v1"
        logger.info("[v1_engine] dkv_storage_path=%s", self._storage_path)

        # v1 storage backend (A1) + metadata (B1)
        self._v1_storage: Optional[V1Storage]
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
        self._radix_request_batch_io = True
        self._radix_profile = False
        self._radix_profile_every = 1
        self._radix_profile_count = 0
        self._radix_buffered_writes = False
        self._radix_buffered_max_bytes = 0
        self._radix_serialize_format = "safetensors"
        self._radix_offset_meta = False
        self._v1_meta_batch_probe = False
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
                    logger.info(
                        "[v1_engine] scheduled initial v1 prefetch for top_k=%d hashes",
                        top_k,
                    )
            except Exception:
                self._v1_meta = None
                self._v1_kv_expire_time = 0
        except Exception:
            # 存储初始化失败时，只保留 debug 路径
            self._v1_storage = None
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
        self._sparse_block_summary_enable = bool(
            self._get_kv_transfer_value("sparse_block_summary_enable", False)
        )
        self._sparse_block_summary_dim = max(
            1,
            self._get_int_config("sparse_block_summary_dim", 256),
        )
        self._sparse_anchor_plan_enable = bool(
            self._get_kv_transfer_value("sparse_anchor_plan_enable", False)
        )
        self._sparse_anchor_top_k = max(0, self._get_int_config("sparse_anchor_top_k", 4))
        self._sparse_anchor_follow_blocks = max(
            0, self._get_int_config("sparse_anchor_follow_blocks", 1)
        )
        self._sparse_anchor_recent_blocks = max(
            0, self._get_int_config("sparse_anchor_recent_blocks", 1)
        )
        self._sparse_anchor_prefix_blocks = max(
            0, self._get_int_config("sparse_anchor_prefix_blocks", 1)
        )
        self._sparse_anchor_trace = str(
            os.getenv(
                "DKV_SPARSE_ANCHOR_TRACE",
                "1"
                if self._get_kv_transfer_value("sparse_anchor_trace", False)
                else "0",
            )
        ).lower() in ("1", "true", "yes", "on")
        self._async_load_workers = self._get_int_config("v1_async_load_workers", 4)
        self._async_stage_workers = self._get_int_config(
            "v1_async_stage_workers", max(1, self._async_load_workers)
        )
        self._async_save_workers = self._get_int_config("v1_async_save_workers", 2)
        self._defer_save_commit = bool(
            self._get_kv_transfer_value("v1_defer_save_commit", True)
        )
        self._save_coalesce_ms = max(
            0, self._get_int_config("v1_save_coalesce_ms", 2)
        )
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
            "[v1_engine] async config: load_workers=%s stage_workers=%s save_workers=%s layer_split_front=%s layer_pipeline_back_m=%s stage_remote_to_local=%s sparse_block_summary_enable=%s sparse_block_summary_dim=%s sparse_anchor_plan_enable=%s sparse_anchor_top_k=%s sparse_anchor_follow_blocks=%s sparse_anchor_recent_blocks=%s sparse_anchor_prefix_blocks=%s warmup_layers=%s defer_save_commit=%s save_coalesce_ms=%s",
            self._async_load_workers,
            self._async_stage_workers,
            self._async_save_workers,
            self._layer_split_front,
            self._layer_pipeline_back_m,
            self._stage_remote_to_local,
            self._sparse_block_summary_enable,
            self._sparse_block_summary_dim,
            self._sparse_anchor_plan_enable,
            self._sparse_anchor_top_k,
            self._sparse_anchor_follow_blocks,
            self._sparse_anchor_recent_blocks,
            self._sparse_anchor_prefix_blocks,
            self._load_warmup_layers,
            self._defer_save_commit,
            self._save_coalesce_ms,
        )
        logger.info("[v1_engine] metadata_batch_probe=%s", self._v1_meta_batch_probe)

    # ---------------- Worker-side ----------------

    def start_load_kv(self, forward_context: Any, **kwargs) -> None:
        metadata: _V1Metadata = self._get_connector_metadata()  # type: ignore
        if metadata is None or not isinstance(metadata, _V1Metadata):
            logger.warning("[v1_engine] start_load_kv: connector metadata is None")
            return
        # TODO: 逐层异步加载设计：
        # - 若 metadata 带有 reqs_to_load_layers，逐层调度后台 download -> GPU copy 任务，记录 layer -> future
        # - get_finished/connector_output 可回传完成的 layer，供调度侧释放/继续
        # - 当前实现按 layer_split_front 同步前层/异步后层。

        attn_metadata = getattr(forward_context, "attn_metadata", None)

        layers = getattr(forward_context, "no_compile_layers", {})
        self._update_observed_num_layers(list(layers.keys()))
        warmup_layer_names = self._select_warmup_layers(
            list(layers.keys()), self._load_warmup_layers
        )
        for req in metadata.requests:
            if req.is_store:
                continue
            logger.info(
                "[v1_engine] inject %d tokens into paged KV",
                int(req.slot_mapping.numel()),
            )
            layer_jobs: list[tuple[str, torch.Tensor, Any, Optional[Any]]] = []
            for layer_name, layer in layers.items():
                kv_cache_attr = getattr(layer, "kv_cache", None)
                if kv_cache_attr is None:
                    continue
                kv_cache_layer = kv_cache_attr[
                    getattr(forward_context, "virtual_engine", 0)
                ]
                layer_attn_metadata = attn_metadata
                if isinstance(attn_metadata, dict):
                    layer_attn_metadata = attn_metadata.get(
                        layer_name, attn_metadata
                    )
                stage_future = None
                if self._stage_remote_to_local and not self._should_sync_layer(layer_name):
                    if self._stage_executor is None:
                        self._stage_remote_layer_to_local(layer_name, req)
                    else:
                        stage_future = self._stage_executor.submit(
                            self._stage_remote_layer_to_local,
                            layer_name,
                            req,
                        )
                layer_jobs.append(
                    (layer_name, kv_cache_layer, layer_attn_metadata, stage_future)
                )

            for layer_name, kv_cache_layer, layer_attn_metadata, stage_future in layer_jobs:
                if self._load_executor is None or self._should_sync_layer(
                    layer_name
                ):
                    self._load_and_inject(
                        layer_name,
                        kv_cache_layer,
                        req,
                        layer_attn_metadata,
                        stage_future=stage_future,
                    )
                    continue
                future = self._load_executor.submit(
                    self._load_and_inject,
                    layer_name,
                    kv_cache_layer,
                    req,
                    layer_attn_metadata,
                    stage_future,
                )
                with self._futures_lock:
                    self._layer_load_futures.setdefault(layer_name, []).append(
                        future
                    )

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

    def wait_for_layer_load(self, layer_name: str) -> None:
        if self._load_executor is None:
            return
        wait_start = time.perf_counter()
        with self._futures_lock:
            futures = self._layer_load_futures.pop(layer_name, [])
        for f in futures:
            try:
                f.result()
            except Exception as exc:
                logger.warning(
                    "[v1_engine] wait_for_layer_load failed: layer=%s err=%s",
                    layer_name,
                    exc,
                )
        if self._wait_trace:
            wait_ms = (time.perf_counter() - wait_start) * 1000.0
            logger.info(
                "[wait_trace] layer=%s futures=%d wait_ms=%.3f",
                layer_name,
                len(futures),
                wait_ms,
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
        metadata: _V1Metadata = self._get_connector_metadata()  # type: ignore
        if metadata is None or not isinstance(metadata, _V1Metadata):
            return
        # TODO: 分层异步存储思路：
        # - 构造 layer_name 对应的 payload bytes（或 GPU -> host copy）后交给后台线程/IO 队列
        # - 记录 layer -> future，等待 wait_for_save 或 get_finished 清理
        # - 当前实现按 layer_split_front 同步前层/异步后层。
        store_reqs = [req for req in metadata.requests if req.is_store]
        if not store_reqs:
            return
        if self._radix_request_batch_io:
            if self._defer_save_commit:
                self._save_layer_batched(
                    layer_name,
                    kv_layer,
                    attn_metadata,
                    store_reqs,
                )
                return
            if self._save_executor is None or self._should_sync_layer(layer_name):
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
            if self._save_executor is None or self._should_sync_layer(layer_name):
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

    def wait_for_save(self):
        if self._save_executor is None:
            self._flush_pending_write_tasks()
            self._finalize_pending_meta()
            return
        with self._futures_lock:
            futures = list(self._save_futures)
            self._save_futures.clear()
        for f in futures:
            try:
                f.result()
            except Exception as exc:
                logger.warning(
                    "[v1_engine] wait_for_save failed: err=%s",
                    exc,
                )
        self._flush_pending_write_tasks()
        self._finalize_pending_meta()
        return

    def get_finished(
        self, finished_req_ids: set[str]
    ) -> tuple[Optional[set[str]], Optional[set[str]]]:
        # TODO: 若维护异步 load/store 任务，可在此返回按层/按请求完成的集合供调度侧消费
        return None, None

    # ---------------- Scheduler-side ----------------

    def get_num_new_matched_tokens(
        self,
        request: "Any",
        num_computed_tokens: int,
    ) -> tuple[int, bool]:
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
                    return 0, False

                try:
                    meta_exists = self._v1_meta.hash_exists(folder)
                except Exception:
                    meta_exists = False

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
                    return 0, False

                logger.info("External Cache Hit!")
                return max(0, num_tokens_to_check - int(num_computed_tokens)), False

            match = self._radix_match_prefix(raw_tokens, mm_hashes)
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
                return 0, False
            return max(0, match.matched_tokens - int(num_computed_tokens)), False
        except Exception:
            return 0, False

    def update_state_after_alloc(
        self,
        request: "Any",
        blocks: "Any",
        num_external_tokens: int,
    ):
        # capture full block id list if available (for slot_mapping)
        try:
            req_id = self._get_req_id(request)
        except Exception:
            req_id = ""
        if req_id:
            self._requests[req_id] = request
        try:
            block_groups = blocks.get_block_ids() if blocks is not None else None
        except Exception:
            block_groups = None
        block_ids = self._normalize_block_ids(block_groups)
        if req_id and block_ids:
            self._merge_block_ids(req_id, block_ids)
        if int(num_external_tokens or 0) > 0:
            self._requests_need_load[getattr(request, "request_id", "")] = request
        return

    def build_connector_meta(self, scheduler_output: Any) -> KVConnectorMetadata:
        meta = _V1Metadata()
        processed_req_ids: set[str] = set()

        # 新调度请求
        for new_req in getattr(scheduler_output, "scheduled_new_reqs", []) or []:
            token_ids = self._get_prompt_token_ids(new_req)
            mm_hashes = self._get_mm_hashes(new_req)
            req_id = self._get_req_id(new_req)
            processed_req_ids.add(req_id)
            raw_tokens = token_ids[: max(0, len(token_ids) - 1)]
            if len(raw_tokens) <= 0:
                continue
            # Prefer full block id list captured earlier; merge any new ids from scheduler output.
            new_block_ids = self._normalize_block_ids(getattr(new_req, "block_ids", None))
            block_ids = self._merge_block_ids(req_id, new_block_ids) if new_block_ids else self._request_block_ids.get(req_id, [])
            if not block_ids:
                block_ids = [0]
            scheduled_tokens = int(
                getattr(scheduler_output, "num_scheduled_tokens", {}).get(req_id, 0)
            )
            if scheduled_tokens > 0:
                scheduled_tokens = _align_to_block_size(
                    scheduled_tokens, self._block_size
                )
            available_tokens = max(0, len(block_ids) * int(self._block_size))
            if scheduled_tokens > 0:
                available_tokens = min(available_tokens, scheduled_tokens)

            if not self._radix_enable:
                num_tokens_to_check = _align_to_block_size(
                    len(raw_tokens), self._block_size
                )
                if num_tokens_to_check <= 0:
                    continue
                aligned_tokens = raw_tokens[:num_tokens_to_check]
                if getattr(new_req, "req_id", None) in self._requests_need_load:
                    logger.info(
                        "[v1_engine] build_connector_meta: new_req=%s -> LOAD",
                        getattr(new_req, "req_id", None),
                    )
                    meta.add_request(
                        req_id=req_id,
                        token_ids=aligned_tokens,
                        block_ids=block_ids,
                        block_size=self._block_size,
                        is_store=False,
                        mm_hashes=mm_hashes,
                    )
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
                        meta.add_request(
                            req_id=req_id,
                            token_ids=aligned_tokens,
                            block_ids=block_ids,
                            block_size=self._block_size,
                            is_store=True,
                            mm_hashes=mm_hashes,
                        )
                    else:
                        try:
                            meta_exists = self._v1_meta.hash_exists(folder)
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
                        if not meta_exists:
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

            aligned_ranges = (
                self._radix_build_aligned_ranges(match)
                if self._radix_chunked_storage
                else []
            )

            if req_id in self._requests_need_load:
                if match.matched_tokens > 0 and match.matched_hash:
                    logger.info(
                        "[v1_engine] build_connector_meta(radix): req=%s -> LOAD prefix=%d",
                        req_id,
                        match.matched_tokens,
                    )
                    if self._radix_chunked_storage and aligned_ranges:
                        load_ranges: list[tuple[int, int, str]] = []
                        for idx, start, end, h in aligned_ranges:
                            if idx > match.matched_index:
                                break
                            if available_tokens and end > available_tokens:
                                break
                            if end <= start:
                                continue
                            load_ranges.append((start, end, h))
                        if load_ranges:
                            folder_abs = os.path.join(
                                self._storage_path, match.matched_hash
                            )
                            meta.add_request(
                                req_id=req_id,
                                token_ids=raw_tokens[: match.matched_tokens],
                                block_ids=block_ids,
                                block_size=self._block_size,
                                is_store=False,
                                mm_hashes=mm_hashes,
                                folder_abs=folder_abs,
                                radix_chunk_ranges=load_ranges,
                            )
                    else:
                        folder_abs = os.path.join(
                            self._storage_path, match.matched_hash
                        )
                        meta.add_request(
                            req_id=req_id,
                            token_ids=raw_tokens[: match.matched_tokens],
                            block_ids=block_ids,
                            block_size=self._block_size,
                            is_store=False,
                            mm_hashes=mm_hashes,
                            folder_abs=folder_abs,
                        )

            store_prefixes = self._radix_select_store_prefixes(match)
            if store_prefixes:
                logger.info(
                    "[v1_engine] build_connector_meta(radix): req=%s -> STORE prefixes=%d",
                    req_id,
                    len(store_prefixes),
                )
            ranges_by_hash = {h: (idx, start, end) for idx, start, end, h in aligned_ranges}
            for end_idx, hash_hex in store_prefixes:
                if not self._should_emit_store_prefix(req_id, end_idx):
                    continue
                if available_tokens and end_idx > available_tokens:
                    continue
                folder_abs = os.path.join(self._storage_path, hash_hex)
                if self._radix_chunked_storage and aligned_ranges:
                    ranged = ranges_by_hash.get(hash_hex)
                    if ranged is None:
                        continue
                    _, start, end = ranged
                    if available_tokens and end > available_tokens:
                        continue
                    if end <= start:
                        continue
                    meta.add_request(
                        req_id=req_id,
                        token_ids=raw_tokens[:end_idx],
                        block_ids=block_ids,
                        block_size=self._block_size,
                        is_store=True,
                        mm_hashes=mm_hashes,
                        folder_abs=folder_abs,
                        radix_chunk_ranges=[(start, end, hash_hex)],
                    )
                    self._mark_store_prefix_emitted(req_id, end_idx)
                else:
                    meta.add_request(
                        req_id=req_id,
                        token_ids=raw_tokens[:end_idx],
                        block_ids=block_ids,
                        block_size=self._block_size,
                        is_store=True,
                        mm_hashes=mm_hashes,
                        folder_abs=folder_abs,
                    )
                    self._mark_store_prefix_emitted(req_id, end_idx)

        # 已缓存请求（可选）
        cached_reqs = getattr(scheduler_output, "scheduled_cached_reqs", None)
        try:
            req_ids = list(getattr(cached_reqs, "req_ids", []) or [])
            resumed = list(
                getattr(cached_reqs, "resumed_from_preemption", []) or []
            )
            new_block_ids = list(getattr(cached_reqs, "new_block_ids", []) or [])
            num_computed = list(
                getattr(cached_reqs, "num_computed_tokens", []) or []
            )
        except Exception:
            req_ids, resumed, new_block_ids, num_computed = [], [], [], []

        for i, req_id in enumerate(req_ids):
            try:
                nbids = new_block_ids[i] if i < len(new_block_ids) else None
                flat = self._normalize_block_ids(nbids)
                if flat:
                    self._merge_block_ids(req_id, flat)
            except Exception:
                pass
            is_resumed = resumed[i] if i < len(resumed) else False
            if is_resumed and req_id in self._requests_need_load:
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
                nbids = new_block_ids[i] if i < len(new_block_ids) else None
                flat = self._normalize_block_ids(nbids)
                block_ids = self._merge_block_ids(req_id, flat) if flat else self._request_block_ids.get(req_id, [])
                if not block_ids:
                    block_ids = [0]
                mm_hashes = [
                    getattr(f, "identifier", "")
                    for f in (getattr(request, "mm_features", []) or [])
                ]
                meta.add_request(
                    req_id=req_id,
                    token_ids=token_ids,
                    block_ids=block_ids,
                    block_size=self._block_size,
                    is_store=False,
                    mm_hashes=mm_hashes,
                )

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
                available_tokens = max(0, len(block_ids_full) * int(self._block_size))
                # cap by computed tokens if available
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
                if self._v1_meta_batch_probe and available_tokens <= 0:
                    continue
                match = self._radix_match_prefix(raw_tokens_full, mm_hashes_full)
                store_prefixes = self._radix_select_store_prefixes(match)
                if not store_prefixes:
                    continue
                aligned_ranges = self._radix_build_aligned_ranges(match)
                ranges_by_hash = {
                    h: (idx, start, end) for idx, start, end, h in aligned_ranges
                }
                for end_idx, hash_hex in store_prefixes:
                    if not self._should_emit_store_prefix(req_id, end_idx):
                        continue
                    if available_tokens and end_idx > available_tokens:
                        continue
                    folder_abs = os.path.join(self._storage_path, hash_hex)
                    if self._radix_chunked_storage:
                        ranged = ranges_by_hash.get(hash_hex)
                        if ranged is None:
                            continue
                        _, start, end = ranged
                        if available_tokens and end > available_tokens:
                            continue
                        if end <= start:
                            continue
                        meta.add_request(
                            req_id=req_id,
                            token_ids=raw_tokens_full[:end_idx],
                            block_ids=block_ids_full,
                            block_size=self._block_size,
                            is_store=True,
                            mm_hashes=mm_hashes_full,
                            folder_abs=folder_abs,
                            radix_chunk_ranges=[(start, end, hash_hex)],
                        )
                        self._mark_store_prefix_emitted(req_id, end_idx)
                    else:
                        meta.add_request(
                            req_id=req_id,
                            token_ids=raw_tokens_full[:end_idx],
                            block_ids=block_ids_full,
                            block_size=self._block_size,
                            is_store=True,
                            mm_hashes=mm_hashes_full,
                            folder_abs=folder_abs,
                        )
                        self._mark_store_prefix_emitted(req_id, end_idx)

        self._requests_need_load.clear()
        return meta

    def request_finished(
        self,
        request: Any,
        block_ids: list[int],
    ) -> tuple[bool, Optional[dict[str, Any]]]:
        if self.role != KVConnectorRole.WORKER:
            return False, None
        try:
            req_id = self._get_req_id(request)
        except Exception:
            req_id = ""
        if req_id:
            if self._radix_buffered_writes:
                self._flush_buffered_writes(req_id)
            self._requests_need_load.pop(req_id, None)
            self._requests.pop(req_id, None)
            self._request_block_ids.pop(req_id, None)
            self._radix_matches.pop(req_id, None)
        self._finalize_pending_meta()
        return False, None

    # ---------------- helpers ----------------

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
        exists_list: Optional[list[bool]] = None
        if self._v1_meta_batch_probe and len(chunk_hashes) > 1:
            try:
                exists_list = self._v1_meta.hash_exists_batch(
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
                    exists = self._v1_meta.hash_exists(folder_abs)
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

    def _radix_select_store_prefixes(
        self, match: _RadixMatch
    ) -> list[tuple[int, str]]:
        if not match.chunk_ends:
            return []
        if not self._radix_store_intermediate:
            end_idx = match.chunk_ends[-1]
            if self._v1_meta is not None and match.matched_index >= len(match.chunk_ends) - 1:
                return []
            return [(end_idx, match.chunk_hashes[-1])]
        out: list[tuple[int, str]] = []
        for i, (end_idx, h) in enumerate(zip(match.chunk_ends, match.chunk_hashes)):
            is_last = i == len(match.chunk_ends) - 1
            if not is_last and (self._radix_store_every_n > 1):
                if ((i + 1) % self._radix_store_every_n) != 0:
                    continue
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
        """Build aligned slot-mapping ranges per radix chunk.

        Returns list of (chunk_index, start, end, hash_hex) where start/end
        are aligned to block_size and refer to indices in slot_mapping.
        """
        ranges: list[tuple[int, int, int, str]] = []
        prev_aligned = 0
        for i, (end_idx, h) in enumerate(zip(match.chunk_ends, match.chunk_hashes)):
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
        arr = array("I", [(tid & 0xFFFFFFFF) for tid in token_ids])
        if sys.byteorder != "little":
            arr.byteswap()
        return arr.tobytes()

    def _update_pending_meta(
        self, folder_abs: str, num_tokens: int, file_size: int, ok: bool
    ) -> None:
        if self._v1_meta is None:
            return
        with self._pending_meta_lock:
            entry = self._pending_meta.get(folder_abs)
            if entry is None:
                entry = _PendingMeta(
                    num_tokens=int(num_tokens or 0),
                    total_size=0,
                    failed=False,
                )
                self._pending_meta[folder_abs] = entry
            entry.num_tokens = max(entry.num_tokens, int(num_tokens or 0))
            entry.total_size += int(file_size or 0)
            if not ok:
                entry.failed = True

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

        upload_batch_fn = getattr(self._v1_storage, "upload_batch", None)
        results: Optional[list[bool]] = None
        if callable(upload_batch_fn):
            try:
                results = upload_batch_fn(
                    [(rec.rel_path, rec.data) for rec in buffered]
                )
            except Exception:
                results = None
        if results is None or len(results) != len(buffered):
            results = []
            for rec in buffered:
                try:
                    ok = self._v1_storage.upload(rec.rel_path, rec.data)
                except Exception:
                    ok = False
                results.append(ok)

        merged: dict[str, tuple[int, int, bool]] = {}
        for rec, ok in zip(buffered, results):
            if not ok:
                try:
                    os.makedirs(rec.folder_abs, exist_ok=True)
                    filename = os.path.join(
                        rec.folder_abs, os.path.basename(rec.rel_path)
                    )
                    with open(filename, "wb") as f:
                        f.write(rec.data)
                except Exception:
                    pass
            if ok and self._radix_offset_meta and self._v1_meta is not None:
                try:
                    offset_info = self._v1_storage.get_record_info(rec.rel_path)
                except Exception:
                    offset_info = None
                if offset_info is not None:
                    fmt = "raw" if rec.rel_path.endswith(".kvbin") else "safetensors"
                    self._store_offset_meta(
                        rec.rel_path,
                        os.path.splitext(os.path.basename(rec.rel_path))[0],
                        rec.num_tokens,
                        offset_info[0],
                        offset_info[1],
                        fmt,
                    )
            entry = merged.get(rec.folder_abs)
            if entry is None:
                merged[rec.folder_abs] = (rec.num_tokens, len(rec.data), ok)
            else:
                prev_tokens, prev_size, prev_ok = entry
                merged[rec.folder_abs] = (
                    max(prev_tokens, rec.num_tokens),
                    prev_size + len(rec.data),
                    prev_ok and ok,
                )

        for folder_abs, (num_tokens, total_size, ok) in merged.items():
            self._update_pending_meta(folder_abs, num_tokens, total_size, ok)

    def _finalize_pending_meta(self) -> None:
        if self._v1_meta is None:
            with self._pending_meta_lock:
                self._pending_meta.clear()
            return
        with self._pending_meta_lock:
            pending = dict(self._pending_meta)
            self._pending_meta.clear()
        for folder_abs, entry in pending.items():
            if entry.failed:
                continue
            try:
                self._v1_meta.mark_hash_stored(
                    folder_abs,
                    num_tokens=entry.num_tokens,
                    file_size=entry.total_size,
                )
            except Exception:
                continue

    def _load_layer_kv(
        self,
        layer_name: str,
        kv_cache_layer: torch.Tensor,
        req: _ReqMeta,
        folder_abs_override: Optional[str] = None,
        expected_tokens: Optional[int] = None,
    ) -> Optional[torch.Tensor]:
        kv_cache = None
        folder_abs = (
            folder_abs_override
            or req.folder_abs
            or self._generate_foldername_debug(
                req.token_ids, req.mm_hashes, create_folder=False
            )
        )
        folder_rel = os.path.basename(folder_abs)
        rel_candidates = self._get_kv_rel_paths(folder_rel, layer_name)
        logger.info(
            "[v1_engine] load path: layer=%s, folder_abs=%s, rel_path=%s",
            layer_name,
            folder_abs,
            rel_candidates[0][0] if rel_candidates else "",
        )
        if self._v1_storage is not None:
            try:
                for rel_path, fmt in rel_candidates:
                    raw = None
                    if self._radix_offset_meta and self._v1_meta is not None:
                        try:
                            meta = self._v1_meta.get_metadata(rel_path)
                        except Exception:
                            meta = None
                        info = self._decode_offset_meta(meta) if meta is not None else None
                        if info is not None:
                            raw = self._v1_storage.download_by_offset(
                                rel_path, info[0], info[1]
                            )
                            if raw is not None:
                                fmt = info[2]
                    if raw is None:
                        raw = self._v1_storage.download(rel_path)
                    if raw is None:
                        continue
                    kv_cache = self._deserialize_kv(raw, fmt)
                    if kv_cache is not None:
                        break
            except Exception:
                kv_cache = None

        if kv_cache is None:
            for rel_path, fmt in rel_candidates:
                filename = self._generate_filename_debug(
                    layer_name,
                    req.token_ids,
                    req.mm_hashes,
                    folder_abs=folder_abs,
                    ext=self._get_kv_ext(fmt),
                )
                try:
                    with open(filename, "rb") as f:
                        raw = f.read()
                    kv_cache = self._deserialize_kv(raw, fmt)
                except Exception:
                    kv_cache = None
                if kv_cache is not None:
                    break
            if kv_cache is None:
                return None
        return self._finalize_loaded_kv(
            kv_cache,
            kv_cache_layer,
            expected_tokens=expected_tokens,
        )

    def _load_sparse_summary_tensors(
        self,
        summary_rel_path: str,
        req: _ReqMeta,
        folder_abs_override: Optional[str] = None,
    ) -> Optional[dict[str, torch.Tensor]]:
        raw = None
        folder_abs = (
            folder_abs_override
            or req.folder_abs
            or self._generate_foldername_debug(
                req.token_ids, req.mm_hashes, create_folder=False
            )
        )
        if self._v1_storage is not None:
            try:
                raw = self._v1_storage.download(summary_rel_path)
            except Exception:
                raw = None
        if raw is None:
            filename = os.path.join(folder_abs, os.path.basename(summary_rel_path))
            try:
                with open(filename, "rb") as f:
                    raw = f.read()
            except Exception:
                raw = None
        if raw is None:
            return None
        try:
            return safetensors.torch.load(raw)
        except Exception:
            return None

    def _cache_sparse_anchor_plans(
        self, req_id: str, layer_name: str, plans: list[_SparseAnchorPlan]
    ) -> None:
        with self._sparse_anchor_lock:
            if plans:
                self._sparse_anchor_plans[(req_id, layer_name)] = list(plans)
            else:
                self._sparse_anchor_plans.pop((req_id, layer_name), None)

    def _trace_sparse_anchor_plan(
        self, layer_name: str, req: _ReqMeta, plans: list[_SparseAnchorPlan]
    ) -> None:
        if not self._sparse_anchor_trace:
            return
        for plan in plans:
            msg = (
                "[sparse_anchor] req=%s layer=%s rel_path=%s summary=%s total_blocks=%d "
                "selected_blocks=%s token_ranges=%s covered_tokens=%d"
            )
            logger.info(
                msg,
                req.req_id,
                layer_name,
                plan.rel_path,
                plan.summary_rel_path,
                plan.total_blocks,
                plan.selected_blocks,
                plan.token_ranges,
                plan.covered_tokens,
            )
            try:
                sys.stderr.write(
                    (
                        "[sparse_anchor] req=%s layer=%s rel_path=%s summary=%s total_blocks=%d "
                        "selected_blocks=%s token_ranges=%s covered_tokens=%d\n"
                    )
                    % (
                        req.req_id,
                        layer_name,
                        plan.rel_path,
                        plan.summary_rel_path,
                        plan.total_blocks,
                        plan.selected_blocks,
                        plan.token_ranges,
                        plan.covered_tokens,
                    )
                )
            except Exception:
                pass

    def _build_sparse_anchor_plans(
        self, layer_name: str, req: _ReqMeta
    ) -> list[_SparseAnchorPlan]:
        if not self._sparse_anchor_plan_enable or req.is_store:
            return []
        plans: list[_SparseAnchorPlan] = []
        if (
            self._radix_chunked_storage
            and self._radix_enable
            and req.radix_chunk_ranges
        ):
            valid_ranges = [
                (start, end, hash_hex)
                for start, end, hash_hex in req.radix_chunk_ranges
                if end > start
            ]
            for start, end, hash_hex in valid_ranges:
                rel_path = os.path.join(hash_hex, f"{layer_name}.safetensors")
                summary_rel_path = _build_sparse_summary_rel_path(rel_path)
                tensors = self._load_sparse_summary_tensors(
                    summary_rel_path,
                    req,
                    folder_abs_override=os.path.join(self._storage_path, hash_hex),
                )
                selected = _build_sparse_anchor_selection_from_summary_tensors(
                    tensors,
                    top_k=self._sparse_anchor_top_k,
                    follow_blocks=self._sparse_anchor_follow_blocks,
                    recent_blocks=self._sparse_anchor_recent_blocks,
                    prefix_blocks=self._sparse_anchor_prefix_blocks,
                    max_tokens=end - start,
                )
                if selected is None:
                    continue
                token_ranges = [
                    (start + local_start, start + local_end)
                    for local_start, local_end in selected["token_ranges"]
                    if local_end > local_start
                ]
                covered_tokens = sum(r_end - r_start for r_start, r_end in token_ranges)
                plans.append(
                    _SparseAnchorPlan(
                        rel_path=rel_path,
                        summary_rel_path=summary_rel_path,
                        selected_blocks=list(selected["selected_blocks"]),
                        token_ranges=token_ranges,
                        total_blocks=int(selected["total_blocks"]),
                        covered_tokens=int(covered_tokens),
                    )
                )
            return plans
        folder_abs = (
            req.folder_abs
            or self._generate_foldername_debug(
                req.token_ids, req.mm_hashes, create_folder=False
            )
        )
        folder_rel = os.path.basename(folder_abs)
        rel_path = os.path.join(folder_rel, f"{layer_name}.safetensors")
        summary_rel_path = _build_sparse_summary_rel_path(rel_path)
        tensors = self._load_sparse_summary_tensors(summary_rel_path, req)
        selected = _build_sparse_anchor_selection_from_summary_tensors(
            tensors,
            top_k=self._sparse_anchor_top_k,
            follow_blocks=self._sparse_anchor_follow_blocks,
            recent_blocks=self._sparse_anchor_recent_blocks,
            prefix_blocks=self._sparse_anchor_prefix_blocks,
        )
        if selected is None:
            return []
        token_ranges = list(selected["token_ranges"])
        covered_tokens = sum(r_end - r_start for r_start, r_end in token_ranges)
        return [
            _SparseAnchorPlan(
                rel_path=rel_path,
                summary_rel_path=summary_rel_path,
                selected_blocks=list(selected["selected_blocks"]),
                token_ranges=token_ranges,
                total_blocks=int(selected["total_blocks"]),
                covered_tokens=int(covered_tokens),
            )
        ]

    def _build_stage_rel_paths(self, layer_name: str, req: _ReqMeta) -> list[str]:
        include_summary = bool(getattr(self, "_sparse_anchor_plan_enable", False))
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
                paths.append(os.path.join(hash_hex, f"{layer_name}.safetensors"))
                if include_summary:
                    paths.append(
                        _build_sparse_summary_rel_path(
                            os.path.join(hash_hex, f"{layer_name}.safetensors")
                        )
                    )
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
        rel_path = os.path.join(folder_rel, f"{layer_name}.safetensors")
        if not include_summary:
            return [rel_path]
        return [rel_path, _build_sparse_summary_rel_path(rel_path)]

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

    def _finalize_loaded_kv(
        self,
        kv_cache: torch.Tensor,
        kv_cache_layer: torch.Tensor,
        expected_tokens: Optional[int] = None,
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

    def _load_and_inject(
        self,
        layer_name: str,
        kv_cache_layer: torch.Tensor,
        req: _ReqMeta,
        attn_metadata: Any,
        stage_future: Optional[Any] = None,
    ) -> None:
        self._trace_pipeline("load_begin", layer_name, req)
        if stage_future is not None:
            self._trace_pipeline("load_wait_stage_begin", layer_name, req)
            try:
                stage_future.result()
            except Exception:
                # Best-effort staging: load path can still fallback to remote.
                pass
            self._trace_pipeline("load_wait_stage_end", layer_name, req)
        sparse_anchor_plans = self._build_sparse_anchor_plans(layer_name, req)
        self._cache_sparse_anchor_plans(req.req_id, layer_name, sparse_anchor_plans)
        self._trace_sparse_anchor_plan(layer_name, req, sparse_anchor_plans)
        if (
            self._radix_chunked_storage
            and self._radix_enable
            and not req.is_store
            and req.radix_chunk_ranges
        ):
            chunks: list[tuple[int, int, torch.Tensor]] = []
            valid_ranges = [
                (start, end, hash_hex)
                for start, end, hash_hex in req.radix_chunk_ranges
                if end > start
            ]
            loaded_by_range: dict[tuple[int, int, str], torch.Tensor] = {}
            if self._radix_request_batch_io and self._v1_storage is not None:
                rel_paths = [
                    os.path.join(hash_hex, f"{layer_name}.safetensors")
                    for _, _, hash_hex in valid_ranges
                ]
                try:
                    raw_list = self._v1_storage.download_batch(rel_paths)
                except Exception:
                    raw_list = None
                if raw_list is not None and len(raw_list) == len(valid_ranges):
                    for (start, end, hash_hex), raw in zip(valid_ranges, raw_list):
                        if raw is None:
                            continue
                        try:
                            kv_raw = safetensors.torch.load(raw)["kv_cache"]
                        except Exception:
                            continue
                        loaded_by_range[(start, end, hash_hex)] = self._finalize_loaded_kv(
                            kv_raw,
                            kv_cache_layer,
                            expected_tokens=end - start,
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
                        expected_tokens=end - start,
                    )
                if kv_chunk is None:
                    return
                chunks.append((start, end, kv_chunk))
            for start, end, kv_chunk in chunks:
                _inject_kv_into_layer(
                    kv_cache_layer,
                    kv_chunk,
                    req.slot_mapping[start:end],
                    attn_metadata,
                )
            self._trace_pipeline("load_end_chunked", layer_name, req)
            return

        kv_cache = self._load_layer_kv(layer_name, kv_cache_layer, req)
        if kv_cache is None:
            self._trace_pipeline("load_end_miss", layer_name, req)
            return
        _inject_kv_into_layer(
            kv_cache_layer,
            kv_cache,
            req.slot_mapping,
            attn_metadata,
        )
        self._trace_pipeline("load_end", layer_name, req)

    def _save_layer_batched(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: Any,
        reqs: list[_ReqMeta],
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

    def _enqueue_write_tasks(self, tasks: list[_LayerWritePlan]) -> None:
        if not tasks:
            return
        should_schedule = False
        with self._pending_write_lock:
            for task in tasks:
                prev = self._pending_write_plans.get(task.rel_path)
                if prev is None or task.num_tokens >= prev.num_tokens:
                    self._pending_write_plans[task.rel_path] = task
            if (
                self._save_executor is not None
                and not self._pending_write_flush_scheduled
                and self._pending_write_plans
            ):
                self._pending_write_flush_scheduled = True
                should_schedule = True
        if should_schedule:
            try:
                future = self._save_executor.submit(
                    self._flush_pending_write_tasks, True
                )
            except Exception:
                with self._pending_write_lock:
                    self._pending_write_flush_scheduled = False
                raise
            with self._futures_lock:
                self._save_futures.append(future)

    def _flush_pending_write_tasks(self, coalesce: bool = False) -> None:
        while True:
            if coalesce and self._save_coalesce_ms > 0:
                time.sleep(self._save_coalesce_ms / 1000.0)
            with self._pending_write_lock:
                if not self._pending_write_plans:
                    self._pending_write_flush_scheduled = False
                    return
                plans = list(self._pending_write_plans.values())
                self._pending_write_plans.clear()
            merged = self._build_layer_write_tasks_from_plans(plans)
            if merged:
                self._commit_layer_write_tasks(merged)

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

    def _mark_write_progress_committed(self, rel_path: str, num_tokens: int) -> None:
        with self._pending_write_lock:
            prev = self._write_committed_tokens.get(rel_path, 0)
            if num_tokens > prev:
                self._write_committed_tokens[rel_path] = num_tokens
            reserved = self._write_reserved_tokens.get(rel_path, 0)
            if reserved <= num_tokens:
                self._write_reserved_tokens.pop(rel_path, None)

    def _build_layer_write_plan(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: Any,
        req: _ReqMeta,
    ) -> Optional[_LayerWritePlan]:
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
                return None
            folder_abs = os.path.join(self._storage_path, hash_hex)

        folder_rel = os.path.basename(folder_abs)
        rel_path = os.path.join(folder_rel, f"{layer_name}.safetensors")
        try:
            num_tokens = int(req.slot_mapping.numel())
        except Exception:
            num_tokens = 0
        if self._reserve_write_progress(rel_path, num_tokens):
            return None
        return _LayerWritePlan(
            rel_path=rel_path,
            folder_abs=folder_abs,
            num_tokens=num_tokens,
            layer_name=layer_name,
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

    def _build_layer_write_task_from_plan(
        self, plan: _LayerWritePlan
    ) -> Optional[_LayerWriteTask]:
        req = plan.req
        chunk_slot_mapping = req.slot_mapping
        if (
            self._radix_chunked_storage
            and self._radix_enable
            and req.is_store
            and req.radix_chunk_ranges
        ):
            start, end, _hash_hex = req.radix_chunk_ranges[0]
            if end <= start:
                self._release_write_progress(plan.rel_path, plan.num_tokens)
                return None
            chunk_slot_mapping = req.slot_mapping[start:end]
        kv_cache = _extract_kv_from_layer(
            plan.kv_layer,
            chunk_slot_mapping,
            plan.attn_metadata,
        )
        try:
            kv_cache_cpu = kv_cache.detach().cpu()
            data = safetensors.torch.save({"kv_cache": kv_cache_cpu})
        except Exception:
            self._release_write_progress(plan.rel_path, plan.num_tokens)
            return None
        summary_rel_path = None
        summary_data = None
        if getattr(self, "_sparse_block_summary_enable", False):
            try:
                summary_data = _build_sparse_block_summary_payload(
                    kv_cache_cpu,
                    block_size=max(1, int(getattr(self, "_block_size", 16))),
                    summary_dim=max(
                        1, int(getattr(self, "_sparse_block_summary_dim", 256))
                    ),
                )
                if summary_data is not None:
                    summary_rel_path = _build_sparse_summary_rel_path(plan.rel_path)
            except Exception:
                summary_rel_path = None
                summary_data = None
        return _LayerWriteTask(
            rel_path=plan.rel_path,
            folder_abs=plan.folder_abs,
            data=data,
            summary_rel_path=summary_rel_path,
            summary_data=summary_data,
            num_tokens=plan.num_tokens,
            layer_name=plan.layer_name,
            token_ids=req.token_ids,
            mm_hashes=req.mm_hashes,
        )

    def _build_layer_write_tasks_from_plans(
        self, plans: list[_LayerWritePlan]
    ) -> list[_LayerWriteTask]:
        tasks: list[_LayerWriteTask] = []
        for plan in plans:
            task = self._build_layer_write_task_from_plan(plan)
            if task is not None:
                tasks.append(task)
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
                try:
                    self._write_bytes_to_local_path(task.folder_abs, task.rel_path, task.data)
                except Exception:
                    pass
                if task.summary_rel_path and task.summary_data:
                    try:
                        self._write_bytes_to_local_path(
                            task.folder_abs,
                            task.summary_rel_path,
                            task.summary_data,
                        )
                    except Exception:
                        pass
                filename = os.path.join(task.folder_abs, os.path.basename(task.rel_path))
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

        upload_batch_fn = getattr(self._v1_storage, "upload_batch", None)
        results: Optional[list[bool]] = None
        if callable(upload_batch_fn):
            try:
                results = upload_batch_fn([(t.rel_path, t.data) for t in tasks])
            except Exception:
                results = None
        if results is None or len(results) != len(tasks):
            results = []
            for task in tasks:
                try:
                    ok = self._v1_storage.upload(task.rel_path, task.data)
                except Exception:
                    ok = False
                results.append(ok)

        for task, ok in zip(tasks, results):
            self._update_pending_meta(
                task.folder_abs,
                task.num_tokens,
                len(task.data),
                ok,
            )
            if ok:
                self._try_commit_summary_sidecar(task)
                self._mark_write_progress_committed(task.rel_path, task.num_tokens)
                continue
            self._release_write_progress(task.rel_path, task.num_tokens)
            try:
                self._write_bytes_to_local_path(task.folder_abs, task.rel_path, task.data)
                if task.summary_rel_path and task.summary_data:
                    self._write_bytes_to_local_path(
                        task.folder_abs,
                        task.summary_rel_path,
                        task.summary_data,
                    )
                self._mark_write_progress_committed(task.rel_path, task.num_tokens)
            except Exception:
                pass

    def _try_commit_summary_sidecar(self, task: _LayerWriteTask) -> None:
        if (
            self._v1_storage is None
            or not task.summary_rel_path
            or not task.summary_data
        ):
            return
        try:
            ok = bool(self._v1_storage.upload(task.summary_rel_path, task.summary_data))
        except Exception:
            ok = False
        if ok:
            return
        try:
            self._write_bytes_to_local_path(
                task.folder_abs,
                task.summary_rel_path,
                task.summary_data,
            )
        except Exception:
            logger.warning(
                "[v1_engine] sparse summary write failed: rel_path=%s",
                task.summary_rel_path,
            )

    def _write_bytes_to_local_path(self, folder_abs: str, rel_path: str, data: bytes) -> None:
        filename = os.path.join(folder_abs, os.path.basename(rel_path))
        os.makedirs(os.path.dirname(filename), exist_ok=True)
        with open(filename, "wb") as f:
            f.write(data)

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
        chunk_slot_mapping = req.slot_mapping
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
            chunk_slot_mapping = req.slot_mapping[start:end]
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
        try:
            num_tokens = int(req.slot_mapping.numel())
        except Exception:
            num_tokens = 0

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
                    if self._radix_offset_meta and self._v1_meta is not None:
                        try:
                            offset_info = self._v1_storage.upload_with_info(
                                rel_path, data
                            )
                        except Exception:
                            offset_info = None
                    if offset_info is not None:
                        ok = True
                        self._store_offset_meta(
                            rel_path,
                            layer_name,
                            num_tokens,
                            offset_info[0],
                            offset_info[1],
                            fmt,
                        )
                    else:
                        ok = self._v1_storage.upload(rel_path, data)
                except Exception:
                    ok = False
                prof_upload_end = time.perf_counter() if self._radix_profile else 0.0
                file_size = len(data) if data is not None else 0
                self._update_pending_meta(folder_abs, num_tokens, file_size, ok)

                if not ok:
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
                    f.write(data)
            except Exception:
                pass
            prof_upload_end = time.perf_counter() if self._radix_profile else 0.0
            file_size = 0
            try:
                file_size = int(os.path.getsize(filename))
            except Exception:
                file_size = 0
            self._update_pending_meta(folder_abs, num_tokens, file_size, True)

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
                    if not fn.endswith(".safetensors"):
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
            if not cpu.is_contiguous():
                cpu = cpu.contiguous()
            shape = tuple(int(s) for s in cpu.shape)
            ndims = len(shape)
            if ndims > 255:
                return None
            header = self._RAW_HEADER.pack(
                self._RAW_MAGIC, self._RAW_VERSION, dtype_code, ndims
            )
            if ndims:
                header += struct.pack("<" + "I" * ndims, *shape)
            byte_view = cpu.view(torch.uint8)
            data = byte_view.numpy().tobytes()
            return header + data
        except Exception:
            return None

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
    shape = dst_kv_cache_layer.shape
    try:
        from vllm.v1.attention.backends.mla.common import (  # type: ignore
            MLACommonMetadata as _MLA,
        )
    except Exception:  # pragma: no cover
        _MLA = object  # type: ignore

    if isinstance(attn_metadata, _MLA):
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
    try:
        from vllm.v1.attention.backends.mla.common import (  # type: ignore
            MLACommonMetadata as _MLA,
        )
    except Exception:  # pragma: no cover
        _MLA = object  # type: ignore

    if isinstance(attn_metadata, _MLA):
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


def _build_sparse_summary_rel_path(rel_path: str) -> str:
    root, ext = os.path.splitext(rel_path)
    if ext:
        return f"{root}.summary{ext}"
    return f"{rel_path}.summary"


def _select_sparse_summary_source(kv_cache: torch.Tensor) -> torch.Tensor:
    if kv_cache.dim() >= 2 and int(kv_cache.shape[0]) == 2:
        return kv_cache[0]
    return kv_cache


def _compress_sparse_block_summary(
    block_summary: torch.Tensor, summary_dim: int
) -> torch.Tensor:
    if block_summary.numel() == 0:
        return block_summary.reshape(block_summary.shape[0], 0)
    feature_dim = int(block_summary.shape[-1])
    target_dim = min(max(1, int(summary_dim)), feature_dim)
    if target_dim == feature_dim:
        return block_summary
    pooled = F.adaptive_avg_pool1d(
        block_summary.unsqueeze(1),
        target_dim,
    )
    return pooled.squeeze(1)


def _build_sparse_block_summary_tensors(
    kv_cache: torch.Tensor,
    block_size: int,
    summary_dim: int,
) -> Optional[dict[str, torch.Tensor]]:
    if block_size <= 0:
        return None
    source = _select_sparse_summary_source(kv_cache)
    if source.numel() == 0:
        return None
    if source.dim() == 0:
        return None
    token_count = int(source.shape[0])
    if token_count <= 0:
        return None
    source_2d = source.reshape(token_count, -1).to(dtype=torch.float32)
    num_blocks = (token_count + block_size - 1) // block_size
    if num_blocks <= 0:
        return None
    summaries: list[torch.Tensor] = []
    starts: list[int] = []
    lengths: list[int] = []
    for block_idx in range(num_blocks):
        start = block_idx * block_size
        end = min(token_count, start + block_size)
        if end <= start:
            continue
        block = source_2d[start:end, :]
        summaries.append(block.mean(dim=0))
        starts.append(start)
        lengths.append(end - start)
    if not summaries:
        return None
    block_summary = torch.stack(summaries, dim=0)
    block_summary = _compress_sparse_block_summary(block_summary, summary_dim).to(
        dtype=torch.float16
    )
    return {
        "block_summary": block_summary.contiguous(),
        "block_starts": torch.tensor(starts, dtype=torch.int32),
        "block_lengths": torch.tensor(lengths, dtype=torch.int32),
        "token_count": torch.tensor([token_count], dtype=torch.int32),
        "block_size": torch.tensor([int(block_size)], dtype=torch.int32),
    }


def _build_sparse_block_summary_payload(
    kv_cache: torch.Tensor,
    block_size: int,
    summary_dim: int,
) -> Optional[bytes]:
    tensors = _build_sparse_block_summary_tensors(
        kv_cache,
        block_size=block_size,
        summary_dim=summary_dim,
    )
    if tensors is None:
        return None
    return safetensors.torch.save(tensors)


def _merge_sparse_token_ranges(
    ranges: list[tuple[int, int]]
) -> list[tuple[int, int]]:
    if not ranges:
        return []
    merged: list[tuple[int, int]] = []
    for start, end in sorted(ranges):
        if end <= start:
            continue
        if not merged or start > merged[-1][1]:
            merged.append((start, end))
            continue
        prev_start, prev_end = merged[-1]
        merged[-1] = (prev_start, max(prev_end, end))
    return merged


def _build_sparse_anchor_selection_from_summary_tensors(
    tensors: Optional[dict[str, torch.Tensor]],
    top_k: int,
    follow_blocks: int,
    recent_blocks: int,
    prefix_blocks: int,
    max_tokens: Optional[int] = None,
) -> Optional[dict[str, Any]]:
    if not tensors:
        return None
    block_summary = tensors.get("block_summary")
    block_starts = tensors.get("block_starts")
    block_lengths = tensors.get("block_lengths")
    if block_summary is None or block_starts is None or block_lengths is None:
        return None
    try:
        total_blocks = min(
            int(block_summary.shape[0]),
            int(block_starts.shape[0]),
            int(block_lengths.shape[0]),
        )
    except Exception:
        return None
    if total_blocks <= 0:
        return None
    starts: list[int] = []
    lengths: list[int] = []
    for idx in range(total_blocks):
        try:
            start = int(block_starts[idx].item())
            length = int(block_lengths[idx].item())
        except Exception:
            return None
        if max_tokens is not None and start >= int(max_tokens):
            break
        if length <= 0:
            continue
        if max_tokens is not None:
            length = min(length, max(0, int(max_tokens) - start))
        if length <= 0:
            continue
        starts.append(start)
        lengths.append(length)
    total_blocks = min(total_blocks, len(starts))
    if total_blocks <= 0:
        return None
    summary_2d = block_summary[:total_blocks].reshape(total_blocks, -1).to(dtype=torch.float32)
    recent_keep = min(max(0, int(recent_blocks)), total_blocks)
    prefix_keep = min(max(0, int(prefix_blocks)), total_blocks)
    if recent_keep > 0:
        query = summary_2d[-recent_keep:, :].mean(dim=0, keepdim=True)
    else:
        query = summary_2d[-1:, :]
    query = F.normalize(query, dim=1, eps=1e-6)
    summary_norm = F.normalize(summary_2d, dim=1, eps=1e-6)
    scores = torch.matmul(summary_norm, query.transpose(0, 1)).reshape(-1)
    locked = set(range(prefix_keep))
    if recent_keep > 0:
        locked.update(range(total_blocks - recent_keep, total_blocks))
    selected: set[int] = set(locked)
    if top_k > 0:
        candidates = [idx for idx in range(total_blocks) if idx not in locked]
        ordered = sorted(
            candidates,
            key=lambda idx: (-float(scores[idx].item()), idx),
        )
        for idx in ordered[: int(top_k)]:
            selected.add(idx)
    base_selected = sorted(selected)
    for idx in base_selected:
        for offset in range(1, max(0, int(follow_blocks)) + 1):
            next_idx = idx + offset
            if next_idx < total_blocks:
                selected.add(next_idx)
    selected_blocks = sorted(selected)
    token_ranges = _merge_sparse_token_ranges(
        [
            (starts[idx], starts[idx] + lengths[idx])
            for idx in selected_blocks
            if idx < total_blocks
        ]
    )
    covered_tokens = sum(end - start for start, end in token_ranges)
    return {
        "selected_blocks": selected_blocks,
        "token_ranges": token_ranges,
        "total_blocks": total_blocks,
        "covered_tokens": covered_tokens,
    }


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
    _CORE_SINGLETON = None

