from __future__ import annotations
"""
带偏移跟踪的 RadixTree 元数据管理。

提供面向 append 存储的增强元数据管理与分块偏移追踪。
"""

import logging
import time
import struct
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from threading import Lock

from ..etcd import KVMetadataManager

logger = logging.getLogger("RadixAppendMetadata")


@dataclass
class ChunkOffsetInfo:
    """append 存储的分块偏移信息"""
    file_path: str                    # 文件路径
    chunk_index: int                  # 文件内 chunk 序号
    start_offset: int                # 文件起始偏移
    end_offset: int                  # 文件结束偏移
    data_size: int                   # 数据字节数
    token_count: int                 # token 数量
    md5_hash: str                    # MD5 哈希
    timestamp: int                   # 创建时间戳
    file_size: int = 0              # 文件总大小
    chunk_count: int = 0            # 文件总分块数


class RadixAppendMetadataManager:
    """
    Radix append 存储的增强元数据管理器

    追踪分块偏移
    """

    def __init__(self, etcd_manager: KVMetadataManager, prefix: str = "/kvmeta_v1/radix"):
        self.etcd_manager = etcd_manager
        self.prefix = prefix.rstrip('/')
        self.local_cache: Dict[str, List[ChunkOffsetInfo]] = {}
        self.cache_lock = Lock()
        self._cache_ttl = 300  # 缓存 TTL：5 分钟

    def _get_cache_key(self, hash_hex: str, layer_name: str) -> str:
        """生成 hash+layer 的缓存 key"""
        return f"{hash_hex}:{layer_name}"

    def _is_cache_valid(self, cache_entry: List[ChunkOffsetInfo]) -> bool:
        """检查缓存条目是否仍有效"""
        if not cache_entry:
            return False
        # 检查最旧条目是否仍在 TTL 内
        oldest_timestamp = min(chunk.timestamp for chunk in cache_entry)
        return (time.time() * 1000 - oldest_timestamp) < self._cache_ttl * 1000

    def get_chunk_offsets(self, hash_hex: str, layer_name: str) -> Optional[List[ChunkOffsetInfo]]:
        """获取指定文件的分块偏移信息"""
        cache_key = self._get_cache_key(hash_hex, layer_name)

        # 先查本地缓存
        with self.cache_lock:
            cached = self.local_cache.get(cache_key)
            if cached and self._is_cache_valid(cached):
                logger.debug(f"Cache hit for {cache_key}")
                return cached

        # 从 ETCD 加载
        try:
            etcd_key = f"{self.prefix}/{cache_key}/offsets"
            data = self.etcd_manager.get(etcd_key)

            if data:
                chunks = self._parse_chunk_data(data)
                with self.cache_lock:
                    self.local_cache[cache_key] = chunks
                logger.debug(f"Loaded {len(chunks)} chunks from ETCD for {cache_key}")
                return chunks
            else:
                # 文件存在但还没有 chunks
                file_key = f"{self.prefix}/{cache_key}/file_info"
                file_data = self.etcd_manager.get(file_key)
                if file_data:
                    logger.debug(f"File exists but no chunks yet: {cache_key}")
                    return []

        except Exception as e:
            logger.error(f"Failed to get chunk offsets for {cache_key}: {e}")

        return None

    def update_chunk_offset(self, hash_hex: str, layer_name: str, chunk_info: ChunkOffsetInfo):
        """更新分块偏移信息"""
        cache_key = self._get_cache_key(hash_hex, layer_name)

        try:
            # 更新本地缓存
            with self.cache_lock:
                if cache_key not in self.local_cache:
                    self.local_cache[cache_key] = []

                # 查找并更新已有 chunk 或追加新 chunk
                found = False
                for i, existing in enumerate(self.local_cache[cache_key]):
                    if existing.chunk_index == chunk_info.chunk_index:
                        self.local_cache[cache_key][i] = chunk_info
                        found = True
                        break

                if not found:
                    self.local_cache[cache_key].append(chunk_info)

            # 写入 ETCD
            etcd_key = f"{self.prefix}/{cache_key}/offsets"
            chunk_data = self._serialize_chunk_info(chunk_info)

            # 读取已有数据或创建新记录
            existing_data = self.etcd_manager.get(etcd_key) or ""
            if existing_data:
                # 追加新 chunk 记录（格式: index|size|offset|hash|tokens|timestamp）
                existing_data += f"\n{chunk_info.chunk_index}|{chunk_info.data_size}|{chunk_info.start_offset}|{chunk_info.md5_hash}|{chunk_info.token_count}|{chunk_info.timestamp}"
            else:
                existing_data = f"{chunk_info.chunk_index}|{chunk_info.data_size}|{chunk_info.start_offset}|{chunk_info.md5_hash}|{chunk_info.token_count}|{chunk_info.timestamp}"

            self.etcd_manager.put(etcd_key, existing_data)
            logger.debug(f"Updated chunk offset for {cache_key}, chunk {chunk_info.chunk_index}")

        except Exception as e:
            logger.error(f"Failed to update chunk offset: {e}")

    def find_longest_prefix_match(self, token_ids: List[int], mm_hashes: List[str],
                                layer_name: str) -> Tuple[int, str, Optional[List[int]]]:
        """
        查找最长前缀匹配，并返回剩余部分对应的 chunk 偏移。

        返回:
            (matched_tokens, matched_hash, remaining_chunk_offsets)
        """
        # 构建 chunk 链
        chunk_ends, chunk_hashes = self._build_chunk_chain(token_ids, mm_hashes)

        # 寻找最长匹配前缀
        matched_tokens = 0
        matched_hash = None
        remaining_offsets = []

        for i, (end_idx, h) in enumerate(zip(chunk_ends, chunk_hashes)):
            # 检查 chunk 是否存在
            offsets = self.get_chunk_offsets(h, layer_name)
            if offsets and i < len(offsets):
                # chunk 存在，继续匹配
                matched_tokens = end_idx
                matched_hash = h

                # 收集后续片段的剩余 chunk 偏移
                remaining_offsets = offsets[i+1:] if i+1 < len(offsets) else []
            else:
                # chunk 不存在，停止匹配
                break

        return matched_tokens, matched_hash, remaining_offsets

    def get_specific_chunks(self, hash_hex: str, layer_name: str,
                          chunk_indices: List[int]) -> List[ChunkOffsetInfo]:
        """按索引获取指定 chunks"""
        all_chunks = self.get_chunk_offsets(hash_hex, layer_name)
        if not all_chunks:
            return []

        # 按请求索引过滤
        result = []
        for idx in chunk_indices:
            if idx < len(all_chunks):
                result.append(all_chunks[idx])

        return result

    def _build_chunk_chain(self, token_ids: List[int], mm_hashes: List[str]) -> Tuple[List[int], List[str]]:
        """使用 radix 逻辑构建 chunk 链（简化版）"""
        # 这里应使用 v1_engine 的原始逻辑
        # 暂时用简单分块
        chunk_size = 128  # token
        chunk_ends = []
        chunk_hashes = []

        cursor = 0
        while cursor < len(token_ids):
            end = min(cursor + chunk_size, len(token_ids))
            chunk_ends.append(end)

            # 生成简易 hash
            chunk_tokens = token_ids[cursor:end]
            chunk_hash = self._simple_hash(chunk_tokens, mm_hashes)
            chunk_hashes.append(chunk_hash)

            cursor = end

        return chunk_ends, chunk_hashes

    def _simple_hash(self, token_ids: List[int], mm_hashes: List[str]) -> str:
        """为 chunk 生成简易 hash"""
        import hashlib
        hasher = hashlib.md5()

        # 追加 token 序列
        for tid in token_ids:
            hasher.update(struct.pack('<I', tid))

        # 追加多模态 hash（如果有）
        if mm_hashes:
            hasher.update('|'.join(mm_hashes).encode())

        return hasher.hexdigest()

    def _parse_chunk_data(self, data: str) -> List[ChunkOffsetInfo]:
        """解析 ETCD 中的 chunk 数据"""
        chunks = []

        if not data:
            return chunks

        for line in data.split('\n'):
            if not line.strip():
                continue

            parts = line.split('|')
            if len(parts) >= 6:
                try:
                    chunk_info = ChunkOffsetInfo(
                        file_path="",  # 由调用方填充
                        chunk_index=int(parts[0]),
                        data_size=int(parts[1]),
                        start_offset=int(parts[2]),
                        end_offset=int(parts[2]) + int(parts[1]),  # 计算结束偏移
                        md5_hash=parts[3],
                        token_count=int(parts[4]),
                        timestamp=int(parts[5])
                    )
                    chunks.append(chunk_info)
                except (ValueError, IndexError) as e:
                    logger.warning(f"Failed to parse chunk data: {line}, error: {e}")
                    continue

        # 按 chunk_index 排序
        chunks.sort(key=lambda x: x.chunk_index)
        return chunks

    def _serialize_chunk_info(self, chunk_info: ChunkOffsetInfo) -> str:
        """序列化 chunk 信息用于 ETCD 存储"""
        return f"{chunk_info.chunk_index}|{chunk_info.data_size}|{chunk_info.start_offset}|{chunk_info.md5_hash}|{chunk_info.token_count}|{chunk_info.timestamp}"

    def register_file_info(self, hash_hex: str, layer_name: str, file_path: str):
        """注册文件信息"""
        cache_key = self._get_cache_key(hash_hex, layer_name)
        etcd_key = f"{self.prefix}/{cache_key}/file_info"

        file_info = {
            'file_path': file_path,
            'registered_at': int(time.time() * 1000),
            'format': 'append'
        }

        try:
            self.etcd_manager.put(etcd_key, str(file_info))
            logger.debug(f"Registered file info for {cache_key}")
        except Exception as e:
            logger.error(f"Failed to register file info: {e}")

    def cleanup_expired_cache(self):
        """清理过期缓存条目"""
        current_time = time.time() * 1000

        with self.cache_lock:
            expired_keys = []
            for key, chunks in self.local_cache.items():
                if not self._is_cache_valid(chunks):
                    expired_keys.append(key)

            for key in expired_keys:
                del self.local_cache[key]
                logger.debug(f"Cleaned up expired cache: {key}")

        logger.info(f"Cache cleanup completed: {len(expired_keys)} entries removed")


