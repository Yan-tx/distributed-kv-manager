import struct
import time
import threading
import os
import json
import logging
from dataclasses import dataclass
from typing import List, Optional, Dict
from concurrent.futures import ThreadPoolExecutor, as_completed

try:
    import etcd3  # type: ignore
    from etcd3 import Etcd3Client  # type: ignore
except Exception:
    etcd3 = None  # type: ignore[assignment]
    Etcd3Client = object  # type: ignore[misc,assignment]
try:
    from distributed_kv_manager.metadata.mock_etcd import MockEtcd3Client
except Exception:
    MockEtcd3Client = None


# 元数据头部常量
METADATA_HEADER = b"KVMD"
METADATA_VERSION = 1
HEADER_SIZE = 8  # METADATA_HEADER (4 bytes) + METADATA_VERSION (4 bytes)
METADATA_SIZE = 320  # KVMetadata 序列化后的大小
logger = logging.getLogger(__name__)


@dataclass
class KVMetadata:
    """KV 元数据结构，定长二进制布局。"""

    session_id: bytes       # 16B
    layer_id: int           # 4B
    token_idx: str          # 例如 "0-1024"，存为 16B
    file_path: str          # 128B
    file_size: int          # 8B
    create_time: int        # 8B (epoch)
    last_access: int        # 8B
    expire_time: int        # 8B (秒，0 表示永不过期)
    replica_locations: List[bytes]  # 3 * 16B = 48B
    status: int             # 1B
    schema_version: int     # 2B
    ext_flags: int          # 4B
    ext_data: bytes         # 64B
    ext_data_len: int       # 4B
    reserved: bytes = b"\x00" * 1  # 1B 保留位（对齐用）

    def pack(self) -> bytes:
        """序列化为固定 320 字节。"""
        return struct.pack(
            "<16sI16s128sQQQQ48sBHI64sI1s",
            self.session_id.ljust(16, b"\x00"),
            self.layer_id,
            self.token_idx.encode("utf-8").ljust(16, b"\x00"),
            self.file_path.encode("utf-8").ljust(128, b"\x00"),
            self.file_size,
            self.create_time,
            self.last_access,
            self.expire_time,
            b"".join(self.replica_locations).ljust(48, b"\x00"),
            self.status,
            self.schema_version,
            self.ext_flags,
            self.ext_data.ljust(64, b"\x00"),
            self.ext_data_len,
            self.reserved,
        )

    @staticmethod
    def unpack(data: bytes) -> "KVMetadata":
        fields = struct.unpack("<16sI16s128sQQQQ48sBHI64sI1s", data)
        return KVMetadata(
            session_id=fields[0].rstrip(b"\x00"),
            layer_id=fields[1],
            token_idx=fields[2].decode("utf-8").rstrip("\x00"),
            file_path=fields[3].decode("utf-8").rstrip("\x00"),
            file_size=fields[4],
            create_time=fields[5],
            last_access=fields[6],
            expire_time=fields[7],
            replica_locations=[fields[8][i:i + 16] for i in range(0, 48, 16)],
            status=fields[9],
            schema_version=fields[10],
            ext_flags=fields[11],
            ext_data=fields[12].rstrip(b"\x00"),
            ext_data_len=fields[13],
            reserved=fields[14],
        )

    def to_dict(self) -> Dict:
        """元数据转为普通 dict，方便 JSON 持久化。"""
        return {
            "session_id": self.session_id.hex(),
            "layer_id": self.layer_id,
            "token_idx": self.token_idx,
            "file_path": self.file_path,
            "file_size": self.file_size,
            "create_time": self.create_time,
            "last_access": self.last_access,
            "expire_time": self.expire_time,
            "replica_locations": [loc.hex() for loc in self.replica_locations],
            "status": self.status,
            "schema_version": self.schema_version,
            "ext_flags": self.ext_flags,
            "ext_data": self.ext_data.hex(),
            "ext_data_len": self.ext_data_len,
        }

    @staticmethod
    def from_dict(data: Dict) -> "KVMetadata":
        """从 dict 还原元数据。"""
        return KVMetadata(
            session_id=bytes.fromhex(data["session_id"]),
            layer_id=data["layer_id"],
            token_idx=data["token_idx"],
            file_path=data["file_path"],
            file_size=data["file_size"],
            create_time=data["create_time"],
            last_access=data["last_access"],
            expire_time=data.get("expire_time", 0),
            replica_locations=[
                bytes.fromhex(loc) for loc in data["replica_locations"]
            ],
            status=data["status"],
            schema_version=data["schema_version"],
            ext_flags=data["ext_flags"],
            ext_data=bytes.fromhex(data["ext_data"]),
            ext_data_len=data["ext_data_len"],
        )

    def pack_with_embedding(self) -> bytes:
        """带文件头的嵌入格式，用于嵌入到 kv_*.pt 等文件中。"""
        header = struct.pack("<4sI", METADATA_HEADER, METADATA_VERSION)
        metadata_bytes = self.pack()
        return header + metadata_bytes

    @staticmethod
    def unpack_from_file(data: bytes) -> Optional["KVMetadata"]:
        """从文件数据中解析嵌入的元数据。"""
        if len(data) < HEADER_SIZE:
            return None

        header, version = struct.unpack("<4sI", data[:HEADER_SIZE])
        if header != METADATA_HEADER or version != METADATA_VERSION:
            return None

        if len(data) < HEADER_SIZE + METADATA_SIZE:
            return None

        return KVMetadata.unpack(data[HEADER_SIZE:HEADER_SIZE + METADATA_SIZE])

    def is_expired(self) -> bool:
        """检查当前元数据是否已过期。"""
        # expire_time 为 0 表示永不过期
        if self.expire_time == 0:
            return False

        current_time = int(time.time())
        return (current_time - self.last_access) >= self.expire_time


class EtcdConnectionPool:
    """简单的 etcd 连接池，负责端点探活和重连。"""

    def __init__(self, endpoints: list[str]):
        self.endpoints = endpoints
        self.clients: Dict[str, Optional[Etcd3Client]] = {}
        self.lock = threading.RLock()
        self.reuse_single_endpoint = False
        self._needs_probe = False
        self._init_connections()

    def _init_connections(self) -> None:
        """初始化所有 etcd 连接。"""
        if etcd3 is None:
            if MockEtcd3Client is not None:
                mock_client = MockEtcd3Client()
                self.clients["mock"] = mock_client
                logger.debug(
                    "[EtcdConnectionPool] Using MockEtcd3Client fallback (no etcd3)"
                )
                return
            raise RuntimeError("etcd3 module not available and no mock client!")
        for ep in self.endpoints:
            try:
                host, port = ep.split(":")
                client = etcd3.client(host=host, port=int(port))  # type: ignore[attr-defined]
                client.status()
                self.clients[ep] = client
                logger.debug("[EtcdConnectionPool] Connected to etcd %s", ep)
            except Exception as e:
                logger.debug("[EtcdConnectionPool] Failed to connect %s: %s", ep, e)
                self.clients[ep] = None

        if not any(self.clients.values()):
            # fall back to in-process mock etcd to avoid startup failure
            if MockEtcd3Client is not None:
                mock_client = MockEtcd3Client()
                self.clients["mock"] = mock_client
                logger.debug("[EtcdConnectionPool] Using MockEtcd3Client fallback")
            else:
                raise RuntimeError("No available etcd endpoints!")

    def _can_reuse(self, endpoint, client):
        return (self.reuse_single_endpoint and len(self.endpoints) == 1
                and self.endpoints[0] == endpoint and client is not None
                and not self._needs_probe and len(self.clients) == 1
                and not (MockEtcd3Client is not None and isinstance(client, MockEtcd3Client)))

    def report_failure(self, client) -> None:
        # The failed write may already be committed. Never replay it here.
        if self.reuse_single_endpoint:
            with self.lock:
                if len(self.endpoints) == 1 and self.clients.get(self.endpoints[0]) is client:
                    self._needs_probe = True

    def _usable(self, endpoint, client, transaction) -> bool:
        if not client:
            return False
        if transaction and self._can_reuse(endpoint, client):
            return True
        if not self._check_connection(client):
            return False
        if self.reuse_single_endpoint and len(self.endpoints) == 1 and endpoint == self.endpoints[0]:
            self._needs_probe = False
        return True

    def get_connection(self, preferred_endpoint: Optional[str] = None, *, transaction: bool = False) -> Etcd3Client:
        """返回一个可用的 etcd 连接。"""
        with self.lock:
            # 1) 优先使用指定端点
            if preferred_endpoint and preferred_endpoint in self.clients:
                client = self.clients[preferred_endpoint]
                if client and self._check_connection(client):
                    return client

            # 2) 选择任意一个可用端点
            for endpoint, client in self.clients.items():
                if self._usable(endpoint, client, transaction):
                    return client

            # 3) 尝试重连所有端点
            self._reconnect_all()
            for endpoint, client in self.clients.items():
                if self._usable(endpoint, client, transaction):
                    return client

            raise RuntimeError("No available etcd connections!")

    def get_all_connections(self) -> list[Etcd3Client]:
        """返回所有可用的 etcd 连接。"""
        with self.lock:
            available_clients: list[Etcd3Client] = []
            for client in self.clients.values():
                if client and self._check_connection(client):
                    available_clients.append(client)
            return available_clients

    def _check_connection(self, client: Etcd3Client) -> bool:
        """简单探活。"""
        try:
            client.status()
            return True
        except Exception:
            return False

    def _reconnect_all(self) -> None:
        """重连所有当前不可用的端点。"""
        for endpoint in self.clients:
            if not self._check_connection(self.clients[endpoint]):
                try:
                    if etcd3 is None:
                        # 保守处理：若无 etcd3，使用 mock
                        self.clients[endpoint] = MockEtcd3Client() if MockEtcd3Client is not None else None
                        logger.debug(
                            "[EtcdConnectionPool] Reconnected (mock) to %s", endpoint
                        )
                    else:
                        host, port = endpoint.split(":")
                        client = etcd3.client(host=host, port=int(port))  # type: ignore[attr-defined]
                        client.status()
                        self.clients[endpoint] = client
                        logger.debug(
                            "[EtcdConnectionPool] Reconnected to etcd %s", endpoint
                        )
                except Exception as e:
                    logger.debug(
                        "[EtcdConnectionPool] Failed to reconnect %s: %s",
                        endpoint,
                        e,
                    )
                    self.clients[endpoint] = None


class KVMetadataManager:
    """基于 etcd 的 KVMetadata 管理器，带简单 failover。"""

    def __init__(
        self,
        endpoints: list[str],
        prefix: str = "/kvmeta",
        max_workers: int = 5,
    ) -> None:
        """
        endpoints: ["ip1:2379", "ip2:2379", "ip3:2379"]
        使用连接池管理多个 etcd 节点，并提供简单的 failover。
        """
        self.endpoints = endpoints
        self.prefix = prefix
        self.connection_pool = EtcdConnectionPool(endpoints)
        self.max_workers = max_workers
        self.thread_pool = ThreadPoolExecutor(max_workers=max_workers)
        self.batch_reads = False

    def _execute_with_failover(self, operation, *args, **kwargs):
        """在可用的 etcd 端点上执行操作，失败自动切换。"""
        last_exception: Optional[Exception] = None

        for client in self.connection_pool.get_all_connections():
            try:
                return operation(client, *args, **kwargs)
            except Exception as e:
                last_exception = e
                logger.debug(
                    "Operation failed on %s: %s", getattr(client, "_url", "?"), e
                )
                continue

        raise last_exception or RuntimeError("Operation failed on all etcd nodes")

    def put_metadata(self, key: str, meta: KVMetadata, replicate: bool = True) -> None:
        """存储元数据，可选是否对所有节点进行复制。"""
        clean_key = key.lstrip("/")

        if not replicate:
            # 单节点写入
            def _put(client: Etcd3Client) -> None:
                full_key = f"{self.prefix}/{clean_key}"
                logger.debug("写入元数据: %s", full_key)
                client.put(full_key, meta.pack())

            self._execute_with_failover(_put)
        else:
            # 多节点并行写入
            self._replicate_operation("put", clean_key, meta)

    def get_metadata_by_full_key(self, full_key: str) -> Optional[KVMetadata]:
        """通过完整 etcd key 获取元数据。"""

        def _get(client: Etcd3Client):
            logger.debug("尝试获取元数据，完整键: %s", full_key)
            value, _ = client.get(full_key)
            return value

        value = self._execute_with_failover(_get)
        if value is None:
            return None
        return KVMetadata.unpack(value)

    def get_metadata(self, key: str) -> Optional[KVMetadata]:
        """按逻辑 key 获取元数据。"""

        def _get(client: Etcd3Client):
            clean_key = key.lstrip("/")
            full_key = f"{self.prefix}/{clean_key}"
            logger.debug("尝试获取元数据，键: %s", full_key)
            value, _ = client.get(full_key)
            return value

        value = self._execute_with_failover(_get)
        if value is None:
            return None
        return KVMetadata.unpack(value)

    def _transaction_client(self):
        if getattr(self.connection_pool, "reuse_single_endpoint", False) is True:
            return self.connection_pool.get_connection(transaction=True)
        return self.connection_pool.get_connection()

    def _transaction(self, client, operations):
        try:
            ok, rows = client.transaction(compare=[], success=operations, failure=[])
            if not ok:
                raise RuntimeError("etcd rejected metadata transaction")
            return rows
        except Exception:
            if getattr(self.connection_pool, "reuse_single_endpoint", False) is True:
                self.connection_pool.report_failure(client)
            raise

    def _read_transaction(self, full_keys: list[str]) -> Optional[list[Optional[bytes]]]:
        """Use bounded exact-key reads on one endpoint, preserving order and misses."""
        if not self.batch_reads or len(self.endpoints) > 1 or len(full_keys) < 2:
            return None
        values = []
        try:
            client = self._transaction_client()
            for start in range(0, len(full_keys), 32):
                keys = full_keys[start:start + 32]
                if not self.endpoints:
                    values.extend(client.get_many(keys))
                    continue
                rows = self._transaction(client, [client.transactions.get(k) for k in keys])
                if len(rows) != len(keys):
                    return None
                for key, row in zip(keys, rows):
                    if not row:
                        values.append(None)
                    elif len(row) == 1 and row[0][1].key == key.encode():
                        values.append(row[0][0])
                    else:
                        return None
            return values
        except Exception:
            # Clients without transaction support and large responses retain
            # the existing per-key read and failover behavior.
            return None

    def get_metadata_batch(self, keys: list[str]) -> list[Optional[KVMetadata]]:
        """按逻辑 key 批量获取元数据，返回顺序与输入一致。"""
        if not keys:
            return []

        clean_keys = [str(key).lstrip("/") for key in keys]
        full_keys = [f"{self.prefix}/{key}" for key in clean_keys]

        def _decode(value: Optional[bytes]) -> Optional[KVMetadata]:
            if value is None:
                return None
            try:
                return KVMetadata.unpack(value)
            except Exception:
                return None

        values = self._read_transaction(full_keys)
        if values is not None:
            return [_decode(value) for value in values]

        def _get_one(client: Etcd3Client, full_key: str) -> Optional[KVMetadata]:
            value, _ = client.get(full_key)
            return _decode(value)

        try:
            client = self.connection_pool.get_connection()
            futures = [
                self.thread_pool.submit(_get_one, client, full_key)
                for full_key in full_keys
            ]
            return [future.result() for future in futures]
        except Exception:
            out: list[Optional[KVMetadata]] = []
            for key in clean_keys:
                try:
                    out.append(self.get_metadata(key))
                except Exception:
                    out.append(None)
            return out

    def get_raw(self, key: str) -> Optional[bytes]:
        """按逻辑 key 获取原始 bytes。用于非 KVMetadata 的辅助索引。"""

        def _get(client: Etcd3Client):
            clean_key = key.lstrip("/")
            full_key = f"{self.prefix}/{clean_key}"
            value, _ = client.get(full_key)
            return value

        return self._execute_with_failover(_get)

    def get_raw_batch(self, keys: list[str]) -> list[Optional[bytes]]:
        """按逻辑 key 批量获取原始 bytes，返回顺序与输入一致。"""
        if not keys:
            return []

        clean_keys = [str(key).lstrip("/") for key in keys]
        full_keys = [f"{self.prefix}/{key}" for key in clean_keys]

        values = self._read_transaction(full_keys)
        if values is not None:
            return values

        def _get_one(client: Etcd3Client, full_key: str) -> Optional[bytes]:
            value, _ = client.get(full_key)
            return value

        try:
            client = self.connection_pool.get_connection()
            futures = [
                self.thread_pool.submit(_get_one, client, full_key)
                for full_key in full_keys
            ]
            return [future.result() for future in futures]
        except Exception:
            out: list[Optional[bytes]] = []
            for key in clean_keys:
                try:
                    out.append(self.get_raw(key))
                except Exception:
                    out.append(None)
            return out

    def get_branch_candidates(self, starts: list[str], limit=1) -> list[tuple[str, bytes]]:
        """Nested hex prefixes. At most 16 records in one read-only transaction."""
        if (limit not in (1, 2) or not 1 <= len(starts) <= 16 // limit
                or not starts[-1] or len(self.endpoints) > 1):
            return []
        root = f"{self.prefix}/"
        bounds = [root + k for k in starts]
        client = self._transaction_client()
        if not self.endpoints:
            rows = client.get_branch_candidates(bounds, limit)
        else:
            # The high endpoint 'g' follows all hexadecimal digits. Do not
            # request DESCEND: etcd can sort the entire interval for limit=1.
            from etcd3 import etcdrpc as rpc
            ops = [rpc.RequestOp(request_range=rpc.RangeRequest(
                      key=lo.encode(), range_end=(lo+"g").encode(), limit=limit))
                   for lo in bounds]
            try:
                rsp = client.kvstub.Txn(rpc.TxnRequest(success=ops), client.timeout,
                    credentials=client.call_credentials, metadata=client.metadata)
                if not rsp.succeeded or len(rsp.responses) != len(ops):
                    raise RuntimeError("incomplete branch lookup")
                rows = [(item.key.decode(), item.value) for result in rsp.responses
                        for item in result.response_range.kvs]
            except Exception:
                if self.connection_pool.reuse_single_endpoint:
                    self.connection_pool.report_failure(client)
                raise
        return list(dict.fromkeys((k[len(root):], v) for k, v in rows
                                  if k.startswith(bounds[-1])))

    def put_raw_transaction(self, items: list[tuple[str, bytes]]) -> None:
        """Publish a bounded batch on a single configured etcd endpoint."""
        if not self.endpoints:
            # An empty endpoint list explicitly selects isolated test storage.
            local = self.connection_pool.get_connection()
            if MockEtcd3Client is not None and isinstance(local, MockEtcd3Client):
                local.put_many([(f"{self.prefix}/{k.lstrip('/')}", v) for k, v in items])
                return
        if len(self.endpoints) != 1:
            raise ValueError("transaction requires a single metadata endpoint")
        if not items:
            return
        client = self._transaction_client()
        ops = [
            client.transactions.put(f"{self.prefix}/{key.lstrip('/')}", value)
            for key, value in items
        ]
        self._transaction(client, ops)

    def put_raw(self, key: str, value: bytes, replicate: bool = True) -> None:
        """写入原始 bytes。用于 manifest 等非固定结构 metadata。"""
        clean_key = key.lstrip("/")

        if not replicate:
            def _put(client: Etcd3Client) -> None:
                client.put(f"{self.prefix}/{clean_key}", value)

            self._execute_with_failover(_put)
            return

        clients = self.connection_pool.get_all_connections()
        futures = [
            self.thread_pool.submit(
                self._safe_put,
                client,
                f"{self.prefix}/{clean_key}",
                value,
            )
            for client in clients
        ]
        for future in as_completed(futures):
            try:
                future.result()
            except Exception:
                logger.debug("Failed to replicate raw put for %s", clean_key)

    def update_access_time(self, key: str, replicate: bool = True) -> None:
        """更新 last_access，并可选写回所有节点。"""
        meta = self.get_metadata(key)
        if meta:
            meta.last_access = int(time.time())
            self.put_metadata(key, meta, replicate)

    def delete_metadata(self, key: str, replicate: bool = True) -> None:
        """删除元数据。"""
        key = key.lstrip("/")
        if not replicate:

            def _delete(client: Etcd3Client) -> None:
                client.delete(f"{self.prefix}/{key}")

            self._execute_with_failover(_delete)
        else:
            self._replicate_operation("delete", key)

    def _replicate_operation(
        self,
        operation: str,
        key: str,
        meta: Optional[KVMetadata] = None,
    ) -> None:
        """在所有 etcd 节点上并行执行 put/delete 操作。"""
        clients = self.connection_pool.get_all_connections()
        futures = []

        for client in clients:
            if operation == "put" and meta is not None:
                futures.append(
                    self.thread_pool.submit(
                        self._safe_put,
                        client,
                        f"{self.prefix}/{key}",
                        meta.pack(),
                    )
                )
            elif operation == "delete":
                futures.append(
                    self.thread_pool.submit(
                        self._safe_delete,
                        client,
                        f"{self.prefix}/{key}",
                    )
                )

        failed_operations = []
        for i, future in enumerate(as_completed(futures)):
            try:
                future.result()
            except Exception as e:
                failed_operations.append((clients[i], e))

        if failed_operations:
            logger.debug(
                "Failed to replicate operation to %d nodes:",
                len(failed_operations),
            )
            for client, error in failed_operations:
                logger.debug("  %s: %s", getattr(client, "_url", "?"), error)

    def _safe_put(self, client: Etcd3Client, key: str, value: bytes) -> None:
        try:
            client.put(key, value)
        except Exception as e:
            logger.debug("Failed to put %s to %s: %s", key, getattr(client, "_url", "?"), e)
            raise

    def _safe_delete(self, client: Etcd3Client, key: str) -> None:
        try:
            client.delete(key)
        except Exception as e:
            logger.debug(
                "Failed to delete %s from %s: %s",
                key,
                getattr(client, "_url", "?"),
                e,
            )
            raise

    def watch_metadata(self, key: str, callback) -> None:
        """监听某个 key 的变更。"""
        client = self.connection_pool.get_connection()
        events_iterator, cancel = client.watch(f"{self.prefix}/{key}")
        for event in events_iterator:
            callback(event)

    def recover_metadata_from_storage(
        self, storage_path: str
    ) -> Dict[str, KVMetadata]:
        """
        从本地存储中扫描并提取嵌入元数据。
        返回: {file_path: KVMetadata}
        """
        recovered_metadata: Dict[str, KVMetadata] = {}

        for root, _, files in os.walk(storage_path):
            for file in files:
                file_path = os.path.join(root, file)
                relative_path = os.path.relpath(file_path, storage_path)

                metadata = self._extract_embedded_metadata_from_file(file_path)
                if metadata:
                    metadata.file_path = relative_path
                    recovered_metadata[relative_path] = metadata

        return recovered_metadata

    def _extract_embedded_metadata_from_file(
        self,
        file_path: str,
    ) -> Optional[KVMetadata]:
        """尝试从文件前缀解析嵌入元数据。"""
        try:
            with open(file_path, "rb") as f:
                data = f.read(HEADER_SIZE + METADATA_SIZE)

            metadata = KVMetadata.unpack_from_file(data)
            if metadata:
                return metadata
            return None
        except Exception as e:
            logger.debug(
                "Failed to extract embedded metadata from %s: %s", file_path, e
            )
            return None

    def write_metadata_to_etcd(self, metadata_dict: Dict[str, KVMetadata]) -> None:
        """将本地恢复的元数据写回 etcd。"""
        for file_path, metadata in metadata_dict.items():
            try:
                key = file_path
                self.put_metadata(key, metadata)
                logger.debug("Successfully wrote metadata for %s to etcd", file_path)
            except Exception as e:
                logger.debug(
                    "Failed to write metadata for %s to etcd: %s", file_path, e
                )

    def scan_all_metadata_keys(self) -> List[str]:
        """
        扫描当前前缀下所有元数据 key。

        Returns:
            完整 etcd key 列表（包含前缀）。
        """

        def _scan(client: Etcd3Client) -> List[str]:
            keys: List[str] = []
            try:
                for _value, meta in client.get_prefix(self.prefix + "/"):
                    key = meta.key.decode("utf-8")
                    if key.startswith(self.prefix):
                        keys.append(key)
                        logger.debug("发现元数据 key: %s", key)
            except Exception as e:
                logger.debug("Failed to scan metadata keys: %s", e, exc_info=True)
            return keys

        try:
            return self._execute_with_failover(_scan)
        except Exception as e:
            logger.debug(
                "Failed to scan metadata keys with failover: %s",
                e,
                exc_info=True,
            )
            return []

