import os
import sqlite3
import tempfile
import threading
from types import SimpleNamespace
from typing import Dict, Iterator, Tuple


class MockEtcd3Client:
    """
    A lightweight stand-in for etcd3.Etcd3Client used in tests and local runs
    where a real etcd cluster is unavailable.
    """

    _global_store: Dict[str, bytes] = {}
    _global_lock = threading.RLock()

    def __init__(
        self,
        endpoint: str = "mock://local",
        store: Dict[str, bytes] | None = None,
        db_path: str | None = None,
    ):
        # Allow sharing a custom store for isolated tests; default is a cross-process db.
        self._store = store
        self._use_memory = store is not None
        self._lock = threading.RLock() if self._use_memory else MockEtcd3Client._global_lock
        if not self._use_memory:
            env_path = os.environ.get("MOCK_ETCD_DB")
            default_path = os.path.join(tempfile.gettempdir(), "mock_etcd.sqlite")
            self._db_path = db_path or env_path or default_path
            self._init_db()
        self.endpoint = endpoint
        self._url = endpoint if endpoint.startswith("mock://") else f"mock://{endpoint}"

    # ----------------- etcd3 compatible API ----------------- #
    def status(self):
        return {"health": "ok", "endpoint": self._url, "count": self._count()}

    def put(self, key, value) -> bool:
        skey = self._normalize_key(key)
        if self._use_memory:
            with self._lock:
                self._store[skey] = value
            return True
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO kv (k, v) VALUES (?, ?)",
                (skey, sqlite3.Binary(value)),
            )
            conn.commit()
        return True

    def put_many(self, pairs: list[tuple[str, bytes]]) -> None:
        """One local transaction for the same publication tests as etcd."""
        if self._use_memory:
            with self._lock:
                self._store.update(pairs)
            return
        with self._connect() as conn:
            conn.executemany("INSERT OR REPLACE INTO kv (k, v) VALUES (?, ?)", pairs)

    def get_branch_candidates(self, starts, limit=1):
        if self._use_memory:
            with self._lock:
                keys = sorted(self._store)
                return [(k, self._store[k]) for lo in starts
                        for k in [k for k in keys if lo <= k < lo+"g"][:limit]]
        rows = []
        with self._connect() as conn:
            conn.execute("BEGIN")
            for lo in starts:
                rows.extend(conn.execute(
                    "SELECT k,v FROM kv WHERE k>=? AND k<? ORDER BY k LIMIT ?",
                    (lo, lo+"g", limit)))
        return rows

    def get_many(self, keys: list[str]) -> list[bytes | None]:
        """One bounded query, preserving duplicate keys, order and misses."""
        if not keys:
            return []
        if self._use_memory:
            with self._lock:
                return [self._store.get(k) for k in keys]
        placeholders = ",".join("?" for _ in keys)
        with self._connect() as conn:
            rows = dict(conn.execute(f"SELECT k,v FROM kv WHERE k IN ({placeholders})", keys))
        return [rows.get(k) for k in keys]

    def get(self, key) -> Tuple[bytes | None, SimpleNamespace]:
        skey = self._normalize_key(key)
        if self._use_memory:
            with self._lock:
                val = self._store.get(skey)
        else:
            with self._connect() as conn:
                row = conn.execute("SELECT v FROM kv WHERE k = ?", (skey,)).fetchone()
                val = row[0] if row else None
        meta = SimpleNamespace(key=skey.encode("utf-8"))
        return val, meta

    def get_prefix(self, prefix: str) -> Iterator[Tuple[bytes, SimpleNamespace]]:
        sprefix = self._normalize_key(prefix)
        if self._use_memory:
            with self._lock:
                items = [(k, v) for k, v in self._store.items() if k.startswith(sprefix)]
            for k, v in items:
                yield v, SimpleNamespace(key=k.encode("utf-8"))
            return
        like_prefix = self._escape_like(sprefix) + "%"
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT k, v FROM kv WHERE k LIKE ? ESCAPE '\\'",
                (like_prefix,),
            ).fetchall()
        for k, v in rows:
            yield v, SimpleNamespace(key=k.encode("utf-8"))

    def delete(self, key) -> bool:
        skey = self._normalize_key(key)
        if self._use_memory:
            with self._lock:
                existed = skey in self._store
                self._store.pop(skey, None)
            return existed
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM kv WHERE k = ?", (skey,))
            conn.commit()
            existed = cur.rowcount > 0
        return existed

    def watch(self, key):
        # Returns an empty iterator and a no-op cancel function.
        return iter([]), (lambda: None)

    # ----------------- Helpers ----------------- #
    def _count(self) -> int:
        if self._use_memory:
            return len(self._store)
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) FROM kv").fetchone()
            return int(row[0]) if row else 0

    def _init_db(self) -> None:
        dir_name = os.path.dirname(self._db_path)
        if dir_name:
            os.makedirs(dir_name, exist_ok=True)
        with self._connect() as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS kv ("
                "k TEXT PRIMARY KEY, "
                "v BLOB"
                ")"
            )
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.commit()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self._db_path, timeout=30)

    @staticmethod
    def _escape_like(text: str) -> str:
        return text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")

    @staticmethod
    def _normalize_key(key) -> str:
        if isinstance(key, bytes):
            return key.decode("utf-8")
        return str(key)


def reset_mock_etcd_store(db_path: str | None = None):
    """Clear the shared in-memory mock etcd store."""
    with MockEtcd3Client._global_lock:
        MockEtcd3Client._global_store.clear()
    path = db_path or os.environ.get("MOCK_ETCD_DB")
    if path and os.path.exists(path):
        try:
            os.remove(path)
        except OSError:
            return
