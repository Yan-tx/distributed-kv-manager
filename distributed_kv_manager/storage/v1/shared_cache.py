"""Process-independent L1 for one local, immutable DKV model namespace.

The owner provides a private tmpfs directory for a run and removes it only
after the last worker stops. SQLite holds *only* the small replacement index.
Each read pins an extent with a kernel-managed shared lock and checks its
generation after pinning. A dead reader cannot strand a reference count.
"""

from __future__ import annotations

import collections
import contextlib
import fcntl
import hashlib
import mmap
import os
from pathlib import Path
import sqlite3
import stat
import threading
import time
import uuid


class SharedCache:
    def __init__(
        self,
        root,
        identity,
        capacity,
        record_bytes=(4 << 20) + 19,
        *,
        protect_hot=False,
        balance_cold=False,
        mapped_windows=False,
    ):
        self.root = Path(root).resolve(strict=True)
        st = self.root.stat()
        if (
            not self.root.is_relative_to("/dev/shm")
            or not stat.S_ISDIR(st.st_mode)
            or st.st_uid != os.getuid()
            or st.st_mode & 0o077
        ):
            raise ValueError("use a private directory under /dev/shm")
        self.capacity = int(capacity)
        self.protect_hot = protect_hot is True
        self.balance_cold = self.protect_hot and balance_cold is True
        self.mapped_windows = mapped_windows is True
        self.stride = int(record_bytes) + 16
        self.limit = self.capacity // self.stride
        if not identity or self.stride <= 16 or not 0 < self.limit <= 1_000_000:
            raise ValueError("invalid shared cache geometry or identity")
        self._lock = threading.RLock()
        self._closed = False
        self._stats = collections.Counter(
            hits=0,
            misses=0,
            hit_bytes=0,
            admitted=0,
            admit_attempts=0,
            admitted_bytes=0,
            streamed=0,
            evicted_groups=0,
            evicted_bytes=0,
            scan_bypass=0,
            write_bypass=0,
            oversize_bypass=0,
        )
        self.db = sqlite3.connect(
            self.root / "index.db",
            timeout=30,
            isolation_level=None,
            check_same_thread=False,
        )
        self.fd = None
        try:
            with self._pin("setup", True):
                self.db.execute("PRAGMA journal_mode=WAL")
                self.db.execute("PRAGMA synchronous=NORMAL")
                with self._tx() as db:
                    db.execute(
                        "CREATE TABLE IF NOT EXISTS cfg(name TEXT,cap INTEGER,stride INTEGER)"
                    )
                    db.execute(
                        "CREATE TABLE IF NOT EXISTS slot(id INTEGER PRIMARY KEY,k TEXT UNIQUE,"
                        "gen BLOB,n INTEGER,hot INTEGER,at INTEGER)"
                    )
                    db.execute("CREATE INDEX IF NOT EXISTS victim ON slot(hot,at)")
                    db.execute(
                        "CREATE TABLE IF NOT EXISTS handoff(k TEXT PRIMARY KEY,owner TEXT,expires INTEGER)"
                    )
                    db.execute(
                        "CREATE TABLE IF NOT EXISTS in_flight(owner TEXT, id INTEGER, gen BLOB)"
                    )
                    row = db.execute("SELECT * FROM cfg").fetchone()
                    desc = (
                        ("balanced/" if self.balance_cold else
                         "protected/" if self.protect_hot else "plain/") + identity,
                        self.capacity,
                        self.stride,
                    )
                    db.execute(
                        "CREATE TABLE IF NOT EXISTS progress(id INTEGER PRIMARY KEY,seq INTEGER)"
                    )
                    db.execute("INSERT OR IGNORE INTO progress VALUES(1,0)")
                    if row is not None and row != desc:
                        raise ValueError("shared KV namespace or capacity mismatch")
                    new = row is None
                    if self.balance_cold:
                        if new:
                            db.execute("ALTER TABLE slot ADD COLUMN rank INTEGER DEFAULT 0")
                        db.execute("CREATE INDEX IF NOT EXISTS cold ON slot(hot,rank,at)")
                    self.fd = os.open(
                        self.root / "arena",
                        os.O_RDWR | os.O_NOFOLLOW | (os.O_CREAT if new else 0),
                        0o600,
                    )
                    if new:
                        os.ftruncate(self.fd, self.capacity)
                        db.execute("INSERT INTO cfg VALUES(?,?,?)", desc)
                    if os.fstat(self.fd).st_size != self.capacity:
                        raise ValueError("shared KV arena size mismatch")
                    self.arena = mmap.mmap(
                        self.fd, self.capacity, access=mmap.ACCESS_READ
                    )
            self.recover_handoff()
        except BaseException:
            self.close()
            raise

    @contextlib.contextmanager
    def _pin(self, ident, exclusive, nowait=False):
        # Each acquisition needs its own open file description, even in one PID.
        fd = os.open(
            self.root / f"pin-{ident}", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600
        )
        try:
            fcntl.flock(
                fd,
                (fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
                | (fcntl.LOCK_NB if nowait else 0),
            )
            yield fd
        finally:
            os.close(fd)

    @contextlib.contextmanager
    def _tx(self):
        with self._lock:
            self.db.execute("BEGIN IMMEDIATE")
            try:
                yield self.db
                self.db.commit()
            except BaseException:
                self.db.rollback()
                raise

    def _add(self, **kw):
        with self._lock:
            self._stats.update(kw)

    def recover_handoff(self):
        # One publisher per immutable local append namespace. A dead writer
        # loses its kernel lock. Discard only generations still associated
        # with its unconfirmed step, never later replacements.
        with self._lock:
            if not self.db.execute("SELECT 1 FROM in_flight LIMIT 1").fetchone():
                return
        try:
            with self._pin("publisher", True, nowait=True):
                with self._tx() as db:
                    rows = db.execute("SELECT id,gen FROM in_flight").fetchall()
                    db.executemany(
                        "UPDATE slot SET k=NULL,n=0,hot=-1,at=0 WHERE id=? AND gen=?",
                        rows,
                    )
                    db.execute("DELETE FROM in_flight")
                    db.execute("DELETE FROM handoff")
                    self._add(recovered_records=len(rows))
        except BlockingIOError:
            return

    def await_handoff(self, keys, seconds=0.05):
        # Advisory only. A missing, expired or aborted receipt never counts
        # as a match. The scheduler still queries committed metadata.
        if not keys:
            return
        self.recover_handoff()
        wanted = set(keys)
        deadline = time.monotonic() + seconds
        while True:
            with self._lock:
                if not any(
                    k in wanted
                    for (k,) in self.db.execute(
                        "SELECT k FROM handoff WHERE expires>?", (time.monotonic_ns(),)
                    )
                ):
                    return
            if time.monotonic() >= deadline:
                self._add(handoff_timeouts=1)
                return
            time.sleep(0.001)

    def note_streamed(self, count):
        self._add(streamed=count)

    def _lookup(self, keys):
        rows = {}
        with self._lock:
            for i in range(0, len(keys), 256):
                part = keys[i : i + 256]
                marks = ",".join("?" for _ in part)
                rows.update(
                    {
                        k: (idx, gen, n)
                        for k, idx, gen, n in self.db.execute(
                            f"SELECT k,id,gen,n FROM slot WHERE n>0 AND k IN ({marks})",
                            part,
                        )
                    }
                )
        return rows

    def _transfer(self, entry, target):
        i, gen, n = entry
        if not 0 <= i < self.limit or not 0 < n <= self.stride - 16:
            raise RuntimeError("invalid shared extent")
        start = i * self.stride
        # Readers never call SQLite with a data pin held. The second check
        # handles a slot recycled between lookup and lock acquisition.
        with self._pin(i, False):
            if self.arena[start : start + 16] != gen:
                return None
            with memoryview(self.arena)[start + 16 : start + 16 + n] as view:
                if target is None:
                    return bytes(view)
                return target.copy_from(view)

    def _deadline(self, db, count):
        # Bound protection by two cache traversals. Misses also count so
        # that a complete change of workload eventually replaces every slot.
        if not self.protect_hot:
            return 1
        if count:
            db.execute("UPDATE progress SET seq=seq+? WHERE id=1", (count,))
        return (
            db.execute("SELECT seq FROM progress WHERE id=1").fetchone()[0]
            + 2 * self.limit
        )

    def _touch(self, hits, total):
        if hits or self.protect_hot:
            with self._tx() as db:
                deadline = self._deadline(db, total)
                stamp = time.monotonic_ns()
                db.executemany(
                    "UPDATE slot SET hot=?,at=? WHERE id=? AND gen=?",
                    [(deadline, stamp, i, g) for i, g, n in hits],
                )
        self._add(
            hits=len(hits), misses=total - len(hits), hit_bytes=sum(v[2] for v in hits)
        )

    def _read_half(self, records):
        ok = []
        for idx, t, (i, gen, n) in records:
            if not (0 <= i < self.limit and n == t.size <= self.stride - 16):
                continue
            if self.mapped_windows:
                # This is an immutable-size, read-only mapping. The scratch
                # destination stays private until read_windows has checked
                # the SQL generation again, including after a concurrent write.
                base = i * self.stride
                if self.arena[base:base+16] == gen:
                    with memoryview(self.arena)[base+16:base+16+n] as view:
                        if t.copy_from(view):
                            ok.append((idx, i, gen, n))
                continue
            h = bytearray(16 + len(t.header))
            try:
                got = os.preadv(self.fd, [h, t.key, t.value], i * self.stride)
            except OSError:
                continue
            if got == 16 + n and h[:16] == gen and h[16:] == t.header:
                ok.append((idx, i, gen, n))
        return ok

    def read_windows(self, targets, helpers=None):
        """Optimistic read into unpublished, disjoint scratch space only.

        Reservation invalidates the old SQL generation before changing bytes.
        Committing a different generation or aborting a write both force the
        affected destinations through the ordinary file path. No partial
        buffer is published on a missing or corrupt file fallback.
        """
        if not targets or not all(t.disjoint for t in targets):
            return self.read_into(targets)
        rows = self._lookup([t.path for t in targets])
        records = [
            (j, t, rows[t.path]) for j, t in enumerate(targets) if t.path in rows
        ]
        if (
            helpers is None
            or len(records) < 2
            or sum(r[2][2] for r in records) < 16 << 20
        ):
            valid = self._read_half(records)
        else:
            half = len(records) // 2
            job = helpers.submit(self._read_half, records[half:])
            try:
                valid = self._read_half(records[:half])
            finally:
                tail = job.result()
            valid.extend(tail)
            self._add(shared_split_reads=1)
        accepted = set()
        if valid or self.protect_hot:
            with self._tx() as db:
                deadline = self._deadline(db, len(targets))
                stamp = time.monotonic_ns()
                for idx, i, g, n in valid:
                    if db.execute(
                        "UPDATE slot SET hot=?,at=? WHERE id=? AND gen=? AND n=? AND k=?",
                        (deadline, stamp, i, g, n, targets[idx].path),
                    ).rowcount:
                        accepted.add(idx)
        self._add(
            hits=len(accepted),
            misses=len(targets) - len(accepted),
            hit_bytes=sum(targets[j].size for j in accepted),
        )
        return [t for j, t in enumerate(targets) if j not in accepted]

    def read_into(self, targets):
        """Return borrowed destinations still requiring a file read."""
        rows = self._lookup([t.path for t in targets])
        missing = []
        hits = []
        for t in targets:
            entry = rows.get(t.path)
            if entry is None or self._transfer(entry, t) is not True:
                missing.append(t)
            else:
                hits.append(entry)
        self._touch(hits, len(targets))
        return missing

    def get(self, key):
        entry = self._lookup([key]).get(key)
        value = None if entry is None else self._transfer(entry, None)
        self._touch([entry] if value is not None else [], 1)
        return value

    @staticmethod
    def _rank(key):
        # Draft UUIDs differ across processes. Use the final immutable path
        # so that arrival order does not decide which cold records survive.
        if key.startswith("@draft/"):
            key = key.split("/", 2)[-1]
        return int.from_bytes(hashlib.blake2s(key.encode(), digest_size=4).digest(), "big")

    def _cold_candidates(self, db, threshold, rank):
        # Only compete against unread records. A repeated miss has priority
        # over the sample. Unclaimed reservations and expired hot records
        # remain recyclable, subject to the usual nonblocking exclusive pin.
        # Pinned final drafts have hot=-1. A whole batch can reserve 224
        # of them. Bound failed pin attempts without hiding usable victims.
        rows = db.execute(
            "SELECT id,n,hot,rank,at FROM slot WHERE hot=-1 AND hot<=? "
            "ORDER BY rank,at LIMIT 8", (threshold,)
        ).fetchall()
        rows += db.execute(
            "SELECT id,n,hot,rank,at FROM slot WHERE hot BETWEEN 0 AND ? "
            "ORDER BY hot,rank,at LIMIT 32", (threshold,)
        ).fetchall()
        if not rows:
            return None
        cutoff = time.monotonic_ns() - 60_000_000_000
        return [(i,n) for i,n,h,r,t in rows if h != 0 or r <= rank or t < cutoff]

    def _reserve(self, key, hot, pins):
        rank = self._rank(key) if self.balance_cold else 0
        # Invalidate before writing any bytes. n=0 plus an exclusive pin is
        # a reservation. If a writer dies another writer can recycle it.
        with self._tx() as db:
            existing = db.execute("SELECT id,n FROM slot WHERE k=?", (key,)).fetchone()
            if existing is not None:
                if existing[1] and hot:
                    return None
                choices = [existing]
            else:
                next_id = db.execute(
                    "SELECT coalesce(max(id)+1,0) FROM slot"
                ).fetchone()[0]
                if next_id < self.limit:
                    choices = [(next_id, 0)]
                else:
                    threshold = int(hot)
                    if self.protect_hot:
                        threshold = db.execute(
                            "SELECT seq FROM progress WHERE id=1"
                        ).fetchone()[0]
                    else:
                        db.execute(
                            "UPDATE slot SET hot=0 WHERE hot=1 AND at<?",
                            (time.monotonic_ns() - 60_000_000_000,),
                        )
                    if self.balance_cold and not hot:
                        choices = self._cold_candidates(db, threshold, rank)
                        if choices == []:
                            self._add(cold_bypass=1)
                            return None
                    else:
                        choices = db.execute(
                            "SELECT id,n FROM slot WHERE hot<=? ORDER BY hot,at LIMIT 320",
                            (threshold,),
                        ).fetchall()
                    if self.protect_hot and not choices:
                        # Even with no reads, dormant entries must expire.
                        choices = db.execute(
                            "SELECT id,n FROM slot WHERE at<? ORDER BY at LIMIT 32",
                            (time.monotonic_ns() - 60_000_000_000,),
                        ).fetchall()
            for i, size in choices:
                try:
                    pins.enter_context(self._pin(i, True, nowait=True))
                except BlockingIOError:
                    # Never wait on another writer while holding the index.
                    # Forget the old version on replacement. A concurrent
                    # reader may finish from its pinned, immutable snapshot.
                    if existing is not None and not hot:
                        db.execute(
                            "UPDATE slot SET k=NULL,n=0,hot=-1,at=0 WHERE id=?", (i,)
                        )
                    continue
                gen = uuid.uuid4().bytes
                if self.balance_cold:
                    db.execute(
                        "INSERT OR REPLACE INTO slot(id,k,gen,n,hot,at,rank) "
                        "VALUES(?,?,?,0,-1,0,?)", (i, key, gen, rank)
                    )
                else:
                    db.execute(
                        "INSERT OR REPLACE INTO slot VALUES(?,?,?,0,-1,0)", (i, key, gen)
                    )
                if size:
                    self._add(evicted_groups=1, evicted_bytes=size)
                return i, gen
        self._add(scan_bypass=1)
        return None

    def put(self, key, data, *, source="read"):
        return self._putv(key, [data], len(data) if data is not None else 0, source)

    def promote(self, t):
        # Synchronous pwritev borrows the completed read slot only until it
        # returns. A rejected admission creates no temporary 4 MiB bytes.
        return self._putv(t.path, [t.header, t.key, t.value], t.size, "reuse")

    def _putv(self, key, parts, size, source):
        self._add(admit_attempts=1)
        if not size or size > self.stride - 16:
            if source == "write":
                self.delete(key)
            self._add(oversize_bypass=1)
            return False
        hot = source in ("read", "reuse")
        with contextlib.ExitStack() as pins:
            record = self._reserve(key, hot, pins)
            if record is None:
                return False
            i, gen = record
            # No writable mmap. An exhausted tmpfs must produce an error,
            # never SIGBUS on a model worker. A partial write stays invisible.
            try:
                if os.pwritev(self.fd, [gen, *parts], i * self.stride) != 16 + size:
                    raise OSError("short shared-cache write")
            except OSError:
                self._add(write_bypass=1)
                return False
            with self._tx() as db:
                done = db.execute(
                    "UPDATE slot SET n=?,hot=?,at=? WHERE id=? AND gen=? AND k=?",
                    (
                        size,
                        self._deadline(db, 0) if hot else 0,
                        time.monotonic_ns(),
                        i,
                        gen,
                        key,
                    ),
                ).rowcount
            if done:
                self._add(admitted=1, admitted_bytes=size)
            return bool(done)

    def delete(self, key):
        with self._tx() as db:
            return bool(
                db.execute(
                    "UPDATE slot SET k=NULL,n=0,hot=-1,at=0 WHERE k=?", (key,)
                ).rowcount
            )

    def stats(self):
        with self._lock:
            n, size = self.db.execute(
                "SELECT count(*),coalesce(sum(n),0) FROM slot WHERE n>0"
            ).fetchone()
            return dict(
                self._stats,
                capacity_bytes=self.capacity,
                size_bytes=size,
                groups=n,
                allocated_bytes=os.fstat(self.fd).st_blocks * 512,
                slots=self.limit,
                shared=True,
                mapped_windows=self.mapped_windows,
                admission_policy="balanced_cold" if self.balance_cold else "shared_protected"
                if self.protect_hot
                else "shared_reuse",
            )

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self.db.close()
            if hasattr(self, "arena"):
                self.arena.close()
            if self.fd is not None:
                os.close(self.fd)
