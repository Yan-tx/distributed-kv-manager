"""One bounded final prefill step. Never advertise a speculative log offset."""

from __future__ import annotations

import contextlib
import os
import sqlite3
import threading
import time
import uuid


class FinalBatch:
    """Hold existing serialized bytes until the append workers acknowledge them.

    Only complete, canonical raw layers can detach. Reserved extents have zero
    length until a single transaction makes *all* layers available locally.
    A failed or oversized batch stays on the synchronous publication path.
    """

    MAX_RECORDS = 224
    MAX_BYTES = 224 * ((4 << 20) + 19)

    def __init__(self, cache):
        self.cache = cache
        self.owner = uuid.uuid4().hex
        self.lock = threading.Lock()
        self.groups = []
        self.paths = set()
        self.reserved = []
        self.lease = contextlib.ExitStack()
        self.size = 0
        self.cancelled = False
        self.ready = False
        self.started = time.perf_counter_ns()

    def stage(self, tasks):
        size = sum(len(t.data) for t in tasks)
        keys = {t.rel_path for t in tasks}
        with self.lock:
            if (
                self.cancelled
                or self.size + size > self.MAX_BYTES
                or len(keys) != len(tasks)
                or not keys.isdisjoint(self.paths)
                or len(self.paths) + len(keys) > min(self.MAX_RECORDS, self.cache.limit)
                or any(
                    type(t.data) is not bytes
                    or not 0 < len(t.data) <= self.cache.stride - 16
                    or t.fmt != "raw"
                    for t in tasks
                )
            ):
                self.cancelled = True
                return False
            self.groups.append(tasks)
            self.size += size
            self.paths.update(keys)

        for task in tasks:
            with contextlib.ExitStack() as pins:
                try:
                    key = "@draft/" + self.owner + "/" + task.rel_path
                    slot = self.cache._reserve(key, False, pins)
                    if slot is None:
                        self.cancelled = True
                        break
                    i, g = slot
                    if (
                        os.pwritev(self.cache.fd, [g, task.data], i * self.cache.stride)
                        != len(task.data) + 16
                    ):
                        self.cancelled = True
                        break
                    with self.lock:
                        self.reserved.append((task, i, g, pins.pop_all()))
                except (OSError, sqlite3.Error):
                    self.cancelled = True
                    break
        # Accepted groups must be replayed even on a local admission failure.
        return True

    def activate(self, folders, layers):
        if (
            self.cancelled
            or not layers
            or not folders
            or len(self.paths) != len(self.reserved)
        ):
            return False
        expected = {(folder, layer) for folder in folders for layer in layers}
        actual = {(task.folder_abs, task.layer_name) for task, *_ in self.reserved}
        if expected != actual or len(expected) != len(self.reserved):
            return False
        stamp = time.monotonic_ns()
        self.cache.recover_handoff()
        try:
            self.lease.enter_context(self.cache._pin("publisher", True, nowait=True))
            with self.cache._tx() as db:
                if db.execute("SELECT 1 FROM in_flight LIMIT 1").fetchone():
                    raise ValueError("another pending publication")
                db.executemany(
                    "INSERT INTO in_flight VALUES(?,?,?)",
                    [(self.owner, i, g) for _, i, g, _ in self.reserved],
                )
                for task, i, g, _ in self.reserved:
                    if not db.execute(
                        "UPDATE slot SET k=?,n=?,hot=0,at=? WHERE id=? AND gen=? AND n=0",
                        (task.rel_path, len(task.data), stamp, i, g),
                    ).rowcount:
                        raise ValueError("stale draft")
                db.executemany(
                    "INSERT INTO handoff VALUES (?,?,?)",
                    [
                        (os.path.basename(f), self.owner, stamp + 30_000_000_000)
                        for f in folders
                    ],
                )
        except (BlockingIOError, sqlite3.IntegrityError, ValueError):
            self.lease.close()
            return False
        self.ready = True
        self.cache._add(
            admitted=len(self.paths),
            admit_attempts=len(self.paths),
            admitted_bytes=self.size,
            dram_ready=1,
            ready_records=len(self.paths),
        )
        # Readers revalidate their captured generation. SSD writes retain
        # immutable task bytes, independent of eviction after this point.
        self.unlock()
        return True

    def unlock(self):
        for *_, pins in self.reserved:
            pins.close()

    def finish(self, confirmed):
        try:
            with self.cache._tx() as db:
                if not (self.ready and confirmed):
                    db.executemany(
                        "UPDATE slot SET k=NULL,n=0,hot=-1,at=0 WHERE id=? AND gen=?",
                        [(i, g) for _, i, g, _ in self.reserved],
                    )
                db.execute("DELETE FROM handoff WHERE owner=?", (self.owner,))
                db.execute("DELETE FROM in_flight WHERE owner=?", (self.owner,))
            if self.ready:
                self.cache._add(
                    **({"append_confirmed": 1} if confirmed else {"handoff_aborted": 1})
                )
        finally:
            self.lease.close()
            self.unlock()
            self.groups.clear()
            self.reserved.clear()
