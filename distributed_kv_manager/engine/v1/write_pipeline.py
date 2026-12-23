"""Bound outstanding serialized KV writes, keeping submission order per shard."""

from concurrent.futures import ThreadPoolExecutor
from threading import Condition


class WritePipeline:
    def __init__(self, shards, commit, capacity):
        if shards < 1 or capacity < 1:
            raise ValueError("nonpositive shard count or pipeline capacity")
        self._lanes = [
            ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"dkv-commit-{i}")
            for i in range(shards)
        ]
        self._commit = commit
        self._capacity = capacity
        self._pending = 0
        self._failure = None
        self._cv = Condition()

    def submit(self, shard, tasks):
        # Only the staging worker for this shard submits here. All buffers are
        # immutable serialized bytes, never views into reusable staging slots.
        size = sum(len(task.data) for task in tasks)
        if size > self._capacity:
            # Keep this oversized batch on the staging thread. Previous writes
            # in this lane must complete before the synchronous call.
            self._lanes[shard].submit(lambda: None).result()
            self._commit(tasks)
            return
        charge = max(size, 1)
        with self._cv:
            self._cv.wait_for(lambda: self._pending + charge <= self._capacity)
            self._pending += charge
            try:
                self._lanes[shard].submit(self._run, tasks, charge)
            except BaseException:
                self._pending -= charge
                self._cv.notify_all()
                raise

    def _run(self, tasks, charge):
        try:
            self._commit(tasks)
        except BaseException as exc:
            with self._cv:
                if self._failure is None:
                    self._failure = exc
        finally:
            with self._cv:
                self._pending -= charge
                self._cv.notify_all()

    def drain(self):
        # Called only after all staging workers have returned.
        with self._cv:
            self._cv.wait_for(lambda: not self._pending)
            if self._failure is not None:
                raise RuntimeError("KV write failed before publication") from self._failure

    def close(self):
        for lane in self._lanes:
            lane.shutdown(wait=True)
