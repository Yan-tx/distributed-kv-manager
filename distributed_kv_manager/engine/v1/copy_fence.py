"""One forward's readers of model KV pages. Never count a queued copy as done."""
from threading import Condition


class CopyFence:
    def __init__(self, *, after_restore=False):
        self.after_restore = after_restore
        self.private_copies = 0
        self._cv = Condition()
        self._pending = 0
        self._failed = False
        self.layers_by_folder = {}

    def add(self, plans):
        with self._cv:
            self._pending += len(plans)
            for p in plans:
                self.layers_by_folder.setdefault(p.folder_abs, set()).add(p.layer_name)

    def copied(self, count):
        with self._cv:
            if not 0 < count <= self._pending:
                raise RuntimeError("unexpected KV copy completion")
            self._pending -= count
            if not self._pending:
                self._cv.notify_all()

    def note_private_copy(self):
        # Completion is counted only by copied(), once for the whole batch.
        with self._cv:
            self.private_copies += 1

    def cancel(self):
        # Never interpret cancellation as page release. Caller joins all workers.
        with self._cv:
            self._failed = True
            self._cv.notify_all()

    def worker_done(self, future):
        if future.cancelled() or future.exception() is not None:
            self.cancel()

    def detached(self, expected):
        with self._cv:
            if not expected or not self.layers_by_folder or any(
                    layers != expected for layers in self.layers_by_folder.values()):
                return False
            # Even a lost notification or a skipped plan must fall back to
            # joining all workers, never to early reuse of a source page.
            self._cv.wait_for(lambda: self._failed or not self._pending, timeout=10)
            return not self._failed and not self._pending
