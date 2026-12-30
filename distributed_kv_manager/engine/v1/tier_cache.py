"""Pressure-driven immutable pages. The model thread never serializes a KV page.

One coordinator publishes both lower tiers. Bounded workers handle page I/O. A key denotes a complete chain of
16-token hashes in one model namespace. Published keys remain readable while
the GPU allocator is reusing the old physical slot.
"""
from collections import Counter, OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
import fcntl
import hashlib
import os
import threading
import time

from . import page_groups


@dataclass(frozen=True, slots=True)
class Page:
    key: bytes
    tokens: int

    def __post_init__(self):
        if len(self.key) != 32 or self.tokens <= 0 or self.tokens % 16:
            raise ValueError("expected a full SHA-256 prefix block")


def _sync_dir(path):
    fd = os.open(path, os.O_DIRECTORY | os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class Shelf:
    """One private tmpfs and one private SSD namespace, both capacity limited."""

    def __init__(self, ram, ssd, namespace, page_bytes, ram_bytes, ssd_bytes, *, io_threads=None, admission="lru", layout="legacy"):
        if (page_bytes <= 0 or ram_bytes < 0 or ssd_bytes < 0
                or len(bytes.fromhex(namespace)) != 32):
            raise ValueError("bad page budget or namespace")
        self.fast_digest = page_groups.choose(layout)
        # Dispatch independent extents to the existing bounded worker pool.
        self.group_pages = 2
        self.size = page_bytes
        self.domain = bytes.fromhex(namespace)
        self.ram = Path(ram) / namespace
        self.ssd = Path(ssd) / namespace
        if self.ram.resolve() == self.ssd.resolve():
            raise ValueError("tier directories must differ")
        self.max_ram = ram_bytes // page_bytes
        self.max_ssd = ssd_bytes // page_bytes
        self.lock = threading.RLock()
        self.stats = Counter()
        self._lease = None
        if io_threads is None:
            io_threads = int(os.getenv("DKV_TIER_IO_THREADS", min(12, len(os.sched_getaffinity(0)))))
        if not 1 <= io_threads <= 32:
            raise ValueError("expected 1 to 32 KV I/O workers")
        if admission not in ("lru", "overflow"):
            raise ValueError("KV admission must be lru or overflow")
        self.admission = admission
        self.workers = io_threads
        self.io = ThreadPoolExecutor(io_threads, thread_name_prefix="kv-page")
        self.migrants = set()
        # On an HBM-only run no files or directories are created here.
        try:
            if self.ssd.exists():
                self._open_disk()
            host = list(self._scan(self.ram))
            self.fast_host = set(self._scan(self.ram, ".kvb"))
            self.groups = page_groups.read_index(self.ssd, self.domain, self.size, self.max_ssd, self._parallel, self.stats)
            if (self.fast_host or self.groups) and not self.fast_digest:
                raise ValueError("packed pages require blake3 and packed reader")
            self.host = OrderedDict.fromkeys(host)
            self.disk = set(self._scan(self.ssd))
            if self.fast_host.intersection(self.host) or self.disk.intersection(self.groups):
                raise IOError("ambiguous lower tier KV page")
            self.host.update(dict.fromkeys(sorted(self.fast_host)))
            self.disk.update(self.groups)
            self.redundant = self.host.keys() & self.disk
            self.migrating = None
            if len(self.host) > self.max_ram or len(self.disk) > self.max_ssd:
                raise ValueError("existing tier exceeds requested capacity")
        except BaseException:
            self.close()
            raise

    def _open_disk(self):
        if self._lease is not None:
            return
        # The caller provides an existing, private root on durable storage.
        if not self.ssd.parent.is_dir():
            raise FileNotFoundError(self.ssd.parent)
        self.ssd.mkdir(mode=0o700, exist_ok=True)
        lease = (self.ssd / "writer").open("a")
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            _sync_dir(self.ssd.parent)
        except BaseException:
            lease.close()
            raise
        self._lease = lease

    @staticmethod
    def _scan(root, suffix=".kv"):
        if root.exists():
            for path in root.glob("*" + suffix):
                key = bytes.fromhex(path.stem)
                if len(key) != 32 or path.stem != key.hex():
                    raise ValueError("invalid cache key")
                yield key

    @staticmethod
    def _path(root, key):
        return root / (key.hex() + ".kv")

    def _digest(self, key, data):
        state = hashlib.sha256(self.domain + key)
        state.update(data)
        return state.digest()

    def _parallel(self, func, items):
        # Only the coordinator or model thread may submit. Join *every*
        # running task on failure before freeing a capture or its writer lease.
        if len(items) < 2 or self.workers == 1:
            return [func(x) for x in items]
        jobs = []
        try:
            for item in items:
                jobs.append(self.io.submit(func, item))
            return [job.result() for job in jobs]
        except BaseException:
            for job in jobs:
                job.cancel()
            for job in jobs:
                if not job.cancelled():
                    job.exception()
            raise

    def _write(self, root, key, data):
        if len(data) != self.size:
            raise ValueError("incomplete KV page")
        if self.fast_digest and root == self.ram:
            self._store(root, key, data, self._fast(key, data))
        else:
            self._store(root, key, data, self._digest(key, data))

    def _fast(self, key, data):
        return page_groups.page_digest(self.fast_digest, self.domain, key, data)

    def _store(self, root, key, data, digest):
        # Parent and lease have been established by the sole publisher.
        dst = self._path(root, key)
        if root == self.ram and self.fast_digest:
            dst = dst.with_suffix(".kvb")
        tmp = dst.with_suffix(".part")
        try:
            with tmp.open("wb") as f:
                f.write(digest)
                f.write(data)
                if root == self.ssd:
                    f.flush()
                    os.fdatasync(f.fileno())
            tmp.replace(dst)
        finally:
            tmp.unlink(missing_ok=True)

    def _verified(self, key, internal, destination=None):
        # Pin the inode under the index lock. Allow concurrent migration or
        # unlink after opening it. Never hash or read bytes under this lock.
        location = None
        with self.lock:
            if key in self.host:
                self.host.move_to_end(key)
                tier = "ram"
                fast = key in self.fast_host
                path = self._path(self.ram, key)
                fd = (path.with_suffix(".kvb") if fast else path).open("rb", buffering=0)
            elif key in self.disk:
                tier = "ssd"
                location = self.groups.get(key)
                fast = location is not None
            else:
                raise KeyError(key)
        if tier == "ssd":
            # Published SSD files are immutable for the lifetime of the writer.
            path = location.path if fast else self._path(self.ssd, key)
            fd = path.open("rb", buffering=0)
        with fd:
            if location:
                check = location.digest
                expected = location.length
                fd.seek(location.offset)
            else:
                check = fd.read(32)
                expected = self.size + 32
            if os.fstat(fd.fileno()).st_size != expected:
                raise IOError("corrupt KV page " + key.hex())
            if destination is None:
                data = fd.read(self.size)
            else:
                data = destination
                if len(data) != self.size or fd.readinto(data) != self.size:
                    raise IOError("corrupt KV page " + key.hex())
        digest = self._fast if fast else self._digest
        if len(data) != self.size or check != digest(key, data):
            raise IOError("corrupt KV page " + key.hex())
        with self.lock:
            self.stats["migration_reads" if internal else tier + "_reads"] += 1
        # Legacy bytes must be re-digested if they migrate to a group.
        if internal and self.fast_digest and not fast:
            check = self._fast(key, data)
        return data, check

    def read(self, key, *, internal=False):
        return self._verified(key, internal)[0]

    def read_many(self, keys, destinations=None):
        if destinations is None:
            return self._parallel(self.read, keys)
        return self._parallel(lambda item: self._verified(item[0], False, item[1])[0],
                              list(zip(keys, destinations, strict=True)))

    def _persist_page(self, record):
        key, data = record
        if data is None:
            # _verified returns immutable bytes. Copy the original verified
            # header along with these identical bytes, in the same namespace.
            data, digest = self._verified(key, True)
            self._store(self.ssd, key, data, digest)
        else:
            self._write(self.ssd, key, data)

    def _prepare_group(self, record):
        key, data = record
        if data is None:
            data, digest = self._verified(key, True)
        else:
            digest = self._fast(key, data)
        return key, data, digest

    def persist_many(self, records, *, reason):
        with self.lock:
            work = [(k, v) for k, v in dict(records).items() if k not in self.disk]
            if not work:
                return
            if len(self.disk) + len(work) > self.max_ssd:
                raise OSError("SSD page budget exhausted")
        self._open_disk()
        added = {}
        group_count = 0
        if self.fast_digest:
            def save(group):
                # Keep the verified bytes local to the I/O worker until
                # fdatasync. Other workers can already start the next reads.
                rows = [self._prepare_group(record) for record in group]
                return page_groups.store(self.ssd, self.domain, self.size, rows)
            groups = [work[i:i+self.group_pages] for i in range(0, len(work), self.group_pages)]
            for locations in self._parallel(save, groups):
                added.update(locations)
                group_count += 1
        elif len(work) == 1:
            key, data = work[0]
            self._write(self.ssd, key, self.read(key, internal=True) if data is None else data)
        else:
            self._parallel(self._persist_page, work)
        # Every file has already been fdatasynced before its rename. Only
        # acknowledge this group after the containing directory is durable.
        _sync_dir(self.ssd)
        with self.lock:
            self.groups.update(added)
            if added:
                self.stats["group_writes"] += group_count
            for key, _ in work:
                self.disk.add(key)
                if key in self.host:
                    self.redundant.add(key)
            self.stats[reason + "_ssd_writes"] += len(work)

    def save_hint(self):
        # The hint is optional. Never hold the publication lock during I/O.
        # Payload files and directory syncs have already completed.
        with self.lock:
            if not self.groups or len(self.groups) > page_groups.MAX_HINT_PAGES:
                return
            locations = self.groups.copy()
        try:
            size = page_groups.save_catalog(self.ssd, self.domain, self.size, locations)
            _sync_dir(self.ssd)
        except OSError:
            with self.lock:
                self.stats["catalog_errors"] += 1
        else:
            with self.lock:
                self.stats["catalog_bytes"] = size

    def persist(self, key, data=None, *, reason):
        self.persist_many([(key, data)], reason=reason)

    def spill_many(self, records, live, wanted):
        with self.lock:
            entries = [(k, v) for k, v in records if k not in self.host and k not in self.disk]
        if not entries:
            return
        if not self.max_ram:
            self.persist_many(entries, reason="pressure")
            return
        self.ram.mkdir(mode=0o700, parents=True, exist_ok=True)
        # Overflow only retains the free portion. A tiny RAM capacity must
        # not fragment one immutable capture into thousands of disk commits.
        stride = len(entries) if self.admission == "overflow" else self.max_ram
        for pos in range(0, len(entries), stride):
            group = entries[pos:pos+stride]
            with self.lock:
                short = len(self.host) + len(group) - self.max_ram
                if short > 0:
                    removable = []
                    for k in self.redundant:
                        if k in self.disk or (k in live and k not in wanted):
                            removable.append(k)
                            if len(removable) == short:
                                break
                    for k in removable:
                        self._drop(k)
                    short -= len(removable)
                victims, overflow = [], []
                if short > 0 and self.admission == "overflow":
                    # Take the excess directly from the existing immutable
                    # capture. Do not reread or evict another host page.
                    group, overflow = group[:-short], group[-short:]
                elif short > 0:
                    from itertools import islice
                    victims = list(islice(self.host, short))
                    self.migrants.update(victims)
                    self.migrating = victims[0]
            if victims:
                try:
                    self.persist_many([(k, None) for k in victims], reason="pressure")
                    with self.lock:
                        for k in victims:
                            self._drop(k)
                finally:
                    with self.lock:
                        self.migrating = None
                        self.migrants.clear()
            self._parallel(lambda pair: self._write(self.ram, *pair), group)
            with self.lock:
                for key, _ in group:
                    if self.fast_digest:
                        self.fast_host.add(key)
                    self.host[key] = None
                    if key in live:
                        self.redundant.add(key)
                self.stats["ram_writes"] += len(group)
            if overflow:
                self.persist_many(overflow, reason="pressure")
                with self.lock:
                    self.stats["direct_ssd_writes"] += len(overflow)

    def spill(self, key, data, live, wanted):
        self.spill_many([(key, data)], live, wanted)

    def _drop(self, key):
        path = self._path(self.ram, key)
        if key in self.fast_host:
            path = path.with_suffix(".kvb")
        path.unlink()
        self.fast_host.discard(key)
        del self.host[key]
        self.redundant.discard(key)

    def close(self):
        self.io.shutdown()
        if self._lease is not None:
            self._lease.close()
            self._lease = None


class TierCache:
    """Only the scheduler mutates slots. Checkpoint and spill share COW work.

    Device.freeze(slots) must enqueue the private copy and return a capture.
    Its fence protects subsequent reuse. Its result waits for D2H on the
    writer thread. Limit staging to 'depth' batches plus the checkpoint window.
    """

    def __init__(self, shelf, device, batch=16, depth=3):
        if min(batch, depth) < 1:
            raise ValueError("positive staging limits required")
        self.shelf, self.device, self.batch = shelf, device, batch
        self.lock = shelf.lock
        self.slots, self.live, self.pending = {}, {}, {}
        self.wanted = set()
        self.fences = {}
        self.credits = threading.BoundedSemaphore(depth)
        self.writer = ThreadPoolExecutor(1, thread_name_prefix="kv-write")
        self.snapshot = ThreadPoolExecutor(1, thread_name_prefix="kv-checkpoint")
        self.checkpoint = self.error = None
        self.checkpoint_window = 2 if shelf.fast_digest else 1
        self.committed = 0
        self.closed = False

    def _check(self):
        if self.error:
            raise RuntimeError("background KV write failed") from self.error
        if self.closed:
            raise RuntimeError("cache closed")

    def publish(self, items):
        """Call only after a successful forward or a validated clean handoff."""
        with self.lock:
            self._check()
            for slot, page in items:
                if not 0 < slot < self.device.capacity:
                    raise ValueError("null or invalid page")
                if slot in self.slots and self.slots[slot] != page:
                    raise RuntimeError("unfenced slot replacement")
                self.slots[slot] = page
                self.live.setdefault(page.key, set()).add(slot)
                if page.key in self.shelf.host:
                    self.shelf.redundant.add(page.key)

    def prefix(self, keys, *, start=0, stop=None):
        with self.lock:
            self._check()
            if not (self.live or self.pending or self.shelf.host or self.shelf.disk):
                return []
            if start or stop is not None:
                keys = keys[start:stop]
            found = []
            for k in keys:
                if (k not in self.live and k not in self.pending
                        and k not in self.shelf.host and k not in self.shelf.disk):
                    break
                found.append(k)
            return found

    def _enqueue(self, copies, checkpoint):
        capture = self.device.freeze([slot for slot, _ in copies])
        self.shelf.stats["checkpoint_copies" if checkpoint else "cow_copies"] += len(copies)
        job = self.writer.submit(self._write_batch, capture, copies, checkpoint)
        for slot, key in copies:
            self.pending[key] = job
            self.fences[slot] = capture.fence
        return job

    def _write_batch(self, capture, copies, checkpoint):
        try:
            data = capture.result()
            pairs = [(k, buf) for (_, k), buf in zip(copies, data, strict=True)]
            # Snapshot the classification only. A later checkpoint always
            # submits its commit barrier after this FIFO job.
            with self.lock:
                durable = [r for r in pairs if r[0] in self.wanted]
                spill = [r for r in pairs if r[0] not in self.wanted]
            if durable:
                self.shelf.persist_many(durable, reason="checkpoint")
            if spill:
                self.shelf.spill_many(spill, self.live, self.wanted)
            with self.lock:
                for key, _ in pairs:
                    del self.pending[key]
        except BaseException as e:
            with self.lock:
                self.error = e
            raise
        finally:
            if not checkpoint:
                self.credits.release()

    def retire(self, slots, retained=()):
        """Retain only the last HBM copy of a page with no lower copy."""
        fences = []
        for offset in range(0, len(slots), self.batch):
            group = slots[offset:offset+self.batch]
            with self.lock:
                self._check()
                if not any(i in self.slots for i in group):
                    continue
            # Never wait for a writer credit while holding its index lock.
            if not self.credits.acquire(blocking=False):
                begin = time.perf_counter_ns()
                self.credits.acquire()
                self.shelf.stats["backpressure_ns"] += time.perf_counter_ns() - begin
            queued = False
            try:
                with self.lock:
                    self._check()
                    copies = []
                    for slot in group:
                        page = self.slots.pop(slot, None)
                        if page is None:
                            continue
                        key = page.key
                        self.live[key].remove(slot)
                        if self.live[key]:
                            continue
                        del self.live[key]
                        if key not in self.shelf.disk:
                            self.shelf.redundant.discard(key)
                        if (key not in retained and key not in self.pending and key not in self.shelf.host
                                and key not in self.shelf.disk):
                            copies.append((slot, key))
                    if copies:
                        self._enqueue(copies, False)
                        queued = True
                    for slot in group:
                        fence = self.fences.pop(slot, None)
                        if fence is not None:
                            fences.append(fence)
            finally:
                if not queued:
                    self.credits.release()
        return fences

    def _stage(self, records):
        keys = [k for _, k in records]
        if records and hasattr(self.device, "staging"):
            buf, rows = self.device.staging(len(records))
            data = self.shelf.read_many(keys, rows)
            with self.lock:
                self.shelf.stats["pinned_reads"] += len(records)
            return buf, data
        return None, self.shelf.read_many(keys)

    def _upload(self, gpu, incoming, buf):
        if buf is None:
            self.device.restore(gpu, incoming)
        else:
            self.device.restore(gpu, incoming, staged=buf)

    def exchange(self, recycled, loads):
        """Exchange incoming and outgoing pages before the model may write.

        Only the synchronous model thread invokes this method. Staging a
        promoted tmpfs page frees its place for the displaced GPU page. This
        avoids a transient SSD spill when the combined working set fits.
        """
        if not loads:
            # Fresh prefill normally allocates only untouched slots. Slot
            # ownership, not a monotonic allocator assumption, proves this.
            if isinstance(recycled, (tuple, list)):
                with self.lock:
                    self._check()
                    if self.slots.keys().isdisjoint(recycled) and self.fences.keys().isdisjoint(recycled):
                        self.shelf.stats["untouched_slots"] += len(recycled)
                        return
            self.device.wait(self.retire(list(dict.fromkeys(recycled))))
            return
        remaining = dict.fromkeys(recycled)
        if len({d for d, k in loads}) != len(loads) or any(
                d not in remaining or not 0 < d < self.device.capacity for d, k in loads):
            raise ValueError("external load outside the new allocation")
        # If the allocator had to create private destinations for a shared
        # nonresident prefix, validate and upload each immutable key once.
        # Publish nothing until all copies and the forward have succeeded.
        if len(loads) > 1 and hasattr(self.device, "move"):
            owners, extra = {}, []
            for dst, key in loads:
                first = owners.setdefault(key, dst)
                if first != dst:
                    extra.append((dst, first))
            if extra:
                loads = [(d, k) for k, d in owners.items()]
                self._exchange_unique(remaining, loads)
                # Extra slots have already been retired, including their
                # COW fences. Sources and destinations are disjoint.
                for off in range(0, len(extra), self.batch):
                    self.device.restore(extra[off:off+self.batch], [])
                with self.lock:
                    self.shelf.stats["fanout_pages"] += len(extra)
                    self.shelf.stats["gpu_copies"] += len(extra)
                return
        self._exchange_unique(remaining, loads)

    def _exchange_unique(self, remaining, loads):
        count = Counter(k for d, k in loads)
        deferred = []
        for offset in range(0, len(loads), self.batch):
            candidates = []
            with self.lock:
                self._check()
                for dst, key in loads[offset:offset+self.batch]:
                    if (key not in self.shelf.host or key in self.shelf.migrants
                            or key in self.live or key in self.pending or key in self.wanted
                            or count[key] != 1):
                        deferred.append((dst, key))
                    else:
                        candidates.append((dst, key))
            buf, data = self._stage(candidates)
            incoming = []
            with self.lock:
                self._check()
                for (dst, key), payload in zip(candidates, data, strict=True):
                    # A migration can finish while reading. Drop only an
                    # ordinary RAM resident, never a snapshot or migration source.
                    if (key in self.shelf.host and key not in self.shelf.migrants
                            and key not in self.wanted and key not in self.pending
                            and key not in self.live):
                        self.shelf._drop(key)
                        self.shelf.stats["ram_promotions"] += 1
                    incoming.append((dst, payload))
                    del remaining[dst]
            if incoming:
                self.device.wait(self.retire([d for d, _ in incoming]))
                self._upload([], incoming, buf)
        # Keep GPU-resident suffixes on device even when allocation permutes
        # physical IDs. A checkpoint still owns its old versions until frozen.
        gpu, lower, keep = [], [], set()
        with self.lock:
            self._check()
            for dst, key in deferred:
                if key in self.live:
                    gpu.append((dst, next(iter(self.live[key]))))
                    if key not in self.wanted:
                        keep.add(key)
                else:
                    lower.append((dst, key))
        if lower and not gpu:
            # No device permutation depends on another destination. Let
            # verified reads overlap COW writes one bounded batch at a time.
            for start in range(0, len(lower), self.batch):
                part = lower[start:start+self.batch]
                for dst, _ in part:
                    del remaining[dst]
                self.device.wait(self.retire([dst for dst, _ in part]))
                self.restore(part)
            self.device.wait(self.retire(list(remaining)))
            return
        self.device.wait(self.retire(list(remaining), keep))
        if gpu:
            self.device.move(gpu, self.batch)
            with self.lock:
                self.shelf.stats["gpu_copies"] += sum(d != s for d, s in gpu)
        if lower:
            self.restore(lower)

    def restore(self, loads):
        """Resolve sources after all allocations, including recycled sources."""
        for offset in range(0, len(loads), self.batch):
            host, gpu = [], []
            for slot, key in loads[offset:offset+self.batch]:
                with self.lock:
                    self._check()
                    if slot in self.slots or not 0 < slot < self.device.capacity:
                        raise ValueError("cannot overwrite a live page")
                    if key in self.live:
                        gpu.append((slot, next(iter(self.live[key]))))
                        continue
                    job = self.pending.get(key)
                if job is not None:
                    job.result()
                host.append((slot, key))
            buf, data = self._stage(host)
            self._upload(gpu, [(slot, page) for (slot, _), page in zip(host, data, strict=True)], buf)
            with self.lock:
                self.shelf.stats["gpu_copies"] += len(gpu)

    def checkpoint_async(self):
        """Reserve a point-in-time set of immutable keys, never physical IDs."""
        with self.lock:
            self._check()
            if self.checkpoint and not self.checkpoint.done():
                raise RuntimeError("checkpoint already running")
            # Preserve publication order so adjacent requests can read
            # contiguous extents, even when Python hash randomization changes.
            ordered = dict.fromkeys(self.shelf.host)
            ordered.update(dict.fromkeys(self.pending))
            ordered.update(dict.fromkeys(self.live))
            keys = [k for k in ordered if k not in self.shelf.disk]
            if len(keys) + len(self.shelf.disk) > self.shelf.max_ssd:
                raise OSError("checkpoint exceeds SSD budget")
            self.wanted.update(keys)
            self.checkpoint = self.snapshot.submit(self._checkpoint, keys)
            return self.checkpoint

    def _checkpoint(self, keys):
        # A second, independent freeze can overlap the preceding file sync.
        # Join all outstanding barriers before unpinning even on failure.
        barriers = deque()
        try:
            for offset in range(0, len(keys), self.batch):
                group = keys[offset:offset+self.batch]
                with self.lock:
                    self._check()
                    copies = [(next(iter(self.live[k])), k) for k in group
                              if k not in self.pending and k not in self.shelf.host
                              and k not in self.shelf.disk]
                    if copies:
                        self._enqueue(copies, True)
                    # The writer is FIFO. All producers of these keys precede
                    # this barrier, even if recycling beat the snapshot thread.
                    barriers.append(self.writer.submit(self._commit, group))
                if len(barriers) >= self.checkpoint_window:
                    barriers.popleft().result()
            while barriers:
                barriers.popleft().result()
            if keys and self.shelf.fast_digest:
                self.shelf.save_hint()
            with self.lock:
                self._check()
                self.committed += 1
            return len(keys)
        except BaseException as e:
            with self.lock:
                self.error = e
            raise
        finally:
            for pending in barriers:
                pending.exception()
            with self.lock:
                self.wanted.clear()

    def _commit(self, keys):
        with self.lock:
            self._check()
        self.shelf.persist_many([(k, None) for k in keys], reason="checkpoint")

    def drain(self):
        if self.checkpoint is not None:
            self.checkpoint.result()
        self.writer.submit(lambda: None).result()
        with self.lock:
            self._check()

    def status(self):
        with self.lock:
            return dict(self.shelf.stats, io_threads=self.shelf.workers, admission=self.shelf.admission,
                        batch=self.batch, page_bytes=self.shelf.size,
                        tier_format="packed" if self.shelf.fast_digest else "legacy",
                        packed_pages=len(self.shelf.groups), checkpoint_window=self.checkpoint_window,
                        group_pages=self.shelf.group_pages if self.shelf.fast_digest else 0,
                        gpu_slots=len(self.slots), gpu_keys=len(self.live),
                        ram_pages=len(self.shelf.host), ssd_pages=len(self.shelf.disk),
                        pending=len(self.pending), failed=self.error is not None,
                        checkpoints_acked=self.committed,
                        checkpoint_active=bool(self.checkpoint and not self.checkpoint.done()))

    def close(self):
        if self.closed:
            return
        try:
            self.drain()
        finally:
            self.snapshot.shutdown()
            self.writer.shutdown()
            self.shelf.close()
            self.closed = True
