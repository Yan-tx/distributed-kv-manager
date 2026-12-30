"""Versioned immutable SSD files for a single locked TierCache namespace.

Only the Shelf coordinator publishes. A 4 KiB directory precedes contiguous
whole pages. SHA-256 binds the directory to its filename and model domain.
BLAKE3-256 binds each data page to its key and domain, including RAM pages.
The vLLM prefix keys and the R10.10 one-file-per-page format are unchanged.
"""
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import struct
import tempfile
import time

BLOCK = 4096
HEADER = struct.Struct("<8sQQ")
MAGIC = b"DKVPACK1"
LIMIT = (BLOCK - HEADER.size) // 64


@dataclass(frozen=True, slots=True)
class Location:
    path: Path
    offset: int
    length: int
    digest: bytes
    stamp: tuple


def choose(layout):
    if layout not in ("auto", "legacy", "packed"):
        raise ValueError("expected auto, legacy or packed")
    if layout == "legacy":
        return None
    try:
        from blake3 import blake3
    except ModuleNotFoundError as exc:
        if layout == "packed" or exc.name != "blake3":
            raise
        return None
    return blake3


def page_digest(blake3, domain, key, data):
    state = blake3(b"DKV-PAGE-V1\x00" + domain + key)
    state.update(data)
    return state.digest()


def filename(domain, header):
    return hashlib.sha256(domain + header).hexdigest() + ".kvp"


def locate(path, header, count, size, identity):
    length = BLOCK + count * size
    for i in range(count):
        pos = HEADER.size + i * 64
        key, digest = header[pos:pos+32], header[pos+32:pos+64]
        yield key, Location(path, BLOCK + i * size, length, digest, identity)


# Rebuildable checkpoint hint. A key only enters the index when its actual
# file is present. New or changed files always take the full validation path.
CATALOG = ".dkv-index-v1"
MAX_HINT_PAGES = 131072
RECORD = struct.Struct("<QQqB")


def stamp(st):
    return st.st_dev, st.st_ino, st.st_ctime_ns


def catalog_digest(domain, size, raw):
    h = hashlib.sha256(b"dkv-index-v1" + domain + struct.pack("<Q", size))
    h.update(raw)
    return h.digest()


def save_catalog(root, domain, size, locations):
    # Versions are immutable. A partial snapshot is safe because the
    # directory is still enumerated and unmatched pages go through inspect.
    from itertools import groupby
    data = bytearray()
    newest = -1
    for path, entries in groupby(locations.items(), lambda item: item[1].path):
        group = list(entries)
        newest = max(newest, group[0][1].stamp[2])
        data.extend(RECORD.pack(*group[0][1].stamp, len(group)))
        for key, where in group:
            data.extend(key)
            data.extend(where.digest)
    fd, tmp = tempfile.mkstemp(suffix=".part", dir=root)
    try:
        with os.fdopen(fd, 'wb', buffering=0) as f:
            write_all(f.fileno(), [catalog_digest(domain, size, data), data])
            # Linux filesystems may assign the same ctime to a group, its
            # catalog and an immediate rewrite. Advance only the optional
            # catalog file, never the immutable payload. Bound the wait and
            # let readers re-inspect any stamps that remain ambiguous.
            for delay in (0.0005, 0.001, 0.002, 0.004):
                if os.fstat(f.fileno()).st_ctime_ns > newest:
                    break
                time.sleep(delay)
                os.utime(f.fileno(), None)
            os.fdatasync(f.fileno())
        os.replace(tmp, root / CATALOG)
    finally:
        Path(tmp).unlink(missing_ok=True)
    return len(data) + 32


def hints(root, domain, size, limit):
    try:
        with (root / CATALOG).open("rb") as f:
            upper = (RECORD.size + 64) * min(limit, MAX_HINT_PAGES)
            info = os.fstat(f.fileno())
            published = min(info.st_ctime_ns, info.st_mtime_ns)
            if not 32 < info.st_size <= upper + 32:
                return {}
            digest = f.read(32)
            raw = f.read(upper + 1)
        if len(raw) > upper or digest != catalog_digest(domain, size, raw):
            return {}
        pos = 0
        result = {}
        while pos < len(raw):
            dev, ino, changed, count = RECORD.unpack_from(raw, pos)
            pos += RECORD.size
            end = pos + count * 64
            if not 1 <= count <= LIMIT or end > len(raw):
                return {}
            # Also reject conflicting hints from pre-barrier catalogs.
            if changed >= published:
                pos = end
                continue
            head = HEADER.pack(MAGIC, size, count) + raw[pos:end]
            # Only keep the compact bytes in RAM.
            result[filename(domain, head.ljust(BLOCK, b"\0"))] = (
                head, count, (dev, ino, changed))
            pos = end
        return result
    except (OSError, struct.error):
        return {}


def read_index(root, domain, size, limit, parallel, stats):
    # Header reads can fault on cold restart. Bound both the temporary path
    # list and outstanding futures, sharing the existing page worker pool.
    from itertools import islice
    def inspect(path):
        with path.open("rb") as f:
            header = f.read(BLOCK)
            if len(header) != BLOCK or path.name != filename(domain, header):
                raise IOError("corrupt KV group directory " + path.name)
            info = os.fstat(f.fileno())
            magic, dim, count = HEADER.unpack_from(header)
            if (magic != MAGIC or dim != size or not 1 <= count <= LIMIT or
                    info.st_size != BLOCK + size * count):
                raise IOError("invalid KV group geometry " + path.name)
        return path, header, count, stamp(info)

    index = {}
    catalog = hints(root, domain, size, limit) if root.is_dir() else {}
    files = root.glob("*.kvp")
    while paths := list(islice(files, 128)):
        ready, missed = [], []
        for path in paths:
            row = catalog.pop(path.name, None)
            if row:
                header, count, identity = row
                current = path.stat()
                if current.st_size == BLOCK + size * count and stamp(current) == identity:
                    ready.append((path, header, count, identity))
                    stats["catalog_hits"] += count
                    continue
            missed.append(path)
        ready.extend(parallel(inspect, missed))
        for path, header, count, identity in ready:
            if len(index) + count > limit:
                raise ValueError("existing tier exceeds requested capacity")
            for key, where in locate(path, header, count, size, identity):
                if key in index:
                    raise IOError("ambiguous grouped KV page " + key.hex())
                index[key] = where
    return index


def write_all(fd, parts):
    # writev can return short even on regular files. Do not concatenate payloads.
    pending = [memoryview(v).cast('B') for v in parts]
    while pending:
        n = os.writev(fd, pending)
        if n <= 0:
            raise OSError("short KV group write")
        while pending and n >= len(pending[0]):
            n -= len(pending.pop(0))
        if n:
            pending[0] = pending[0][n:]


def store(root, domain, size, rows):
    count = len(rows)
    if not 1 <= count <= LIMIT:
        raise ValueError("invalid KV group count")
    header = bytearray(BLOCK)
    HEADER.pack_into(header, 0, MAGIC, size, count)
    for i, (key, data, digest) in enumerate(rows):
        if len(key) != 32 or len(digest) != 32 or len(data) != size:
            raise ValueError("incomplete KV group")
        pos = HEADER.size + 64*i
        header[pos:pos+64] = key + digest
    path = root / filename(domain, header)
    fd, tmp = tempfile.mkstemp(suffix=".part", dir=root)
    try:
        with os.fdopen(fd, 'wb', buffering=0) as f:
            write_all(f.fileno(), [header, *(data for _, data, _ in rows)])
            os.fdatasync(f.fileno())
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)
    # Directory fsync and in-memory publication are the coordinator's job.
    return dict(locate(path, bytes(header), count, size, stamp(path.stat())))
