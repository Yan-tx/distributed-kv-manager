"""Read new append records independently of both V1 stores and their manifests."""

import os
import struct
import zlib
from pathlib import Path

from digest import HEADER, REF

# BF16 keys followed by values, each with 2048 tokens and four 128-wide heads.
RAW = struct.pack("<4sBBBIII", b"KVBN", 1, 2, 3, 2, 2048, 512)
SIZE = len(RAW) + 2 * 2048 * 512 * 2


class Log:
    def __init__(self, path):
        self.path = Path(path)
        self.pos = 0
        self.entries = {}
        self.targets = {}

    def scan(self, expected, *, sizes=None):
        with self.path.open("rb") as f:
            f.seek(self.pos)
            new = set()
            while header := f.read(HEADER.size):
                magic, version, plen, size, crc = HEADER.unpack(header)
                assert magic == b"APND" and version == 1 and 0 < plen < 4096
                key = f.read(plen).decode()
                assert key not in self.entries, (self.path, key, "duplicate")
                offset = f.tell()
                if size == REF.size:
                    magic, offset, size, crc = REF.unpack(f.read(size))
                    assert magic == b"AREF" and self.targets[offset] == (size, crc)
                else:
                    self.targets[offset] = (size, crc)
                    f.seek(size, os.SEEK_CUR)
                assert size == (SIZE if sizes is None else sizes[key])
                self.entries[key] = (offset, size, crc)
                new.add(key)
            assert f.tell() == os.fstat(f.fileno()).st_size
            self.pos = f.tell()
            assert new == expected, (self.path, new ^ expected)

    def read(self, key):
        offset, size, crc = self.entries[key]
        with self.path.open("rb") as f:
            f.seek(offset)
            data = f.read(size)
        assert len(data) == size and data.startswith(RAW) and zlib.crc32(data) == crc
        return data
