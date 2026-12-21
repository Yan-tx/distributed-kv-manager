"""Independently verify each append payload, including backreferences, without loading the model."""

import argparse
import hashlib
import json
import struct
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HEADER = struct.Struct("<4sIIQI")
REF = struct.Struct("<4sQII")


def verify(path):
    offsets = {}
    with path.open("rb") as f:
        while header := f.read(HEADER.size):
            magic, version, plen, size, crc = HEADER.unpack(header)
            assert magic == b"APND" and version == 1 and 0 < plen < 4096
            key = f.read(plen).decode()
            off = f.tell()
            assert 0 < size <= 2048 * 2048 + 19
            data = f.read(size)
            assert len(data) == size
            if size == REF.size:
                magic, target, size, crc = REF.unpack(data)
                assert magic == b"AREF" and (size, crc) == offsets[target][:2]
                sha = offsets[target][2]
            else:
                assert data[:4] == b"KVBN" and zlib.crc32(data) == crc, (path, key)
                sha = hashlib.sha256(data).hexdigest()
                offsets[off] = (size, crc, sha)
            yield key, [size, sha]


def read_layer(path):
    return list(verify(path))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run", type=Path)
    ap.add_argument("--fast", action="store_true")
    args = ap.parse_args()
    result = {}
    folder = Path("/fast") / args.run.name if args.fast else args.run
    paths = [folder / "remote_dir" / f"layer.{i}.kvlog" for i in range(28)]
    with ThreadPoolExecutor(max_workers=6 if args.fast else 1) as pool:
        for layer, entries in enumerate(pool.map(read_layer, paths)):
            for key, value in entries:
                assert key.endswith(f"/model.layers.{layer}.self_attn.attn.kvbin")
                assert key not in result, key
                result[key] = value
    dest = args.run.parent / (args.run.name + ".digest.json")
    dest.write_text(json.dumps(result, sort_keys=True))
    print(args.run, len(result), sum(v[0] for v in result.values()))


if __name__ == "__main__":
    main()
