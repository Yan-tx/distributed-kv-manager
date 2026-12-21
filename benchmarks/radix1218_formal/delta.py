"""Locate differences in the Qwen BF16 records identified by digest.py, before cleanup."""

import argparse
import json
import struct
import zlib
from pathlib import Path

import numpy as np
from digest import HEADER, REF


def offsets(stream, keys):
    found = {}
    while header := stream.read(HEADER.size):
        magic, version, plen, size, crc = HEADER.unpack(header)
        assert magic == b"APND" and version == 1
        key = stream.read(plen).decode()
        start = stream.tell()
        if key in keys:
            if size == REF.size:
                magic, target, n, crc = REF.unpack(stream.read(size))
                assert magic == b"AREF"
                found[key] = target, n, crc
            else:
                found[key] = start, size, crc
            if len(found) == len(keys):
                break
        stream.seek(start + size)
    assert found.keys() == keys
    return found


def tensor(f, where):
    start, size, crc = where
    f.seek(start)
    data = f.read(size)
    assert len(data) == size and zlib.crc32(data) == crc
    assert struct.unpack_from("<4sBBBIII", data) == (b"KVBN", 1, 2, 3, 2, 2048, 512)
    bits = np.frombuffer(data, dtype="<u2", offset=19).reshape((2, 2048, 512))
    return (bits.astype("<u4") << 16).view("<f4")


def compare(folder, tag_a, tag_b):
    a, b = [
        json.loads(Path("/exp", t + ".digest.json").read_text()) for t in [tag_a, tag_b]
    ]
    assert a.keys() == b.keys()
    changed = {k for k in a if a[k] != b[k]}
    n = values = unequal = nonfinite = positions = 0
    absolute_sum = largest = 0.0
    bounds = []
    for layer in range(28):
        keys = {k for k in changed if f".layers.{layer}." in k}
        if not keys:
            continue
        name = f"layer.{layer}.kvlog"
        with (
            (folder / tag_a / "remote_dir" / name).open("rb") as fa,
            (folder / tag_b / "remote_dir" / name).open("rb") as fb,
        ):
            x = offsets(fa, keys)
            y = offsets(fb, keys)
            for k in sorted(keys):
                first = tensor(fa, x[k])
                second = tensor(fb, y[k])
                n += 1
                values += first.size
                nonfinite += int((~np.isfinite(first) | ~np.isfinite(second)).sum())
                diff = np.abs(first - second)
                unequal += int(np.count_nonzero(diff))
                absolute_sum += float(diff.sum(dtype=np.float64))
                largest = max(largest, float(diff.max()))
                ix = np.flatnonzero(np.any(diff != 0, axis=(0, 2)))
                positions += len(ix)
                if len(ix):
                    bounds.extend((int(ix.min()), int(ix.max())))
    assert n == len(changed)
    return {
        "changed_records_including_warmup": n,
        "elements_in_those_records": values,
        "unequal_values": unequal,
        "nonfinite_pairs": nonfinite,
        "max_abs": largest,
        "mean_abs": absolute_sum / values if values else None,
        "changed_layer_token_positions": positions,
        "first_local_token": min(bounds, default=None),
        "last_local_token": max(bounds, default=None),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tag_a")
    ap.add_argument("tag_b")
    args = ap.parse_args()
    print(json.dumps(compare(Path("/fast"), args.tag_a, args.tag_b), indent=2))
