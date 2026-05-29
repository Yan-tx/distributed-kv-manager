#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field

from distributed_kv_manager.storage.v1.hash_cached_storage import V1HashCachedStorage


@dataclass
class _Backend:
    data: dict[str, bytes] = field(default_factory=dict)
    upload_calls: int = 0
    download_calls: int = 0
    upload_bytes: int = 0
    download_bytes: int = 0

    def upload(self, file_path: str, data: bytes) -> bool:
        self.upload_calls += 1
        self.upload_bytes += len(data)
        self.data[file_path] = data
        return True

    def download(self, file_path: str):
        self.download_calls += 1
        data = self.data.get(file_path)
        if data is not None:
            self.download_bytes += len(data)
        return data

    def download_batch(self, file_paths: list[str]):
        return [self.download(path) for path in file_paths]


def _payload(size: int, seed: int) -> bytes:
    value = seed % 251
    return bytes([value]) * size


def run_policy(
    policy: str,
    *,
    capacity_bytes: int,
    layer_bytes: int,
    hot_layers: int,
    cold_prefixes: int,
    cold_layers: int,
    hot_replays: int,
) -> dict:
    backend = _Backend()
    storage = V1HashCachedStorage(
        backend,
        capacity_bytes=capacity_bytes,
        admission_policy=policy,
    )

    hot_paths = [f"hot/layer_{i}.bin" for i in range(hot_layers)]
    for i, path in enumerate(hot_paths):
        backend.data[path] = _payload(layer_bytes, i)

    # Warm the hot prefix by reading it once.
    for path in hot_paths:
        assert storage.download(path) is not None
    warm_backend_downloads = backend.download_calls

    # Simulate materializing a long one-pass working set. Upload admission can
    # evict the hot prefix even though these cold prefixes are not replayed.
    start = time.perf_counter()
    for prefix_idx in range(cold_prefixes):
        for layer_idx in range(cold_layers):
            path = f"cold_{prefix_idx}/layer_{layer_idx}.bin"
            storage.upload(path, _payload(layer_bytes, prefix_idx + layer_idx))
    upload_elapsed_ms = (time.perf_counter() - start) * 1000.0

    before_replay_downloads = backend.download_calls
    for _ in range(hot_replays):
        for path in hot_paths:
            assert storage.download(path) is not None
    replay_backend_downloads = backend.download_calls - before_replay_downloads

    stats = storage.cache_stats()
    return {
        "policy": policy,
        "capacity_bytes": capacity_bytes,
        "hot_prefix_bytes": hot_layers * layer_bytes,
        "cold_stream_bytes": cold_prefixes * cold_layers * layer_bytes,
        "warm_backend_downloads": warm_backend_downloads,
        "replay_backend_downloads": replay_backend_downloads,
        "upload_elapsed_ms": round(upload_elapsed_ms, 3),
        "cache_stats": stats,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--policies",
        default="always,read_only,scan_protect,read_only_scan_protect",
    )
    parser.add_argument("--capacity-bytes", type=int, default=1024 * 1024)
    parser.add_argument("--layer-bytes", type=int, default=64 * 1024)
    parser.add_argument("--hot-layers", type=int, default=8)
    parser.add_argument("--cold-prefixes", type=int, default=64)
    parser.add_argument("--cold-layers", type=int, default=8)
    parser.add_argument("--hot-replays", type=int, default=4)
    args = parser.parse_args()

    policies = [p.strip() for p in args.policies.split(",") if p.strip()]
    rows = [
        run_policy(
            policy,
            capacity_bytes=args.capacity_bytes,
            layer_bytes=args.layer_bytes,
            hot_layers=args.hot_layers,
            cold_prefixes=args.cold_prefixes,
            cold_layers=args.cold_layers,
            hot_replays=args.hot_replays,
        )
        for policy in policies
    ]
    print(json.dumps(rows, ensure_ascii=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
