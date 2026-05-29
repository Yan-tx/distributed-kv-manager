from distributed_kv_manager.storage.v1.hash_cached_storage import (
    V1HashCachedStorage,
    V1HashDRAMCache,
)


def test_oversize_group_does_not_evict_existing_hot_group():
    cache = V1HashDRAMCache(capacity_bytes=10)

    assert cache.put("hot/a", b"1111")
    assert cache.put("big/a", b"222222")

    assert not cache.put("big/b", b"333333")

    assert cache.get("hot/a") == b"1111"
    assert cache.get("big/a") is None
    stats = cache.stats()
    assert stats["oversize_bypass"] == 1
    assert stats["evicted_groups"] == 1


def test_read_only_admission_skips_upload_cache_and_caches_reads():
    class _Backend:
        def __init__(self):
            self.data = {}
            self.download_calls = []

        def upload(self, file_path: str, data: bytes) -> bool:
            self.data[file_path] = data
            return True

        def download(self, file_path: str):
            self.download_calls.append(file_path)
            return self.data.get(file_path)

    backend = _Backend()
    storage = V1HashCachedStorage(
        backend,
        capacity_bytes=32,
        admission_policy="read_only",
    )

    assert storage.upload("hash/a", b"cached-after-read")
    assert storage.cache_stats()["write_bypass"] == 1

    assert storage.download("hash/a") == b"cached-after-read"
    assert storage.download("hash/a") == b"cached-after-read"

    assert backend.download_calls == ["hash/a"]
    stats = storage.cache_stats()
    assert stats["hits"] == 1
    assert stats["admitted"] == 1


def test_scan_protect_preserves_existing_group_on_one_pass_scan():
    cache = V1HashDRAMCache(capacity_bytes=10, admission_policy="scan_protect")

    assert cache.put("hot/a", b"111111")
    assert not cache.put("cold/a", b"222222")

    assert cache.get("hot/a") == b"111111"
    assert cache.get("cold/a") is None
    assert cache.stats()["scan_bypass"] == 1
