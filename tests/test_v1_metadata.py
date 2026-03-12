from __future__ import annotations

from dataclasses import dataclass

from distributed_kv_manager.metadata.v1.metadata import V1MetadataClient


@dataclass
class _FakeMeta:
    status: int = 1
    expired: bool = False

    def is_expired(self) -> bool:
        return self.expired


class _FakeManager:
    def __init__(self, data: dict[str, _FakeMeta | None]) -> None:
        self._data = data
        self.calls: list[str] = []

    def get_metadata(self, key: str):
        self.calls.append(key)
        return self._data.get(key)

    def put_metadata(self, key: str, meta, replicate: bool = True) -> None:
        self._data[key] = meta


def test_hash_exists_batch_uses_cache_for_repeated_lookup():
    manager = _FakeManager(
        {
            "/cache/h1": _FakeMeta(status=1, expired=False),
            "/cache/h2": None,
        }
    )
    client = V1MetadataClient(manager, default_expire=0)
    client._access_update_interval_sec = 0

    first = client.hash_exists_batch(["/cache/h1", "/cache/h2"])
    second = client.hash_exists_batch(["/cache/h1", "/cache/h2"])

    assert first == [True, False]
    assert second == [True, False]
    assert manager.calls == ["/cache/h1", "/cache/h2"]


def test_hash_exists_batch_handles_expired_entries():
    manager = _FakeManager(
        {
            "/cache/h1": _FakeMeta(status=1, expired=True),
            "/cache/h2": _FakeMeta(status=0, expired=False),
            "/cache/h3": _FakeMeta(status=1, expired=False),
        }
    )
    client = V1MetadataClient(manager, default_expire=0)

    out = client.hash_exists_batch(["/cache/h1", "/cache/h2", "/cache/h3"])

    assert out == [False, False, True]
