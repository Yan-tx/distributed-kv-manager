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
        self._raw: dict[str, bytes] = {}
        self.calls: list[str] = []

    def get_metadata(self, key: str):
        self.calls.append(key)
        return self._data.get(key)

    def put_metadata(self, key: str, meta, replicate: bool = True) -> None:
        self._data[key] = meta

    def get_raw(self, key: str):
        return self._raw.get(key)

    def put_raw(self, key: str, value: bytes, replicate: bool = True) -> None:
        self._raw[key] = value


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


def test_mark_hash_stored_writes_frontier_sideband():
    manager = _FakeManager({})
    client = V1MetadataClient(manager, default_expire=0)

    client.mark_hash_stored(
        "/cache/h1",
        num_tokens=128,
        file_size=4096,
        readiness="PARTIAL_READY",
        capsule_id="capsule-a",
        frontier_version=3,
    )

    state = client.get_frontier_state("/cache/h1")
    assert state is not None
    assert state["readiness"] == "PARTIAL_READY"
    assert state["capsule_id"] == "capsule-a"
    assert state["frontier_version"] == 3
    assert state["num_tokens"] == 128


def test_mark_hash_writing_can_transition_to_ready():
    manager = _FakeManager({})
    client = V1MetadataClient(manager, default_expire=0)

    client.mark_hash_writing("/cache/h1", num_tokens=128)

    writing = client.get_frontier_state("/cache/h1")
    assert writing is not None
    assert writing["readiness"] == "WRITING"
    assert writing["num_tokens"] == 128
    assert client.hash_exists("/cache/h1")

    client.mark_hash_stored("/cache/h1", num_tokens=128, file_size=4096)

    ready = client.get_frontier_state("/cache/h1")
    assert ready is not None
    assert ready["readiness"] == "FULL_READY"
    assert ready["file_size"] == 4096


def test_prefix_capsule_and_frontier_stats_sidebands_roundtrip():
    manager = _FakeManager({})
    client = V1MetadataClient(manager, default_expire=0)

    client.put_prefix_capsule("capsule-a", {"model_id": "m", "schema_version": 1})
    client.put_frontier_stats("capsule-a", {"fanout_count": 2})

    assert client.get_prefix_capsule("capsule-a") == {
        "model_id": "m",
        "schema_version": 1,
    }
    assert client.get_frontier_stats("capsule-a") == {"fanout_count": 2}
