"""Test the synchronous append publication path without a GPU or external etcd."""

import json
import threading
from types import SimpleNamespace

import pytest

from distributed_kv_manager.metadata.etcd import KVMetadata, KVMetadataManager
from distributed_kv_manager.metadata.v1.metadata import V1MetadataClient


def make_engine(n=1, *, fail=False):
    from distributed_kv_manager.engine.v1.v1_engine import V1KVEngineImpl, _PendingMeta

    engine = object.__new__(V1KVEngineImpl)
    commits = []

    def transaction(compare, success, failure):
        assert compare == failure == []
        if fail:
            return False, []
        commits.append(dict(success))
        return True, []

    client = SimpleNamespace(
        transactions=SimpleNamespace(put=lambda key, data: (key, data)),
        transaction=transaction,
    )
    manager = object.__new__(KVMetadataManager)
    manager.endpoints = ["single"]
    manager.prefix = "/test"
    manager.connection_pool = SimpleNamespace(get_connection=lambda: client)
    engine._v1_meta = V1MetadataClient(manager)
    engine._async_store_publish = False
    engine._batch_publish = True
    engine._expected_append_layers = {"a", "b"}
    engine._pending_meta = {}
    engine._offset_manifest_pending = {}
    engine._offset_meta_cache = {}
    engine._offset_manifest_cache = {}
    engine._offset_manifest_cache_max = 128
    engine._write_committed_tokens = {}
    engine._write_reserved_tokens = {}
    engine._pending_store_revision = 0
    for name in (
        "pending_meta",
        "pending_write",
        "offset_meta_cache",
        "offset_manifest",
        "pending_store",
    ):
        setattr(engine, f"_{name}_lock", threading.Lock())
    for i in range(n):
        folder = f"/cache/h{i}"
        paths = {name: f"h{i}/{name}.kvbin" for name in ("a", "b")}
        engine._pending_meta[folder] = _PendingMeta(2048, 20, False, paths)
        manifest = {name: (path, 40, 10, "raw") for name, path in paths.items()}
        engine._offset_manifest_pending[f"h{i}"] = manifest
        engine._offset_manifest_cache[f"h{i}"] = manifest
        for path in paths.values():
            engine._write_committed_tokens[path] = 2048
            engine._offset_meta_cache[path] = (40, 10, "raw")
    return engine, commits


def test_complete_prefix_in_one_transaction():
    e, commits = make_engine(33)
    e._finalize_pending_meta()
    assert [len(c) for c in commits] == [96, 3]
    for i in range(33):
        c = commits[i // 32]
        m = KVMetadata.unpack(c[f"/test/cache/h{i}"])
        state = json.loads(c[f"/test/research/frontier_state/%2Fcache%2Fh{i}"])
        manifest = json.loads(c[f"/test/__manifest__/h{i}"])
        assert set(manifest["layers"]) == {"a", "b"}
        assert state["readiness"] == "FULL_READY"
        assert state["file_size"] == m.file_size == 20
        assert state["num_tokens"] == int(m.token_idx) == 2048
        assert m.status == 1 and m.file_path == f"/cache/h{i}"
        assert e._v1_meta._get_cached_hash_exists(m.file_path) is True
    e._finalize_pending_meta()
    assert len(commits) == 2


@pytest.mark.parametrize(
    "fault", ["failed", "missing", "offset", "wrong_path", "transaction"]
)
def test_incomplete_prefix_not_published_and_retriable(fault):
    e, commits = make_engine(2, fail=fault == "transaction")
    entry = e._pending_meta["/cache/h0"]
    manifest = e._offset_manifest_pending["h0"]
    if fault == "failed":
        entry.failed = True
    if fault == "missing":
        manifest.pop("b")
    if fault == "offset":
        manifest["b"] = ("h0/b.kvbin", None, 10, "raw")
    if fault == "wrong_path":
        manifest["b"] = ("h0/a.kvbin", 40, 10, "raw")
    e._finalize_pending_meta()
    assert e._v1_meta._get_cached_hash_exists("/cache/h0") is None
    assert "h0" not in e._offset_manifest_cache
    assert all(path not in e._offset_meta_cache for path in entry.layer_paths.values())
    assert all(
        path not in e._write_committed_tokens for path in entry.layer_paths.values()
    )
    assert not e._reserve_write_progress("h0/a.kvbin", 2048)
    assert not e._reserve_write_progress("h0/b.kvbin", 2048)
    if fault == "transaction":
        assert not commits and not e._write_committed_tokens
    else:
        assert len(commits) == 1 and len(commits[0]) == 3
        assert "/test/cache/h1" in commits[0]


def test_transaction_cannot_bypass_replication():
    e, _ = make_engine()
    manager = e._v1_meta._manager
    manager.endpoints.append("second")
    with pytest.raises(ValueError):
        manager.put_raw_transaction([("h", b"value")])


def test_transaction_exception_allows_later_batches_to_commit():
    e, commits = make_engine(33)
    manager = e._v1_meta._manager
    write = manager.put_raw_transaction
    attempts = []

    def fail_once(items):
        attempts.append(len(items))
        if len(attempts) == 1:
            raise TimeoutError
        write(items)

    manager.put_raw_transaction = fail_once
    e._finalize_pending_meta()
    assert attempts == [96, 3] and len(commits) == 1
    assert set(e._write_committed_tokens) == {"h32/a.kvbin", "h32/b.kvbin"}
    assert e._v1_meta._get_cached_hash_exists("/cache/h31") is None
    assert e._v1_meta._get_cached_hash_exists("/cache/h32") is True


@pytest.mark.parametrize("enabled,async_publish", [(False, False), (True, True)])
def test_original_publication_path_unchanged(enabled, async_publish):
    e, commits = make_engine()
    e._batch_publish = enabled
    e._async_store_publish = async_publish
    calls = []
    e._flush_offset_manifests = lambda: calls.append("manifest")
    e._publish_pending_hashes = lambda pending: calls.extend(pending)
    e._finalize_pending_meta()
    assert calls == ["manifest", "/cache/h0"]
    assert not commits
