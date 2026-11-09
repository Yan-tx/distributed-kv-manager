from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_v1_engine_has_dkv_metrics_marker():
    text = (ROOT / "distributed_kv_manager/engine/v1/v1_engine.py").read_text()
    assert "[dkv_metrics]" in text


def test_metadata_backend_marker_exists():
    text = (ROOT / "distributed_kv_manager/metadata/etcd.py").read_text()
    assert "[dkv_metadata_backend]" in text


def test_hash_cache_marker_exists():
    text = (
        ROOT / "distributed_kv_manager/storage/v1/hash_cached_storage.py"
    ).read_text()
    assert "[dkv_cache]" in text
