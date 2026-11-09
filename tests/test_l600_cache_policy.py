import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_hash_cache_policy_markers_exist():
    text = (
        ROOT / "distributed_kv_manager/storage/v1/hash_cached_storage.py"
    ).read_text()
    assert "policy: str = \"lru\"" in text
    assert "\"lfu\"" in text
    assert "\"weighted\"" in text
    assert "weight_frequency" in text
    assert "prefix_score" in text


def test_storage_reads_l600_cache_policy_config():
    text = (ROOT / "distributed_kv_manager/storage/v1/storage.py").read_text()
    assert "v1_hash_cache_policy" in text
    assert "v1_hash_cache_log_metrics" in text
    assert "v1_hash_cache_weight_recency" in text
    assert "v1_hash_cache_weight_frequency" in text
    assert "v1_hash_cache_weight_prefix" in text


def test_cache_annotate_does_not_refresh_lru_recency():
    path = ROOT / "distributed_kv_manager/storage/v1/hash_cached_storage.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    annotate = None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "annotate":
            annotate = node
            break
    assert annotate is not None
    for node in ast.walk(annotate):
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            assert not (
                isinstance(target, ast.Attribute)
                and target.attr == "last_access"
            )
